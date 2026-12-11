# backend/services/webhook_service.py
"""
NEXUS Backend - Webhook delivery for programmatic API integrations.

On pipeline completion/failure a signed JSON payload is POSTed to the caller's
registered callback_url. Signature: HMAC-SHA256 of the raw body with
WEBHOOK_SIGNING_SECRET, sent as `X-Nexus-Signature: sha256=<hex>`. Consumers must
verify with a timing-safe comparison (hmac.compare_digest).

SSRF defense: validate_callback_url() requires every resolved address to be
globally routable (ipaddress.is_global — blocks RFC-1918, loopback, link-local
incl. 169.254.169.254, CGNAT 100.64/10 incl. 100.100.100.200, IPv4-mapped IPv6).
It is called at submit time and again before each delivery attempt, and the
delivery connects to the address that was validated (Host header + TLS SNI keep
the original hostname), so a DNS answer that changes between check and connect
(rebinding) can't redirect the request.

Per-request callback_url deliveries are signed with a per-user secret derived
from WEBHOOK_SIGNING_SECRET (callback_secret_for_user), so one tenant can't forge
another tenant's webhooks. Managed endpoints use their own whsec_ secret.
"""
import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import socket
import urllib.parse
import uuid as _uuid
from datetime import datetime, timezone
from typing import Optional

import httpx
from fastapi import HTTPException

logger = logging.getLogger("nexus.backend.webhooks")

WEBHOOK_SIGNING_SECRET = os.getenv("WEBHOOK_SIGNING_SECRET", "")
WEBHOOK_MAX_ATTEMPTS = int(os.getenv("WEBHOOK_MAX_ATTEMPTS", "3"))
WEBHOOK_TIMEOUT_SECONDS = float(os.getenv("WEBHOOK_TIMEOUT_SECONDS", "10"))


def _is_public(ip: "ipaddress.IPv4Address | ipaddress.IPv6Address") -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


async def validate_callback_url(url: str) -> list[str]:
    """validate_public_url for a webhook target."""
    return await validate_public_url(url, "callback_url")


async def validate_public_url(url: str, label: str) -> list[str]:
    """
    Raise HTTPException(422) unless the URL is http(s) and EVERY A/AAAA record
    of its host is a public address. Returns the validated IPs (resolution runs
    on the event loop's resolver, not a blocking socket call).
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(422, f"{label} must be http(s)")
    host = parsed.hostname
    if not host:
        raise HTTPException(422, f"{label} has no host")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise HTTPException(422, f"{label} host does not resolve")
    ips: list[str] = []
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not _is_public(ip):
            raise HTTPException(422, f"{label} resolves to a disallowed (non-public) address")
        if str(ip) not in ips:
            ips.append(str(ip))
    if not ips:
        raise HTTPException(422, f"{label} host does not resolve")
    return ips


def _pinned_request(url: str, ip: str) -> tuple[str, dict, dict]:
    """
    Rewrite `url` to connect to the already-validated `ip`.
    Returns (url_with_ip, extra_headers, httpx_extensions): the Host header and
    TLS SNI keep the original hostname, so virtual hosting and certificate
    verification still apply to that name.
    """
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    ip_host = f"[{ip}]" if ":" in ip else ip
    netloc = f"{ip_host}:{parsed.port}" if parsed.port else ip_host
    host_header = f"{host}:{parsed.port}" if parsed.port else host
    extensions = {"sni_hostname": host} if parsed.scheme == "https" else {}
    return urllib.parse.urlunparse(parsed._replace(netloc=netloc)), {"Host": host_header}, extensions


def callback_secret_for_user(user_id: str) -> Optional[str]:
    """
    Per-user signing secret for per-request callback_url webhooks:
    HMAC(WEBHOOK_SIGNING_SECRET, user_id). None when the global secret is unset.
    Exposed to the user via GET /v1/webhooks/callback-secret.
    """
    if not WEBHOOK_SIGNING_SECRET or not user_id:
        return None
    digest = hmac.new(
        WEBHOOK_SIGNING_SECRET.encode("utf-8"), str(user_id).encode("utf-8"), hashlib.sha256,
    ).hexdigest()
    return f"whcb_{digest}"


def _sign(body: bytes, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


async def deliver_webhook(
    *,
    session_id: str,
    event: str,
    payload: dict,
    callback_url: str,
    key_id: Optional[str],
    pool,
    secret: Optional[str] = None,
) -> None:
    """
    Sign + POST the payload with retries; record the attempt in webhook_deliveries.
    Signs with `secret` (a managed endpoint's whsec_… or the user's derived
    callback secret). No secret → not delivered (an unsigned or shared-secret
    webhook can be forged). Never raises — webhook failures are non-fatal.
    """
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    signature = _sign(body, secret) if secret else None

    # Audit row first (delivered=false) so a crash mid-delivery is still recorded.
    delivery_id = None
    try:
        row = await pool.fetchrow(
            """
            INSERT INTO webhook_deliveries
                (session_id, key_id, callback_url, event, payload)
            VALUES ($1, $2, $3, $4, $5::jsonb)
            RETURNING id
            """,
            _uuid.UUID(session_id) if session_id else None,
            _uuid.UUID(key_id) if key_id else None,
            callback_url,
            event,
            json.dumps(payload),
        )
        delivery_id = row["id"] if row else None
    except Exception as exc:
        logger.warning("[%s] webhook audit insert failed (continuing): %s", session_id, exc)

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "NEXUS-Webhook/1",
        "X-Nexus-Event": event,
        "X-Nexus-Signature": f"sha256={signature}",
        "X-Nexus-Delivery": str(delivery_id) if delivery_id else "",
    }

    last_status: Optional[int] = None
    last_error: Optional[str] = None
    delivered = False
    attempt = 0

    if signature is None:
        last_error = "signing secret not configured"
    else:
        for attempt in range(1, max(WEBHOOK_MAX_ATTEMPTS, 1) + 1):
            try:
                # Re-resolve + re-validate each attempt, then connect to that IP.
                ips = await validate_callback_url(callback_url)
                pinned_url, host_header, extensions = _pinned_request(callback_url, ips[0])
                async with httpx.AsyncClient(timeout=WEBHOOK_TIMEOUT_SECONDS) as client:
                    resp = await client.post(
                        pinned_url, content=body,
                        headers={**headers, **host_header}, extensions=extensions,
                    )
                last_status = resp.status_code
                if 200 <= resp.status_code < 300:
                    delivered = True
                    break
            except HTTPException as exc:
                last_error = f"blocked: {exc.detail}"
                break  # SSRF block — do not retry
            except Exception as exc:
                last_error = str(exc)
            if attempt < WEBHOOK_MAX_ATTEMPTS:
                await asyncio.sleep(2 ** attempt)  # 2s, 4s, 8s …

    if delivery_id is not None:
        try:
            await pool.execute(
                """
                UPDATE webhook_deliveries
                SET attempts = $2, delivered = $3, last_status = $4,
                    last_error = $5, delivered_at = $6
                WHERE id = $1
                """,
                delivery_id,
                attempt,
                delivered,
                last_status,
                last_error,
                datetime.now(timezone.utc) if delivered else None,
            )
        except Exception as exc:
            logger.warning("[%s] webhook audit update failed: %s", session_id, exc)

    if delivered:
        logger.info("[%s] Webhook delivered (%s) → %s", session_id, event, callback_url)
    else:
        logger.warning(
            "[%s] Webhook delivery failed (%s) after %d attempts: status=%s error=%s",
            session_id, event, attempt, last_status, last_error,
        )
