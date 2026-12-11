"""
The MCP server object, and who is calling it.

Two ways to run, same as keyword-research-mcp:

  stdio (default)      on one person's computer; signs in to NEXUS with their own API key.
  MCP_TRANSPORT=http   hosted for the team; people sign in through Auth0. Requires MCP_OAUTH_ISSUER
                       and MCP_OAUTH_AUDIENCE, and refuses to start without them.

NEXUS recordings belong to people, so over HTTP every call to NEXUS is made as the signed-in person,
identified by the email in their token (MCP_EMAIL_CLAIM, added by an Auth0 action; see HOSTING.md).
"""
from __future__ import annotations

import functools
import os
from urllib.parse import urlparse

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from nexus_mcp.api import NexusClient, NexusError
from nexus_mcp.auth import verifier_from_env
from nexus_mcp.video_links import SITES


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _enabled(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() not in ("0", "false", "no", "off")


HOSTED = _env("MCP_TRANSPORT", "stdio").lower() in ("http", "streamable-http")
# Sites whose video links people may give: all unless set, "off" = none. Hosted, the
# backend does the downloading and checks its own copy of this setting too.
VIDEO_SITES = frozenset(SITES) & {
    name.strip() for name in _env("VIDEO_SITES", ",".join(SITES)).lower().split(",")}


def build_server(instructions: str) -> FastMCP:
    if not HOSTED:
        return FastMCP("nexus", instructions=instructions, log_level="WARNING")

    verifier = verifier_from_env()
    if verifier is None:
        raise RuntimeError(
            "MCP_TRANSPORT=http requires sign-in to be configured: set MCP_OAUTH_ISSUER and MCP_OAUTH_AUDIENCE. "
            "Without it, anyone who finds the URL could read your team's recordings."
        )
    if not _env("MCP_EMAIL_CLAIM"):
        raise RuntimeError(
            "Set MCP_EMAIL_CLAIM to the access-token claim holding the person's email (HOSTING.md, step 1). "
            "It decides whose recordings they can see."
        )
    if not _env("NEXUS_API_URL") or not _env("MCP_SERVICE_TOKEN"):
        raise RuntimeError("Set NEXUS_API_URL and MCP_SERVICE_TOKEN (the same token as on the NEXUS backend).")

    audience = os.environ["MCP_OAUTH_AUDIENCE"].strip()
    hostname = _env("MCP_PUBLIC_HOSTNAME", urlparse(audience).hostname or "")
    return FastMCP(
        "nexus",
        instructions=instructions,
        log_level="WARNING",
        token_verifier=verifier,
        auth=AuthSettings(
            issuer_url=os.environ["MCP_OAUTH_ISSUER"].strip(),
            # The server's public address: both the resource indicator (RFC 8707)
            # and the audience tokens are checked against.
            resource_server_url=audience,
            # Also advertised as scopes_supported, which is what makes clients ask
            # Auth0 for offline_access and so get a refresh token.
            required_scopes=[s.strip() for s in _env("MCP_REQUIRED_SCOPES").split(",") if s.strip()] or None,
        ),
        host=_env("MCP_HOST", "127.0.0.1"),
        port=int(_env("MCP_PORT", "8082")),
        streamable_http_path=_env("MCP_PATH", "/mcp"),
        # No server-side session to expire, and restarts are invisible to people.
        stateless_http=_enabled("MCP_STATELESS", True),
        transport_security=TransportSecuritySettings(
            allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*", hostname],
            allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*", f"https://{hostname}"],
        ),
    )


def public_address() -> str:
    """Where a person's browser reaches NEXUS. Hosted, it shares this server's public address."""
    if not HOSTED:
        return _env("NEXUS_API_URL").rstrip("/")
    address = urlparse(os.environ["MCP_OAUTH_AUDIENCE"].strip())
    return f"{address.scheme}://{address.netloc}"


def signed_in_email() -> str:
    """The caller's email from their verified Auth0 token. Never taken from tool input."""
    token = get_access_token()
    email = (token.claims or {}).get(_env("MCP_EMAIL_CLAIM")) if token else None
    if not isinstance(email, str) or "@" not in email:
        raise NexusError(
            "Your sign-in doesn't include an email address, so NEXUS can't tell which recordings are yours. "
            "Ask whoever runs this server to check the Auth0 email action."
        )
    return email.strip().lower()


def _hosted_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {_env('MCP_SERVICE_TOKEN')}",
        "X-Nexus-User-Email": signed_in_email(),
    }


@functools.lru_cache(maxsize=1)
def client() -> NexusClient:
    """One connection pool. Over HTTP the identity is worked out again for every request."""
    if HOSTED:
        return NexusClient(_env("NEXUS_API_URL"), _hosted_headers)
    url, key = _env("NEXUS_API_URL"), _env("NEXUS_API_KEY")
    if not url or not key:
        raise NexusError(
            "Set NEXUS_API_URL and NEXUS_API_KEY for this MCP server. "
            "Create a key in the NEXUS dashboard under Settings → API Tokens."
        )
    return NexusClient(url, lambda: {"Authorization": f"Bearer {key}"})
