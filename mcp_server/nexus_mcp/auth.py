"""OAuth 2.1 Resource Server token verification.

This server is a *resource server* only. It never issues tokens; an external
identity provider (Auth0, WorkOS, Stytch, Okta, Keycloak -- anything OIDC) acts
as the authorization server. We validate what it issued.

Configured entirely by URL, so the IdP is swappable without code changes:

    MCP_OAUTH_ISSUER      https://your-tenant.auth0.com/
    MCP_OAUTH_AUDIENCE    https://mcp.yourdomain.com   (must equal the server's canonical URI)
    MCP_OAUTH_JWKS_URI    optional; derived from the issuer when omitted
    MCP_ALLOWED_DOMAINS   optional, comma-separated: example.com,other.com
    MCP_EMAIL_CLAIM       optional; claim holding the user's email
"""

from __future__ import annotations

import logging
import os
import time

import anyio.to_thread
import jwt
from jwt import PyJWKClient
from mcp.server.auth.provider import AccessToken, TokenVerifier

logger = logging.getLogger(__name__)


def _split(value: str) -> list[str]:
    return [p.strip() for p in value.split(",") if p.strip()]


class IdPTokenVerifier(TokenVerifier):
    """Validates JWT access tokens issued by an external OIDC provider."""

    def __init__(
        self,
        issuer: str,
        audience: str,
        jwks_uri: str | None = None,
        allowed_domains: list[str] | None = None,
        email_claim: str | None = None,
        algorithms: list[str] | None = None,
    ) -> None:
        self.issuer = issuer.rstrip("/") + "/"
        self.audience = audience
        self.allowed_domains = [d.lower().lstrip("@") for d in (allowed_domains or [])]
        self.email_claim = email_claim
        self.algorithms = algorithms or ["RS256"]
        # (subject, scope string) pairs already logged -- see verify_token.
        # Bounded by users times distinct scope sets, so it does not grow.
        self._logged_scopes: set[tuple[str, str]] = set()
        uri = jwks_uri or f"{self.issuer}.well-known/jwks.json"
        # Caches keys in-process; refetches only when an unknown `kid` appears,
        # so key rotation is picked up without a restart.
        self._jwks = PyJWKClient(uri, cache_keys=True, lifespan=3600)

    def _decode(self, token: str) -> dict:
        signing_key = self._jwks.get_signing_key_from_jwt(token)
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=self.algorithms,
            # Audience binding is the load-bearing check. Without it, a token
            # minted for any *other* API in the same tenant would be accepted
            # here -- the confused-deputy hole the MCP spec calls out. RFC 8707
            # requires the resource server to verify it is the intended audience.
            audience=self.audience,
            issuer=self.issuer,
            options={"require": ["exp", "iat", "aud", "iss"]},
        )

    def _domain_ok(self, claims: dict) -> bool:
        """Optional second gate behind the IdP's own domain restriction.

        The IdP should refuse non-team logins outright, so no token ever exists
        for an outsider. This is defence in depth for when that rule is
        misconfigured -- but it only works if the email actually rides in the
        *access* token, which is not the default for most providers (it is
        normally an ID-token claim). Configure MCP_EMAIL_CLAIM only if you have
        added it; otherwise we cannot check and defer to the IdP.
        """
        if not self.allowed_domains:
            return True
        claim = self.email_claim or "email"
        email = claims.get(claim)
        if not email or not isinstance(email, str):
            logger.warning(
                "MCP_ALLOWED_DOMAINS is set but no %r claim is present in the "
                "access token; relying on the IdP's own restriction. Add the "
                "claim via an IdP action to enable this check.",
                claim,
            )
            return True
        domain = email.rsplit("@", 1)[-1].lower()
        if domain not in self.allowed_domains:
            logger.warning("Rejected token for non-allowed domain: %s", domain)
            return False
        return True

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            # PyJWKClient does blocking network I/O on a cache miss.
            claims = await anyio.to_thread.run_sync(self._decode, token)
        except jwt.ExpiredSignatureError:
            logger.info("Token rejected: expired")
            return None
        except jwt.InvalidAudienceError:
            logger.warning("Token rejected: wrong audience (expected %s)", self.audience)
            return None
        except jwt.InvalidIssuerError:
            logger.warning("Token rejected: wrong issuer (expected %s)", self.issuer)
            return None
        except jwt.PyJWTError as exc:
            logger.warning("Token rejected: %s", exc)
            return None
        except Exception as exc:
            # A JWKS fetch failure must not be mistaken for a bad token.
            logger.error("Token verification error (JWKS unreachable?): %s", exc)
            return None

        if not self._domain_ok(claims):
            return None

        scope = claims.get("scope") or ""
        scopes = scope.split() if isinstance(scope, str) else list(scope)

        # The only server-side view of what the IdP actually granted, and the
        # decisive evidence when a connection keeps dying at token expiry: if
        # offline_access is missing here, no refresh token was issued and the
        # client must re-authorise by hand -- which looks like a server fault
        # and is not. Logged once per subject and scope set, because at INFO on
        # every tool call this would drown the log. Safe without a lock:
        # verify_token runs on the event loop, so the set is never touched
        # concurrently.
        granted = " ".join(scopes)
        seen = (claims.get("sub") or "unknown", granted)
        if seen not in self._logged_scopes:
            self._logged_scopes.add(seen)
            logger.info(
                "Token accepted for %s; granted scopes: %s", seen[0], granted or "(none)"
            )

        return AccessToken(
            token=token,
            client_id=claims.get("azp") or claims.get("client_id") or "unknown",
            scopes=scopes,
            expires_at=claims.get("exp"),
            resource=self.audience,
            subject=claims.get("sub"),
            claims=claims,
        )


def verifier_from_env() -> IdPTokenVerifier | None:
    """Build the verifier from environment, or None when auth is not configured."""
    issuer = os.environ.get("MCP_OAUTH_ISSUER", "").strip()
    audience = os.environ.get("MCP_OAUTH_AUDIENCE", "").strip()
    if not issuer or not audience:
        return None
    return IdPTokenVerifier(
        issuer=issuer,
        audience=audience,
        jwks_uri=os.environ.get("MCP_OAUTH_JWKS_URI", "").strip() or None,
        allowed_domains=_split(os.environ.get("MCP_ALLOWED_DOMAINS", "")),
        email_claim=os.environ.get("MCP_EMAIL_CLAIM", "").strip() or None,
    )
