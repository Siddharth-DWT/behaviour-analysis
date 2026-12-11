# backend/core/account_provisioning.py
"""
Create a NEXUS account the first time someone signs in through Auth0 (Claude).

MCP_AUTO_CREATE_ACCOUNTS lists who may get one: email domains and/or full
addresses, comma separated ("company.com, ana@gmail.com"). Empty = nobody, and
"*" = anyone Auth0 lets in. The list is explicit because an Auth0 tenant can
allow public sign-ups, and every account can spend transcription and AI credit.
"""
import logging
import os
from typing import Optional

from core.database import DEV_ORG_ID

logger = logging.getLogger("nexus.backend.accounts")


def _allowed_entries() -> frozenset[str]:
    raw = os.getenv("MCP_AUTO_CREATE_ACCOUNTS", "")
    return frozenset(e.strip().lower().lstrip("@") for e in raw.split(",") if e.strip())


def may_create(email: str) -> bool:
    allowed = _allowed_entries()
    return "*" in allowed or email in allowed or email.rpartition("@")[2] in allowed


# An unverified row for this address was made by whoever typed it into the
# sign-up form, with a password of their choosing. Auth0 has now proved who owns
# the address, so that password is dropped. Otherwise it would start working and
# let them into this person's recordings. Verified and deactivated accounts are
# left alone.
_CLAIM_ACCOUNT_SQL = """
    INSERT INTO users (org_id, email, name, full_name, role, is_verified)
    VALUES ($1, $2, $3, $3, 'member', true)
    ON CONFLICT (email) DO UPDATE
        SET is_verified = true, password_hash = NULL, role = 'member', updated_at = NOW()
        WHERE users.is_active AND NOT users.is_verified
    RETURNING id
"""


async def create_account(pool, email: str) -> bool:
    """
    Give `email` (lower case, verified by Auth0) an account if the list allows it.
    True when one was created or claimed; safe to call twice at once. The account
    has no password: the person sets one with "Forgot password" if they want the
    dashboard too.
    """
    if not may_create(email):
        return False
    name = email.partition("@")[0].replace(".", " ").replace("_", " ").title()
    created: Optional[object] = await pool.fetchval(_CLAIM_ACCOUNT_SQL, DEV_ORG_ID, email, name)
    if created:
        logger.info("Created NEXUS account %s on first Auth0 sign-in", created)
    return created is not None
