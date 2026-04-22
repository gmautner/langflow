"""JIT provisioning for SSO logins.

Given the validated ID-token claims, locate or create the corresponding
Langflow ``User`` and update the linked ``SSOUserProfile`` row.

The schema enforces ``SSOUserProfile.user_id`` UNIQUE, so each Langflow user is
linked to exactly one external identity. We therefore key matches on
``(sso_provider, sso_user_id)`` and reject IDs that would attach a second
profile to an existing user.
"""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from lfx.log.logger import logger
from sqlmodel import select

from langflow.services.database.models.auth.sso import SSOUserProfile
from langflow.services.database.models.user.model import User
from langflow.services.deps import get_auth_service

if TYPE_CHECKING:
    from sqlmodel.ext.asyncio.session import AsyncSession

    from langflow.sso_plugin.config import ProviderConfig


def _claim(claims: dict[str, Any], name: str) -> str | None:
    value = claims.get(name)
    if value is None:
        return None
    return str(value)


def _username_from_claims(provider: ProviderConfig, claims: dict[str, Any]) -> str:
    """Pick a username, falling back to email local-part then ``sub``."""
    candidate = _claim(claims, provider.username_claim)
    if candidate:
        return candidate
    email = _claim(claims, provider.email_claim)
    if email and "@" in email:
        return email.split("@", 1)[0]
    sub = _claim(claims, "sub")
    if sub:
        return f"{provider.id}:{sub}"
    msg = "ID token has no usable username, email, or sub claim"
    raise ValueError(msg)


async def _find_user_by_username(db: AsyncSession, username: str) -> User | None:
    result = await db.exec(select(User).where(User.username == username))
    return result.first()


async def provision_user(
    db: AsyncSession,
    *,
    provider: ProviderConfig,
    claims: dict[str, Any],
) -> User:
    """Find or create the Langflow user that corresponds to the SSO claims."""
    sso_user_id = _claim(claims, provider.user_id_claim)
    if not sso_user_id:
        msg = f"ID token missing user-id claim '{provider.user_id_claim}'"
        raise ValueError(msg)

    email = _claim(claims, provider.email_claim)
    desired_username = _username_from_claims(provider, claims)

    profile_result = await db.exec(
        select(SSOUserProfile).where(
            SSOUserProfile.sso_provider == provider.id,
            SSOUserProfile.sso_user_id == sso_user_id,
        )
    )
    profile = profile_result.first()

    user: User | None = None
    if profile:
        user_result = await db.exec(select(User).where(User.id == profile.user_id))
        user = user_result.first()

    if user is None:
        # Avoid colliding with an existing local username.
        username = desired_username
        if await _find_user_by_username(db, username):
            username = f"{desired_username}-{sso_user_id[:8]}"
        random_password = secrets.token_urlsafe(48)
        user = User(
            username=username,
            password=get_auth_service().get_password_hash(random_password),
            is_active=True,
            is_superuser=False,
            last_login_at=datetime.now(timezone.utc),
        )
        db.add(user)
        await db.flush()
        logger.info(f"SSO: provisioned new user '{user.username}' from provider '{provider.id}'")

    now = datetime.now(timezone.utc)
    if profile is None:
        profile = SSOUserProfile(
            id=uuid4(),
            user_id=user.id,
            sso_provider=provider.id,
            sso_user_id=sso_user_id,
            email=email,
            sso_last_login_at=now,
            created_at=now,
            updated_at=now,
        )
        db.add(profile)
    else:
        profile.email = email or profile.email
        profile.sso_last_login_at = now
        profile.updated_at = now
        db.add(profile)

    await db.flush()
    return user
