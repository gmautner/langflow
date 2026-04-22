"""SSO plugin FastAPI routes.

Three endpoints, all under ``/api/v1/sso``:

* ``GET /providers`` - public list of enabled providers (id + name) so the
  frontend can render login buttons.
* ``GET /login?provider=<id>`` - generates state + PKCE, stores them in a
  short-lived signed cookie, and redirects to the provider's authorization
  endpoint.
* ``GET /callback?code=...&state=...`` - validates state, exchanges the code
  for an ID token, JIT-provisions the user, sets the standard Langflow cookies
  (``access_token_lf`` / ``refresh_token_lf`` / ``apikey_tkn_lflw``) and
  redirects to ``/``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import jwt
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from lfx.log.logger import logger
from pydantic import BaseModel

from langflow.api.utils.core import DbSession  # noqa: TC001 - FastAPI evaluates Annotated[..., Depends(...)] at runtime
from langflow.initial_setup.setup import get_or_create_default_folder
from langflow.services.deps import get_auth_service, get_settings_service, get_variable_service
from langflow.sso_plugin import oidc
from langflow.sso_plugin.provisioning import provision_user

if TYPE_CHECKING:
    from langflow.sso_plugin.config import ProviderConfig

_STATE_COOKIE = "lf_sso_state"
_STATE_MAX_AGE_SECONDS = 600  # 10 minutes
_STATE_JWT_ALG = "HS256"
_STATE_JWT_AUDIENCE = "langflow-sso-state"


class _ProviderSummary(BaseModel):
    id: str
    name: str


class _ProvidersResponse(BaseModel):
    providers: list[_ProviderSummary]


def _state_secret() -> str:
    return get_settings_service().auth_settings.SECRET_KEY.get_secret_value()


def _encode_state(payload: dict[str, Any]) -> str:
    now = datetime.now(timezone.utc)
    body = {
        **payload,
        "iat": now,
        "exp": now + timedelta(seconds=_STATE_MAX_AGE_SECONDS),
        "aud": _STATE_JWT_AUDIENCE,
    }
    return jwt.encode(body, _state_secret(), algorithm=_STATE_JWT_ALG)


def _decode_state(token: str) -> dict[str, Any]:
    return jwt.decode(
        token,
        _state_secret(),
        algorithms=[_STATE_JWT_ALG],
        audience=_STATE_JWT_AUDIENCE,
    )


def build_router(providers: list[ProviderConfig], post_login_redirect: str = "/") -> APIRouter:
    """Construct the SSO router bound to a configured set of providers."""
    router = APIRouter(prefix="/api/v1/sso", tags=["SSO"])
    by_id: dict[str, ProviderConfig] = {p.id: p for p in providers}

    @router.get("/providers", response_model=_ProvidersResponse, include_in_schema=False)
    async def list_providers() -> _ProvidersResponse:
        return _ProvidersResponse(
            providers=[_ProviderSummary(id=p.id, name=p.provider_name) for p in providers]
        )

    @router.get("/login", include_in_schema=False)
    async def sso_login(provider: str) -> RedirectResponse:
        cfg = by_id.get(provider)
        if cfg is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown SSO provider")

        state = oidc.make_state()
        verifier, challenge = oidc.make_pkce_pair()
        try:
            authorization_url = await oidc.build_authorization_url(
                cfg, state=state, code_challenge=challenge
            )
        except Exception as exc:
            logger.error(f"SSO: failed to build authorization URL for '{provider}': {exc}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="SSO provider is unavailable",
            ) from exc

        token = _encode_state({"provider": provider, "state": state, "verifier": verifier})
        auth_settings = get_settings_service().auth_settings
        response = RedirectResponse(url=authorization_url, status_code=status.HTTP_302_FOUND)
        response.set_cookie(
            _STATE_COOKIE,
            token,
            max_age=_STATE_MAX_AGE_SECONDS,
            httponly=True,
            samesite="lax",
            secure=auth_settings.ACCESS_SECURE,
            domain=auth_settings.COOKIE_DOMAIN,
            path="/api/v1/sso",
        )
        return response

    @router.get("/callback", include_in_schema=False)
    async def sso_callback(
        request: Request,
        db: DbSession,
        code: str | None = None,
        state: str | None = None,
        error: str | None = None,
    ) -> RedirectResponse:
        if error:
            logger.warning(f"SSO: provider returned error: {error}")
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"SSO error: {error}")
        if not code or not state:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing code or state parameter",
            )

        cookie_value = request.cookies.get(_STATE_COOKIE)
        if not cookie_value:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing SSO state cookie")
        try:
            payload: dict[str, Any] = _decode_state(cookie_value)
        except jwt.PyJWTError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid SSO state cookie"
            ) from exc

        if payload.get("state") != state:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="State mismatch")

        provider_id = payload.get("provider")
        cfg = by_id.get(provider_id) if isinstance(provider_id, str) else None
        if cfg is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown SSO provider")

        verifier = payload.get("verifier")
        if not isinstance(verifier, str):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Malformed SSO state")

        try:
            claims = await oidc.exchange_code_for_claims(cfg, code=code, code_verifier=verifier)
        except Exception as exc:
            logger.error(f"SSO: token exchange failed for '{cfg.id}': {exc}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="SSO authentication failed"
            ) from exc

        try:
            user = await provision_user(db, provider=cfg, claims=claims)
        except Exception as exc:
            logger.error(f"SSO: provisioning failed for '{cfg.id}': {exc}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Could not provision SSO user",
            ) from exc

        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="User account is disabled"
            )

        auth = get_auth_service()
        tokens = await auth.create_user_tokens(user_id=user.id, db=db, update_last_login=True)
        await get_variable_service().initialize_user_variables(user.id, db)
        _ = await get_or_create_default_folder(db, user.id)
        if get_settings_service().settings.agentic_experience:
            from langflow.api.utils.mcp.agentic_mcp import initialize_agentic_user_variables

            await initialize_agentic_user_variables(user.id, db)

        auth_settings = get_settings_service().auth_settings
        response = RedirectResponse(url=post_login_redirect, status_code=status.HTTP_302_FOUND)
        response.delete_cookie(_STATE_COOKIE, path="/api/v1/sso")
        response.set_cookie(
            "refresh_token_lf",
            tokens["refresh_token"],
            httponly=auth_settings.REFRESH_HTTPONLY,
            samesite=auth_settings.REFRESH_SAME_SITE,
            secure=auth_settings.REFRESH_SECURE,
            expires=auth_settings.REFRESH_TOKEN_EXPIRE_SECONDS,
            domain=auth_settings.COOKIE_DOMAIN,
        )
        response.set_cookie(
            "access_token_lf",
            tokens["access_token"],
            httponly=auth_settings.ACCESS_HTTPONLY,
            samesite=auth_settings.ACCESS_SAME_SITE,
            secure=auth_settings.ACCESS_SECURE,
            expires=auth_settings.ACCESS_TOKEN_EXPIRE_SECONDS,
            domain=auth_settings.COOKIE_DOMAIN,
        )
        response.set_cookie(
            "apikey_tkn_lflw",
            str(user.store_api_key or ""),
            httponly=auth_settings.ACCESS_HTTPONLY,
            samesite=auth_settings.ACCESS_SAME_SITE,
            secure=auth_settings.ACCESS_SECURE,
            expires=None,
            domain=auth_settings.COOKIE_DOMAIN,
        )
        # Surface a tiny header for tests/observability without leaking claims.
        response.headers["X-SSO-Provider"] = cfg.id
        return response

    return router
