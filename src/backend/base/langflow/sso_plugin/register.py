"""Plugin entry point.

Registered via the ``langflow.plugins`` entry-point group in ``pyproject.toml``.
``langflow.plugin_routes.load_plugin_routes`` invokes :func:`register` at app
startup; if SSO is not enabled in settings, the function is a no-op so the
plugin imposes zero runtime cost when unused.
"""

from __future__ import annotations

from lfx.log.logger import logger

from langflow.services.deps import get_settings_service
from langflow.sso_plugin.config import load_config
from langflow.sso_plugin.routes import build_router


def register(app) -> None:
    """Register SSO routes on the given app wrapper if SSO is enabled."""
    settings = get_settings_service().auth_settings
    if not getattr(settings, "SSO_ENABLED", False):
        logger.debug("SSO plugin not loaded: LANGFLOW_SSO_ENABLED is false")
        return
    if getattr(settings, "SSO_PROVIDER", "jwt") not in ("oidc", "jwt"):
        logger.warning(
            "SSO plugin only supports OIDC; SSO_PROVIDER='%s' is not handled.",
            settings.SSO_PROVIDER,
        )
        return
    config_path = getattr(settings, "SSO_CONFIG_FILE", None)
    if not config_path:
        logger.error("SSO plugin: LANGFLOW_SSO_ENABLED=true but LANGFLOW_SSO_CONFIG_FILE is not set")
        return

    try:
        providers = load_config(config_path)
    except Exception:  # noqa: BLE001 - want to swallow any config error so plugin failure can't take down the app
        logger.exception("SSO plugin: failed to load config file %s", config_path)
        return

    if not providers:
        logger.warning("SSO plugin: config file %s has no enabled providers", config_path)
        return

    router = build_router(providers)
    app.include_router(router)
    logger.info(
        "SSO plugin registered with %d provider(s): %s",
        len(providers),
        ", ".join(p.id for p in providers),
    )
