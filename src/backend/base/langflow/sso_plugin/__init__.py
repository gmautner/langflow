"""OIDC single sign-on plugin for Langflow.

Self-contained plugin that uses the upstream ``langflow.plugins`` entry point
(see ``langflow.plugin_routes``) and the upstream ``SSOConfig`` /
``SSOUserProfile`` tables. Lives in its own package so it can be carried across
forks/upgrades with minimal merge conflicts.

Activate by setting ``LANGFLOW_SSO_ENABLED=true`` and pointing
``LANGFLOW_SSO_CONFIG_FILE`` at a YAML file (see ``config.py`` for format).
"""

from langflow.sso_plugin.register import register

__all__ = ["register"]
