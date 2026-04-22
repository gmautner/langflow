"""SSO configuration loader.

Reads a YAML config file referenced by ``LANGFLOW_SSO_CONFIG_FILE`` and returns
validated :class:`ProviderConfig` objects. The file may declare one or more
providers under a top-level ``providers`` list, e.g.::

    providers:
      - id: google
        provider: oidc
        provider_name: "Google"
        client_id: "..."
        client_secret: "..."
        discovery_url: "https://accounts.google.com/.well-known/openid-configuration"
        redirect_uri: "https://langflow.example.com/api/v1/sso/callback"
        scopes: "openid email profile"
        email_claim: "email"
        username_claim: "email"
        user_id_claim: "sub"

Single-provider shorthand (no ``providers`` list) is also accepted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class ProviderConfig(BaseModel):
    """One OIDC provider configuration."""

    id: str = Field(description="URL-safe identifier used in /sso/login?provider=<id>")
    provider: str = Field(default="oidc")
    provider_name: str = Field(description="Human-readable name shown on the login button")
    enabled: bool = True
    client_id: str
    client_secret: str
    discovery_url: str | None = None
    authorization_endpoint: str | None = None
    token_endpoint: str | None = None
    jwks_uri: str | None = None
    issuer: str | None = None
    redirect_uri: str
    scopes: str = "openid email profile"
    email_claim: str = "email"
    username_claim: str = "preferred_username"
    user_id_claim: str = "sub"

    @field_validator("provider")
    @classmethod
    def _only_oidc(cls, value: str) -> str:
        if value != "oidc":
            msg = f"Only 'oidc' provider is supported in this build, got '{value}'"
            raise ValueError(msg)
        return value

    def has_static_endpoints(self) -> bool:
        return bool(self.authorization_endpoint and self.token_endpoint and self.jwks_uri)


class SSOConfigFile(BaseModel):
    providers: list[ProviderConfig]


def load_config(path: str | Path) -> list[ProviderConfig]:
    """Load and validate an SSO config file. Returns the list of enabled providers."""
    raw_path = Path(path)
    if not raw_path.is_file():
        msg = f"SSO config file not found: {raw_path}"
        raise FileNotFoundError(msg)

    with raw_path.open("r", encoding="utf-8") as fh:
        data: Any = yaml.safe_load(fh) or {}

    if isinstance(data, dict) and "providers" not in data:
        # Single-provider shorthand
        data = {"providers": [data]}

    parsed = SSOConfigFile.model_validate(data)
    seen: set[str] = set()
    enabled: list[ProviderConfig] = []
    for provider in parsed.providers:
        if not provider.enabled:
            continue
        if provider.id in seen:
            msg = f"Duplicate SSO provider id: {provider.id}"
            raise ValueError(msg)
        seen.add(provider.id)
        if not provider.discovery_url and not provider.has_static_endpoints():
            msg = (
                f"Provider '{provider.id}' must define either 'discovery_url' or all of "
                "'authorization_endpoint', 'token_endpoint', 'jwks_uri'"
            )
            raise ValueError(msg)
        enabled.append(provider)
    return enabled
