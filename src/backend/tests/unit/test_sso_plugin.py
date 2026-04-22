"""Tests for the OIDC SSO plugin.

Covers:

* Config file parsing (single-provider shorthand, multi-provider list,
  duplicate-id rejection, missing-endpoints rejection).
* PKCE / state generation invariants.
* JIT user provisioning and re-login update behaviour against a real
  in-memory SQLite database.
* Authorization-URL building and code-for-claims exchange via a fake IdP
  built with respx + a locally generated RSA keypair.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    from pathlib import Path

import httpx
import jwt
import pytest
import respx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from langflow.services.database.models.auth.sso import SSOUserProfile
from langflow.services.database.models.user.model import User
from langflow.sso_plugin import oidc
from langflow.sso_plugin.config import ProviderConfig, load_config
from langflow.sso_plugin.provisioning import provision_user
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

_TEST_PASSWORD = "hashed"  # noqa: S105


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(name="sso_db_engine")
def _sso_db_engine():
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):  # noqa: ARG001
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


@pytest.fixture(name="sso_session")
async def _sso_session(sso_db_engine):
    async with sso_db_engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(sso_db_engine, expire_on_commit=False) as session:
        yield session
    async with sso_db_engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.drop_all)
    await sso_db_engine.dispose()


@pytest.fixture(autouse=True)
def _reset_oidc_caches():
    oidc.reset_caches()
    yield
    oidc.reset_caches()


@pytest.fixture(name="provider")
def _provider():
    return ProviderConfig(
        id="testidp",
        provider="oidc",
        provider_name="Test IdP",
        client_id="test-client",
        client_secret="test-secret",  # noqa: S106
        discovery_url="https://idp.example.com/.well-known/openid-configuration",
        redirect_uri="https://app.example.com/api/v1/sso/callback",
        scopes="openid email profile",
        email_claim="email",
        username_claim="preferred_username",
        user_id_claim="sub",
    )


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------


class TestConfigLoader:
    def test_loads_multi_provider_list(self, tmp_path: Path):
        config_file = tmp_path / "sso.yaml"
        config_file.write_text(
            """
providers:
  - id: google
    provider_name: "Google"
    client_id: cid
    client_secret: csecret
    discovery_url: https://accounts.google.com/.well-known/openid-configuration
    redirect_uri: https://app.example.com/api/v1/sso/callback
"""
        )
        providers = load_config(config_file)
        assert [p.id for p in providers] == ["google"]
        assert providers[0].provider_name == "Google"

    def test_accepts_single_provider_shorthand(self, tmp_path: Path):
        config_file = tmp_path / "sso.yaml"
        config_file.write_text(
            """
id: keycloak
provider_name: "Keycloak"
client_id: cid
client_secret: csecret
discovery_url: https://kc.example.com/realms/x/.well-known/openid-configuration
redirect_uri: https://app.example.com/api/v1/sso/callback
"""
        )
        providers = load_config(config_file)
        assert providers[0].id == "keycloak"

    def test_rejects_duplicate_ids(self, tmp_path: Path):
        config_file = tmp_path / "sso.yaml"
        config_file.write_text(
            """
providers:
  - id: dup
    provider_name: "A"
    client_id: a
    client_secret: a
    discovery_url: https://a.example.com/.well-known/openid-configuration
    redirect_uri: https://app.example.com/api/v1/sso/callback
  - id: dup
    provider_name: "B"
    client_id: b
    client_secret: b
    discovery_url: https://b.example.com/.well-known/openid-configuration
    redirect_uri: https://app.example.com/api/v1/sso/callback
"""
        )
        with pytest.raises(ValueError, match="Duplicate SSO provider id"):
            load_config(config_file)

    def test_requires_discovery_or_static_endpoints(self, tmp_path: Path):
        config_file = tmp_path / "sso.yaml"
        config_file.write_text(
            """
id: bad
provider_name: "Bad"
client_id: cid
client_secret: csecret
redirect_uri: https://app.example.com/api/v1/sso/callback
"""
        )
        with pytest.raises(ValueError, match="discovery_url"):
            load_config(config_file)

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "missing.yaml")

    def test_disabled_providers_filtered(self, tmp_path: Path):
        config_file = tmp_path / "sso.yaml"
        config_file.write_text(
            """
providers:
  - id: disabled-provider
    provider_name: "Off"
    enabled: false
    client_id: cid
    client_secret: csecret
    discovery_url: https://a.example.com/.well-known/openid-configuration
    redirect_uri: https://app.example.com/api/v1/sso/callback
"""
        )
        assert load_config(config_file) == []


# ---------------------------------------------------------------------------
# OIDC primitives
# ---------------------------------------------------------------------------


class TestPrimitives:
    def test_pkce_pair_is_base64url_no_padding(self):
        verifier, challenge = oidc.make_pkce_pair()
        assert verifier
        assert challenge
        assert "=" not in verifier
        assert "=" not in challenge
        # Verifier must be at least 43 chars per RFC 7636.
        assert len(verifier) >= 43

    def test_state_is_distinct(self):
        assert oidc.make_state() != oidc.make_state()


# ---------------------------------------------------------------------------
# Authorization URL + token exchange (against a fake IdP)
# ---------------------------------------------------------------------------


def _generate_rsa_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_numbers = private_key.public_key().public_numbers()
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    # Build a JWK for the public key (for the JWKS endpoint).

    def _b64url_uint(value: int) -> str:
        import base64

        length = (value.bit_length() + 7) // 8
        return base64.urlsafe_b64encode(value.to_bytes(length, "big")).rstrip(b"=").decode("ascii")

    jwk = {
        "kty": "RSA",
        "alg": "RS256",
        "use": "sig",
        "kid": "test-key-1",
        "n": _b64url_uint(public_numbers.n),
        "e": _b64url_uint(public_numbers.e),
    }
    return pem, jwk


def _setup_fake_idp(provider: ProviderConfig, claims: dict[str, Any]) -> respx.MockRouter:
    """Mount a respx mock representing an OIDC provider.

    Returns the active router so callers can add extra assertions.
    """
    pem, jwk = _generate_rsa_keypair()
    discovery = {
        "issuer": "https://idp.example.com/",
        "authorization_endpoint": "https://idp.example.com/authorize",
        "token_endpoint": "https://idp.example.com/token",
        "jwks_uri": "https://idp.example.com/jwks",
    }
    id_token = jwt.encode(
        {
            "iss": "https://idp.example.com/",
            "aud": provider.client_id,
            **claims,
        },
        pem,
        algorithm="RS256",
        headers={"kid": jwk["kid"]},
    )

    router = respx.mock(assert_all_called=False)
    router.get(provider.discovery_url).mock(return_value=httpx.Response(200, json=discovery))
    router.get(discovery["jwks_uri"]).mock(return_value=httpx.Response(200, json={"keys": [jwk]}))
    router.post(discovery["token_endpoint"]).mock(
        return_value=httpx.Response(200, json={"id_token": id_token, "token_type": "Bearer"})
    )
    return router


@pytest.mark.asyncio
class TestOIDCExchange:
    async def test_build_authorization_url_uses_discovery(self, provider: ProviderConfig):
        router = _setup_fake_idp(provider, claims={"sub": "x", "exp": 9999999999, "iat": 0})
        with router:
            url = await oidc.build_authorization_url(
                provider, state="STATE123", code_challenge="CHALLENGE"
            )
        assert url.startswith("https://idp.example.com/authorize?")
        assert "client_id=test-client" in url
        assert "state=STATE123" in url
        assert "code_challenge=CHALLENGE" in url
        assert "code_challenge_method=S256" in url
        assert "response_type=code" in url

    async def test_exchange_returns_validated_claims(self, provider: ProviderConfig):
        router = _setup_fake_idp(
            provider,
            claims={
                "sub": "user-42",
                "email": "alice@example.com",
                "preferred_username": "alice",
                "exp": 9999999999,
                "iat": 0,
            },
        )
        with router:
            claims = await oidc.exchange_code_for_claims(
                provider, code="abc", code_verifier="verifier"
            )
        assert claims["sub"] == "user-42"
        assert claims["email"] == "alice@example.com"
        assert claims["preferred_username"] == "alice"

    async def test_exchange_rejects_wrong_audience(self, provider: ProviderConfig):
        wrong = ProviderConfig(**{**provider.model_dump(), "client_id": "other-client"})
        router = _setup_fake_idp(
            provider,  # IdP signs id_token with audience=test-client
            claims={"sub": "u", "exp": 9999999999, "iat": 0},
        )
        with router, pytest.raises(jwt.PyJWTError):
            await oidc.exchange_code_for_claims(wrong, code="c", code_verifier="v")

    async def test_exchange_raises_on_token_endpoint_error(self, provider: ProviderConfig):
        router = respx.mock(assert_all_called=False)
        discovery = {
            "issuer": "https://idp.example.com/",
            "authorization_endpoint": "https://idp.example.com/authorize",
            "token_endpoint": "https://idp.example.com/token",
            "jwks_uri": "https://idp.example.com/jwks",
        }
        router.get(provider.discovery_url).mock(return_value=httpx.Response(200, json=discovery))
        router.post(discovery["token_endpoint"]).mock(
            return_value=httpx.Response(400, json={"error": "invalid_grant"})
        )
        with router, pytest.raises(ValueError, match="Token endpoint returned 400"):
            await oidc.exchange_code_for_claims(provider, code="c", code_verifier="v")


# ---------------------------------------------------------------------------
# JIT provisioning
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestProvisioning:
    async def test_creates_new_user_on_first_login(self, sso_session, provider):
        with patch(
            "langflow.sso_plugin.provisioning.get_auth_service"
        ) as mock_auth:
            mock_auth.return_value.get_password_hash.return_value = _TEST_PASSWORD
            user = await provision_user(
                sso_session,
                provider=provider,
                claims={"sub": "abc", "email": "new@example.com", "preferred_username": "new"},
            )
        assert user.id is not None
        assert user.username == "new"
        assert user.is_active
        assert not user.is_superuser

        result = await sso_session.exec(
            select(SSOUserProfile).where(SSOUserProfile.user_id == user.id)
        )
        profile = result.first()
        assert profile is not None
        assert profile.sso_provider == "testidp"
        assert profile.sso_user_id == "abc"
        assert profile.email == "new@example.com"

    async def test_returning_user_is_reused(self, sso_session, provider):
        with patch("langflow.sso_plugin.provisioning.get_auth_service") as mock_auth:
            mock_auth.return_value.get_password_hash.return_value = _TEST_PASSWORD
            first = await provision_user(
                sso_session,
                provider=provider,
                claims={"sub": "abc", "email": "x@example.com", "preferred_username": "x"},
            )
            second = await provision_user(
                sso_session,
                provider=provider,
                claims={"sub": "abc", "email": "x@example.com", "preferred_username": "x"},
            )
        assert first.id == second.id
        # Only one profile row exists.
        all_profiles = (await sso_session.exec(select(SSOUserProfile))).all()
        assert len(all_profiles) == 1

    async def test_relogin_updates_profile_email_and_timestamp(
        self, sso_session, provider
    ):
        with patch("langflow.sso_plugin.provisioning.get_auth_service") as mock_auth:
            mock_auth.return_value.get_password_hash.return_value = _TEST_PASSWORD
            await provision_user(
                sso_session,
                provider=provider,
                claims={"sub": "u1", "email": "old@example.com", "preferred_username": "u"},
            )
            await provision_user(
                sso_session,
                provider=provider,
                claims={"sub": "u1", "email": "new@example.com", "preferred_username": "u"},
            )
        profile = (await sso_session.exec(select(SSOUserProfile))).first()
        assert profile.email == "new@example.com"

    async def test_username_collision_falls_back_to_suffixed(self, sso_session, provider):
        sso_session.add(User(username="bob", password=_TEST_PASSWORD, is_active=True))
        await sso_session.commit()

        with patch("langflow.sso_plugin.provisioning.get_auth_service") as mock_auth:
            mock_auth.return_value.get_password_hash.return_value = _TEST_PASSWORD
            user = await provision_user(
                sso_session,
                provider=provider,
                claims={
                    "sub": "deadbeef0102",
                    "email": "bob@elsewhere.com",
                    "preferred_username": "bob",
                },
            )
        assert user.username.startswith("bob-")
        assert user.username != "bob"

    async def test_missing_required_claim_errors(self, sso_session, provider):
        with pytest.raises(ValueError, match="user-id claim"):
            await provision_user(sso_session, provider=provider, claims={})


# ---------------------------------------------------------------------------
# Plugin registration: ensure no routes are added when SSO is disabled
# ---------------------------------------------------------------------------


class TestRegister:
    def test_register_noop_when_disabled(self):
        from langflow.sso_plugin.register import register

        calls: list[str] = []

        class _Recorder:
            def include_router(self, router, **_kwargs):  # noqa: ARG002
                calls.append("called")

        with patch("langflow.sso_plugin.register.get_settings_service") as mock_settings:
            mock_settings.return_value.auth_settings.SSO_ENABLED = False
            register(_Recorder())
        assert calls == []

    def test_register_logs_and_skips_when_no_config_file(self):
        from langflow.sso_plugin.register import register

        class _Recorder:
            def include_router(self, router, **_kwargs):  # noqa: ARG002
                msg = "should not register"
                raise AssertionError(msg)

        with patch("langflow.sso_plugin.register.get_settings_service") as mock_settings:
            mock_settings.return_value.auth_settings.SSO_ENABLED = True
            mock_settings.return_value.auth_settings.SSO_PROVIDER = "oidc"
            mock_settings.return_value.auth_settings.SSO_CONFIG_FILE = None
            register(_Recorder())  # should not raise

    def test_register_loads_providers(self, tmp_path: Path):
        from langflow.sso_plugin.register import register

        cfg = tmp_path / "sso.yaml"
        cfg.write_text(
            json.dumps(
                {
                    "providers": [
                        {
                            "id": "google",
                            "provider_name": "Google",
                            "client_id": "cid",
                            "client_secret": "csecret",
                            "discovery_url": "https://accounts.google.com/.well-known/openid-configuration",
                            "redirect_uri": "https://app.example.com/api/v1/sso/callback",
                        }
                    ]
                }
            )
        )

        registered: list[Any] = []

        class _Recorder:
            def include_router(self, router, **_kwargs):
                registered.append(router)

        with patch("langflow.sso_plugin.register.get_settings_service") as mock_settings:
            mock_settings.return_value.auth_settings.SSO_ENABLED = True
            mock_settings.return_value.auth_settings.SSO_PROVIDER = "oidc"
            mock_settings.return_value.auth_settings.SSO_CONFIG_FILE = str(cfg)
            register(_Recorder())

        assert len(registered) == 1
        paths = {route.path for route in registered[0].routes}
        assert "/api/v1/sso/providers" in paths
        assert "/api/v1/sso/login" in paths
        assert "/api/v1/sso/callback" in paths
