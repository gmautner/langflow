"""Minimal OIDC client used by the SSO plugin.

Implements only the authorization-code flow with PKCE that the plugin needs:
fetch the discovery document, exchange a code for tokens, verify the ID token
against the provider JWKS, and return the claims.

Built on dependencies already in Langflow (httpx, PyJWT, cryptography). No
extra third-party OIDC library is required.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

import httpx
import jwt
from jwt import PyJWK

if TYPE_CHECKING:
    from langflow.sso_plugin.config import ProviderConfig

_DISCOVERY_TIMEOUT = httpx.Timeout(10.0, connect=5.0)
_TOKEN_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
# Cache discovery docs for an hour. Providers are configured at startup, so this
# is a per-process cache; restart to pick up changes mid-run.
_DISCOVERY_TTL_SECONDS = 3600
_ALLOWED_ID_TOKEN_ALGS = ["RS256", "RS384", "RS512", "ES256", "ES384", "ES512"]


@dataclass
class _DiscoveryEntry:
    fetched_at: float
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    issuer: str | None


@dataclass
class _JwksEntry:
    fetched_at: float
    keys: list[dict[str, Any]]


_discovery_cache: dict[str, _DiscoveryEntry] = {}
_jwks_cache: dict[str, _JwksEntry] = {}
_JWKS_TTL_SECONDS = 3600


def make_pkce_pair() -> tuple[str, str]:
    """Return (code_verifier, code_challenge) for PKCE S256."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(64)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def make_state() -> str:
    return secrets.token_urlsafe(32)


async def _fetch_discovery(provider: ProviderConfig) -> _DiscoveryEntry:
    cached = _discovery_cache.get(provider.id)
    now = time.time()
    if cached and (now - cached.fetched_at) < _DISCOVERY_TTL_SECONDS:
        return cached

    if provider.has_static_endpoints():
        entry = _DiscoveryEntry(
            fetched_at=now,
            authorization_endpoint=provider.authorization_endpoint,  # type: ignore[arg-type]
            token_endpoint=provider.token_endpoint,  # type: ignore[arg-type]
            jwks_uri=provider.jwks_uri,  # type: ignore[arg-type]
            issuer=provider.issuer,
        )
        _discovery_cache[provider.id] = entry
        return entry

    async with httpx.AsyncClient(timeout=_DISCOVERY_TIMEOUT) as client:
        response = await client.get(provider.discovery_url)  # type: ignore[arg-type]
        response.raise_for_status()
        doc = response.json()

    try:
        entry = _DiscoveryEntry(
            fetched_at=now,
            authorization_endpoint=doc["authorization_endpoint"],
            token_endpoint=doc["token_endpoint"],
            jwks_uri=doc["jwks_uri"],
            issuer=doc.get("issuer"),
        )
    except KeyError as exc:
        msg = f"Discovery document for {provider.id} is missing required field: {exc}"
        raise ValueError(msg) from exc

    _discovery_cache[provider.id] = entry
    return entry


async def _fetch_jwks(provider_id: str, jwks_uri: str, *, force: bool = False) -> list[dict[str, Any]]:
    cached = _jwks_cache.get(provider_id)
    now = time.time()
    if cached and not force and (now - cached.fetched_at) < _JWKS_TTL_SECONDS:
        return cached.keys
    async with httpx.AsyncClient(timeout=_DISCOVERY_TIMEOUT) as client:
        response = await client.get(jwks_uri)
        response.raise_for_status()
        keys = response.json().get("keys") or []
    _jwks_cache[provider_id] = _JwksEntry(fetched_at=now, keys=keys)
    return keys


def _select_signing_key(keys: list[dict[str, Any]], id_token: str):
    """Pick the JWK that matches the id_token's ``kid`` (or the only key)."""
    header = jwt.get_unverified_header(id_token)
    kid = header.get("kid")
    if kid:
        for key in keys:
            if key.get("kid") == kid:
                return PyJWK(key)
        msg = f"No JWKS key matches id_token kid '{kid}'"
        raise ValueError(msg)
    if len(keys) == 1:
        return PyJWK(keys[0])
    msg = "id_token has no kid and JWKS exposes multiple keys"
    raise ValueError(msg)


async def build_authorization_url(
    provider: ProviderConfig, *, state: str, code_challenge: str
) -> str:
    """Construct the IdP authorization-endpoint URL for the auth-code flow."""
    discovery = await _fetch_discovery(provider)
    params = {
        "response_type": "code",
        "client_id": provider.client_id,
        "redirect_uri": provider.redirect_uri,
        "scope": provider.scopes,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    return f"{discovery.authorization_endpoint}?{urlencode(params)}"


async def exchange_code_for_claims(
    provider: ProviderConfig, *, code: str, code_verifier: str
) -> dict[str, Any]:
    """Exchange the authorization ``code`` for tokens and return validated ID-token claims."""
    discovery = await _fetch_discovery(provider)

    async with httpx.AsyncClient(timeout=_TOKEN_TIMEOUT) as client:
        response = await client.post(
            discovery.token_endpoint,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": provider.redirect_uri,
                "client_id": provider.client_id,
                "client_secret": provider.client_secret,
                "code_verifier": code_verifier,
            },
            headers={"Accept": "application/json"},
        )
    if response.is_error:
        # Don't include the upstream body verbatim; it can echo the secret back.
        msg = f"Token endpoint returned {response.status_code}"
        raise ValueError(msg)
    payload = response.json()
    id_token = payload.get("id_token")
    if not id_token:
        msg = "Token response did not contain an id_token"
        raise ValueError(msg)

    keys = await _fetch_jwks(provider.id, discovery.jwks_uri)
    try:
        signing_key = _select_signing_key(keys, id_token)
    except ValueError:
        # Key rotation: refetch once before giving up.
        keys = await _fetch_jwks(provider.id, discovery.jwks_uri, force=True)
        signing_key = _select_signing_key(keys, id_token)

    expected_issuer = provider.issuer or discovery.issuer
    decode_kwargs: dict[str, Any] = {
        "audience": provider.client_id,
        "options": {"require": ["exp", "iat", "sub"]},
    }
    if expected_issuer:
        decode_kwargs["issuer"] = expected_issuer

    return jwt.decode(
        id_token,
        signing_key.key,
        algorithms=_ALLOWED_ID_TOKEN_ALGS,
        **decode_kwargs,
    )


def reset_caches() -> None:
    """Clear the in-process discovery and JWKS caches. Used by tests."""
    _discovery_cache.clear()
    _jwks_cache.clear()
