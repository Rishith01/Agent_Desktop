from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from pydantic import SecretStr

logger = logging.getLogger(__name__)

SERVICE_NAME = "omnidesk"
REDACTED = "***"

PROVIDER_ENV: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "telegram": "TELEGRAM_BOT_TOKEN",
    "omnidesk-ws": "OMNIDESK_WS_TOKEN",
}

_PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")

_TOKEN_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"sk-(?:ant|or|proj)-[0-9A-Za-z_\-]{10,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{16,}"),
    re.compile(r"gsk_[0-9A-Za-z]{16,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"),
)
_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|key|token|secret|authorization|x-goog-api-key|x-api-key)"
    r"(\"?\s*[=:]\s*\"?)([^\s&\"',;}]{8,})"
)


class KeyringBackend(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None: ...

    def set_password(self, service_name: str, username: str, password: str) -> None: ...

    def delete_password(self, service_name: str, username: str) -> None: ...


class KeyVaultError(RuntimeError):
    pass


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    for secret in sorted({s for s in secrets if s and len(s) >= 6}, key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    for pattern in _TOKEN_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return _ASSIGNMENT_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)


class KeyVault:
    def __init__(
        self,
        *,
        backend: KeyringBackend | None = None,
        env: Mapping[str, str] | None = None,
        service: str = SERVICE_NAME,
    ) -> None:
        self._backend = backend
        self._env = os.environ if env is None else env
        self._service = service
        self._seen: set[str] = set()

    def get(self, provider: str) -> SecretStr | None:
        name = _normalize(provider)
        value: str | None = None
        try:
            value = self._keyring().get_password(self._service, name)
        except Exception as exc:
            logger.warning("keyring read failed for %s (%s)", name, type(exc).__name__)
        if not value:
            value = self._env.get(_env_name(name)) or None
        if not value:
            return None
        value = value.strip()
        self._seen.add(value)
        return SecretStr(value)

    def has(self, provider: str) -> bool:
        return self.get(provider) is not None

    def set(self, provider: str, key: str | SecretStr) -> None:
        name = _normalize(provider)
        raw = (key.get_secret_value() if isinstance(key, SecretStr) else key).strip()
        if not raw:
            raise ValueError("key must not be empty")
        try:
            self._keyring().set_password(self._service, name, raw)
        except Exception as exc:
            error = KeyVaultError(f"could not store key for {name} ({type(exc).__name__})")
        else:
            self._seen.add(raw)
            return
        raise error

    def delete(self, provider: str) -> bool:
        name = _normalize(provider)
        try:
            self._keyring().delete_password(self._service, name)
        except Exception:
            return False
        return True

    def redact(self, text: str) -> str:
        env_values = (self._env.get(var, "") for var in PROVIDER_ENV.values())
        return redact(text, [*self._seen, *env_values])

    def _keyring(self) -> Any:
        if self._backend is None:
            import keyring

            self._backend = keyring
        return self._backend


def _normalize(provider: str) -> str:
    name = provider.strip().lower()
    if not _PROVIDER_RE.match(name):
        raise ValueError(f"invalid provider name: {provider!r}")
    return name


def _env_name(provider: str) -> str:
    return PROVIDER_ENV.get(provider, f"{provider.upper().replace('-', '_')}_API_KEY")
