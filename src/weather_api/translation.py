"""Translate the agent's English reply for users who ask in Ukrainian or Polish.

Small local models write poor Ukrainian and Polish (they invent words), so for such questions the agent answers in
English and a machine-translation service turns the reply into the user's language. Which language is
`weather_agent.agent.translation_target`; a question in any other language is answered by the agent itself.

Translation is best effort. A failed call, or a translation that loses a number, falls back to the English reply.
"""

import os
import re
from pathlib import Path
from typing import Protocol

import httpx2
from dotenv import dotenv_values

from weather_agent.agent import TranslatedLanguage

DEEPL_FREE_URL = "https://api-free.deepl.com/v2/translate"
DEEPL_PRO_URL = "https://api.deepl.com/v2/translate"
TIMEOUT_SECONDS = 5.0
DEEPL_TARGETS: dict[TranslatedLanguage, str] = {"uk": "UK", "pl": "PL"}

ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
DIGITS = re.compile(r"\d+")


class TranslationError(Exception):
    """The translation service failed. The message is for the log, never for the user."""


class Translator(Protocol):
    async def translate(self, text: str, target: TranslatedLanguage) -> str: ...


def numbers_preserved(source: str, translated: str) -> bool:
    """Every number of the English text is still in the translation.

    Dates are left out of the source: DeepL rewrites "2025-03-14" as "14 березня 2025 року" or "14 marca 2025".
    Digit groups are compared, so "2.3" and "2,3", or "25,000" and "25 000", count as the same.
    """

    def groups(text: str) -> set[str]:
        return {str(int(group)) for group in DIGITS.findall(text)}

    return groups(ISO_DATE.sub(" ", source)) <= groups(translated)


class DeepLTranslator:
    """DeepL's REST API on the service's own `httpx2` client. Keys ending in ":fx" belong to the free plan."""

    def __init__(self, client: httpx2.AsyncClient, api_key: str) -> None:
        self._client = client
        self._api_key = api_key
        self._url = DEEPL_FREE_URL if api_key.endswith(":fx") else DEEPL_PRO_URL

    async def translate(self, text: str, target: TranslatedLanguage) -> str:
        try:
            response = await self._client.post(
                self._url,
                json={"text": [text], "source_lang": "EN", "target_lang": DEEPL_TARGETS[target]},
                headers={"Authorization": f"DeepL-Auth-Key {self._api_key}"},
                timeout=TIMEOUT_SECONDS,
            )
        except httpx2.HTTPError as error:
            raise TranslationError(f"DeepL request failed: {type(error).__name__}") from None
        if response.status_code != 200:  # 403 bad key, 429 too many requests, 456 quota used up; never retried
            raise TranslationError(f"DeepL answered {response.status_code}")
        try:
            return str(response.json()["translations"][0]["text"])
        except (ValueError, KeyError, IndexError, TypeError):
            raise TranslationError("DeepL sent an unexpected response") from None


def translator_from_env(client: httpx2.AsyncClient, env_file: Path | None = None) -> Translator | None:
    """DeepL, if `DEEPL_API_KEY` is in the environment or in the repo's `.env`; None without a key.

    The environment wins over the file. Only that one variable is read from `.env`, so nothing else in the file
    leaks into `os.environ`. Without `env_file` the nearest `.env` above this module is used.
    """
    key = os.environ.get("DEEPL_API_KEY") or dotenv_values(env_file).get("DEEPL_API_KEY")
    return DeepLTranslator(client, key) if key else None
