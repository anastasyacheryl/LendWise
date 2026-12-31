"""Thin wrapper around the Gemini SDK: embeddings and structured answers."""
import logging
import time
from typing import TypeVar

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from .config import RagSettings

T = TypeVar("T", bound=BaseModel)
EMBED_BATCH = 50
# The free tier allows 100 embedded texts per minute, and every text in a batch counts.
EMBED_PAUSE_SECONDS = 35
# Generation and questions are not retried on 429: free-tier limits are daily and every retry uses one more request.
OVERLOADED = [500, 502, 503, 504]

logger = logging.getLogger("lendwise.rag")


def _reason(error: Exception) -> str:
    return f"{type(error).__name__} {getattr(error, 'code', '')}".strip()


class GeminiError(RuntimeError):
    """Gemini could not be used (missing key, quota, timeout or an unusable reply)."""


class GeminiRateLimitError(GeminiError):
    """The free-tier request limit was reached (HTTP 429)."""


def _failure(what: str, error: Exception) -> GeminiError:
    if getattr(error, "code", None) == 429:
        return GeminiRateLimitError("The Gemini request limit was reached (429). Wait a minute and try again. "
                                    "If it still fails, the daily limit may be used up.")
    # Gemini answers an invalid key with 400, not only 401 or 403.
    if getattr(error, "code", None) in (401, 403) or "API key" in str(error):
        return GeminiError("Gemini refused the API key. Check GEMINI_API_KEY in the .env file "
                           "and start LendWise again (docker compose up -d).")
    return GeminiError(f"{what} request failed ({_reason(error)}).")


class GeminiClient:
    def __init__(self, settings: RagSettings):
        self.settings = settings
        options = types.HttpOptions(
            timeout=settings.request_timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2, max_delay=30),
        )
        if not settings.gemini_api_key:
            raise GeminiError("No Gemini key is set. Add GEMINI_API_KEY to the .env file and start LendWise again (docker compose up -d). "
                              "Until then, the agent and the policy chat are off. History still works.")
        # Passed explicitly because the SDK would otherwise prefer GOOGLE_API_KEY.
        self._client = genai.Client(api_key=settings.gemini_api_key, http_options=options)

    def _embed(self, texts: list[str], options: types.HttpOptions | None = None) -> list[list[float]]:
        # gemini-embedding-2 merges a plain list of strings into one vector, so each text gets its own Content.
        contents = [types.Content(parts=[types.Part.from_text(text=text)]) for text in texts]
        try:
            response = self._client.models.embed_content(
                model=self.settings.embedding_model, contents=contents,
                config=types.EmbedContentConfig(output_dimensionality=self.settings.embedding_dim, http_options=options),
            )
        except (errors.APIError, httpx.HTTPError) as error:
            raise _failure("Embedding", error) from error
        vectors = [embedding.values for embedding in response.embeddings or []]
        if len(vectors) != len(texts):
            raise GeminiError(f"Expected {len(texts)} embeddings, got {len(vectors)}.")
        return vectors

    # The two prefixes are the format gemini-embedding-2 documents for asymmetric search.
    def embed_documents(self, items: list[tuple[str, str]]) -> list[list[float]]:
        texts = [f"title: {title} | text: {text}" for title, text in items]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            if start:
                time.sleep(EMBED_PAUSE_SECONDS)
            vectors.extend(self._embed(texts[start:start + EMBED_BATCH]))
            logger.info("Embedded %d of %d chunks", len(vectors), len(texts))
        return vectors

    def embed_query(self, question: str) -> list[float]:
        return self._embed([f"task: search result | query: {question}"], self._generation_options())[0]

    def _generation_options(self, attempts: int = 3) -> types.HttpOptions:
        return types.HttpOptions(
            timeout=self.settings.request_timeout_ms,
            retry_options=types.HttpRetryOptions(
                attempts=attempts, initial_delay=5, max_delay=30, http_status_codes=OVERLOADED),
        )

    def generate(self, prompt: str, system: str, schema: type[T], model: str | None = None, attempts: int = 3) -> T:
        try:
            response = self._client.models.generate_content(
                model=model or self.settings.answer_model, contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system, temperature=0,
                    response_mime_type="application/json", response_schema=schema,
                    http_options=self._generation_options(attempts),
                ),
            )
        except (errors.APIError, httpx.HTTPError) as error:
            raise _failure("Generation", error) from error
        if not isinstance(response.parsed, schema):
            raise GeminiError("Gemini returned a reply that does not match the expected format.")
        return response.parsed

    def chat(self, contents: list[types.Content], system: str, tools: list[types.FunctionDeclaration],
             allow_tools: bool = True) -> types.Content:
        """One agent turn. The reply is returned unchanged, because Gemini needs its thought signatures back."""
        mode = types.FunctionCallingConfigMode.AUTO if allow_tools else types.FunctionCallingConfigMode.NONE
        try:
            response = self._client.models.generate_content(
                model=self.settings.answer_model, contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system, temperature=0,
                    tools=[types.Tool(function_declarations=tools)],
                    tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode)),
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    http_options=self._generation_options(),
                ),
            )
        except (errors.APIError, httpx.HTTPError) as error:
            raise _failure("Generation", error) from error
        content = response.candidates[0].content if response.candidates else None
        if content is None or not content.parts:
            raise GeminiError("Gemini returned an empty reply.")
        return content
