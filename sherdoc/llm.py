"""LLM backends. They are interchangeable, because all of them have the same two methods:
generate() returns the whole LLMReply, and stream() yields it in pieces as the model writes it.
"""
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class LLMReply:
    text: str
    cut_off: bool = False  # True if the model stopped because it ran out of output tokens


class LLMError(RuntimeError):
    """The model could not answer. The message is safe to show to a user."""


@contextmanager
def readable_gemini_errors():
    """Turn Google's errors into short messages, so the web page never shows a raw traceback."""
    import httpx
    from google.genai import errors

    try:
        yield
    except errors.APIError as e:
        if e.code == 429:
            raise LLMError("Gemini's request limit is used up for now. Please try again later.") from e
        # Google's own reason goes to the server log: useful to the owner, not to a visitor.
        logger.error("Gemini error %s %s: %s", e.code, e.status, e.message)
        if "API_KEY_INVALID" in str(e.details):  # Google reports a wrong key as a plain 400
            raise LLMError("Gemini rejected the API key. The app's owner needs to check GEMINI_API_KEY.") from e
        if e.code >= 500:  # a problem on Google's side, so waiting can help
            raise LLMError(f"Gemini is having problems (error {e.code}). Please try again later.") from e
        raise LLMError(f"Gemini refused the request (error {e.code}). The reason is in the app's log.") from e
    except httpx.TransportError as e:
        raise LLMError("Could not reach Gemini. Check the internet connection.") from e


class GeminiLLM:
    # Input limit from Google's model page for gemini-3.5-flash-lite.
    context_window = 1_048_576

    # There is no temperature option: Gemini 3.5 Flash-Lite and later accept it but ignore it,
    # so offering it here would suggest a control that does nothing.
    def __init__(self, model: str = "gemini-3.5-flash-lite", api_key: str | None = None,
                 max_output_tokens: int = 1024):
        from google import genai

        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()  # pasting often adds a space or new line
        if not key:
            raise LLMError("Set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)")
        if not key.isascii():
            raise LLMError("GEMINI_API_KEY contains a character that no key has, such as a curly quote. Copy it again.")
        self.client = genai.Client(api_key=key)
        self.model = model
        self.max_output_tokens = max_output_tokens

    def _request(self, system: str, prompt: str) -> dict:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_output_tokens,  # also counts the model's thinking tokens
        )
        return {"model": self.model, "contents": prompt, "config": config}

    @staticmethod
    def _to_reply(response) -> LLMReply:
        from google.genai import types

        # A blocked prompt has no candidates, and a blocked answer has no text.
        reason = response.candidates[0].finish_reason if response.candidates else None
        return LLMReply(response.text or "", cut_off=reason == types.FinishReason.MAX_TOKENS)

    def generate(self, system: str, prompt: str) -> LLMReply:
        with readable_gemini_errors():
            reply = self._to_reply(self.client.models.generate_content(**self._request(system, prompt)))
        return LLMReply(reply.text.strip(), reply.cut_off)

    def stream(self, system: str, prompt: str) -> Iterator[LLMReply]:
        with readable_gemini_errors():
            for part in self.client.models.generate_content_stream(**self._request(system, prompt)):
                yield self._to_reply(part)


class OllamaLLM:
    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434",
                 temperature: float = 0.1, max_output_tokens: int = 1024, context_window: int = 4096):
        self.model, self.host = model, host
        self.temperature = temperature  # low = the model nearly always picks its most likely next token
        self.max_output_tokens = max_output_tokens
        self.context_window = context_window

    def generate(self, system: str, prompt: str) -> LLMReply:
        # The same request either way, so an answer does not depend on whether it was streamed.
        parts = list(self.stream(system, prompt))
        return LLMReply("".join(p.text for p in parts).strip(), any(p.cut_off for p in parts))

    def stream(self, system: str, prompt: str) -> Iterator[LLMReply]:
        options = {
            "temperature": self.temperature,
            "num_predict": self.max_output_tokens,
            # Sent on every call so that Ollama really uses the size our own check assumes.
            "num_ctx": self.context_window,
        }
        request_body = {"model": self.model, "system": system, "prompt": prompt, "stream": True, "options": options}
        request = urllib.request.Request(f"{self.host}/api/generate", json.dumps(request_body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                for line in response:  # Ollama sends one JSON object per line
                    part = json.loads(line)
                    if "error" in part:  # a failure after the answer has started
                        raise LLMError(f"Ollama stopped: {part['error']}")
                    yield LLMReply(part["response"], cut_off=part.get("done_reason") == "length")
        except urllib.error.HTTPError as e:
            raise LLMError(f"Ollama could not answer (error {e.code}). Is the model {self.model} pulled?") from e
        except OSError as e:
            raise LLMError("Could not reach Ollama. Start it with: ollama serve") from e


class StubLLM:
    """Offline test double: repeats the start of passage 1. Never use for real answers."""
    context_window = 4096
    max_output_tokens = 1024

    def generate(self, system: str, prompt: str) -> LLMReply:
        start = prompt.find("[1]")
        return LLMReply("(stub) " + prompt[start : start + 200].replace("\n", " "))

    def stream(self, system: str, prompt: str) -> Iterator[LLMReply]:
        for word in self.generate(system, prompt).text.split(" "):
            yield LLMReply(word + " ")


def ollama_is_running(host: str = "http://localhost:11434") -> bool:
    try:
        with urllib.request.urlopen(host, timeout=0.5):
            return True
    except OSError:
        return False


def get_llm(name: str, model: str | None = None, temperature: float = 0.1, max_output_tokens: int = 1024):
    if name == "stub":
        return StubLLM()
    options = {"max_output_tokens": max_output_tokens}
    if model:
        options["model"] = model
    if name == "gemini":
        return GeminiLLM(**options)
    if name == "ollama":
        return OllamaLLM(temperature=temperature, **options)
    raise ValueError(f"Unknown LLM: {name}")
