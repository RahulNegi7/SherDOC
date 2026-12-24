"""LLM backends. All expose generate(system, prompt) -> LLMReply, so they are interchangeable."""
import json
import os
import urllib.request
from dataclasses import dataclass


@dataclass
class LLMReply:
    text: str
    cut_off: bool = False  # True if the model stopped because it ran out of output tokens


class GeminiLLM:
    # Input limit from Google's model page for gemini-3.5-flash-lite.
    context_window = 1_048_576

    # There is no temperature option: Gemini 3.5 Flash-Lite and later accept it but ignore it,
    # so offering it here would suggest a control that does nothing.
    def __init__(self, model: str = "gemini-3.5-flash-lite", api_key: str | None = None,
                 max_output_tokens: int = 1024):
        from google import genai

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)")
        self.client = genai.Client(api_key=key)
        self.model = model
        self.max_output_tokens = max_output_tokens

    def generate(self, system: str, prompt: str) -> LLMReply:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_output_tokens,  # also counts the model's thinking tokens
        )
        response = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
        # A blocked prompt has no candidates, and a blocked answer has no text.
        reason = response.candidates[0].finish_reason if response.candidates else None
        return LLMReply((response.text or "").strip(), cut_off=reason == types.FinishReason.MAX_TOKENS)


class OllamaLLM:
    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434",
                 temperature: float = 0.1, max_output_tokens: int = 1024, context_window: int = 4096):
        self.model, self.host = model, host
        self.temperature = temperature  # low = the model nearly always picks its most likely next token
        self.max_output_tokens = max_output_tokens
        self.context_window = context_window

    def generate(self, system: str, prompt: str) -> LLMReply:
        options = {
            "temperature": self.temperature,
            "num_predict": self.max_output_tokens,
            # Sent on every call so that Ollama really uses the size our own check assumes.
            "num_ctx": self.context_window,
        }
        request_body = {"model": self.model, "system": system, "prompt": prompt, "stream": False, "options": options}
        request = urllib.request.Request(f"{self.host}/api/generate", json.dumps(request_body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            reply = json.loads(response.read())
        return LLMReply(reply["response"].strip(), cut_off=reply.get("done_reason") == "length")


class StubLLM:
    """Offline test double: repeats the start of passage 1. Never use for real answers."""
    context_window = 4096
    max_output_tokens = 1024

    def generate(self, system: str, prompt: str) -> LLMReply:
        start = prompt.find("[1]")
        return LLMReply("(stub) " + prompt[start : start + 200].replace("\n", " "))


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
