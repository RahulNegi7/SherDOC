"""LLM backends. All expose generate(prompt) -> str, so they are interchangeable."""
import json
import os
import urllib.request


class GeminiLLM:
    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None,
                 temperature: float = 0.1, max_output_tokens: int = 512):
        from google import genai
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)")
        self.client = genai.Client(api_key=key)
        self.model = model
        # Low temperature = focused, repeatable answers (what we want for grounded RAG)
        self.config = types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_output_tokens)

    def generate(self, prompt: str) -> str:
        resp = self.client.models.generate_content(model=self.model, contents=prompt, config=self.config)
        return (resp.text or "").strip()


class OllamaLLM:
    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434",
                 temperature: float = 0.1, max_output_tokens: int = 512):
        self.model, self.host = model, host
        self.options = {"temperature": temperature, "num_predict": max_output_tokens}

    def generate(self, prompt: str) -> str:
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False, "options": self.options}).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["response"].strip()


class StubLLM:
    """Offline test double: echoes the first context passage. Never use for real answers."""

    def generate(self, prompt: str) -> str:
        marker = "[1]"
        i = prompt.find(marker)
        return ("(stub) " + prompt[i : i + 200].replace("\n", " ")) if i >= 0 else "I don't know."


def get_llm(name: str, **kwargs):
    if name == "stub":
        return StubLLM()
    return {"gemini": GeminiLLM, "ollama": OllamaLLM}[name](**kwargs)
