"""Model client. Orion by default (what the brief asks for); the HF endpoint from the midterm still works.

`chat()` is the harness's single gateway to the model: it retries transient API failures with backoff
and records token usage. The naive baseline does NOT use it (the midterm loop called the client directly).
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import (APIConnectionError, APITimeoutError, InternalServerError, OpenAI,
                    RateLimitError)

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def make_client():
    """Return (client, model_name, backend_label)."""
    if os.environ.get("ORION_API_KEY"):
        base = os.environ.get("ORION_BASE_URL", "https://api.orion.cmkl.ai/v1")
        model = os.environ.get("ORION_MODEL", "Mango 1.5-9B")
        return OpenAI(base_url=base, api_key=os.environ["ORION_API_KEY"], timeout=300), model, "orion"
    if os.environ.get("HF_ENDPOINT_URL") and os.environ.get("HF_TOKEN"):
        base = os.environ["HF_ENDPOINT_URL"].rstrip("/")
        base = base if base.endswith("/v1") else base + "/v1"
        return OpenAI(base_url=base, api_key=os.environ["HF_TOKEN"], timeout=600), \
            os.environ.get("MODEL_NAME", "mango"), "huggingface"
    raise RuntimeError("Set ORION_API_KEY (or HF_ENDPOINT_URL + HF_TOKEN) in agentic_ai/.env")


TRANSIENT = (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)


def chat(client, model, messages, tools=None, retries=3, temperature=0):
    """One model call with retry on transient errors. Returns the raw response."""
    kwargs = dict(model=model, messages=messages, temperature=temperature)
    if tools:
        kwargs["tools"] = tools
    for attempt in range(retries + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except TRANSIENT:
            if attempt == retries:
                raise
            time.sleep(2 ** (attempt + 1))         # 2s, 4s, 8s


class ContextLimitedClient:
    """Wraps a client so any request whose prompt exceeds `limit` tokens fails the way the midterm's
    16,384-token endpoint failed (HTTP 400). Orion's window is 262k, which would hide that failure mode;
    this lets the before/after comparison run under the midterm's real constraint.
    Rejected requests are not counted as spent tokens (the real server would not have run them)."""

    def __init__(self, client, limit):
        self._client, self.limit = client, limit
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        import httpx
        from openai import BadRequestError
        resp = self._client.chat.completions.create(**kwargs)
        if resp.usage and resp.usage.prompt_tokens > self.limit:
            raise BadRequestError(
                f"This model's maximum context length is {self.limit} tokens. However, your prompt contains "
                f"{resp.usage.prompt_tokens} input tokens (simulated limit)",
                response=httpx.Response(400, request=httpx.Request("POST", "http://simulated")), body=None)
        return resp
