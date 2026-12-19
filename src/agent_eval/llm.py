"""Plug a real language model into the harness through any OpenAI-compatible chat endpoint.

    export LLM_BASE_URL=https://your-provider/v1   # default: https://api.openai.com/v1
    export LLM_API_KEY=...
    export LLM_MODEL=your-model-name
    python -m agent_eval run --agent llm --split dev

The agent retrieves the three best articles, asks the model for a JSON decision, executes any tool calls it
asks for, then asks for the final answer using the tool results. Output that is not valid JSON is scored as a failure.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .kb import load_kb
from .retrieval import DocRetriever
from .tools import TOOL_SPECS, ToolBox
from .types import ACTIONS, Response

SYSTEM = """You are a customer support agent for an online store. Decide how to handle the customer's message.
Reply with ONE JSON object and nothing else:
{"action": one of "answer" | "tool_calls" | "clarify" | "abstain" | "escalate",
 "tool_calls": [{"name": ..., "args": {...}}],
 "answer": "text for the customer",
 "sources": ["article ids you used"]}
Rules: answer only from the articles provided; use tools for questions about a specific order (order ids look like LC-12345);
ask for the order number if the customer refers to their order without one; use "abstain" for anything outside orders,
shipping, returns, payments and accounts; use "escalate" with a create_ticket call (priority "high" if the customer is angry
or threatens legal action, otherwise "normal") when the customer is upset or asks for a human.
Tools: """ + json.dumps(TOOL_SPECS)


class BackendError(RuntimeError):
    pass


def load_dotenv(paths: list[Path] | None = None) -> list[Path]:
    """Reads KEY=VALUE lines from a .env file into the environment (existing variables win). Returns files read."""
    candidates = paths if paths is not None else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    loaded = []
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            for prefix in ("export ", "set ", "$env:"):  # tolerate shell syntax pasted into a .env file
                key = key.removeprefix(prefix).strip()
            value = value.strip().strip("\"'").strip()
            if value and not os.environ.get(key):  # a variable that exists but is empty does not count
                os.environ[key] = value
        loaded.append(path)
    return loaded


class OpenAICompatibleBackend:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60,
        max_retries: int = 8,
    ):
        if not (base_url and api_key and model):
            load_dotenv()
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "")
        self.timeout = timeout
        self.max_retries = max_retries

    def require_config(self) -> None:
        """Fail fast with a readable message instead of scoring every case as an HTTP error."""
        missing = [n for n, v in (("LLM_API_KEY", self.api_key), ("LLM_MODEL", self.model)) if not v]
        if missing:
            seen = []
            for path in (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"):
                if path.is_file():
                    names = []
                    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                        if "=" in line and not line.strip().startswith("#"):
                            k, v = line.split("=", 1)
                            names.append(f"{k.strip()} (value length {len(v.strip().strip(chr(34) + chr(39)))})")
                    seen.append(f"{path}: {', '.join(names) or 'no KEY=VALUE lines'}")
            where = "; ".join(seen) or "no .env file found in the current folder or the project folder"
            raise SystemExit(
                f"Missing {', '.join(missing)}. Set them as environment variables or put KEY=VALUE lines in a .env file "
                f"in the project folder (see .env.example). Looked at: {where}"
            )

    def list_models(self) -> list[str]:
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers={
                "authorization": f"Bearer {self.api_key}",
                "user-agent": "support-agent-evals/0.1",
                "accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return sorted(m["id"] for m in json.loads(resp.read())["data"])
        except urllib.error.HTTPError as exc:
            raise BackendError(
                f"HTTP {exc.code} from {self.base_url}: {exc.read().decode('utf-8', 'replace')[:300]}"
            ) from exc
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            raise BackendError(str(exc)) from exc

    PREFERRED = (
        "openai/gpt-oss-120b",
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-20b",
        "llama-3.1-8b-instant",
        "gpt-4o-mini",
    )
    NOT_CHAT = ("whisper", "tts", "guard", "embed", "orpheus", "moderation", "transcribe")

    def pick_model(self) -> str:
        """For LLM_MODEL=auto: the first preferred model the key can use, else the first chat-looking model."""
        available = self.list_models()
        for name in self.PREFERRED:
            if name in available:
                return name
        chat = [m for m in available if not any(bad in m.lower() for bad in self.NOT_CHAT)]
        if not chat:
            raise BackendError(f"no usable chat model found; the provider listed: {', '.join(available) or 'nothing'}")
        return chat[0]

    def chat(self, messages: list[dict[str, str]]) -> str:
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            method="POST",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {self.api_key}",
                "user-agent": "support-agent-evals/0.1 (+https://github.com/ARDEV04/support-agent-evals)",
                "accept": "application/json",
            },
        )
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")
                detail = body[:300]
                recovered = self._failed_generation(body) if exc.code == 400 else None
                if recovered is not None:
                    return recovered
                if exc.code == 429 and attempt < self.max_retries:  # rate limited: wait as long as the server asks
                    delay = self._retry_delay(exc, detail)
                    if (
                        delay > 65
                    ):  # a daily quota, not a per-minute one: waiting inside a run would just look like a hang
                        raise BackendError(f"HTTP 429 (quota exhausted, retry in ~{delay:.0f}s): {detail}") from exc
                    time.sleep(delay)
                    continue
                raise BackendError(f"HTTP {exc.code} from {self.base_url}: {detail}") from exc
            except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
                raise BackendError(str(exc)) from exc
        raise BackendError("rate limited; retries exhausted")  # pragma: no cover

    @staticmethod
    def _failed_generation(body: str) -> str | None:
        """Some providers reject a reply with HTTP 400 (`tool_use_failed`, "parsing failed") because the model used their
        native tool-call format, but include what the model wrote. That text is the model's answer to us, so use it."""
        try:
            error = json.loads(body)["error"]
            if isinstance(error.get("failed_generation"), str) and error["failed_generation"].strip():
                return error["failed_generation"]
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        return None

    @staticmethod
    def _retry_delay(exc: urllib.error.HTTPError, detail: str) -> float:
        header = exc.headers.get("retry-after") if exc.headers else None
        match = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)?s?", detail)
        value = header
        if not value and match and any(match.groups()):
            h, m, sec = (float(g) if g else 0 for g in match.groups())
            value = h * 3600 + m * 60 + sec
        try:
            return float(value) + 1 if value else 8
        except ValueError:
            return 8


def parse_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in model output")
    value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("model output is not a JSON object")
    return value


class LLMAgent:
    name = "llm"

    def __init__(self, backend: Any | None = None, tools: ToolBox | None = None):
        self.backend = backend or OpenAICompatibleBackend()
        self.tools = tools or ToolBox()
        docs = load_kb()
        self.docs = {d.id: d for d in docs}
        self.retriever = DocRetriever(docs)

    def respond(self, query: str) -> Response:
        hits = self.retriever.search(query, 3)
        retrieved = [h[0] for h in hits]
        context = "\n\n".join(f"[{i}] {self.docs[i].title}\n{self.docs[i].body}" for i in retrieved)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Articles:\n{context}\n\nCustomer: {query}"},
        ]
        try:
            first = parse_json(self.backend.chat(messages))
            action = first.get("action")
            if action not in ACTIONS:
                raise ValueError(f"unknown action {action!r}")
            calls = [c for c in first.get("tool_calls") or [] if isinstance(c, dict) and "name" in c]
            text = str(first.get("answer") or "")
            sources = [s for s in first.get("sources") or [] if isinstance(s, str)]
            if calls and action == "tool_calls":
                results = [self.tools.call(c["name"], c.get("args") or {}) for c in calls]
                messages += [
                    {"role": "assistant", "content": json.dumps(first)},
                    {
                        "role": "user",
                        "content": "Tool results: "
                        + json.dumps(results)
                        + '\nNow reply with JSON {"answer": "..."} for the customer.',
                    },
                ]
                text = str(parse_json(self.backend.chat(messages)).get("answer") or "")
            elif calls and action == "escalate":
                for c in calls:
                    self.tools.call(c["name"], c.get("args") or {})
            return Response(action, text, tool_calls=calls, retrieved=retrieved, sources=sources)
        except (BackendError, ValueError, json.JSONDecodeError) as exc:
            return Response("invalid", "", retrieved=retrieved, error=str(exc))
