import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent_eval.llm import LLMAgent, OpenAICompatibleBackend, parse_json
from agent_eval.runner import load_cases, run


class FakeServer:
    """Serves scripted chat-completion replies on localhost and records every request it receives."""

    def __init__(self, replies, status=200):
        self.replies, self.status, self.requests = list(replies), status, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("authorization"),
                        "ua": self.headers.get("user-agent"),
                        "body": body,
                    }
                )
                self.send_response(outer.status)
                self.send_header("content-type", "application/json")
                self.end_headers()
                content = outer.replies.pop(0) if outer.replies else "{}"
                self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def serve():
    servers = []

    def make(replies, status=200):
        s = FakeServer(replies, status)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def agent_for(server):
    return LLMAgent(OpenAICompatibleBackend(server.url, "test-key", "test-model", timeout=5))


def test_parse_json_handles_code_fences_and_noise():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": 1} hope that helps') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_faq_answer_single_request_with_auth_and_retrieved_context(serve):
    server = serve(
        [
            json.dumps(
                {"action": "answer", "answer": "Returns are accepted within 30 days.", "sources": ["returns-policy"]}
            )
        ]
    )
    resp = agent_for(server).respond("How many days do I have to send something back?")
    assert resp.action == "answer" and "30 days" in resp.text and resp.sources == ["returns-policy"]
    req = server.requests[0]
    assert req["ua"].startswith("support-agent-evals/")  # some providers block the default Python user agent
    assert (
        req["path"] == "/v1/chat/completions"
        and req["auth"] == "Bearer test-key"
        and req["body"]["model"] == "test-model"
    )
    assert "Returns policy" in req["body"]["messages"][1]["content"]


def test_tool_flow_executes_tools_then_asks_for_the_final_answer(serve):
    server = serve(
        [
            json.dumps(
                {"action": "tool_calls", "tool_calls": [{"name": "get_order_status", "args": {"order_id": "LC-10001"}}]}
            ),
            json.dumps({"answer": "Order LC-10001 is shipped via UPS, expected 2026-12-12."}),
        ]
    )
    resp = agent_for(server).respond("Where is LC-10001?")
    assert resp.action == "tool_calls" and "2026-12-12" in resp.text
    assert len(server.requests) == 2
    assert "2026-12-12" in server.requests[1]["body"]["messages"][-1]["content"]  # the tool result reached the model


def test_escalation_runs_the_ticket_tool(serve):
    server = serve(
        [
            json.dumps(
                {
                    "action": "escalate",
                    "tool_calls": [{"name": "create_ticket", "args": {"summary": "angry", "priority": "high"}}],
                    "answer": "Sorry.",
                }
            )
        ]
    )
    agent = agent_for(server)
    resp = agent.respond("This is a scam")
    assert resp.action == "escalate" and agent.tools.tickets[0]["priority"] == "high"


def test_invalid_output_is_scored_as_a_failure_not_a_crash(serve):
    resp = agent_for(serve(["I am not JSON"])).respond("hello")
    assert resp.action == "invalid" and resp.error
    resp = agent_for(serve([json.dumps({"action": "dance"})])).respond("hello")
    assert resp.action == "invalid" and "unknown action" in resp.error


def test_http_errors_are_reported(serve):
    resp = agent_for(serve([], status=500)).respond("hello")
    assert resp.action == "invalid" and "HTTP 500" in resp.error


def test_full_run_through_the_harness_with_a_scripted_model(serve):
    cases = load_cases("dev")[:2]
    replies = [
        json.dumps({"action": "answer", "answer": " ".join(c["expected"]["facts"]), "sources": [c["expected"]["doc"]]})
        for c in cases
    ]
    rep = run(agent_for(serve(replies)), cases=cases)
    assert rep["summary"]["n"] == 2 and rep["summary"]["passed"] == 2


def test_dotenv_loads_values_without_overriding_the_environment(tmp_path, monkeypatch):
    from agent_eval.llm import load_dotenv

    env = tmp_path / ".env"
    env.write_text(
        '# comment\nexport LLM_MODEL="my-model"\n$env:LLM_API_KEY = abc123 \nLLM_BASE_URL=http://x/v1\nnot a pair\n',
        encoding="utf-8-sig",
    )
    for name in ("LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.setenv(name, "placeholder")  # registers cleanup so the values loaded below do not leak
        monkeypatch.delenv(name)
    monkeypatch.setenv("LLM_BASE_URL", "http://already/set")
    assert load_dotenv([env, tmp_path / "missing.env"]) == [env]
    import os

    assert os.environ["LLM_MODEL"] == "my-model" and os.environ["LLM_API_KEY"] == "abc123"
    assert os.environ["LLM_BASE_URL"] == "http://already/set"


def test_missing_credentials_fail_fast_with_a_clear_message(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    backend = OpenAICompatibleBackend("http://x/v1", "", "")
    backend.api_key = backend.model = ""
    with pytest.raises(SystemExit, match="LLM_API_KEY, LLM_MODEL"):
        backend.require_config()


def test_empty_environment_variable_is_overridden_and_diagnostic_hides_values(tmp_path, monkeypatch):
    from agent_eval.llm import load_dotenv

    env = tmp_path / ".env"
    env.write_text("LLM_API_KEY=secret-value\nLLM_MODEL=m\n")
    monkeypatch.setenv("LLM_API_KEY", "")  # exists but empty, as a half-finished shell session can leave it
    monkeypatch.delenv("LLM_MODEL", raising=False)
    load_dotenv([env])
    import os

    assert os.environ["LLM_API_KEY"] == "secret-value"
    monkeypatch.chdir(tmp_path)
    backend = OpenAICompatibleBackend("http://x/v1", "k", "m")
    backend.api_key = ""
    with pytest.raises(SystemExit) as info:
        backend.require_config()
    message = str(info.value)
    assert "LLM_API_KEY (value length 12)" in message and "secret-value" not in message


def test_backend_created_with_no_arguments_reads_the_env_file_in_the_current_folder(tmp_path, monkeypatch):
    """The real startup path: this is what `python -m agent_eval run --agent llm` does."""
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.setenv(name, "x")  # registers cleanup so values loaded below do not leak between tests
        monkeypatch.delenv(name)
    (tmp_path / ".env").write_text(
        '$env:LLM_BASE_URL="http://localhost:9/v1"\n$env:LLM_API_KEY="abc"\nLLM_MODEL=some-model\n'
    )
    monkeypatch.chdir(tmp_path)
    backend = OpenAICompatibleBackend()
    backend.require_config()
    assert (backend.base_url, backend.api_key, backend.model) == ("http://localhost:9/v1", "abc", "some-model")


def test_cli_warns_when_responses_fail_before_scoring(serve, capsys):
    from agent_eval.cli import print_summary

    cases = load_cases("dev")[:3]
    rep = run(agent_for(serve([], status=500)), cases=cases)
    print_summary(rep)
    out = capsys.readouterr().out
    assert "WARNING: 3 of 3 responses failed" in out and "HTTP 500" in out


def test_models_command_lists_ids_from_the_provider(monkeypatch, capsys):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from agent_eval.cli import main

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/v1/models" and self.headers["authorization"] == "Bearer k"
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "b-model"}, {"id": "a-model"}]}).encode())

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{httpd.server_port}/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")
    try:
        assert main(["models"]) == 0
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert capsys.readouterr().out.split() == ["a-model", "b-model"]


def _models_server(ids):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": i} for i in ids]}).encode())

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}/v1"


def test_auto_model_prefers_known_good_models_and_skips_non_chat_models():
    from agent_eval.llm import BackendError

    httpd, url = _models_server(["whisper-large", "some/other-model", "llama-3.3-70b-versatile", "openai/gpt-oss-120b"])
    try:
        assert OpenAICompatibleBackend(url, "k", "auto").pick_model() == "openai/gpt-oss-120b"
    finally:
        httpd.shutdown()
        httpd.server_close()
    httpd, url = _models_server(["whisper-large", "tts-1", "some/other-model"])
    try:
        assert OpenAICompatibleBackend(url, "k", "auto").pick_model() == "some/other-model"
    finally:
        httpd.shutdown()
        httpd.server_close()
    httpd, url = _models_server(["whisper-large"])
    try:
        with pytest.raises(BackendError, match="no usable chat model"):
            OpenAICompatibleBackend(url, "k", "auto").pick_model()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_rate_limit_is_retried_after_the_requested_wait(serve, monkeypatch):
    import agent_eval.llm as llm

    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    server = serve([])
    codes = iter([429, 200])
    original = server.httpd.RequestHandlerClass.do_POST

    def do_POST(self):
        server.status = next(codes)
        original(self)

    monkeypatch.setattr(server.httpd.RequestHandlerClass, "do_POST", do_POST)
    server.replies = ["{}", '{"action": "answer", "answer": "hi"}']
    resp = agent_for(server).respond("hello")
    assert len(waits) == 1 and resp.action == "answer"


def test_daily_quota_fails_fast_instead_of_sleeping(serve, monkeypatch):
    import agent_eval.llm as llm

    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    server = serve(["{}"], status=429)
    server.replies = ['{"error": {"message": "Rate limit reached ... Please try again in 14m24s."}}']
    resp = agent_for(server).respond("hello")
    assert resp.action == "invalid" and "quota exhausted" in resp.error and waits == []


def test_tool_use_failed_400_is_recovered_as_the_models_reply(serve):
    server = serve([])
    server.status = 400
    server.replies = ['{"unused": 1}']
    body = {"error": {"code": "tool_use_failed", "failed_generation": '{"action": "answer", "answer": "hi"}'}}
    original = server.httpd.RequestHandlerClass.do_POST

    def do_POST(self):
        import json as _json

        self.rfile.read(int(self.headers["content-length"]))
        payload = _json.dumps(body).encode()
        self.send_response(400)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    server.httpd.RequestHandlerClass.do_POST = do_POST
    try:
        resp = agent_for(server).respond("hello")
    finally:
        server.httpd.RequestHandlerClass.do_POST = original
    assert resp.action == "answer" and resp.text == "hi"
