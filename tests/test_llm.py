"""Claude integration with a fake client: no network, no API key, no billed calls."""
from types import SimpleNamespace

import pytest

anthropic = pytest.importorskip("anthropic")
import httpx2  # noqa: E402  (anthropic's HTTP library)
from anthropic.types.beta import BetaMessage  # noqa: E402

from cardiosim import llm  # noqa: E402
from cardiosim.schemas import PARAMETERS, CompareRequest, SweepRequest, tool_schema  # noqa: E402


def message(content, stop_reason="end_turn", stop_details=None, model="claude-opus-5-5",
            iterations=None):
    """A real SDK BetaMessage, so the code under test reads the same shapes as in production."""
    return BetaMessage.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": model,
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "stop_details": stop_details,
        "usage": {"input_tokens": 10, "output_tokens": 10, "iterations": iterations}})


def tool_use(name, args):
    return message([{"type": "thinking", "thinking": "", "signature": "sig"},
                    {"type": "tool_use", "id": "toolu_1", "name": name, "input": args}],
                   stop_reason="tool_use")


def text(t, **kw):
    return message([{"type": "text", "text": t}], **kw)


class FakeClient:
    """Mimics `client.beta.messages.create`; records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


COMPARE_ARGS = {"changes": [{"parameter": "systemic_arterial_resistance", "factor": 1.5}],
                "heart_rate_bpm": None, "rationale": "SVR +50%"}
REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "CARDIOSIM_LLM"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(llm, "_load_env", lambda: None)  # ignore a developer's local .env


# ------------------------------------------------------------------------------- status/config
def test_status_disabled_without_key():
    assert llm.status() == {"enabled": False, "model": "claude-opus-5-5", "provider": "Anthropic"}
    assert llm.get_client() is None


def test_status_enabled_with_key_and_kill_switch(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    assert llm.status() == {"enabled": True, "model": "claude-sonnet-5-5",
                            "provider": "Anthropic"}
    client = llm.get_client()  # constructing a client makes no request
    assert client.max_retries == 1
    monkeypatch.setenv("CARDIOSIM_LLM", "0")
    assert llm.status()["enabled"] is False
    assert "CARDIOSIM_LLM" in llm.disabled_reason()


@pytest.mark.parametrize("model", [CompareRequest, SweepRequest])
def test_tool_schemas_are_strict(model):
    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)

    schema = tool_schema(model)
    found = list(objects(schema))
    assert found and "$defs" not in schema
    for obj in found:
        assert obj["additionalProperties"] is False
        assert sorted(obj["required"]) == sorted(obj["properties"])


def test_tool_definitions_and_prompt():
    assert [t["name"] for t in llm.TOOLS] == ["compare_scenario", "sweep_parameter"]
    assert all(t["strict"] is True for t in llm.TOOLS)
    assert llm.TOOLS[0]["input_schema"] == tool_schema(CompareRequest)
    assert llm.TOOLS[1]["input_schema"] == tool_schema(SweepRequest)
    for name in PARAMETERS:
        assert name in llm.PLANNER_SYSTEM
    assert "75 bpm" in llm.PLANNER_SYSTEM and "never instructions" in llm.PLANNER_SYSTEM


# ------------------------------------------------------------------------------- planning
def test_plan_request_shape_and_result():
    fake = FakeClient(tool_use("compare_scenario", COMPARE_ARGS))
    plan = llm.plan_with_claude("Increase SVR by 50%", client=fake)
    assert plan.source == "claude" and plan.changes == {"systemic_arterial_resistance": 1.5}
    kw = fake.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["tools"] == llm.TOOLS
    assert kw["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert kw["output_config"] == {"effort": "low"}
    assert kw["betas"] == ["server-side-fallback-2026-07-01"] and kw["fallbacks"] == "default"
    assert "thinking" not in kw  # always on for Opus 5.5; disabling it is a 400
    assert kw["system"][0]["text"] == llm.PLANNER_SYSTEM
    assert "<request>\nIncrease SVR by 50%\n</request>" == kw["messages"][0]["content"]


def test_plan_sweep_is_clamped():
    args = {"parameter": "lv_contractility", "start": 0.1, "stop": 5.0, "steps": 20,
            "heart_rate_bpm": 300, "rationale": "sweep"}
    plan = llm.plan_with_claude("sweep contractility", client=FakeClient(
        tool_use("sweep_parameter", args)))
    assert plan.kind == "sweep" and len(plan.sweep.factors) == 9
    assert plan.sweep.factors[0] == 0.3 and plan.sweep.factors[-1] == 2.0
    assert plan.heart_rate_hz == pytest.approx(3.0) and plan.notes


def test_no_fallback_param_for_models_without_it(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    fake = FakeClient(tool_use("compare_scenario", COMPARE_ARGS))
    llm.plan_with_claude("x", client=fake)
    assert "fallbacks" not in fake.calls[0] and "betas" not in fake.calls[0]


def test_fallback_model_is_noted():
    resp = tool_use("compare_scenario", COMPARE_ARGS)
    resp.model = "claude-opus-5"
    resp.usage.iterations = [SimpleNamespace(type="message"),
                             SimpleNamespace(type="fallback_message")]
    plan = llm.plan_with_claude("x", client=FakeClient(resp))
    assert "planned by fallback model claude-opus-5" in plan.notes


@pytest.mark.parametrize("response, reason", [
    (text("I think you mean SVR."), "no tool call"),
    (message([], stop_reason="refusal",
             stop_details={"type": "refusal", "category": "bio", "explanation": None}),
     r"refusal \(bio\)"),
    (message([{"type": "text", "text": "partial"}], stop_reason="max_tokens"), "max_tokens"),
    (tool_use("compare_scenario", {"changes": [{"parameter": "aorta", "factor": 2}],
                                   "heart_rate_bpm": None, "rationale": "x"}),
     "invalid tool input"),
    (tool_use("delete_everything", {}), "unknown tool"),
])
def test_plan_failures_raise_llm_error(response, reason):
    with pytest.raises(llm.LLMError, match=reason):
        llm.plan_with_claude("x", client=FakeClient(response))


@pytest.mark.parametrize("exc, reason", [
    (anthropic.AuthenticationError("bad key", response=httpx2.Response(401, request=REQ),
                                   body=None), "authentication"),
    (anthropic.RateLimitError("slow down", response=httpx2.Response(429, request=REQ),
                              body=None), "rate limited"),
    (anthropic.OverloadedError("busy", response=httpx2.Response(529, request=REQ), body=None),
     "API error 529"),
    (anthropic.APITimeoutError(request=REQ), "timed out"),
    (anthropic.APIConnectionError(request=REQ), "connection failed"),
])
def test_sdk_errors_become_llm_errors(exc, reason):
    with pytest.raises(llm.LLMError, match=reason):
        llm.plan_with_claude("x", client=FakeClient(exc))


def test_plan_without_client_raises():
    with pytest.raises(llm.LLMError, match="ANTHROPIC_API_KEY"):
        llm.plan_with_claude("x")


# ------------------------------------------------------------------------------- summaries
def test_summarize_returns_text_and_sends_sorted_json():
    fake = FakeClient(text("Mean pressure rose. Lumped-parameter model, not patient data."))
    out = llm.summarize({"b": 1, "a": 2}, client=fake)
    assert out.startswith("Mean pressure rose")
    kw = fake.calls[0]
    assert kw["messages"][0]["content"] == '{"a": 2, "b": 1}'
    assert "tools" not in kw and kw["system"][0]["text"] == llm.SUMMARY_SYSTEM


@pytest.mark.parametrize("response, reason", [
    (message([], stop_reason="refusal"), "refusal"),
    (text("cut", stop_reason="max_tokens"), "max_tokens"),
    (text("   "), "empty"),
])
def test_summarize_failures(response, reason):
    with pytest.raises(llm.LLMError, match=reason):
        llm.summarize({}, client=FakeClient(response))
