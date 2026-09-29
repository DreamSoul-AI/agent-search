from tests.conftest import write_experiment, edit_registry
import json

import pytest

from agentexp.config import ConfigurationError
from agentexp.models.litellm import validate_generation
from agentexp.reporter import build_report
from agentexp.runner import resume_experiment, run_experiment
from agentexp.storage import read_json


@pytest.mark.parametrize("stream,reported_usage", [(False, True), (True, True), (True, False)])
def test_litellm_image_tool_loop_usage_and_resume(make_manifest, endpoint, monkeypatch, stream, reported_usage):
    # Real LiteLLM SDK and HTTP requests; no paid provider.
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("TEST_LITELLM_KEY", "fixture-key")
    url, requests = endpoint
    image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII="
    samples = [{"id": "image", "input": [{"role": "user", "content": [{"type": "text", "text": "calculate" if reported_usage else "calculate no_usage"},
                                                                                 {"type": "image", "image": image}]}], "target": "42"}]
    path, config = make_manifest(agent="agentexp.agents.react:create_agent", samples=samples,
                                 repetitions=1, base_url=url, tools="agentexp.tools:arithmetic")
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"].update(type="litellm", model_name="openai/test-model", modalities=["text", "image"],
                                            stream=stream, api_key_env="TEST_LITELLM_KEY")
    config["execution"]["timeout_seconds_per_task"] = 45
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    assert len(requests) == 2
    assert requests[0]["messages"][0]["content"][1]["image_url"]["url"] == image
    assert requests[0]["temperature"] == 0
    assert requests[1]["messages"][-1]["role"] == "tool"
    table = build_report([run])["tables"][0]
    assert table["metrics"]["tokens"]["value"] == (26 if reported_usage else None)
    if not reported_usage:
        assert all(c["usage_kind"] == "estimated" and c["estimated_usage"] for c in table["calls"])
    assert all(c["usage_source"] == "litellm_normalized" for c in table["calls"])
    assert "fixture-key" not in json.dumps(table)
    assert resume_experiment(run)[1] == 0 and len(requests) == 2


@pytest.mark.parametrize("generation", [{"extra_body": {"drop_params": True}}, {"extra_body": {"fallbacks": []}},
                                         {"temperature": 0, "extra_body": {"temperature": 1}}, {"reasoning_tokens": 10}])
def test_litellm_does_not_silently_drop_or_override_parameters(generation):
    with pytest.raises(ConfigurationError):
        validate_generation(generation)


async def test_provider_signatures_survive_message_serialization(monkeypatch):
    import litellm
    from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, GenerateConfig, get_model
    from inspect_ai.tool import ToolInfo

    requests = []

    async def completion(**kwargs):
        requests.append(kwargs)
        return litellm.ModelResponse(model="fixture", choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "provider_specific_fields": {"thought_signatures": ["message-signature"]},
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "test", "arguments": "{}"},
                            "provider_specific_fields": {"thought_signature": "call-signature"}}]}}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})

    monkeypatch.setattr(litellm, "acompletion", completion)
    model = get_model("agentexp_litellm/gemini/fixture", api_key="fixture", memoize=False)
    tools = [ToolInfo(name="test", description="test")]
    output, _ = await model.api.generate([ChatMessageUser(content="test")], tools, "auto", GenerateConfig())
    restored = ChatMessageAssistant.model_validate_json(output.message.model_dump_json())
    await model.api.generate([restored], tools, "auto", GenerateConfig())
    message = requests[1]["messages"][0]
    assert message["provider_specific_fields"]["thought_signatures"] == ["message-signature"]
    assert message["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == "call-signature"
