import json
from pathlib import Path

import pytest
import yaml

from agentexp.catalog import catalog_models
from agentexp.config import ConfigurationError, ModelConfig, load_manifest
from agentexp.models import server_arguments
from agentexp.runner import generation_config, prepare, check_snapshot

CATALOG = Path(__file__).resolve().parents[2] / "python/dreamark/backend/module/devtools/model_defaults.json"


def test_catalog_lists_only_chat_models():
    models = catalog_models(CATALOG)
    assert models["Qwen3.8-27B-UD-IQ3_S"]["kind"] == "VLM"
    assert models["Qwen3.6-35B-A3B-UD-Q4_K_M"]["kind"] == "VLM"
    assert models["cloud-openrouter-xiaomi-mimo-v2.5"]["kind"] == "VLM"
    assert "codex-default" not in models
    assert "cloud-gemini-veo-3.1-generate-preview" not in models


def test_qwen_catalog_startup_and_generation_match(make_manifest, tmp_path):
    path, raw = make_manifest()
    weight = tmp_path / "Qwen3.8-27B-UD-IQ3_S.gguf"
    weight.touch()
    projector = tmp_path / "mmproj-F16.gguf"
    projector.write_bytes(b"projector")
    raw["variants"][0]["model"] = {"catalog": {"path": str(CATALOG), "variant": weight.stem, "model_root": str(tmp_path)}}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    manifest = load_manifest(path)
    model = manifest.variants[0].model
    args = server_arguments(model, "llama-server")
    assert model.modalities == ["text", "image"]
    assert args[args.index("--mmproj") + 1] == str(projector)
    assert args[args.index("--ctx-size") + 1] == "65536"
    for key, value in {"flash-attn": "on", "cache-type-k": "q4_0", "cache-type-v": "q4_0",
                       "spec-type": "draft-mtp", "spec-draft-n-max": "2", "threads": "20", "batch-size": "512"}.items():
        assert args[args.index(f"--{key}") + 1] == value
    assert "--warmup" in args and "--no-warmup" not in args
    config = generation_config(manifest, manifest.variants[0])
    assert config["temperature"] == 1 and config["top_p"] == 0.95
    assert "max_tokens" not in config
    assert config["extra_body"] == {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True,
                                    "stream_options": {"include_usage": True}}


def test_vlm_resolves_projector_and_freezes_its_hash(make_manifest, tmp_path):
    import sys
    path, raw = make_manifest()
    weight = tmp_path / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    weight.touch()
    projector = tmp_path / "mmproj-F16.gguf"
    projector.write_bytes(b"projector")
    raw["variants"][0]["model"] = {"catalog": {"path": str(CATALOG), "variant": weight.stem},
                                   "model_path": str(weight), "server_path": sys.executable,
                                   "runtime_options": {"warmup": False}}
    raw["variants"][0]["generation"] = {"temperature": 0, "max_tokens": 32,
                                        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    manifest = load_manifest(path)
    model = manifest.variants[0].model
    assert model.mmproj_path == str(projector) and model.modalities == ["text", "image"]
    assert "--mmproj" in server_arguments(model, sys.executable)
    plan, _ = prepare(manifest)
    assert plan["variants"]["v0"]["mmproj_sha256"]
    assert plan["variants"]["v0"]["generation"]["extra_body"]["chat_template_kwargs"]["enable_thinking"]
    projector.write_bytes(b"changed")
    with pytest.raises(ConfigurationError, match="projection"):
        check_snapshot(plan)


def test_cloud_catalog_uses_litellm_and_does_not_load_weights(make_manifest, monkeypatch):
    path, raw = make_manifest()
    raw["variants"][0]["model"] = {"catalog": {"path": str(CATALOG), "variant": "cloud-openrouter-xiaomi-mimo-v2.5"}}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    manifest = load_manifest(path)
    model = manifest.variants[0].model
    assert model.type == "litellm" and model.model_name == "openrouter/xiaomi/mimo-v2.5"
    assert model.model_path is None and model.stream is True
    plan, _ = prepare(manifest)
    generation = plan["variants"]["v0"]["generation"]
    assert generation["temperature"] == 1 and generation["timeout"] == 60
    assert "top_k" not in generation.get("extra_body", {})
    assert "test-not-a-real-key" not in json.dumps(plan)


@pytest.mark.parametrize("options", [{"model": "other.gguf"}, {"threads": "20"}, {"warmup": "false"},
                                     {"kv-offload": True, "no-kv-offload": False}])
def test_reject_ambiguous_or_unsafe_startup_options(options):
    with pytest.raises((ValueError, ConfigurationError)):
        ModelConfig(type="llama_cpp", model_name="test", model_path="test.gguf", runtime_options=options)


def test_local_image_is_frozen_and_llm_rejects_it(make_manifest, tmp_path):
    import base64
    from agentexp.benchmarks import build_benchmark
    from agentexp.storage import atomic_json

    image = tmp_path / "picture.png"
    image.write_bytes(b"image bytes for snapshot test")
    sample = {"id": "picture", "input": [{"role": "user", "content": [{"type": "image", "image": "picture.png"}]}], "target": "42"}
    path, raw = make_manifest(samples=[sample])
    raw["variants"][0]["model"]["modalities"] = ["text", "image"]
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    manifest = load_manifest(path)
    plan, datasets = prepare(manifest)
    frozen = tmp_path / "frozen.json"
    atomic_json(frozen, datasets["tiny"])
    image.unlink()
    task = build_benchmark(manifest.benchmarks[0], manifest.variants[0], frozen_data={"path": str(frozen), "sha256": plan["benchmarks"]["tiny"]["sha256"]})
    assert task.dataset[0].input[0].content[0].image == "data:image/png;base64," + base64.b64encode(b"image bytes for snapshot test").decode()
    image.write_bytes(b"changed")
    manifest.variants[0].model.modalities = ["text"]
    with pytest.raises(ConfigurationError, match="modalities"):
        prepare(manifest)
