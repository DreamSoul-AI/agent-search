from tests.conftest import write_experiment, edit_registry
import json
from pathlib import Path

import pytest
import yaml

from agentexp.models.catalog import catalog_models
from agentexp.config import ConfigurationError, ModelConfig, load_manifest
from agentexp.models import server_arguments
from agentexp.runner import generation_config, prepare, check_snapshot

MODELS_CONFIG = Path(__file__).resolve().parents[1] / "configs/models.yaml"
CATALOG = (MODELS_CONFIG.parent / yaml.safe_load(MODELS_CONFIG.read_text(encoding="utf-8"))["catalog"]["path"]).resolve()


def test_catalog_lists_only_chat_models():
    models = catalog_models(CATALOG)
    assert models["Qwen3.8-27B-UD-IQ3_S"]["kind"] == "VLM"
    assert models["Qwen3.6-35B-A3B-UD-Q4_K_M"]["kind"] == "VLM"
    assert models["cloud-openrouter-nvidia-nemotron-3.5-super-vl"]["kind"] == "VLM"
    assert models["MiniCPM5-2B-Q8_0"]["kind"] == "LLM"
    assert "codex-default" not in models
    assert "cloud-openrouter-x-ai-grok-imagine-video-1.5-lite" not in models


def test_qwen_catalog_startup_and_generation_match(make_manifest, tmp_path):
    path, raw = make_manifest()
    weight = tmp_path / "Qwen3.8-27B-UD-IQ3_S.gguf"
    weight.touch()
    projector = tmp_path / "mmproj-F16.gguf"
    projector.write_bytes(b"projector")
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"] = {"catalog": {"path": str(CATALOG), "variant": weight.stem, "model_root": str(tmp_path)}}
    write_experiment(path, raw)
    manifest = load_manifest(path)
    model = manifest.variants[0].model
    args = server_arguments(model, "llama-server")
    assert model.modalities == ["text", "image"]
    assert args[args.index("--mmproj") + 1] == str(projector)
    assert args[args.index("--ctx-size") + 1] == "73728"
    assert args[args.index("--parallel") + 1] == "1"
    assert args[args.index("--n-gpu-layers") + 1] == "-1"
    assert args[args.index("--fit") + 1] == "on"
    for key, value in {"flash-attn": "on", "cache-type-k": "q4_0", "cache-type-v": "q4_0",
                       "spec-type": "draft-mtp", "spec-draft-n-max": "2", "batch-size": "512",
                       "ubatch-size": "256", "ctx-checkpoints": "0", "load-mode": "mmap"}.items():
        assert args[args.index(f"--{key}") + 1] == value
    assert "--threads" not in args and "--threads-batch" not in args
    assert "--no-mmproj-offload" in args
    assert "--warmup" in args and "--no-warmup" not in args
    assert "--mmap" not in args and "--no-mmap" not in args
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
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"] = {"catalog": {"path": str(CATALOG), "variant": weight.stem},
                                       "model_path": str(weight), "server_path": sys.executable,
                                       "runtime_options": {"warmup": False}}
    raw["generation"] = {"temperature": 0, "max_tokens": 32,
                                        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
    write_experiment(path, raw)
    manifest = load_manifest(path)
    model = manifest.variants[0].model
    assert model.mmproj_path == str(projector) and model.modalities == ["text", "image"]
    assert "--mmproj" in server_arguments(model, sys.executable)
    plan, _ = prepare(manifest)
    assert plan["variants"]["v0--model"]["mmproj_sha256"]
    assert plan["variants"]["v0--model"]["generation"]["extra_body"]["chat_template_kwargs"]["enable_thinking"]
    projector.write_bytes(b"changed")
    with pytest.raises(ConfigurationError, match="projection"):
        check_snapshot(plan)


def test_cloud_catalog_uses_litellm_and_does_not_load_weights(make_manifest, monkeypatch):
    path, raw = make_manifest()
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"] = {"catalog": {"path": str(CATALOG), "variant": "cloud-openrouter-nvidia-nemotron-3.5-super-vl"}}
    write_experiment(path, raw)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    manifest = load_manifest(path)
    model = manifest.variants[0].model
    assert model.type == "litellm" and model.model_name == "openrouter/nvidia/nemotron-3.5-super-vl:free"
    assert model.model_path is None and model.stream is True
    plan, _ = prepare(manifest)
    generation = plan["variants"]["v0--model"]["generation"]
    assert generation["temperature"] == 1 and generation["timeout"] == 60
    assert "top_k" not in generation.get("extra_body", {})
    assert "test-not-a-real-key" not in json.dumps(plan)


@pytest.mark.parametrize("options", [{"model": "other.gguf"}, {"threads": "20"}, {"warmup": "false"},
                                     {"kv-offload": True, "no-kv-offload": False}, {"mmap": True}, {"load-mode": True}])
def test_reject_ambiguous_or_unsafe_startup_options(options):
    with pytest.raises((ValueError, ConfigurationError)):
        ModelConfig(type="llama_cpp", model_name="test", model_path="test.gguf", runtime_options=options)


def test_local_image_is_frozen_and_llm_rejects_it(make_manifest, tmp_path, monkeypatch):
    import base64
    from agentexp.benchmarks import build_benchmark
    from agentexp.storage import atomic_json

    image = tmp_path / "picture.png"
    image.write_bytes(b"image bytes for snapshot test")
    sample = {"id": "picture", "input": [{"role": "user", "content": [{"type": "image", "image": "picture.png"}]}], "target": "42"}
    path, raw = make_manifest(samples=[sample])
    with edit_registry(path, "models") as registry:
        registry["profiles"]["model"]["model"]["modalities"] = ["text", "image"]
    write_experiment(path, raw)
    manifest = load_manifest(path)
    plan, datasets = prepare(manifest)
    frozen = tmp_path / "frozen.json"
    atomic_json(frozen, datasets["tiny"])
    image.unlink()
    import agentexp.benchmarks as benchmarks
    native_read, reads = benchmarks.read_json, []
    def read(path):
        reads.append(path)
        return native_read(path)
    monkeypatch.setattr(benchmarks, "read_json", read)
    task = build_benchmark(manifest.benchmarks[0], manifest.variants[0], frozen_data={"path": str(frozen), "sha256": plan["benchmarks"]["tiny"]["sha256"]})
    assert reads == [str(frozen)]
    assert task.dataset[0].input[0].content[0].image == "data:image/png;base64," + base64.b64encode(b"image bytes for snapshot test").decode()
    atomic_json(frozen, {**datasets["tiny"], "name": "tampered"})
    with pytest.raises(ConfigurationError, match="Frozen dataset has changed"):
        build_benchmark(manifest.benchmarks[0], manifest.variants[0], frozen_data={"path": str(frozen), "sha256": plan["benchmarks"]["tiny"]["sha256"]})
    image.write_bytes(b"changed")
    manifest.variants[0].model.modalities = ["text"]
    with pytest.raises(ConfigurationError, match="modalities"):
        prepare(manifest)
