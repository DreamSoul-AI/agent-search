"""Read DreamArk catalog data without importing or starting the product runtime."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agentexp.config import ConfigurationError
from agentexp.storage import file_hash, read_json

# Defaults inherited from the lower-layer router's [*] section. Variant options
# override these; the complete resolved set is frozen in the experiment.
ROUTER_DEFAULTS = {"ctx-size": 4096, "batch-size": 2048, "ubatch-size": 512,
                   "n-gpu-layers": -1, "load-mode": "mmap", "op-offload": True, "warmup": True}


def catalog_models(path: str | Path) -> dict[str, dict[str, Any]]:
    result = {}
    for family, model in read_json(Path(path))["models"].items():
        for name, variant in model["variants"].items():
            capabilities = [c for c in variant.get("capabilities", [])
                            if c.get("output") == "text" and "text" in c.get("required_inputs", [])]
            if "text_gen" not in variant.get("task_types", []) or not capabilities:
                continue
            if name in result:
                raise ConfigurationError(f"Ambiguous catalog variant: {name}")
            image = any("image" in c.get("required_inputs", []) + c.get("optional_inputs", []) for c in capabilities)
            result[name] = {"family": family, "kind": "VLM" if image else "LLM",
                            "modalities": ["text", "image"] if image else ["text"],
                            "capabilities": capabilities, "variant": variant}
    return result


def merge_generation(defaults: dict, overrides: dict) -> dict:
    result = {**defaults, **overrides}
    if defaults.get("extra_body") or overrides.get("extra_body"):
        result["extra_body"] = {**defaults.get("extra_body", {}), **overrides.get("extra_body", {})}
        template = {**defaults.get("extra_body", {}).get("chat_template_kwargs", {}),
                    **overrides.get("extra_body", {}).get("chat_template_kwargs", {})}
        if template:
            result["extra_body"]["chat_template_kwargs"] = template
    return result


def resolve_catalogs(manifest: dict, base: Path) -> None:
    for item in manifest.get("variants", []):
        model = item["model"]
        reference = model.pop("catalog", None)
        if reference is None:
            continue
        if not isinstance(reference, dict) or set(reference) - {"path", "variant", "algorithm_path", "model_root"}:
            raise ConfigurationError("catalog accepts path, variant, algorithm_path and model_root")
        if not {"path", "variant"}.issubset(reference):
            raise ConfigurationError("catalog requires path and variant")
        catalog_path = (base / reference["path"]).resolve()
        selected = catalog_models(catalog_path).get(reference["variant"])
        if selected is None:
            raise ConfigurationError(f"Not an LLM/VLM catalog variant: {reference['variant']}")
        variant = selected["variant"]
        local = variant["runtime_type"] == "llama_cpp_server"
        if not local and (variant["runtime_type"] != "cloud_endpoint" or variant.get("transport_type") != "litellm"):
            raise ConfigurationError(f"Unsupported chat transport: {variant['runtime_type']}")
        algorithm_path = (base / reference["algorithm_path"]).resolve() if reference.get("algorithm_path") else catalog_path.with_name("algorithm_default.json")
        profiles = {c["algorithm_profile_id"] for c in selected["capabilities"]}
        if len(profiles) != 1:
            raise ConfigurationError("Catalog variant must select one chat algorithm profile")
        profile = profiles.pop()
        algorithm = read_json(algorithm_path)["algorithms"][profile]["config_template"]["generation"]
        generation = {"max_tokens": algorithm.get("max_new_tokens"),
                      **{k: algorithm[k] for k in ("temperature", "top_p") if k in algorithm}}
        extra = {k: algorithm[k] for k in (("top_k", "min_p") if local else ("min_p",)) if algorithm.get(k) is not None}
        if local and algorithm.get("enable_thinking") is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": algorithm["enable_thinking"]}
        defaults = {"modalities": selected["modalities"], "stream": True}
        if local:
            options = {**ROUTER_DEFAULTS, **variant.get("runtime_defaults", {})}
            defaults.update(type="llama_cpp", model_name=reference["variant"],
                            context_size=options.pop("ctx-size"), n_gpu_layers=options.pop("n-gpu-layers"),
                            runtime_options=options, cache_prompt=True)
            root = (base / Path(reference["model_root"]).expanduser()).resolve() if reference.get("model_root") else None
            patterns = variant.get("file_patterns", [])
            weights = [p for p in patterns if p.endswith(".gguf") and "mmproj" not in p.lower()]
            if not model.get("model_path") and root:
                defaults["model_path"] = unique_file(root, weights, "model weights")
            weight = model.get("model_path") or defaults.get("model_path")
            projector_patterns = [p for p in patterns if "mmproj" in p.lower()]
            if weight and projector_patterns and not model.get("mmproj_path"):
                defaults["mmproj_path"] = unique_file((base / Path(weight).expanduser()).resolve().parent, projector_patterns, "mmproj")
        else:
            endpoint = variant["endpoint_config"]
            unknown = set(endpoint) - {"provider", "model", "base_url", "api_key_env", "extra_params", "timeout_seconds"}
            if unknown:
                raise ConfigurationError(f"Unsupported cloud endpoint fields: {sorted(unknown)}")
            defaults.update(type="litellm", model_name=endpoint["model"],
                            base_url=endpoint.get("base_url"), api_key_env=endpoint.get("api_key_env"),
                            request_timeout_seconds=endpoint.get("timeout_seconds", 60))
            # Match lower-layer precedence: algorithm parameters override endpoint extras.
            extra = {**endpoint.get("extra_params", {}), **extra}
            for key in ("temperature", "top_p"):
                extra.pop(key, None)
            if generation.get("max_tokens") is not None:
                extra.pop("max_tokens", None)
            elif "max_tokens" in extra:
                generation["max_tokens"] = extra.pop("max_tokens")
        if extra:
            generation["extra_body"] = extra
        options = {**defaults.get("runtime_options", {}), **model.get("runtime_options", {})}
        item["model"] = {**defaults, **model}
        if local:
            item["model"]["runtime_options"] = options
        item["model"]["catalog_source"] = {"path": str(catalog_path), "sha256": file_hash(catalog_path),
                                           "variant": reference["variant"], "family": selected["family"],
                                           "algorithm_path": str(algorithm_path), "algorithm_sha256": file_hash(algorithm_path),
                                           "algorithm_profile": profile}
        item["generation"] = merge_generation(generation, item.get("generation", {}))


def unique_file(root: Path, patterns: list[str], description: str) -> str:
    matches = {p.resolve() for pattern in patterns for p in root.rglob(pattern) if p.is_file()}
    if len(matches) != 1:
        raise ConfigurationError(f"Expected one {description} under {root}, found {len(matches)}; specify its path explicitly")
    return str(matches.pop())
