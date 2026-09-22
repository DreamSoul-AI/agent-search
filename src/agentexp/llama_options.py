"""Validated llama.cpp startup options, separate from service-owned flags."""
from typing import Any

from .config import ConfigurationError

# These are the native options used by the DreamArk LLM/VLM catalog.
# Model identity, file paths, networking and process management stay typed fields.
POSITIVE = {"batch-size", "ubatch-size", "threads", "threads-batch", "parallel"}
NONNEGATIVE = {"cache-ram", "ctx-checkpoints", "n-cpu-moe", "spec-draft-n-max", "cache-reuse"}
BOOLEANS = {"kv-offload", "no-kv-offload", "mmap", "op-offload", "warmup", "no-mmproj-offload"}
STRINGS = {"cache-type-k", "cache-type-v", "spec-draft-type-k", "spec-draft-type-v", "spec-type"}
CHOICES = {"fit": {"on", "off"}, "flash-attn": {"on", "off", "auto"}}


def validate_options(options: dict[str, Any]) -> None:
    unknown = set(options) - POSITIVE - NONNEGATIVE - BOOLEANS - STRINGS - CHOICES.keys()
    if unknown:
        raise ConfigurationError(f"Unsupported or service-owned llama.cpp options: {sorted(unknown)}")
    for key, value in options.items():
        if key in POSITIVE | NONNEGATIVE:
            if type(value) is not int or value < (1 if key in POSITIVE else 0):
                raise ConfigurationError(f"Invalid integer for llama.cpp {key}")
        elif key in BOOLEANS:
            if type(value) is not bool:
                raise ConfigurationError(f"llama.cpp {key} must be boolean")
        elif key in CHOICES:
            if not isinstance(value, str) or value not in CHOICES[key]:
                raise ConfigurationError(f"Invalid llama.cpp {key}: {value}")
        elif not isinstance(value, str) or not value or value.startswith("-") or any(c.isspace() for c in value):
            raise ConfigurationError(f"Invalid llama.cpp {key}")
    if "kv-offload" in options and "no-kv-offload" in options:
        raise ConfigurationError("Specify only one of kv-offload and no-kv-offload")


def option_arguments(options: dict[str, Any]) -> list[str]:
    validate_options(options)
    args = []
    for key, value in sorted(options.items()):
        if key in BOOLEANS:
            flag = key if value else (key[3:] if key.startswith("no-") else f"no-{key}")
            args.append(f"--{flag}")
        else:
            args.extend([f"--{key}", str(value)])
    return args
