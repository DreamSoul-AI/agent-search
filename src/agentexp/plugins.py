from importlib.metadata import entry_points
from importlib import import_module
from typing import Any

BUILTINS = {
    "agents": {"direct": "agentexp.builtins:DirectAgent", "react": "agentexp.builtins:ReActAgent", "dreamark_react": "agentexp.dreamark_adapter:DreamArkReActAgent"},
    "benchmarks": {"jsonl": "agentexp.builtins:JsonlBenchmark", "gsm8k": "agentexp.builtins:GSM8KBenchmark", "counter": "agentexp.builtins:CounterBenchmark"},
    "metrics": {n: f"agentexp.metrics:{c}" for n, c in {"benchmark_score": "BenchmarkScore", "token_usage": "TokenUsage", "cost": "Cost", "runtime": "Runtime", "human_intervention": "HumanIntervention"}.items()},
}


def discover(kind: str) -> dict[str, Any]:
    found = dict(BUILTINS[kind])
    for entry in entry_points(group=f"agentexp.{kind}"):
        if entry.name in found:
            raise ValueError(f"duplicate {kind} plugin: {entry.name}")
        found[entry.name] = entry
    return found


def create(kind: str, config: Any) -> Any:
    if hasattr(config, "model_dump"):
        config = config.model_dump()
    name = config["plugin"]
    registry = discover(kind)
    if name not in registry:
        raise ValueError(f"unknown {kind} plugin: {name}")
    factory = registry[name]
    if isinstance(factory, str):
        module, attribute = factory.split(":")
        factory = getattr(import_module(module), attribute)
    else:
        factory = factory.load()
    plugin = factory(**config.get("parameters", {}))
    version = plugin.spec.version if kind == "metrics" else plugin.version
    if config.get("version") is not None and config["version"] != version:
        raise ValueError(f"{name}: requested version {config['version']}, installed {version}")
    return plugin
