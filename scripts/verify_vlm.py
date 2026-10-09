"""Run a white-image acceptance sample using a model from an existing experiment."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import yaml

from agentexp.config import load_manifest
from agentexp.reporter import build_report
from agentexp.runner import run_experiment
from agentexp.storage import unique_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--variant", help="Required when the experiment selects multiple variants")
    args = parser.parse_args()
    manifest = load_manifest(args.experiment)
    selected = [v for v in manifest.variants if not args.variant or v.id == args.variant]
    if len(selected) != 1 or "image" not in selected[0].model.modalities:
        parser.error("Select exactly one variant whose model supports images")
    folder = unique_directory(Path(manifest.output.root) / "vlm-inputs")
    image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII="
    (folder / "white.png").write_bytes(base64.b64decode(image))
    sample = {"id": "white", "input": [{"role": "user", "content": [
        {"type": "text", "text": "这张图片主要是什么颜色？只回答白色或黑色，不要解释。"},
        {"type": "image", "image": "white.png"}]}], "target": "白色"}
    (folder / "tasks.jsonl").write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    variant = selected[0].model_dump()
    variant.update(agent="agentexp.agents.react:create_agent", agent_params={},
                   tools={"factory": "agentexp.tools:empty"})
    variant["generation"].update(temperature=0, max_tokens=64)
    registries = {
        "models": {"profiles": {"selected": {"model": variant["model"], "generation": variant["generation"]}}},
        "agents": {"react": {"factory": variant["agent"]}},
        "benchmarks": {"custom": {"image-color": {"factory": "agentexp.benchmarks:json_task",
                       "params": {"path": "tasks.jsonl"}, "score": {"scorer": "exact", "metric": "mean"}}}},
    }
    for name, registry in registries.items():
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(registry), encoding="utf-8")
    config = {"name": "vlm-acceptance", "registry": {k: f"{k}.yaml" for k in registries},
              "matrix": {"agents": ["react"], "models": ["selected"], "benchmarks": ["image-color"]},
              "execution": {"timeout_seconds_per_task": 180, "max_turns_per_task": 2},
              "output": manifest.output.model_dump()}
    path = folder / "experiment.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    run, code = run_experiment(path)
    print(run)
    if code:
        raise SystemExit(code)
    if build_report([run])["tables"][0]["metrics"]["primary"]["value"] != 1:
        raise SystemExit("VLM sample did not pass; inspect the report")


if __name__ == "__main__":
    main()
