"""Compare an owned local model service with an owned product-preset router."""
import argparse
import configparser
import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import psutil

from agentexp.config import load_manifest
from agentexp.models import ModelService, local_server, stop_process
from agentexp.runner import generation_config
from agentexp.storage import atomic_json, file_hash, unique_directory


def http(url, path, body=None):
    request = urllib.request.Request(url + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def memory():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def evaluate(url, model, manifest, variant, router=False):
    props = http(url, "/props" + ("?model=" + model.model_name if router else ""))
    generation = generation_config(manifest, variant)
    body = {k: v for k, v in generation.items() if k in {"temperature", "top_p"}}
    body.update(generation["extra_body"])
    body.pop("stream_options", None)
    body.update(model=model.model_name, stream=False, temperature=0, seed=20260922, max_tokens=128, cache_prompt=False)
    records = []
    for prompt in ["请用三句话解释为什么做 Agent 对照实验需要固定模型和工具。", "写一个 Python 函数，返回整数列表中的最大值。空列表返回 None。"]:
        request = {**body, "messages": [{"role": "user", "content": prompt}]}
        started = time.monotonic()
        response = http(url, "/v1/chat/completions", request)
        records.append({"request": request, "response": response, "wall_seconds": time.monotonic() - started})
    return {"properties": props, "gpu_total_used_mib_after_load": memory(), "samples": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--preset", required=True, type=Path, help="Product-generated router_models.ini")
    parser.add_argument("--variant", help="Required when the experiment selects multiple variants")
    args = parser.parse_args()
    manifest = load_manifest(args.experiment)
    selected = [v for v in manifest.variants if not args.variant or v.id == args.variant]
    if len(selected) != 1:
        parser.error("Select exactly one variant")
    variant = selected[0]
    model = variant.model
    if model.type != "llama_cpp":
        parser.error("Runtime comparison requires a local llama_cpp model")
    if not args.preset.is_file():
        parser.error("Reference preset file does not exist")
    model.server_path = local_server(model.server_path)
    source = args.preset.resolve()
    preset = configparser.ConfigParser(interpolation=None)
    preset.read_string("[metadata]\n" + source.read_text(encoding="utf-8"))
    if "*" not in preset or model.model_name not in preset:
        parser.error("Preset must declare general defaults and the selected model")
    result_dir = unique_directory(Path(manifest.output.root) / "runtime-comparison")
    result = {"binary": model.server_path, "binary_sha256": file_hash(model.server_path),
              "model_sha256": file_hash(model.model_path), "gpu_total_used_mib_before": memory()}
    service = ModelService(result_dir)
    try:
        url, _ = service.prepare(model, result["model_sha256"])
        result["managed"] = evaluate(service.url, model, manifest, variant)
    finally:
        service.close()
    atomic_json(result_dir / "comparison.json", result)

    lines = ["version = 1", "", "[*]"] + [f"{k} = {v}" for k, v in preset["*"].items()]
    lines += ["", f"[{model.model_name}]"] + [f"{k} = {v}" for k, v in preset[model.model_name].items()]
    reference_path = result_dir / "reference.ini"
    reference_path.write_text("\n".join(lines), encoding="utf-8")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [model.server_path, "--models-preset", str(reference_path.resolve()), "--models-max", "1", "--no-models-autoload",
               "--sleep-idle-seconds", "-1", "--metrics", "--host", "127.0.0.1", "--port", str(port)]
    with (result_dir / "reference.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        owned = {"pid": process.pid, "created_at": psutil.Process(process.pid).create_time()}
        atomic_json(result_dir / "reference-process.json", owned)
        try:
            deadline = time.monotonic() + 120
            while True:
                try:
                    http(url, "/health")
                    break
                except OSError:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("reference router failed to start")
                    time.sleep(0.2)
            http(url, "/models/load", {"model": model.model_name})
            deadline = time.monotonic() + 180
            while True:
                try:
                    http(url, "/props?model=" + model.model_name)
                    break
                except OSError:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("reference model failed to load")
                    time.sleep(0.2)
            result["reference"] = evaluate(url, model, manifest, variant, router=True)
        finally:
            stop_process(owned)
    result["gpu_total_used_mib_after_cleanup"] = memory()
    result["same_chat_template"] = result["managed"]["properties"]["chat_template"] == result["reference"]["properties"]["chat_template"]
    result["same_generation_defaults"] = result["managed"]["properties"]["default_generation_settings"] == result["reference"]["properties"]["default_generation_settings"]
    result["same_responses"] = [a["response"]["choices"] == b["response"]["choices"] for a, b in zip(result["managed"]["samples"], result["reference"]["samples"])]
    atomic_json(result_dir / "comparison.json", result)
    print(result_dir)
    print({k: result[k] for k in ("same_chat_template", "same_generation_defaults", "same_responses")})


if __name__ == "__main__":
    main()
