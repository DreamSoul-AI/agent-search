import importlib

import pytest
from inspect_ai.dataset import MemoryDataset, Sample

from agentexp.reporter import build_report
from agentexp.runner import run_experiment
from agentexp.storage import read_json
from tests.test_experiments import rewrite


@pytest.mark.parametrize("fewshot", [0, 1])
def test_official_gsm8k_protocol_retained_and_frozen(make_manifest, monkeypatch, fewshot):
    pytest.importorskip("inspect_evals")
    official = importlib.import_module("inspect_evals.gsm8k.gsm8k")
    loads = []

    def dataset(**kwargs):
        loads.append(kwargs["split"])
        return MemoryDataset([Sample(id="math-1", input="What is 17 + 25?", target="42", metadata={"reasoning": "17 plus 25 equals 42"})])

    monkeypatch.setattr(official, "hf_dataset", dataset)
    path, config = make_manifest(params={"answer": "ANSWER: 42"}, repetitions=1)
    config["benchmarks"][0].update(factory="agentexp.benchmarks:gsm8k", params={"fewshot": fewshot}, score={"scorer": "match", "metric": "accuracy"})
    rewrite(path, config)
    run, code = run_experiment(path)
    assert code == 0, read_json(run / "run.json")
    assert loads == (["train", "test"] if fewshot else ["test"])  # execution uses only frozen protocol/data
    table = build_report([run])["tables"][0]
    assert table["metrics"]["primary"]["value"] == 1
    assert table["score_spec"]["scorer_params"]["numeric"] is True
    from inspect_ai.log import read_eval_log
    log = read_eval_log(str(next((run / "logs").rglob("*.eval"))))
    messages = log.samples[0].messages
    assert any(official.MATH_PROMPT_TEMPLATE.format(prompt="What is 17 + 25?") == m.text for m in messages)
    assert any(m.role == "system" for m in messages) == bool(fewshot)
