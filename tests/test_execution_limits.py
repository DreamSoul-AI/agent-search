import pytest

from agentexp.config import Execution
from agentexp.reporter import build_report
from agentexp.runner import resume_experiment, run_experiment
from agentexp.storage import read_json
from tests.conftest import write_experiment, edit_registry


@pytest.mark.parametrize("execution", [None, {}, {
    "timeout_seconds_per_task": None, "max_turns_per_task": None,
    "budget": {"max_tokens_per_task": None}}, {"budget": {"max_tokens_per_task": 100}}])
def test_optional_limits_complete_record_and_resume(make_manifest, endpoint, execution):
    url, requests = endpoint
    path, config = make_manifest(agent="agentexp.agents.react:create_agent", base_url=url,
                                repetitions=1, tools="agentexp.tools:arithmetic",
                                samples=[{"id": "one", "input": "calculate", "target": "42"}])
    if execution is None:
        config.pop("execution")
    else:
        config["execution"] = execution
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0
    table = build_report([run])["tables"][0]
    assert table["counts"]["completed"] == 1
    assert table["metrics"]["tokens"]["value"] == 26
    frozen = read_json(run / "manifest.lock.json")["manifest"]["execution"]
    assert frozen["concurrency"] == frozen["repetitions"] == 1
    assert frozen["timeout_seconds_per_task"] is None
    assert frozen["max_turns_per_task"] is None
    assert frozen["request_timeout_seconds"] == 120
    assert resume_experiment(run)[1] == 0
    assert len(requests) == 2


@pytest.mark.parametrize("cap", [None, 100])
def test_benchmark_limits_survive_omitted_or_looser_caps(make_manifest, endpoint, cap):
    url, requests = endpoint
    path, config = make_manifest(agent="agentexp.agents.react:create_agent", base_url=url,
                                repetitions=1, tools="agentexp.tools:arithmetic",
                                samples=[{"id": "one", "input": "calculate", "target": "42"}])
    with edit_registry(path, "benchmarks") as registry:
        registry["custom"]["tiny"]["factory"] = "tests.plugins:limited_task"
    config["execution"] = {"max_turns_per_task": cap}
    write_experiment(path, config)
    run, code = run_experiment(path)
    assert code == 0
    table = build_report([run])["tables"][0]
    assert table["counts"]["limit"] == 1
    limits = table["score_spec"]["protocol"]["execution_limits"]
    assert limits["benchmark"]["turn_limit"] == limits["effective"]["turn_limit"] == 1
    assert limits["experiment"]["turn_limit"] == cap
    assert len(requests) == 1


@pytest.mark.parametrize("value", [0, -1, True, "100"])
def test_optional_limits_still_require_positive_integers(value):
    for config in ({"timeout_seconds_per_task": value}, {"max_turns_per_task": value},
                   {"budget": {"max_tokens_per_task": value}}):
        with pytest.raises(ValueError):
            Execution.model_validate(config)
