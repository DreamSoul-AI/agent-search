"""Reloadable fixtures for tests requiring the optional Inspect Evals package."""
from inspect_ai.scorer import Score, scorer
from inspect_evals.ifeval.ifeval import if_metric


@scorer(metrics=[if_metric()])
def instruction_scores():
    # Fixed scores exercise real IFEval aggregation without its optional checker.
    async def score(state, target):
        passed = state.output.completion == "42"
        return Score(value={"prompt_level_strict": passed, "prompt_level_loose": passed,
                            "inst_level_strict": int(passed), "inst_level_loose": int(passed),
                            "num_instructions": 1})
    return score
