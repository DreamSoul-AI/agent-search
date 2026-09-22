"""Small runtime index hooks; all trajectories stay in Inspect logs."""
from contextvars import ContextVar
import time

from inspect_ai.hooks import Hooks, hooks

from .storage import atomic_json
from .progress import progress

active_index = ContextVar("agentexp_active_index", default=None)


@hooks(name="agentexp_index", description="Persist started round identities for crash accounting")
class IndexHooks(Hooks):
    def enabled(self):
        # Inspect caches hook discovery before eval enters the sample context.
        # Each callback is a no-op outside an agentexp invocation.
        return True

    async def on_sample_start(self, data):
        current = active_index.get()
        if current:
            progress(f"Sample {data.summary.id} / epoch {data.summary.epoch}: started")
            run_dir, index, unit = current
            unit.setdefault("started_attempts", []).append({"sample_id": data.summary.id, "epoch": data.summary.epoch,
                                                           "uuid": data.sample_id, "started_at": time.time()})
            atomic_json(run_dir / "run.json", index)

    async def on_sample_end(self, data):
        if active_index.get():
            sample = data.sample
            status = 'error' if sample.error else 'limited' if sample.limit else 'completed'
            scores = {name: score.value for name, score in (sample.scores or {}).items()}
            progress(f"Sample {sample.id} / epoch {sample.epoch}: {status}; scores={scores}")
