"""Small runtime index hooks; all trajectories stay in Inspect logs."""
from contextvars import ContextVar
import time

from inspect_ai.hooks import Hooks, hooks

from .storage import atomic_json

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
            run_dir, index, unit = current
            unit.setdefault("started_attempts", []).append({"sample_id": data.summary.id, "epoch": data.summary.epoch,
                                                           "uuid": data.sample_id, "started_at": time.time()})
            atomic_json(run_dir / "run.json", index)
