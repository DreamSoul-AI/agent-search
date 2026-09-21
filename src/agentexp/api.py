"""Synchronous Python API matching the CLI; async planning is separately public."""
import asyncio
from pathlib import Path

from .config import ExperimentConfig, load_config
from . import planning, reporting, runner, scheduling
from .storage import Store


class Framework:
    def __init__(self, root: str | Path = ".agentexp"):
        self.store = Store(root)

    def _config(self, config):
        return load_config(config) if isinstance(config, (str, Path)) else config if isinstance(config, ExperimentConfig) else ExperimentConfig.model_validate(config)

    def validate(self, config):
        return asyncio.run(planning.validate(self._config(config)))

    def plan(self, config):
        return asyncio.run(planning.plan(self.store, self._config(config)))

    def run(self, config):
        experiment = self.plan(config)
        return self.resume(experiment["id"])

    def resume(self, experiment_id):
        return runner.resume(self.store, experiment_id)

    def status(self, experiment_id):
        return {"experiment": self.store.get("experiment", experiment_id), "trials": self.store.list("trial", experiment_id),
                "native_runs": self.store.list("native_run", experiment_id)}

    def cancel(self, experiment_id):
        runner.cancel(self.store, experiment_id)

    def report(self, experiment_id, metrics=None):
        return reporting.report(self.store, experiment_id, metrics)

    def compare(self, experiment_a, experiment_b):
        return reporting.compare(self.store, experiment_a, experiment_b)

    def schedule_create(self, config):
        return asyncio.run(scheduling.create_schedule(self.store, self._config(config)))

    def schedule_status(self, id):
        return {"schedule": self.store.get("schedule", id), "history": self.store.list("schedule_event", id)}

    def schedule_pause(self, id):
        return scheduling.set_schedule_status(self.store, id, "paused")

    def schedule_resume(self, id):
        return scheduling.set_schedule_status(self.store, id, "active")

    def respond(self, human_id, response):
        return runner.respond(self.store, human_id, response)
