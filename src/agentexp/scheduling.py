"""One scheduled invocation; recurrence belongs to the OS task scheduler."""
import os
from pathlib import Path

from .config import ConfigurationError, load_manifest
from .runner import _new_run, _resume_run
from .storage import atomic_json, manifest_lock, read_json


def scheduled_run(path, *, max_resumes=3, output_root=None):
    if max_resumes < 0:
        raise ValueError("max_resumes must be nonnegative")
    source = Path(path).resolve()
    with manifest_lock(source):
        if output_root is None:
            # Read only the discovery location. An edited experiment must not
            # prevent recovery using the previous run's frozen configuration.
            import yaml
            raw = yaml.safe_load(source.read_text(encoding="utf-8"))
            output_root = (source.parent / raw.get("output", {}).get("root", "./eval_results")).resolve()
        runs = []
        for index_path in Path(output_root).glob("*/run.json"):
            index = read_json(index_path)
            if os.path.normcase(index["source"]) == os.path.normcase(str(source)):
                runs.append((index_path.parent, index))
        runs.sort(key=lambda r: r[1]["created_at"], reverse=True)
        if runs and runs[0][1].get("needs_attention"):
            return runs[0][0], 2
        unfinished = [(folder, index) for folder, index in runs if not index["ended"]]
        if len(unfinished) > 1:
            raise ConfigurationError("Multiple unfinished runs; choose one explicitly with resume")
        if unfinished:
            folder, index = unfinished[0]
            if index.get("resume_count", 0) >= max_resumes:
                index.update(needs_attention=True, reason="Scheduled recovery limit reached")
                atomic_json(folder / "run.json", index)
                return folder, 2
            try:
                return _resume_run(folder, read_json(folder / "manifest.lock.json"))
            except Exception as exc:
                index.update(needs_attention=True, reason=f"Scheduled resume failed: {exc}")
                atomic_json(folder / "run.json", index)
                raise
        return _new_run(source)
