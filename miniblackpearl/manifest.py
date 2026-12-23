"""Record the exact inputs and model revisions used by a run."""

import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path

from .artifacts import file_digest, fingerprint, write_json


def _run_identity(cfg, data_dir):
    files = ["train.csv"]
    if cfg.use_external:
        files.append("extra.csv")
    if cfg.warmup:
        files.append("ut.csv")

    packages = ("torch", "transformers", "peft", "numpy", "scikit-learn")
    sources = sorted(Path(__file__).parent.glob("*.py"))
    return {
        # JSON stores tuples as lists. Compare the same representation on resume.
        "config": json.loads(json.dumps(asdict(cfg))),
        "data": {name: file_digest(data_dir / name) for name in files},
        "code": {path.name: file_digest(path) for path in sources},
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }


def load_manifest(cfg, data_dir, output_dir):
    """Resolve model revisions once, then reuse the recorded versions on restart."""
    identity = _run_identity(cfg, data_dir)
    path = output_dir / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["identity"] != identity:
            raise ValueError(
                "Run manifest mismatch (code/config/data/packages). Use a new run_id"
            )
        return manifest

    from huggingface_hub import model_info

    names = sorted(set((*cfg.active_teachers, cfg.student)))
    revisions = {name: model_info(name).sha for name in names}
    return {"identity": identity, "revisions": revisions}


def save_manifest(output_dir, manifest, assignments):
    """Refuse to resume if any row has moved to another fold."""
    path = output_dir / "splits.json"
    if path.exists() and json.loads(path.read_text()) != assignments:
        raise ValueError("Persisted split assignment mismatch")
    manifest["split_fingerprint"] = fingerprint(assignments)
    write_json(output_dir / "manifest.json", manifest)
    write_json(path, assignments)
