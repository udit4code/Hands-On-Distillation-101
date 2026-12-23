"""P11–P13. Follow Pipeline.run to see how one experiment fits together."""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from . import adapters, evaluation, training
from .artifacts import fingerprint, write_json
from .batching import loader
from .checkpoints import (
    checkpoint_info,
    completed_checkpoint,
    latest_checkpoint,
    restore_training,
    save_checkpoint,
)
from .config import CLASSES, Config
from .data import orient
from .manifest import load_manifest, save_manifest
from .models import attach_adapter, configure_tokenizer, load_model
from .runtime import clear_gpu, require_gpu, resource_metrics, seed_all
from .splits import assert_isolated, inner_splits, split_dataset
from .teacher_cache import join_teacher_cache, load_cache, save_cache

# Preserve imports from the original single-file harness.
__all__ = [
    "Pipeline",
    "Config",
    "loader",
    "checkpoint_info",
    "latest_checkpoint",
    "restore_training",
    "save_checkpoint",
    "attach_adapter",
    "configure_tokenizer",
    "load_model",
    "clear_gpu",
    "require_gpu",
    "resource_metrics",
    "seed_all",
]


class Pipeline:
    """Coordinate the phases of one run. Model weights live only inside fit or infer."""

    def __init__(self, cfg: Config, work=Path("."), persist=None):
        self.cfg = cfg
        self.work = Path(work)
        self.data = self.work / "data"
        self.out = self.work / "runs" / cfg.run_id
        self.persist = persist or self._sync
        self.manifest = None

    def _sync(self):
        if self.work == Path("/work"):
            subprocess.run(["sync", "/work"], check=True)

    def run(self, phase):
        """Run one CLI phase, or run teachers, student and final scoring in sequence."""
        if self.manifest is None:
            self.prepare()
        if phase == "prepare":
            return self.manifest
        if phase == "teacher1":
            return self.teacher_phase(0)
        if phase == "teacher2":
            return self.teacher_phase(1)
        if phase == "student":
            return self.student_phase()
        if phase == "evaluate":
            return self.final_phase()
        if phase == "int8":
            return self.final_phase(quant=8)
        if phase == "all":
            for index in range(len(self.cfg.active_teachers)):
                self.teacher_phase(index)
            self.student_phase()
            return self.final_phase()
        raise ValueError(f"Unknown phase: {phase}")

    def prepare(self):
        """Validate the run identity and reconstruct the same splits on every restart."""
        manifest = load_manifest(self.cfg, self.data, self.out)
        splits = split_dataset(self.data, self.cfg)
        save_manifest(self.out, manifest, splits.assignments())
        self.manifest = manifest
        self.pool = splits.pool
        self.holdout = splits.holdout
        self.folds = splits.folds
        self.extra = splits.extra
        self.warm = splits.warm
        self.persist()
        return manifest

    def fold_rows(self, fold):
        """Only the training side of an outer fold may include extra rows."""
        train_indices, validation_indices = self.folds[fold]
        train = [self.pool[i] for i in train_indices] + self.extra
        validation = [self.pool[i] for i in validation_indices]
        assert_isolated(train, validation)
        assert_isolated(train, self.holdout)
        assert_isolated(self.warm, train)
        return train, validation

    def warm_start(self, name, teacher):
        if not self.warm:
            return None
        directory = self.out / "warmup" / name.replace("/", "--")
        return self.fit(name, orient(self.warm, self.cfg.augment), directory, teacher=teacher)

    def teacher_phase(self, index):
        """Generate out-of-fold targets, then measure this teacher independently."""
        if index >= len(self.cfg.active_teachers):
            raise ValueError("Teacher not active in this experiment")
        name = self.cfg.active_teachers[index]
        initial = self.warm_start(name, teacher=True)

        for fold in range(self.cfg.folds):
            train, validation = self.fold_rows(fold)
            root = self.out / f"fold{fold}" / f"teacher{index+1}"
            self._cache_predictions(name, fold, train, root, initial)

            # This full-fold model is used only for outer validation.
            rows = orient(train, self.cfg.augment)
            adapter = self.fit(name, rows, root / "full", teacher=True, initial=initial)
            self.evaluate(name, adapter, validation, root / "validation.json", teacher=True)

    def _cache_predictions(self, name, fold, train, root, initial):
        """Each inner teacher scores only the prompt groups excluded from its training."""
        for inner, fit_rows, predict_rows in inner_splits(train, self.cfg):
            adapter = self.fit(
                name,
                orient(fit_rows, self.cfg.augment),
                root / f"inner{inner}",
                teacher=True,
                initial=initial,
            )
            metadata = self.cache_metadata(name, fold, inner, fit_rows, predict_rows, adapter)
            rows = orient(predict_rows, self.cfg.augment)
            path = root / f"oof{inner}.npz"
            if path.exists():
                load_cache(path, rows, metadata)
                continue
            logits = self.infer(name, adapter, rows, teacher=True)
            save_cache(path, rows, logits.numpy(), metadata)
            self.persist()

    def cache_metadata(self, teacher, fold, inner, train, predicted, adapter):
        """Bind cached predictions to both sides of the split and the exact teacher."""
        assert_isolated(train, predicted)
        assert_isolated(self.warm, predicted)
        return {
            "manifest": fingerprint(self.manifest),
            "model": teacher,
            "model_revision": self.manifest["revisions"][teacher],
            "fold_id": fold,
            "inner_fold_id": inner,
            "train_fingerprint": fingerprint(train),
            "prediction_fingerprint": fingerprint(predicted),
            "train_groups": sorted({row["group"] for row in train}),
            "checkpoint": checkpoint_info(adapter),
            "class_order": CLASSES,
        }

    def teacher_targets(self, fold, train):
        """Align raw logits to the student's exact row order, including swaps."""
        if not self.cfg.active_teachers:
            return None

        caches = []
        for index, name in enumerate(self.cfg.active_teachers):
            root = self.out / f"fold{fold}" / f"teacher{index+1}"
            cache = {}
            for inner, fit_rows, predict_rows in inner_splits(train, self.cfg):
                adapter = completed_checkpoint(root / f"inner{inner}")
                metadata = self.cache_metadata(
                    name, fold, inner, fit_rows, predict_rows, adapter
                )
                rows = orient(predict_rows, self.cfg.augment)
                part = load_cache(root / f"oof{inner}.npz", rows, metadata)
                if cache.keys() & part.keys():
                    raise ValueError("Duplicate OOF predictions")
                cache.update(part)
            caches.append(cache)

        keys = [row["key"] for row in orient(train, self.cfg.augment)]
        return join_teacher_cache(keys, *caches)

    def student_phase(self):
        """Train one student per outer fold with cached supervision if enabled."""
        name = self.cfg.student
        initial = self.warm_start(name, teacher=False)
        for fold in range(self.cfg.folds):
            train, validation = self.fold_rows(fold)
            targets = self.teacher_targets(fold, train)
            root = self.out / f"fold{fold}" / "student"
            rows = orient(train, self.cfg.augment)
            adapter = self.fit(name, rows, root, targets=targets, initial=initial)
            self.evaluate(name, adapter, validation, root / "validation.json")

    def average_adapters(self):
        paths = [
            completed_checkpoint(self.out / f"fold{fold}" / "student")
            for fold in range(self.cfg.folds)
        ]
        return adapters.average_adapters(paths, self.out / "averaged_student", self.persist)

    def final_phase(self, quant=None):
        """Score the averaged adapter on the holdout, separately from fold validation."""
        if self.manifest is None:
            self.prepare()
        adapter = self.average_adapters()
        suffix = "int8" if quant == 8 else "averaged_student"
        path = self.out / f"holdout_{suffix}.json"
        result = self.evaluate(self.cfg.student, adapter, self.holdout, path, quant=quant)
        fold_reports = []
        for fold in range(self.cfg.folds):
            report = self.out / f"fold{fold}" / "student" / "validation.json"
            fold_reports.append(json.loads(report.read_text()))
        comparison = {
            "experiment": self.cfg.run_id,
            "config": asdict(self.cfg),
            "holdout": result,
            "fold_validation": fold_reports,
        }
        write_json(self.out / f"results_{suffix}.json", comparison)
        self.persist()
        return comparison

    def fit(self, name, rows, dest, teacher=False, targets=None, initial=None):
        return training.train_adapter(
            name,
            rows,
            dest,
            cfg=self.cfg,
            manifest=self.manifest,
            persist=self.persist,
            teacher=teacher,
            targets=targets,
            initial=initial,
        )

    def infer(self, name, adapter, rows, teacher=False, quant=None):
        return evaluation.predict(
            name,
            adapter,
            rows,
            revision=self.manifest["revisions"][name],
            cfg=self.cfg,
            teacher=teacher,
            quant=quant,
        )

    def evaluate(self, name, adapter, rows, path, teacher=False, quant=None):
        return evaluation.evaluate_adapter(
            name,
            adapter,
            rows,
            path,
            cfg=self.cfg,
            manifest=self.manifest,
            infer=self.infer,
            persist=self.persist,
            teacher=teacher,
            quant=quant,
        )
