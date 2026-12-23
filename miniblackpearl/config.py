"""Model choices, training settings and controlled experiments E1–E6."""

from dataclasses import dataclass, replace

import numpy as np

CLASSES = ["winner_model_a", "winner_model_b", "winner_tie"]
TEACHERS = ("Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B-Instruct")
STUDENT = "Qwen/Qwen3-1.7B"
LARGE_STUDENT = "Qwen/Qwen3-4B-Instruct-2507"
MODES = ("supervised", "single", "multi", "no-cosine")


# Each preset selects a student and its supervision mode.
EXPERIMENTS = {
    "E1": ("Qwen/Qwen2.5-0.5B", "supervised"),
    "E2": (STUDENT, "supervised"),
    "E3": (STUDENT, "single"),
    "E4": (STUDENT, "multi"),
    "E5": (LARGE_STUDENT, "supervised"),
    "E6": (LARGE_STUDENT, "multi"),
}


@dataclass(frozen=True)
class Config:
    """Settings for a single reproducible run. A zero row limit uses the full CSV."""

    run_id: str = "upgraded-v1"
    teachers: tuple = TEACHERS
    student: str = STUDENT
    mode: str = "multi"

    # Split the data before augmenting it with swapped responses.
    rows: int = 400
    folds: int = 2
    inner_folds: int = 2
    seed: int = 42

    # One optimizer update uses batch × accum examples, except at epoch end.
    max_len: int = 1024
    infer_len: int = 1024
    batch: int = 1
    accum: int = 16
    epochs: int = 1
    teacher_rank: int = 32
    student_rank: int = 16
    temperature: float = 2.0
    loss_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)  # CE, KL1, KL2, cos1, cos2
    lr: float = 5e-5
    qlora_teachers: bool = True
    student_quant: int | None = None
    gradient_checkpointing: bool = True
    augment: bool = True

    # Optional datasets and recovery settings.
    use_external: bool = False
    warmup: bool = False
    extra_limit: int = 400
    warmup_limit: int = 400
    checkpoint_steps: int = 25
    hourly_cost: float | None = None  # User-supplied combined GPU/CPU/RAM rate

    def __post_init__(self):
        if self.mode not in MODES or self.folds < 2 or self.inner_folds < 2:
            raise ValueError("Invalid mode or fold count")
        if any(
            x <= 0
            for x in (
                self.max_len,
                self.infer_len,
                self.batch,
                self.accum,
                self.epochs,
                self.teacher_rank,
                self.student_rank,
                self.temperature,
                self.lr,
                self.checkpoint_steps,
            )
        ):
            raise ValueError("Training parameters must be positive")
        if self.rows < 0 or self.student_quant not in (None, 4):
            raise ValueError("Invalid row limit or student quantization")
        if len(self.loss_weights) != 5 or any(
            not np.isfinite(w) or w < 0 for w in self.loss_weights
        ):
            raise ValueError("Expected five finite nonnegative weights")
        if self.hourly_cost is not None and self.hourly_cost < 0:
            raise ValueError("Cost rate must be nonnegative")
        if "/" in self.run_id or self.run_id in ("", ".", ".."):
            raise ValueError("run_id must be a directory name")

    @property
    def active_teachers(self):
        """Keep teachers in the same order as the loss terms and cache files."""
        if self.mode == "supervised":
            return ()
        if self.mode == "single":
            return self.teachers[:1]
        return self.teachers[:2]


def make_config(profile="upgraded", experiment=None, **overrides):
    """Start with a profile, apply an experiment, then apply explicit CLI overrides."""
    config = Config()
    if profile == "dev":
        config = replace(
            config,
            run_id="dev-v1",
            teachers=("Qwen/Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B"),
            student="Qwen/Qwen2.5-0.5B",
            max_len=256,
            infer_len=256,
            teacher_rank=8,
            student_rank=8,
        )
    elif profile != "upgraded":
        raise ValueError("Unknown profile")
    if experiment:
        if profile != "upgraded":
            raise ValueError(
                "E1–E6 use the upgraded profile to keep training budgets identical"
            )
        student, mode = EXPERIMENTS[experiment]
        config = replace(config, run_id=experiment, student=student, mode=mode)
    return replace(config, **{k: v for k, v in overrides.items() if v is not None})
