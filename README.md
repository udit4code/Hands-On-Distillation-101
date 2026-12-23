# MiniBlackPearl: multi-teacher preference distillation

Train three-class preference classifiers (A wins, B wins, tie), then test whether a smaller student retains teacher quality. The upgraded harness targets **one Modal L4 (24 GB VRAM)** and runs models sequentially. It preserves the original five-term objective and the notebook's P01–P14 learning sequence. No benchmark improvement or full-size GPU fit has been measured in this repository.

P01–P10 remain intentional notebook exercises. The shared reference implementation makes the CLI executable independently of those stubs. No command runs automatically; the notebook's training, final evaluation and INT8 switches default to `False`.

## Models and defaults

| Component | Development profile (original models) | Upgraded default |
|---|---|---|
| Teacher 1 | Qwen/Qwen2.5-1.5B | Qwen/Qwen3-8B |
| Teacher 2 | HuggingFaceTB/SmolLM2-1.7B | meta-llama/Llama-3.1-8B-Instruct |
| Student | Qwen/Qwen2.5-0.5B | Qwen/Qwen3-1.7B |
| Optional student | — | Qwen/Qwen3-4B-Instruct-2507 |

Use `--profile dev` for the original small models, length 256 and LoRA ranks 8. Upgraded defaults: NF4 double-quantized teachers with BF16 compute and LoRA rank 32; BF16 student with LoRA rank 16; gradient checkpointing; length 1024 for training and inference; micro-batch 1 × accumulation 16; two outer folds and two inner folds; temperature 2; seed 42; one epoch; 400 source rows for initial plumbing checks. Configure `--max-len 2048`, `--folds 5`, `--rows 0` (all rows), or other flags explicitly. Effective batch size is per GPU; incomplete final windows are normalized by their actual example count.

All models use `AutoModelForSequenceClassification`, never generated labels. Each adapter saves its trainable three-output `score` head. Runtime checks verify the supported decoder architecture and head; LoRA discovers all linear modules. Token IDs come from each tokenizer. Explicit field budgets retain prompt and both responses. A distinct padding token avoids ambiguous last-non-padding-token pooling; tokenizer files and resized embeddings, when needed, travel with the checkpoint.

[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) and [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/main/config.json) use the Qwen3 architecture supported by the pinned Transformers 4.51.3. [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) requires access approval under its model terms and an authorized Hugging Face token.

## Architecture and leakage prevention

```mermaid
flowchart TD
    data["data/train.csv"] --> split["Deterministic prompt-grouped split"]
    split --> pool["Training pool"]
    split --> holdout["Untouched final holdout"]
    pool --> outer["Outer grouped folds"]
    outer --> train["Outer training rows + optional extra data"]
    outer --> val["Outer validation"]
    train --> inner["Inner grouped folds"]
    inner --> t1["Teacher 1: train on inner train, score inner validation"]
    t1 --> c1["Save OOF logits; release teacher"]
    inner --> t2["Teacher 2: train on inner train, score inner validation"]
    c1 -.->|"Then"| t2
    t2 --> c2["Save OOF logits; release teacher"]
    c1 --> student["Train student with cached targets"]
    c2 --> student
    train --> student
    student --> val
    train --> full["Separate full-fold teachers"]
    full --> val
    student --> avg["Check compatibility; average adapters"]
    avg --> eval["Original + swapped inference; undo swap; average probabilities"]
    holdout --> eval
```

The former harness generated teacher targets on the teacher's own training rows. The upgraded harness uses **nested grouped OOF predictions** within each outer training fold. Neither the predicted sample nor its normalized prompt group appears in that teacher checkpoint's training or warm-up set. Outer validation and the final holdout never enter target generation. Swapped copies remain in the same fold; their labels and inference probabilities use the A/B permutation.

Separate full-fold teachers provide independent outer-validation quality measurements. Their logits are not used for student training. Extra data participates in the inner grouped splits; warm-up data excludes groups from the entire main dataset and the selected extra data. This protects exact normalized prompt matches, not semantic near-duplicates.

The distillation loss is a weighted mean of CE, KL1, KL2, cosine1 and cosine2, with unit weights by default. KL is `KL(teacher || student)` with batch-mean reduction; teachers are detached; cosine operates on temperature-softened class probabilities. As in the original objective, there is **no T² multiplier**. `--loss-weights CE KL1 KL2 COS1 COS2` normalizes by the sum of active weights. Modes are `supervised`, `single`, `multi`, and `no-cosine`.

## Local setup and CPU smoke

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repo root:

```bash
uv sync --locked --extra ml
uv run --extra ml python -m miniblackpearl.cli local-smoke
uv run jupyter lab miniblackpearl_distillation.ipynb
```

The CPU smoke needs no CUDA, Kaggle files, credentials, or model downloads. It uses synthetic data and tiny randomly initialized Qwen2, Qwen3 and Llama classifiers. It checks loss modes/gradients, swap transformations, cache alignment/staleness, nested fold isolation, pooling, head persistence, optimizer recovery and the phase orchestration. Install requires network access the first time.

Python 3.11 and dependencies are pinned in `.python-version`, `pyproject.toml` and `uv.lock`. `ml` adds the training libraries for CPU tests. The Linux-only `gpu` extra adds bitsandbytes. Both Modal entrypoints build their image from this lockfile.

## Dataset and credentials

Accept the [competition rules](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data). Put the dataset under `data/`, which is ignored by Git:

```bash
mkdir -p data
uv sync --locked --extra ml --extra kaggle
uv run --extra kaggle kaggle competitions download -c lmsys-chatbot-arena -p data
unzip data/lmsys-chatbot-arena.zip -d data
```

Required: `data/train.csv`. Optional: `data/extra.csv` and `data/ut.csv`, normalized to the same schema, enabled by `--use-external` and `--warmup`. `data/test.csv` and `data/sample_submission.csv` are not used; final evaluation uses a holdout from the labeled training data. Never use leaked competition test labels.

Configure Modal and create its persistent Volume once:

```bash
uv run modal setup
uv run modal volume create --version 2 miniblackpearl-work
uv run modal volume put miniblackpearl-work data/train.csv /data/train.csv
uv run modal volume put miniblackpearl-work miniblackpearl_distillation.ipynb /miniblackpearl_distillation.ipynb
```

Optional uploads:

```bash
uv run modal volume put miniblackpearl-work data/ut.csv /data/ut.csv
uv run modal volume put miniblackpearl-work data/extra.csv /data/extra.csv
```

The Volume mounts at `/work`; `/data/train.csv` on the Volume becomes `/work/data/train.csv`. Older Volumes with root-level CSVs need uploads to the new paths. Create a Modal Secret named **`miniblackpearl-hf`** in the Modal dashboard containing `HF_TOKEN`, using a token with access to the Llama repository. No token belongs in this repo or notebook. The default runner expects this secret even for the development profile.

## How to read the package

Start with [Pipeline.run](miniblackpearl/pipeline.py) and follow the `all` branch. For a first pass, look at E2 in [config.py](miniblackpearl/config.py). It has no teachers, so you can follow a labeled row straight to the student. Then compare E4. Its two teachers save predictions for examples they have never trained on. The student reads those predictions alongside the labels.

| Question | Where to look |
|---|---|
| How does one CSV row become a labeled example? | P01–P02 · [data.py](miniblackpearl/data.py) |
| How do we keep the same prompt out of training and validation? | P03 · [splits.py](miniblackpearl/splits.py) |
| How do both responses fit in the token budget? | P04 · [batching.py](miniblackpearl/batching.py) |
| What does the student learn from the teachers? | P05–P06 · [losses.py](miniblackpearl/losses.py) |
| How do we match saved predictions to the right response order? | P07 · [teacher_cache.py](miniblackpearl/teacher_cache.py) |
| How do we average adapters and score both response orders? | P08–P10 · [adapters.py](miniblackpearl/adapters.py) and [metrics.py](miniblackpearl/metrics.py) |
| Where do model loading, gradient updates and evaluation happen? | P11–P13 · [models.py](miniblackpearl/models.py), [training.py](miniblackpearl/training.py) and [evaluation.py](miniblackpearl/evaluation.py) |
| How do I choose an experiment or override a setting? | P14 · [config.py](miniblackpearl/config.py) and [cli.py](miniblackpearl/cli.py) |

For recovery, [manifest.py](miniblackpearl/manifest.py) checks that the run still has the same inputs, and [checkpoints.py](miniblackpearl/checkpoints.py) restores the last saved update. [core.py](miniblackpearl/core.py) keeps earlier notebook imports working.

## Run an experiment

Run commands from the repo root after [local setup](#local-setup-and-cpu-smoke) and [dataset and credential setup](#dataset-and-credentials). Every Modal phase reserves a paid L4, including `prepare`. The defaults use 400 rows and a sequence length of 1024.

| Experiment | Student | Teacher supervision |
|---|---|---|
| [E1](#e1) | Qwen2.5-0.5B | None |
| [E2](#e2) | Qwen3-1.7B | None |
| [E3](#e3) | Qwen3-1.7B | Qwen3-8B |
| [E4](#e4) | Qwen3-1.7B | Qwen3-8B and Llama-3.1-8B-Instruct |
| [E5](#e5) | Qwen3-4B-Instruct-2507 | None |
| [E6](#e6) | Qwen3-4B-Instruct-2507 | Qwen3-8B and Llama-3.1-8B-Instruct |

**Choose one experiment and one way to run it.** Start with its GPU smoke test. Then use either `all` for a complete run or the individual phases to inspect validation results before final evaluation. Run one command at a time and wait for it to succeed.

| Phase | What it does |
|---|---|
| `gpu-smoke` | Runs one optimizer step per active model on synthetic examples, saves the adapters and reloads them for inference. It uses a separate run directory. |
| `prepare` | Checks the CSVs, records the splits and pins model revisions. Each training command also prepares the run automatically. |
| `teacher1`, `teacher2` | Train the selected teachers, save out-of-fold predictions and report each teacher's validation scores. Only run the teachers shown for your preset. |
| `student` | Trains and validates one student per fold, using the saved teacher predictions when applicable. |
| `evaluate` | Averages the student adapters and scores the final holdout. Run this after settling on the configuration using fold validation. |
| `all` | Runs preparation, the required teachers, student training and final evaluation in order. |
| `int8` | Optionally evaluates the trained student with 8-bit inference and saves a separate report. |

Keep the same `--options` across phases of a run. To resume after an interruption, repeat the interrupted command. For a fair comparison across experiments, keep data selection, folds, sequence length, seed and training budget the same. E3, E4 and E6 each train their own teachers.

### E1

Train Qwen2.5-0.5B on the observed labels only.

**GPU smoke test**

```bash
uv run modal run modal_pipeline.py --phase gpu-smoke --options '--experiment E1'
```

**Complete run**

```bash
uv run modal run modal_pipeline.py --phase all --options '--experiment E1'
```

**Or run phase by phase**

```bash
uv run modal run modal_pipeline.py --phase prepare --options '--experiment E1'
uv run modal run modal_pipeline.py --phase student --options '--experiment E1'
uv run modal run modal_pipeline.py --phase evaluate --options '--experiment E1'
```

**Optional INT8 evaluation after training**

```bash
uv run modal run modal_pipeline.py --phase int8 --options '--experiment E1'
```

**Download the standard holdout and fold results**

```bash
uv run modal volume get miniblackpearl-work /runs/E1/results_averaged_student.json ./E1-results.json
```

### E2

Train Qwen3-1.7B on the observed labels only. Compare with E1 to measure the change in student model.

**GPU smoke test**

```bash
uv run modal run modal_pipeline.py --phase gpu-smoke --options '--experiment E2'
```

**Complete run**

```bash
uv run modal run modal_pipeline.py --phase all --options '--experiment E2'
```

**Or run phase by phase**

```bash
uv run modal run modal_pipeline.py --phase prepare --options '--experiment E2'
uv run modal run modal_pipeline.py --phase student --options '--experiment E2'
uv run modal run modal_pipeline.py --phase evaluate --options '--experiment E2'
```

**Optional INT8 evaluation after training**

```bash
uv run modal run modal_pipeline.py --phase int8 --options '--experiment E2'
```

**Download the standard holdout and fold results**

```bash
uv run modal volume get miniblackpearl-work /runs/E2/results_averaged_student.json ./E2-results.json
```

### E3

Distill Qwen3-8B into Qwen3-1.7B. Compare with E2 to measure the effect of one teacher.

**GPU smoke test**

```bash
uv run modal run modal_pipeline.py --phase gpu-smoke --options '--experiment E3'
```

**Complete run**

```bash
uv run modal run modal_pipeline.py --phase all --options '--experiment E3'
```

**Or run phase by phase**

```bash
uv run modal run modal_pipeline.py --phase prepare --options '--experiment E3'
uv run modal run modal_pipeline.py --phase teacher1 --options '--experiment E3'
uv run modal run modal_pipeline.py --phase student --options '--experiment E3'
uv run modal run modal_pipeline.py --phase evaluate --options '--experiment E3'
```

**Optional INT8 evaluation after training**

```bash
uv run modal run modal_pipeline.py --phase int8 --options '--experiment E3'
```

**Download the standard holdout and fold results**

```bash
uv run modal volume get miniblackpearl-work /runs/E3/results_averaged_student.json ./E3-results.json
```

### E4

Distill both 8B teachers into Qwen3-1.7B. Compare with E3 to measure the effect of adding Llama.

**GPU smoke test**

```bash
uv run modal run modal_pipeline.py --phase gpu-smoke --options '--experiment E4'
```

**Complete run**

```bash
uv run modal run modal_pipeline.py --phase all --options '--experiment E4'
```

**Or run phase by phase**

```bash
uv run modal run modal_pipeline.py --phase prepare --options '--experiment E4'
uv run modal run modal_pipeline.py --phase teacher1 --options '--experiment E4'
uv run modal run modal_pipeline.py --phase teacher2 --options '--experiment E4'
uv run modal run modal_pipeline.py --phase student --options '--experiment E4'
uv run modal run modal_pipeline.py --phase evaluate --options '--experiment E4'
```

**Optional INT8 evaluation after training**

```bash
uv run modal run modal_pipeline.py --phase int8 --options '--experiment E4'
```

**Download the standard holdout and fold results**

```bash
uv run modal volume get miniblackpearl-work /runs/E4/results_averaged_student.json ./E4-results.json
```

### E5

Train Qwen3-4B-Instruct-2507 on the observed labels only. This is the baseline for E6.

**GPU smoke test**

```bash
uv run modal run modal_pipeline.py --phase gpu-smoke --options '--experiment E5'
```

**Complete run**

```bash
uv run modal run modal_pipeline.py --phase all --options '--experiment E5'
```

**Or run phase by phase**

```bash
uv run modal run modal_pipeline.py --phase prepare --options '--experiment E5'
uv run modal run modal_pipeline.py --phase student --options '--experiment E5'
uv run modal run modal_pipeline.py --phase evaluate --options '--experiment E5'
```

**Optional INT8 evaluation after training**

```bash
uv run modal run modal_pipeline.py --phase int8 --options '--experiment E5'
```

**Download the standard holdout and fold results**

```bash
uv run modal volume get miniblackpearl-work /runs/E5/results_averaged_student.json ./E5-results.json
```

### E6

Distill both 8B teachers into Qwen3-4B-Instruct-2507. Compare with E5 to measure the effect of distillation.

**GPU smoke test**

```bash
uv run modal run modal_pipeline.py --phase gpu-smoke --options '--experiment E6'
```

**Complete run**

```bash
uv run modal run modal_pipeline.py --phase all --options '--experiment E6'
```

**Or run phase by phase**

```bash
uv run modal run modal_pipeline.py --phase prepare --options '--experiment E6'
uv run modal run modal_pipeline.py --phase teacher1 --options '--experiment E6'
uv run modal run modal_pipeline.py --phase teacher2 --options '--experiment E6'
uv run modal run modal_pipeline.py --phase student --options '--experiment E6'
uv run modal run modal_pipeline.py --phase evaluate --options '--experiment E6'
```

**Optional INT8 evaluation after training**

```bash
uv run modal run modal_pipeline.py --phase int8 --options '--experiment E6'
```

**Download the standard holdout and fold results**

```bash
uv run modal volume get miniblackpearl-work /runs/E6/results_averaged_student.json ./E6-results.json
```

### Direct Python CLI

The same presets and phases work with `python -m miniblackpearl.cli`. For example, on a Mac with local data and `HF_TOKEN` configured, you can inspect E4's split assignments without allocating a GPU.

```bash
uv run --extra ml python -m miniblackpearl.cli --help
uv run --extra ml python -m miniblackpearl.cli prepare --experiment E4
```

Local preparation writes to `runs/E4/` on your machine. Modal uses its own Volume. On a Linux host with a compatible CUDA GPU, choose one of these commands to run directly on that host.

```bash
uv run --extra gpu python -m miniblackpearl.cli all --experiment E1
uv run --extra gpu python -m miniblackpearl.cli all --experiment E2
uv run --extra gpu python -m miniblackpearl.cli all --experiment E3
uv run --extra gpu python -m miniblackpearl.cli all --experiment E4
uv run --extra gpu python -m miniblackpearl.cli all --experiment E5
uv run --extra gpu python -m miniblackpearl.cli all --experiment E6
```

For individual phases, replace `all` with the phase listed under the corresponding experiment. Add `--work /work` if your dataset is at `/work/data/train.csv`.

### Other configurations

These commands use separate run IDs to keep the results distinct from the six presets. The development profile uses the original small models. To explore 4-bit student training, add `--student-quant 4` and choose a new `--run-id`.

```bash
# Shorter smoke test for the default models
uv run modal run modal_pipeline.py --phase gpu-smoke --options '--run-id l4-smoke --max-len 128'

# E4 without the cosine loss terms
uv run modal run modal_pipeline.py --phase all --options '--experiment E4 --mode no-cosine --run-id E4-no-cosine'

# Lightweight development profile
uv run modal run modal_pipeline.py --phase all --options '--profile dev --run-id dev-v1'
```

### Interactive Jupyter on Modal

```bash
uv run python launch_modal.py --gpu L4 --minutes 60 --volume miniblackpearl-work
```

Open the printed private URL and select a preset in the notebook with `make_config(experiment="E4")`. Save the notebook and run its final persist cell before stopping. The optional `--hf-secret` flag selects another secret. Jupyter allocates the GPU for its entire lifetime.

## Results, resources and recovery

Artifacts live under `/work/runs/<run-id>/`: `manifest.json`, `splits.json`, per-fold teacher `oof*.npz` and adapter generations, student checkpoints, individual `validation.json`, `averaged_student/`, `holdout_averaged_student.json`, and `results_averaged_student.json`. Model downloads persist in `/work/hf_cache`.

Validation and final reports include multiclass log loss (primary), accuracy, macro/per-class F1, confusion matrix, ECE, response-swap probability gap/agreement, duration, throughput, and peak allocated/reserved CUDA memory. Training stages write `training_metrics.json`. Evaluation throughput counts both original and swapped forward examples; duration includes model loading. The current attempt's memory peak is reported, while training time/examples accumulate across committed checkpoints.

Pass `--hourly-cost RATE` consistently across phases to estimate USD at your current combined GPU/CPU/RAM hourly rate. Otherwise cost is `null`, not a made-up quote. Stage estimates exclude storage, idle Jupyter time, image build and work lost since the last checkpoint; they are not invoices. Check [Modal pricing](https://modal.com/pricing) before budgeting.

Checkpoint generations contain adapters/head/tokenizer plus optimizer, scheduler, RNG states and epoch/batch cursor. Completion checksums are committed before the recovery pointer advances. The current and previous generations are retained. Rerun the **same command** after interruption: completed stages/caches are validated and reused, and partial training resumes at the last committed optimizer-step boundary (default every 25 steps and every epoch). Work since that checkpoint may repeat. Training state is a trusted local PyTorch artifact; do not replace it with untrusted files.

The manifest now hashes every Python file in `miniblackpearl/`. Use a fresh `--run-id` for runs created with this refactor. To resume a run created with the old two-file layout, use its original code and environment. Changing code, configuration, packages, data or model identity requires a new run ID. Cache metadata binds sample ID, orientation, prompt group, outer/inner fold, immutable model revision, training/prediction data, checkpoint and run fingerprints. Do not run concurrent writers to one run directory. A failed final evaluation can be rerun without retraining.

Adapter averaging verifies configurations, tensor compatibility and checkpoint provenance; it includes the classification head. Factor averaging differs from averaging dense LoRA updates or ensembling predictions. Its holdout performance is reported separately from individual-fold validation, never as validation on training rows.

Expected resource limits and unverified areas:

- One 24 GB L4, 4 CPUs and 32 GB host RAM are requested. NF4 teachers, micro-batch 1 and checkpointing target this budget; actual 8B/4B memory use and length-2048 fit require GPU measurement.
- Nested OOF is more expensive than the old in-sample shortcut: with two outer and two inner folds, each teacher trains six adapters (four OOF and two full-fold evaluation adapters), plus any optional warm-up. Students train two adapters.
- Model weights, logits, adapters, saved embeddings and optimizer generations can consume tens of GB on the Volume. Check storage usage; no automatic deletion of complete runs is performed.
- Each Modal phase has a four-hour timeout. Reissue the phase to resume. Use a fresh small run before increasing rows/folds/length.
- The 400-row default is a plumbing profile. It cannot establish that larger teachers or distillation improve accuracy, calibration, latency or cost.
- CPU tests validate small real model architectures and simulated orchestration. Full model access, NF4 kernels, L4 peak VRAM, Modal image execution, Volume durability under hard interruption and training quality have not been verified here.

Retrieve artifacts after stopping the run:

```bash
uv run modal volume get miniblackpearl-work /runs/E4 ./results/E4
uv run modal volume get miniblackpearl-work /miniblackpearl_distillation.ipynb ./completed.ipynb
uv run modal volume ls miniblackpearl-work /runs
```

## Sources

- [Winning solution write-up](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629)
- [Original objective and code](https://github.com/shyoulala/LMSYS_BlackPearl)
- [PEFT quantized training](https://huggingface.co/docs/peft/developer_guides/quantization)
- [Modal Volume persistence](https://modal.com/docs/guide/volumes)
- [Transformers Qwen3 classification implementation](https://raw.githubusercontent.com/huggingface/transformers/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py)
