# MiniBlackPearl: LMSYS distillation lab

**Goal:** implement the winning solution's two-teacher, five-loss preference distillation algorithm through LeetCode-style problems, with an inexpensive small-model replication on a single Modal GPU.

This is a scaffold, not a completed solution. P01–P10 have intentional `NotImplementedError` stubs and assertion-based judges; P11–P14 are controlled experiments. Training is explicitly disabled by default. The original trained ~70B teachers and a 9B student using 8 A100s; this version uses two ~1.5–1.7B teachers and a ~0.5B student.

## 1. Start local on your MacBook

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then enter this directory:
```bash
uv sync --locked
uv run jupyter lab miniblackpearl_distillation.ipynb
```

The project pins Python 3.11 in `.python-version` and records the local environment in `pyproject.toml` and `uv.lock`. `uv sync --locked` creates `.venv` and installs the locked dependencies; no manual activation is needed with `uv run`. Jupyter uses this environment for the notebook kernel. The GPU dependencies remain separately pinned in `launch_modal.py` and are installed inside Modal.

Complete P01 through P10 first. Each exercise has a toy input/output, function stub and deterministic assertions. No weights, GPU or Kaggle data are needed for these cells. Stop at the GPU pipeline section locally unless you install the other dependencies. Save the edited notebook.

## 2. Get the dataset

Accept the [Kaggle competition rules](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data), save the training file as `data/train.csv` under the repo root. Start Jupyter from the repo root so the local kernel resolves `data/` correctly. Alternatively, if you already have Kaggle CLI credentials:

```bash
mkdir -p data
uv sync --locked --extra kaggle
uv run --extra kaggle kaggle competitions download -c lmsys-chatbot-arena -p data
unzip data/lmsys-chatbot-arena.zip -d data
```

Optional: obtain UT and 33k datasets from the winner's linked sources, normalize them to the identical Kaggle schema and save as `data/ut.csv` and `data/extra.csv`. They are not necessary for the smoke profile. Do not use any leaked test labels. In the notebook enable the optional warm-up / extra flags after uploading the files. The supplied warm-up uses the task's label format rather than reproducing all source preprocessing.

`data/` is ignored by Git. The scaffold reads `data/train.csv` and, when enabled, `data/ut.csv` and `data/extra.csv`. The competition files `data/test.csv` and `data/sample_submission.csv` can stay there too; this lab evaluates a holdout from the training data and does not use those files.

## 3. Upload to a persistent Modal Volume

```bash
uv run modal setup
uv run modal volume create --version 2 miniblackpearl-work
uv run modal volume put miniblackpearl-work miniblackpearl_distillation.ipynb /miniblackpearl_distillation.ipynb
uv run modal volume put miniblackpearl-work data/train.csv /data/train.csv
```

The volume creation is a one-time command. To continue a run already on the Volume, do not overwrite your edited notebook there. Download it first if needed. Only operate one notebook sandbox on this Volume at a time.

Optional data:
```bash
uv run modal volume put miniblackpearl-work data/ut.csv /data/ut.csv
uv run modal volume put miniblackpearl-work data/extra.csv /data/extra.csv
```

The Volume is mounted at `/work`, so `/data/train.csv` on the Volume is read as `/work/data/train.csv` by the notebook. Existing Volumes with CSVs at their root need the files uploaded to these new `/data/` paths. Checkpoints and metrics still go under `/work/runs/`.

## 4. Run on Modal

```bash
uv run python launch_modal.py --gpu L4 --minutes 60
```

Open the printed private Jupyter URL, select the notebook. The kernel runs inside the GPU sandbox. The current first-run profile uses 400 real rows, two folds and one epoch; it verifies plumbing, not leaderboard quality. Complete the unit tests then set RUN_GPU=True in the orchestration cell. After training, set RUN_EVAL=True to average adapters and evaluate the untouched holdout. INT8 is a separate opt-in experiment.

The GPU is allocated for the entire sandbox lifetime. Don't leave it idle while learning or debugging; do the exercises locally. Actual spend depends on GPU runtime, CPU, memory, storage and current rates (see https://modal.com/pricing). Initial model downloads/image build also take time. No monetary guarantee.

## 5. Save and resume

Save the notebook in Jupyter (Ctrl-S) then execute the final persist cell (sync /work). Stop the launcher with Ctrl-C or terminate in Modal's dashboard. The sandbox has an independent timeout. The volume persists; completed checkpoints/caches can be reused on a matching manifest. Mid-epoch resume is not supported. Change run_id if changing implementation, configuration, model revision or inputs.

To resume, run the launcher again. To download the edited notebook after stopping:
```bash
uv run modal volume get miniblackpearl-work /miniblackpearl_distillation.ipynb ./completed.ipynb
uv run modal volume ls miniblackpearl-work /runs
```
For a longer profile use e.g. Config(run_id='fivefold-v1',rows=5000,folds=5,max_len=512,epochs=2) and increase timeout intentionally. Do not delete the persistent volume until all files have been retrieved.

## Sources
- [Winner's Kaggle write-up](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629)
- [Winner's code and documented objective](https://github.com/shyoulala/LMSYS_BlackPearl)
- [Modal Jupyter Sandbox example](https://modal.com/docs/examples/jupyter_sandbox)
- [Modal filesystem persistence](https://modal.com/docs/guide/sandbox-files)

**Validation status:** notebook code cells and launcher syntax checked. Exercise assertions are intentionally not passing until student implementations are supplied; GPU model loading, dependency installation and training have not been executed in the author's Modal account. No scores or runtime claims are prefilled. The notebook's INT8 path is a teaching substitute, not GPTQ.
