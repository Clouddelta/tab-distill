<h1 align="center"> ⚗️ TabDistill ⚗️ </h1>
<p align="center"> <b>Selecting Feature Interactions for GAMs by Distilling Foundation Models</b> (<a href="https://arxiv.org/abs/2604.13332">Jia, Singh, Carauana, & Lengerich 2026</a>).
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-mit-blue.svg">
  <img src="https://img.shields.io/badge/python-3.12+-blue">
</p>  

![](./tabdistill_pipeline.png)

The repo is organized around three themes:

1. **TabArena workflow** — how to run interaction selection (TabDistill) and evaluate downstream models on the benchmark tasks.
2. **Experiments and simulations** — batch pipelines under `experiments/` (including broader benchmarks such as PMLB Table 1).
3. **Case study** — narrative analysis in the notebooks (e.g. `notebooks/03_case_study.ipynb`).

### Installation

This repository uses [uv](https://docs.astral.sh/uv/) for Python and dependency management. Treat `pyproject.toml` and `uv.lock` as the source of truth: the environment pins **TabPFN 8.2.0**, whose local API can explicitly load TabPFN v2, v2.5, v2.6, or v3. The root `requirements.txt` is retained only as a legacy full-environment snapshot; prefer the reproducible uv setup below.

Python 3.13 is recommended and selected by `.python-version`; the project metadata allows Python 3.12 or newer. A CUDA-capable GPU is strongly recommended for interaction search. CPU execution is possible for small smoke tests but can be very slow. The uv configuration pins **PyTorch 2.9.1** and selects the official **CUDA 13.0 (`cu130`)** wheel on Windows and Linux; macOS uses the standard PyPI build.

#### 1. Install uv

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS/Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Alternatively, install uv with a supported package manager as described in the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

#### 2. Create the project environment

From the repository root:

```bash
uv python install 3.13
uv sync --locked
```


#### 3. Verify the environment

```bash
uv run python -c "import sys; from importlib.metadata import version; print(sys.version); print('tabpfn', version('tabpfn'))"
```

The TabPFN line should report `tabpfn 8.2.0`.

On an NVIDIA GPU machine, verify that PyTorch can use CUDA:

```bash
uv run python -c "import torch; print('torch', torch.__version__); print('CUDA runtime', torch.version.cuda); print('CUDA available', torch.cuda.is_available()); print('GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

`CUDA available` should be `True`. In the tested Windows environment this reports PyTorch `2.9.1+cu130`, CUDA runtime `13.0`, and `NVIDIA GeForce RTX 5070 Ti`.

Verify that all four model generations are available:

```bash
uv run python -c "from tabpfn.constants import ModelVersion; print([v.value for v in ModelVersion])"
```

The output should contain `v2`, `v2.5`, `v2.6`, and `v3`.

The first OpenML or TabPFN run requires network access to download datasets and model weights. The main scripts use the libraries' default cache locations. `src/config.py` is only used by the alternative helpers under `src/`; if you run those helpers outside the authors' server environment, update `cache_dir_openml` to a writable local directory and remove the fallback `ValueError` first.

#### Optional experiment dependencies

- The PMLB Table 1 pipeline additionally imports `pmlb` and `pygam`, which are not direct dependencies in `pyproject.toml`. Run it with an isolated dependency overlay:

  ```bash
  uv run --with pmlb --with pygam --with xgboost python experiments/EBM_comparison/run.py --tabpfn-version v3
  ```

TabDistill relies heavily on, and includes small modifications to, the [SPEX](https://github.com/basics-lab/spectral-explain) library.

### Organization

- **`src/`** — importable utilities, `config.py`, Talent OpenML helpers, vendored `spectralexplain`.
- **`experiments/`** — runnable pipelines: `interaction_search/` (TabArena interaction JSON files), `TabDistill_downstream_comparison/` (index and baseline comparisons), `EBM_comparison/` (PMLB Table 1).
- **`notebooks/`** — EDA and case study notebooks (and related scripts).

### Dataset

The default interaction-search batch contains all **30 binary-classification tasks** from the official [TabArena-v0.1 metadata](https://github.com/TabArena/tabarena_dataset_curation/blob/main/dataset_creation_scripts/metadata/tabarena_dataset_metadata.csv) (OpenML suite 457):

```text
363613 363616 363618 363619 363620 363621 363623 363624 363626 363627
363628 363629 363630 363632 363671 363673 363674 363676 363679 363681
363682 363683 363684 363689 363691 363694 363696 363700 363706 363712
```

The script orders them approximately from smallest to largest so that early failures are easier to diagnose. Positional task IDs can still be supplied to run any custom subset.

### Usage

Run commands from the **repository root** unless noted.

**1. TabArena — batch interaction search**

Script: `experiments/interaction_search/tabarena_batch_tasks_mulindex.py` (imports `tabarena_single_mulindex.process_task`). It writes human-readable UTF-8 JSON for each task id and index type, including files such as `interactions_summary_{task_id}_{index_type}.json`. Feature combinations are represented as arrays, for example `"features": [1, 2]`.

Choose the foundation-model generation with `--tabpfn-version {v2,v2.5,v2.6,v3}`; the default is `v3`. Select one or more interaction indices with `--indices`; omitting it preserves the legacy behavior of computing all seven supported indices. Results are placed in a version-specific child folder such as `tabpfn_v2_6`, so runs from different generations do not overwrite each other.

The default base output directory is `tabarena_result` in the repository root (override with `--output-dir`). A TabPFN v2.6 run therefore writes to `tabarena_result/tabpfn_v2_6`.

```bash
# Recommended smoke test: smallest task, one explained row, FBII only
uv run python experiments/interaction_search/tabarena_batch_tasks_mulindex.py 363621 --tabpfn-version v2.6 --indices fbii --num-samples 1 --output-dir tabarena_result

# All 30 binary tasks, TabPFN v2.6, FBII only; 0 means all explained rows (capped at 1,000 per task)
uv run python experiments/interaction_search/tabarena_batch_tasks_mulindex.py --tabpfn-version v2.6 --indices fbii --num-samples 0 --output-dir tabarena_result
```


**2. TabArena — compare SPEX indices on downstream EBM**

Script: `experiments/TabDistill_downstream_comparison/compare_index_performance.py`. Expects summaries named `interactions_summary_{task_id}_{index_type}.json` under `--interaction-dir`.

Default `--interaction-dir` is `experiments/interaction_search/interaction_output` (not the batch script’s default folder). Point it at the corrected run's version-specific folder, for example `tabarena_result_fixed/tabpfn_v2_6`.

```bash
uv run python experiments/TabDistill_downstream_comparison/compare_index_performance.py 363621 10 --max-interaction-order 4 --output comparison.png --no-show --interaction-dir tabarena_result_fixed/tabpfn_v2_6
```

**3. Batch driver (index comparison + RuleFit baseline)**

`experiments/TabDistill_downstream_comparison/run.py` loops over tasks and subprocesses `compare_index_performance.py` and `rulefit_baseline_ebm.py`. Use `--interaction-dir` consistent with step 1.

```bash
uv run python experiments/TabDistill_downstream_comparison/run.py --experiment all
uv run python experiments/TabDistill_downstream_comparison/run.py --tasks 363615 363698 --experiment index --interaction-dir experiments/interaction_search/interaction_1_14_2026_500/tabpfn_v3
```

**4. PMLB Table 1 pipeline**

`experiments/EBM_comparison/run.py` — select the TabPFN generation with `--tabpfn-version`. Output CSV names and their `Method` column include the selected version.

```bash
uv run --with pmlb --with pygam --with xgboost python experiments/EBM_comparison/run.py --tabpfn-version v2.5
```

#### Supported TabPFN generations

| CLI value | Explicit model selection |
| :-------- | :----------------------- |
| `v2`      | `ModelVersion.V2`        |
| `v2.5`    | `ModelVersion.V2_5`      |
| `v2.6`    | `ModelVersion.V2_6`      |
| `v3`      | `ModelVersion.V3`        |

The scripts always select a generation explicitly instead of relying on TabPFN's package default. Model checkpoints are downloaded on first use. Some generations require signing in to Prior Labs and accepting their model license; for headless runs, configure `TABPFN_TOKEN` outside the repository and never commit it.

### Parameters

**`tabarena_batch_tasks_mulindex.py`**

- **`task_ids`** (optional positionals): OpenML task ids; if omitted, uses all 30 official TabArena-v0.1 binary tasks.
- **`--num-samples`**: Training rows to explain per task; **`0` = all rows, capped at 1,000** (default: `0`).
- **`--tabpfn-version`**: `v2` | `v2.5` | `v2.6` | `v3` (default: `v3`).
- **`--indices`**: One or more of `fbii`, `fsii`, `stii`, `bii`, `sii`, `fourier`, `mobius`; if omitted, computes all seven.
- **`--output-dir`**: Base directory for JSON results (default: `tabarena_result`); a `tabpfn_<version>` child directory is added automatically.
- **`--ignore-pretraining-limits`**: Explicitly allow datasets beyond the selected checkpoint's advertised sample or feature limits.

**`compare_index_performance.py`**

- **`task_id`** (positional): OpenML task id.
- **`N_interactions`** (positional): Number of interactions to feed into the SPEX-EBM pipeline (not a `--flag`).
- **`--output` / `-o`**: Controls where the figure is saved: the script resolves a **directory** from this argument (e.g. `out/plot.png` → `out/`; `plot.png` → `.`). The image filename is always **`index_comparison_{task_id}_{order}.png`** in that directory—not necessarily the name you pass. If `-o` is omitted, **no PNG** is written; **`index_results_{task_id}_{order}.csv`** is still saved under **`.`** (cwd).
- **`--max-interaction-order`**: `2`, `3`, or `4` (default **`2`**): 2-way only; 2+3-way; or 2+3+4-way.
- **`--interaction-dir`**: Folder with `interactions_summary_{task_id}_*.json` (default **`experiments/interaction_search/interaction_output`** relative to repo layout).
- **`--no-show`**: Do not open an interactive plot window (typical for headless / when saving).
- **`--indices`**: Space-separated index names to compare (e.g. `fbii bii sii`); default is all indices found under `--interaction-dir` for that task. Typical index names match the batch run: `fbii`, `fsii`, `stii`, `bii`, `sii`, `fourier`, `mobius`.

**`rulefit_baseline_ebm.py`** (same positional `task_id` and `N_interactions`; no `--interaction-dir` / `--indices`). **`--max-interaction-order`** applies to the RuleFit side; **`--output`**, **`--no-show`** as above.

**`experiments/TabDistill_downstream_comparison/run.py`**

- **`--tasks`**: OpenML ids (default: all ten TabArena ids in code).
- **`--experiment`**: `all` | `index` | `baseline`.
- **`--interaction-dir`**: JSON summary root for the index experiment (default: `experiments/interaction_search/interaction_output`).
- **`--output-dir`**: Base directory for subprocess outputs (default: `experiments/TabDistill_downstream_comparison/output`).

```r
@misc{jia2026tabdistill,
      title={Selecting Feature Interactions for Generalized Additive Models by Distilling Foundation Models}, 
      author={Jingyun Jia and Chandan Singh and Rich Caruana and Ben Lengerich},
      year={2026},
      eprint={2604.13332},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2604.13332}, 
}
```
