# Running the Feynman benchmark on a SLURM cluster (Vera, Arrhenius)

One array task = one (equation, seed); it runs all arms (pipeline,
portfolio, PySR alone) with the same PySR budget and writes its own results
folder, so tasks never share files.

## 1. Copy the repository (from your laptop)

```bash
rsync -av --exclude .venv --exclude .uv-cache --exclude results --exclude data/feynman_tables/pmlb_data ./ <user>@<cluster>:<project-dir>/Invariant-Generator/
```

## 2. One-time setup, once per node architecture

On Arrhenius the login node is x86_64 and the GPU nodes are aarch64, so the
environment is built twice (`.venv-x86_64`, `.venv-aarch64`); the scripts
pick the right one with `uname -m`.

```bash
cd <project-dir>/Invariant-Generator
bash cluster/setup_env.sh
srun -A <project-account> -p gpu --gpus=1 -t 01:00:00 --pty bash cluster/setup_env.sh
```

Each run installs a per-architecture uv and the Python environment,
downloads Julia and precompiles PySR (`.julia_depot-<arch>/`), and
regenerates the noiseless Feynman data for all 119 equations
(`data/feynman/`).

## 3. Make the task list and submit

```bash
.venv-$(uname -m)/bin/python cluster/make_tasks.py --positive-only --seeds 42,43,44,45,46
mkdir -p cluster/logs
sbatch -A <project-account> --array=1-$(wc -l < cluster/tasks.txt)%40 cluster/feynman_array.sbatch
```

File quota: the project allows 250,000 files. Each task keeps only
`benchmark_summary.json` and one `artifacts.tar.gz` (no models or PySR
checkpoints); set `KEEP_ARTIFACTS=summary` to keep only the summary or
`KEEP_ARTIFACTS=full` to keep everything (debugging only). Only
`.venv-aarch64` and `.julia_depot-aarch64` are needed (jobs run on the
aarch64 GPU nodes); `cluster/make_tasks.py` needs only the standard library,
so on the login node run it with the system `python3`, and run setup only via
`srun ... --pty bash cluster/setup_env.sh`.

`%40` caps concurrent tasks; adjust to your allocation. Each task asks for
16 cores and at most 1.5 h (Stage 1-2 plus up to 15 min PySR per arm, with
early stopping when the formula is found). Override with environment
variables, e.g. `RUN=v2 CONFIG=configs/feynman_benchmark_v2.toml
TIMEOUT_MINUTES=15 sbatch ...`.

Budget: 110 equations x 5 seeds = 550 tasks; upper bound about
550 x 1.5 h x 16 cores ~ 13,000 core-hours, expected well below that because
easy equations stop early. Start with one seed (110 tasks) to measure.

## 4. Collect and merge

```bash
rsync -av <user>@<cluster>:<project-dir>/Invariant-Generator/results/feynman_benchmark/v2/ results/feynman_benchmark/v2/
.venv/bin/python scripts/merge_feynman_benchmark.py results/feynman_benchmark/v2
```

Vera has a 60,000-file home quota: use the container setup in
`cluster/vera/README.md`. Partition names, module systems and per-cluster limits differ between Vera
and Arrhenius; add `#SBATCH -p <partition>` if your project requires one.

## LLM-SRBench (LSR-Transform)

Copy the downloaded dataset (`data/llm_srbench/`, gated: access must be
approved on Hugging Face) to the cluster, then on the login node:

```bash
.venv-$(uname -m)/bin/python scripts/prepare_llm_srbench.py
.venv-$(uname -m)/bin/python cluster/make_tasks.py --manifest data/llm_srbench_converted/manifest.json --seeds 42 --output cluster/tasks_llmsr.txt
RUN=llmsr_v3 CONFIG=configs/feynman_benchmark_v3.toml MANIFEST=data/llm_srbench_converted/manifest.json DATA_DIR=data/llm_srbench_converted TASKS=cluster/tasks_llmsr.txt \
  sbatch -A <project-account> --array=1-$(wc -l < cluster/tasks_llmsr.txt)%40 cluster/feynman_array.sbatch
```

All 111 problems are included; the 20 with non-positive inputs run the
pipeline arm as PySR alone (reported as `skipped`). Start with seed 42 and
add seeds 43-46 (new task file) only where an effect shows.

## Feynman with target noise

`TARGET_NOISE=0.01` adds y + N(0, (0.01 std(y))^2) to the train and
validation rows (test rows and the fresh recovery points stay noiseless;
the draw is fixed, independent of the seed). The v3 config is unchanged.

```bash
.venv-$(uname -m)/bin/python cluster/make_tasks.py --positive-only --seeds 42 --output cluster/tasks_noise.txt
RUN=v3_noise1pct CONFIG=configs/feynman_benchmark_v3.toml TARGET_NOISE=0.01 TASKS=cluster/tasks_noise.txt \
  sbatch -A <project-account> --array=1-$(wc -l < cluster/tasks_noise.txt)%40 cluster/feynman_array.sbatch
```

With noise PySR's early stop (nrmse 1e-6) cannot trigger, so every arm uses
its full 15 minutes: expect about 50 min per task (Stage 1-2 plus three
PySR runs), roughly 2-3x the noiseless cost. Exact recovery (relative L2
< 1e-6) is out of reach with noisy constants; score afterwards from each
arm's `expanded_equation` (fresh-point R^2, symbolic check with constants
rounded to fewer digits).

## S1: Stage 1 with a bigger decoder (FEY-S1-DEC, RESEARCH_LOG 120)

Stage 1 sweeps only (no PySR); the decoder is [256, 256, 256] + L2 1e-6
(`configs/s1_bigdec/`). From the Mac, copy the gitignored data first (no-op if
already there):

    rsync -av data/synthetic/sa/ arrhenius:/nobackup/proj/disk/naiss2026-4-599/personal/maryam/projects/symbolic_regression/Invariant-Generator/data/synthetic/sa/
    rsync -av data/yield_benchmarks/ arrhenius:/nobackup/proj/disk/naiss2026-4-599/personal/maryam/projects/symbolic_regression/Invariant-Generator/data/yield_benchmarks/

On the cluster (repository root, after `git pull`):

    CONFIG=configs/s1_bigdec/feynman_l1_bigdec.toml RUN=fey_l1_s1_bigdec TASKS=cluster/tasks_s1_l1.txt \
      sbatch -A naiss2026-4-599-gpu -p gpu --gpus=1 -t 06:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    CONFIG=configs/unified_rule_sa.toml RUN=sa_s1 TASKS=cluster/tasks_s1_sa.txt DATA_DIR=data/synthetic/sa \
      sbatch -A naiss2026-4-599-gpu -p gpu --gpus=1 -t 04:00:00 --array=1-70%40 cluster/stage1_sweep_array.sbatch
    CONFIG=configs/s1_bigdec/sa_bigdec.toml RUN=sa_s1_bigdec TASKS=cluster/tasks_s1_sa.txt DATA_DIR=data/synthetic/sa \
      sbatch -A naiss2026-4-599-gpu -p gpu --gpus=1 -t 06:00:00 --array=1-70%40 cluster/stage1_sweep_array.sbatch
    sbatch -A naiss2026-4-599-gpu -p gpu --gpus=1 --array=1-6 cluster/s1_bigdec_yield.sbatch

Back on the Mac when all are done:

    R=arrhenius:/nobackup/proj/disk/naiss2026-4-599/personal/maryam/projects/symbolic_regression/Invariant-Generator
    rsync -av $R/results/feynman_benchmark/fey_l1_s1_bigdec $R/results/feynman_benchmark/sa_s1 $R/results/feynman_benchmark/sa_s1_bigdec results/feynman_benchmark/
    rsync -av $R/experiments/outputs/s1_bigdec_yield experiments/outputs/
    uv run python experiments/probes/s1_bigdec_replay.py > experiments/outputs/s1_bigdec_replay.txt

### S1 on Vera (CPU only, container; see cluster/vera/README.md)

From the Mac (gitignored data; Hill data is in git):

    rsync -av data/feynman_redundant/L1/ vera2.c3se.chalmers.se:Invariant-Generator/data/feynman_redundant/L1/
    rsync -av data/synthetic/sa/ vera2.c3se.chalmers.se:Invariant-Generator/data/synthetic/sa/
    rsync -av data/yield_benchmarks/ vera2.c3se.chalmers.se:Invariant-Generator/data/yield_benchmarks/

On Vera:

    cd ~/Invariant-Generator && git pull && mkdir -p cluster/logs
    PYTHON=cluster/vera/python THREADS=4 CONFIG=configs/s1_bigdec/feynman_l1_bigdec.toml RUN=fey_l1_s1_bigdec TASKS=cluster/tasks_s1_l1.txt \
      sbatch -A C3SE2026-1-12 -p vera -c 4 -t 12:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    PYTHON=cluster/vera/python THREADS=4 CONFIG=configs/unified_rule_sa.toml RUN=sa_s1 TASKS=cluster/tasks_s1_sa.txt DATA_DIR=data/synthetic/sa \
      sbatch -A C3SE2026-1-12 -p vera -c 4 -t 12:00:00 --array=1-70%40 cluster/stage1_sweep_array.sbatch
    PYTHON=cluster/vera/python THREADS=4 CONFIG=configs/s1_bigdec/sa_bigdec.toml RUN=sa_s1_bigdec TASKS=cluster/tasks_s1_sa.txt DATA_DIR=data/synthetic/sa \
      sbatch -A C3SE2026-1-12 -p vera -c 4 -t 12:00:00 --array=1-70%40 cluster/stage1_sweep_array.sbatch
    # yield: CPU. Do NOT use a GPU: a GPU run (2026-12-09) used ~5% of the A40
    # (small full-batch MLP, Python-bound) and Vera warned it would kill the jobs.
    PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera -c 8 -t 2-00:00:00 --array=1-6 cluster/s1_bigdec_yield.sbatch

The Feynman and set a configs set device = "cpu" (the [64, 64] runs they are
compared with also ran on CPU), so those sweeps gain nothing from a GPU.

Results back to the Mac:

    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/feynman_benchmark/fey_l1_s1_bigdec vera2.c3se.chalmers.se:Invariant-Generator/results/feynman_benchmark/sa_s1 vera2.c3se.chalmers.se:Invariant-Generator/results/feynman_benchmark/sa_s1_bigdec results/feynman_benchmark/
    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/experiments/outputs/s1_bigdec_yield experiments/outputs/

## BIGDEC-L2: decoder L2 for the bigger decoder (RESEARCH_LOG 123, Vera CPU)

60 single Stage 1 trainings (3 surfaces x 4 L2 values x 5 starts), ~20-40 min
each, all in parallel. CPU only: the bigger decoder is 2x faster on CPU
(21-26 ms per step on the Mac) than on an A40 (51 ms).

On Vera:

    cd ~/Invariant-Generator && git pull && mkdir -p cluster/logs
    PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera --array=1-60 cluster/bigdec_l2.sbatch

Check: `squeue -u $USER`; finished = `ls experiments/outputs/bigdec_l2/*.json | wc -l` (60).

Back to the Mac:

    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/experiments/outputs/bigdec_l2 experiments/outputs/
    uv run python experiments/probes/bigdec_l2_probe.py --report


## BIGDEC-EQ: bigger decoder + equal encoder start (RESEARCH_LOG 125, Vera CPU)

Same as S1 on Vera (above), but with `encoder.init = "equal"`. Data is already
on Vera from S1. Outputs go to new folders; the S1 results are not touched.

On Vera:

    cd ~/Invariant-Generator && git pull && mkdir -p cluster/logs
    PYTHON=cluster/vera/python THREADS=4 CONFIG=configs/s1_bigdec/feynman_l1_bigdec_equal.toml RUN=fey_l1_s1_bigdec_equal TASKS=cluster/tasks_s1_l1.txt \
      sbatch -A C3SE2026-1-12 -p vera -c 4 -t 12:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    PYTHON=cluster/vera/python THREADS=4 CONFIG=configs/s1_bigdec/sa_bigdec_equal.toml RUN=sa_s1_bigdec_equal TASKS=cluster/tasks_s1_sa.txt DATA_DIR=data/synthetic/sa \
      sbatch -A C3SE2026-1-12 -p vera -c 4 -t 12:00:00 --array=1-70%40 cluster/stage1_sweep_array.sbatch
    S1_ENC_INIT=equal PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera -c 8 -t 2-00:00:00 --array=1-6 cluster/s1_bigdec_yield.sbatch

Results back to the Mac:

    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/feynman_benchmark/fey_l1_s1_bigdec_equal vera2.c3se.chalmers.se:Invariant-Generator/results/feynman_benchmark/sa_s1_bigdec_equal results/feynman_benchmark/
    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/experiments/outputs/s1_bigdec_yield_equal experiments/outputs/
    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/yield_benchmarks/stage1_bigdec_equal results/yield_benchmarks/
    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/stage1_bigdec_equal results/   # vm25, vm100, hill, rh2, rh3 checkpoints

## DEC-CMP: [64, 64] vs bigger decoder, both with the equal start (RESEARCH_LOG 128, Vera CPU)

Stage 1 sweeps only (no PySR). Already done: Feynman L1, set a and 6 yield
surfaces with the bigger decoder + equal start (BIGDEC-EQ). New: [64, 64] +
equal start everywhere, bigger + equal start on Feynman original / L2 / L3
and Yld2004.

From the Mac (data; skipped if already there):

    rsync -av data/feynman_all/ vera2.c3se.chalmers.se:Invariant-Generator/data/feynman_all/
    rsync -av data/feynman_redundant/ vera2.c3se.chalmers.se:Invariant-Generator/data/feynman_redundant/
    rsync -av data/yield_benchmarks/ vera2.c3se.chalmers.se:Invariant-Generator/data/yield_benchmarks/

On Vera (one sbatch per line; S = small [64, 64], B = bigger):

    cd ~/Invariant-Generator && git pull && git log --oneline -1 && mkdir -p cluster/logs
    export PYTHON=cluster/vera/python THREADS=4
    S=configs/s1_bigdec/feynman_small_equal.toml; B=configs/s1_bigdec/feynman_l1_bigdec_equal.toml
    CONFIG=$S RUN=fey_orig_s1_small_equal TASKS=cluster/tasks_fey.txt DATA_DIR=data/feynman_all sbatch -A C3SE2026-1-12 -p vera -c 4 -t 24:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    CONFIG=$B RUN=fey_orig_s1_bigdec_equal TASKS=cluster/tasks_fey.txt DATA_DIR=data/feynman_all sbatch -A C3SE2026-1-12 -p vera -c 4 -t 24:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    CONFIG=$S RUN=fey_l1_s1_small_equal TASKS=cluster/tasks_s1_l1.txt LEVEL=L1 sbatch -A C3SE2026-1-12 -p vera -c 4 -t 24:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    CONFIG=$S RUN=fey_l2_s1_small_equal TASKS=cluster/tasks_l2.txt LEVEL=L2 sbatch -A C3SE2026-1-12 -p vera -c 4 -t 24:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    CONFIG=$B RUN=fey_l2_s1_bigdec_equal TASKS=cluster/tasks_l2.txt LEVEL=L2 sbatch -A C3SE2026-1-12 -p vera -c 4 -t 24:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    CONFIG=$S RUN=fey_l3_s1_small_equal TASKS=cluster/tasks_l3.txt LEVEL=L3 sbatch -A C3SE2026-1-12 -p vera -c 4 -t 24:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    CONFIG=$B RUN=fey_l3_s1_bigdec_equal TASKS=cluster/tasks_l3.txt LEVEL=L3 sbatch -A C3SE2026-1-12 -p vera -c 4 -t 24:00:00 --array=1-119%40 cluster/stage1_sweep_array.sbatch
    CONFIG=configs/s1_bigdec/sa_small_equal.toml RUN=sa_s1_small_equal TASKS=cluster/tasks_s1_sa.txt DATA_DIR=data/synthetic/sa sbatch -A C3SE2026-1-12 -p vera -c 4 -t 24:00:00 --array=1-70%40 cluster/stage1_sweep_array.sbatch
    S1_DECODER=small S1_ENC_INIT=equal sbatch -A C3SE2026-1-12 -p vera -c 8 -t 2-00:00:00 --array=1-7 cluster/s1_bigdec_yield.sbatch
    S1_ENC_INIT=equal sbatch -A C3SE2026-1-12 -p vera -c 8 -t 2-00:00:00 --array=7 cluster/s1_bigdec_yield.sbatch

Results back to the Mac:

    V=vera2.c3se.chalmers.se:Invariant-Generator
    rsync -av $V/results/feynman_benchmark/fey_orig_s1_small_equal $V/results/feynman_benchmark/fey_orig_s1_bigdec_equal $V/results/feynman_benchmark/fey_l1_s1_small_equal $V/results/feynman_benchmark/fey_l2_s1_small_equal $V/results/feynman_benchmark/fey_l2_s1_bigdec_equal $V/results/feynman_benchmark/fey_l3_s1_small_equal $V/results/feynman_benchmark/fey_l3_s1_bigdec_equal $V/results/feynman_benchmark/sa_s1_small_equal results/feynman_benchmark/
    rsync -av $V/experiments/outputs/s1_bigdec_yield_small_equal $V/experiments/outputs/s1_bigdec_yield_equal experiments/outputs/
    rsync -av $V/results/stage1_bigdec_small_equal $V/results/stage1_bigdec_equal results/
    rsync -av $V/results/yield_benchmarks/stage1_bigdec_small_equal $V/results/yield_benchmarks/stage1_bigdec_equal results/yield_benchmarks/

## VARCHECK: which variables Stages 1-2 find (RESEARCH_LOG 130, Vera CPU)

Needs the DEC-CMP sweeps on Vera (results/feynman_benchmark/*_s1_small_equal,
*_s1_bigdec_equal) and the data folders (already there). No PySR.

On Vera:

    cd ~/Invariant-Generator && git pull && git log --oneline -1
    bash cluster/varcheck_submit.sh

Results back to the Mac:

    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/varcheck/ results/varcheck/


## PYSR-DIFF: PySR where decoders or rules differ (RESEARCH_LOG 131, Vera CPU)

Needs the VARCHECK results (`results/varcheck/`) and data already on Vera.
Task list `cluster/tasks_pysrdiff.txt` (566 lines) is committed.

On Vera:

    cd ~/Invariant-Generator && git pull
    PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera \
      --array=1-$(wc -l < cluster/tasks_pysrdiff.txt)%40 cluster/pysrdiff_array.sbatch

Back on the Mac:

    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/pysrdiff/ results/pysrdiff/

## SNAP-ONLY: snap as the only Stage 2 method (RESEARCH_LOG 132, Vera CPU)

Hill ladder (5 cases x gated / snap, Stage 3 PySR 1 h) and set a (59
equations with an n from S-ours; Stage 1 at that n, then graded and snap
Stage 2, each + PySR 0.25 h). Task list `cluster/tasks_snaponly.txt`
(69 lines) is committed. Set a needs `results/varcheck/` (already on Vera).

From the Mac, upload the saved Hill ladder Stage 1 / Stage 2 folders (54 MB):

    rsync -av -m --include='*/' --include='**/stage1/n01/**' --include='**/stage2_sparse/**' --exclude='*' results/yield_benchmark/hill_ladder/seed42/ vera2.c3se.chalmers.se:Invariant-Generator/results/yield_benchmark/hill_ladder/seed42/

On Vera:

    cd ~/Invariant-Generator && git pull
    PYTHON=cluster/vera/python sbatch -A C3SE2026-1-12 -p vera \
      --array=1-$(wc -l < cluster/tasks_snaponly.txt)%40 cluster/snaponly_array.sbatch

Back on the Mac:

    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/snaponly/ results/snaponly/
    uv run python experiments/probes/snap_only_score.py

Rerun of the 20 set a tasks that crashed on fractional exact rows (probe
bug, fixed in log 132). On Vera, after `git pull`:

    PYTHON=cluster/vera/python TASKS=cluster/tasks_snaponly_rerun.txt sbatch -A C3SE2026-1-12 -p vera \
      --array=1-$(wc -l < cluster/tasks_snaponly_rerun.txt)%40 cluster/snaponly_array.sbatch

Then the same rsync back and scoring as above.

## PAPER-RUNS: seeds, yield final setting, gradient-subspace baseline (RESEARCH_LOG 138, Vera CPU)

Data needed on Vera (already there from the ladder, DEC-CMP and SNAP-ONLY):
`data/feynman_all`, `data/feynman_redundant/{L1,L2,L3}`, `data/hill_ladder_full`.

On Vera, from `~/Invariant-Generator`:

    git pull
    bash cluster/paper_runs_submit.sh yield
    bash cluster/paper_runs_submit.sh gradsub
    bash cluster/paper_runs_submit.sh seeds1
    bash cluster/paper_runs_submit.sh seeds2

seeds1 = Feynman seeds 43-44 (8 arrays), seeds2 = seeds 45-46. Results:
`results/yield_benchmark/paper_yield_{a,b}/`, `results/gradsub/`,
`results/feynman_benchmark/seeds_<level>_{a,b}/`.

Rerun after a quota failure (RESEARCH_LOG 139; never submit everything at
once again, Vera's home quota is 60,000 files):

    bash cluster/paper_runs_rerun.sh check
    bash cluster/paper_runs_rerun.sh clean
    bash cluster/paper_runs_rerun.sh pack
    bash cluster/paper_runs_rerun.sh submit

Back on the Mac:

    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/yield_benchmark/paper_yield_a/ results/yield_benchmark/paper_yield_a/
    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/yield_benchmark/paper_yield_b/ results/yield_benchmark/paper_yield_b/
    rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/gradsub/ results/gradsub/
    rsync -av --include='seeds_*/***' --exclude='*' vera2.c3se.chalmers.se:Invariant-Generator/results/feynman_benchmark/ results/feynman_benchmark/

## PAPER-FINAL: ours with the single final setting (RESEARCH_LOG 141, Vera CPU)

`cluster/paper_final.sh`; configs `configs/paper/final/`. On Vera, with an empty queue:

    git pull
    bash cluster/paper_final.sh pack        # zip old results (all on the Mac) to free files
    bash cluster/paper_final.sh yield       # 20 tasks
    bash cluster/paper_final.sh feynman     # 4 x 595 tasks, 14 at once per level
    bash cluster/paper_final.sh baseline42  # 357 tasks, PySR alone, seed 42
    bash cluster/paper_final.sh check       # not-finished tasks (queued ones count)

After a crash (Julia): wait for an empty queue, run the same commands again;
only unfinished tasks are submitted. Results on the Mac:

    rsync -av --exclude '*.pt' --exclude '*.pkl' <user>@vera2.c3se.chalmers.se:~/Invariant-Generator/results/feynman_benchmark/ results/feynman_benchmark/
    rsync -av <user>@vera2.c3se.chalmers.se:~/Invariant-Generator/results/yield_benchmark/paper_final_a results/yield_benchmark/

## GRAD-FINAL: gradient baseline at the final setting (RESEARCH_LOG 144, Vera CPU)

Ours with the trained encoder replaced by the gradient directions of a normal network, same n, seeds 42-46
(1824 tasks). On Vera, with an empty queue:

    git pull
    bash cluster/grad_final.sh pack    # zip PAPER-FINAL results (all on the Mac) to free files
    bash cluster/grad_final.sh run     # submit; after a crash wait for an empty queue and run it again
    bash cluster/grad_final.sh check   # finished / not finished

After `pack`, `paper_final.sh check` reports everything as unfinished: ignore it and do not resubmit. Results on
the Mac:

    rsync -av <user>@vera2.c3se.chalmers.se:~/Invariant-Generator/results/grad_final results/
