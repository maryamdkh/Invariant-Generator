# Running on C3SE Vera (container, file-quota safe)

Vera home: 30 GiB and **60,000 files**. A normal setup does not fit: on the
Mac the venv alone is ~38,700 files and the Julia depot ~24,900. So the
whole runtime (Python 3.12 venv with the uv.lock versions, CPU torch, Julia,
precompiled PySR) lives in **one Apptainer image file**. The code stays a
normal git checkout (~600 files) and is read from `src/` at run time, so
`git pull` is enough after code changes; rebuild the image only when
`pyproject.toml` or `uv.lock` change.

Compute: departmental project `C3SE2026-1-12` (CSE, ends 2027-01-01, already
over its allocation, so jobs run at low priority). Partition `vera`. Vera
also has GPU nodes (A40, A100, T4, H100; request with e.g.
`--gpus-per-node=A40:1`), but the default image has CPU torch: GPU jobs need
the GPU image (section 8).

File budget per run: 2 files per task (summary + artifacts tar, as on
Arrhenius) + 1 log per task, e.g. FEY-L2-B = 119 tasks ~ 360 files.

## 1. Check what already uses your files (login node)

```bash
C3SE_quota
du --inodes -d1 ~ 2>/dev/null | sort -n | tail
```

## 2. Get the code (login node)

```bash
cd ~ && git clone git@github.com:maryamdkh/Invariant-Generator.git
cd ~/Invariant-Generator && git checkout feynman-generalization
```

## 3. Build the image once (login node, ~20-40 min)

Apptainer's cache and build space must NOT go to the home quota:

```bash
cd ~/Invariant-Generator
mkdir -p ~/containers
export APPTAINER_CACHEDIR=/tmp/$USER-apptainer-cache APPTAINER_TMPDIR=/tmp/$USER-apptainer-tmp
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
apptainer build ~/containers/invariant-generator.sif cluster/vera/invariant-generator.def
```

It ends with `PySR ready`. Result: one ~1.5-2.5 GB file.

## 4. Smoke test on a compute node

```bash
srun -A C3SE2026-1-12 -p vera -n 1 -c 8 -t 00:30:00 --pty bash
cd ~/Invariant-Generator
time cluster/vera/python -c "import invariant_generator, torch, pysr; print('imports ok', torch.__version__)"
time cluster/vera/python -c "import numpy as np; from pysr import PySRRegressor; X=np.random.default_rng(0).uniform(1,2,(100,2)); m=PySRRegressor(niterations=5, progress=False).fit(X, X[:,0]/X[:,1]); print(m.sympy())"
exit
```

The PySR test should take well under a minute. If it spends minutes
"Precompiling", the node's CPU did not match the image's Julia targets:
it still works (compiles into node-local `$TMPDIR`), just slower per task.

## 5. Data (from the Mac; gitignored)

```bash
rsync -av data/feynman_redundant/ vera2.c3se.chalmers.se:Invariant-Generator/data/feynman_redundant/
```

## 6. Submit (one experiment at a time, same settings as Arrhenius)

Same `cluster/feynman_array.sbatch` as Arrhenius; `PYTHON=cluster/vera/python`
switches it to the container. Example, FEY-L2-B (PySR alone, 8 cores,
1 h PySR, 2 h wall):

```bash
cd ~/Invariant-Generator && git pull && mkdir -p cluster/logs
PYTHON=cluster/vera/python CONFIG=configs/feynman_pysr_paper.toml RUN=fey_l2_b ARMS=baseline TIMEOUT_MINUTES=60 \
  MANIFEST=data/feynman_redundant/L2/manifest.json DATA_DIR=data/feynman_redundant/L2 TASKS=cluster/tasks_l2.txt \
  sbatch -A C3SE2026-1-12 -p vera -c 8 -t 02:00:00 --array=1-119%40 cluster/feynman_array.sbatch
squeue -u $USER --start
```

## 7. Results back to the Mac

```bash
rsync -av vera2.c3se.chalmers.se:Invariant-Generator/results/feynman_benchmark/fey_l2_b/ results/feynman_benchmark/fey_l2_b/
```

## 8. GPU image (optional, for GPU jobs)

Warning: our Stage 1 trainings are too small for a GPU. S1 yield on an A40
used ~5% of it and Vera's monitor warned the jobs would be killed
(2026-12-09). Use the GPU only for work that keeps it busy.

The default image has the CPU build of torch. For GPU jobs build a second
image with the CUDA torch pinned in uv.lock (~3 GB larger, one file):

```bash
cd ~/Invariant-Generator
export APPTAINER_CACHEDIR=/tmp/$USER-apptainer-cache APPTAINER_TMPDIR=/tmp/$USER-apptainer-tmp
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
apptainer build ~/containers/invariant-generator-gpu.sif cluster/vera/invariant-generator-gpu.def
```

Check on a GPU node:

```bash
srun -A C3SE2026-1-12 -p vera --gpus-per-node=A40:1 -t 00:15:00 --pty bash
cd ~/Invariant-Generator
IG_SIF=~/containers/invariant-generator-gpu.sif cluster/vera/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
exit
```

Submit with `IG_SIF=$HOME/containers/invariant-generator-gpu.sif PYTHON=cluster/vera/python`
and `--gpus-per-node=A40:1 -c 16` (Vera requires exactly 16 cores per A40);
`cluster/vera/python` adds `--nv` when the job
has a GPU (CPU jobs are unchanged).
