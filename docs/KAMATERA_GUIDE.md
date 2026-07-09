# Kamatera HPC validation guide (real FHE: OpenFHE CKKS + Concrete TFHE)

Step-by-step recipe for running the `crag_bench` **real-FHE validation pass** on your own
Kamatera cloud VM. This is the companion runbook for
[`../scripts/setup_hpc.sh`](../scripts/setup_hpc.sh) — read those first; this guide just wires
them to a concrete Ubuntu box.

**Goal (not "bigger numbers"):** run *real* CKKS arithmetic (OpenFHE) and *real* TFHE control
(Concrete preferred, OpenFHE binFHE as a secondary) on the same kernels the analytical cost
model predicts, and emit the **measured-vs-modeled** validation table. This converts every
Level-4 extrapolation from "trust us" to "validated to ±X%."

**Lifecycle (cheap):** an 8-vCPU CPU-only VM is inexpensive per hour and Stage A is short.
The intended flow is **provision → preflight → Stage A → Stage B → copy results back →
deprovision**. Don't leave the VM running between sessions.

> All commands below are run **on the VM** as a normal user with `sudo`, from the repo root
> (`~/acns27`), unless a block is explicitly marked **(on Windows / PowerShell)**.

---

## 1. Provision the VM

In the [Kamatera console](https://console.kamatera.com) → **Create New Server**:

| Setting     | Value                                                              |
|-------------|-------------------------------------------------------------------|
| Zone        | Any nearby region                                                  |
| Image       | **Ubuntu Server 22.04 LTS 64-bit** (target; 24.04 also fine)       |
| Type        | **General Purpose** (dedicated/B is fine; CPU-only — no GPU needed)|
| CPU         | **8 vCPU**                                                         |
| RAM         | **16 GB minimum, 32 GB recommended** (CKKS bootstrap + ring N=2^16 is RAM-hungry) |
| Disk        | **~40 GB SSD** (code + venv + wheels + datasets + results)         |
| Networking  | Public internet, **one public IPv4**                              |
| Password/SSH| Set a strong root password and/or add your SSH public key         |

After it boots, note the **public IP** (call it `VM_IP` below) from the server's *Information*
tab.

**Open SSH (port 22).** Kamatera VMs are open by default, but if you attach a firewall, allow
inbound TCP 22 from your IP. Smoke-test from your machine:

```powershell
# (on Windows / PowerShell)
ssh root@VM_IP        # accept the host key on first connect
```

If you prefer a non-root user, create one with `adduser` + `usermod -aG sudo`; otherwise `root`
is fine for a throwaway validation VM.

---

## 2. First login + system prep

```bash
sudo apt-get update && sudo apt-get -y upgrade
sudo apt-get install -y build-essential cmake git python3 python3-venv python3-pip
# sanity
python3 --version           # expect 3.10.x on 22.04 (3.12 on 24.04)
nproc                       # expect 8
free -h                     # confirm RAM
```

`setup_hpc.sh` also installs these, but doing it up front lets the build-from-source OpenFHE
fallback (Step 4) work without surprises. `build-essential` + `cmake` are only needed if the
OpenFHE wheel is missing.

---

## 3. Get the code onto the VM

Pick **one** of the three options. The repo lives locally at `<LOCAL_REPO_PATH>`.

**Option A — git clone (if you've pushed `acns27` to a remote):**

```bash
cd ~
git clone <your-repo-url> acns27
cd acns27
```

**Option B — scp the whole folder (on Windows / PowerShell):**

```powershell
# (on Windows / PowerShell) — copy the project tree to the VM home dir.
# Exclude the giant zip and any local results/venv to keep the transfer small.
scp -r `
  --exclude=acns27_codebase.zip `
  "<LOCAL_REPO_PATH>" root@VM_IP:~/acns27
# scp has no --exclude; if your scp rejects it, zip-then-copy instead:
#   Compress-Archive <LOCAL_REPO_PATH>\* <LOCAL_PATH>\acns27_src.zip
#   scp <LOCAL_PATH>\acns27_src.zip root@VM_IP:~/  ; then unzip on the VM.
```

**Option C — rsync over SSH (best; skips junk, resumable). Run from Git Bash / WSL on Windows:**

```bash
# (on Windows / Git Bash or WSL) — note the /c/ path form for the local drive.
rsync -avz --progress \
  --exclude '.venv/' --exclude 'results/' --exclude '__pycache__/' \
  --exclude 'acns27_codebase.zip' --exclude '*.pyc' \
  <LOCAL_REPO_PATH>/  root@VM_IP:~/acns27/
```

After any option you should have `~/acns27/pyproject.toml`, `~/acns27/crag_bench/`,
`~/acns27/scripts/`, and `~/acns27/experiments/` on the VM.

---

## 4. Install (venv + real FHE backends)

From the repo root:

```bash
cd ~/acns27
bash scripts/setup_hpc.sh        # venv + pip install -e . + openfhe + concrete-python + reqs
source .venv/bin/activate        # activate it for this shell (the script does not persist)
```

`setup_hpc.sh` creates `.venv/`, installs the core suite (`pip install -e .`), then attempts
`pip install openfhe` (real CKKS + binFHE/TFHE) and `pip install concrete-python` (real TFHE,
Linux only), then `requirements-fhe.txt` (embeddings + datasets), and finally prints an
import/availability check.

### 4a. OpenFHE fallback — build `openfhe-python` from source

If the script prints `[warn] 'pip install openfhe' failed -- build from source`, there is no
matching wheel for this Python. Build the C++ core, then the Python bindings
(see <https://github.com/openfheorg/openfhe-python>):

```bash
sudo apt-get install -y libgmp-dev autoconf   # extra build deps
mkdir -p ~/src && cd ~/src

# 1) OpenFHE C++ core
git clone https://github.com/openfheorg/openfhe-development.git
cd openfhe-development
mkdir build && cd build
cmake -DBUILD_BENCHMARKS=OFF -DBUILD_UNITTESTS=OFF ..
make -j"$(nproc)"
sudo make install
sudo ldconfig                                  # so the .so is found at import time
cd ~/src

# 2) OpenFHE Python bindings (into the active venv)
source ~/acns27/.venv/bin/activate
git clone https://github.com/openfheorg/openfhe-python.git
cd openfhe-python
mkdir build && cd build
cmake ..                                       # picks up the venv's python
make -j"$(nproc)"
make install                                   # installs the openfhe module into the venv
python -c "import openfhe; print('openfhe OK')"
```

The C++ `make -j8` build takes ~15–30 min on 8 vCPU. `concrete-python` ships Linux x86-64
wheels, so it normally installs from pip without a build step.

Re-verify both libraries are importable:

```bash
python - <<'PY'
import importlib
for m in ("openfhe", "concrete.fhe", "tenseal", "sentence_transformers"):
    try: importlib.import_module(m); print("OK  ", m)
    except Exception as e: print("MISS", m, type(e).__name__)
PY
python -m crag_bench.runner.cli probe       # crag_bench's own backend availability probe
```

---

## 5. Thread tuning for 8 cores

OpenFHE parallelizes its NTTs / key-switches with **OpenMP**. Pin it to all 8 vCPU for every
run (do this once per shell, before launching experiments):

```bash
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8   # numpy/BLAS in the plaintext oracle and embeddings
```

Add them to `~/.bashrc` if you'll open multiple shells. Concrete manages its own threading; no
extra flag needed. Don't oversubscribe past 8 — it adds context-switching, not speed.

---

## 6. PREFLIGHT — run this FIRST

Before any long run, verify the real backends actually work on *this* build:

```bash
python scripts/hpc_preflight.py            # writes results/validation/preflight.json
```

It prints (a) the environment (python / CPU / RAM / library versions), (b) raw library smoke
tests for **OpenFHE CKKS**, **OpenFHE binFHE**, and **Concrete**, (c) a `crag_bench`
wrapper-level correctness check per op (encrypt → add/mul/rotate/dot/compare/pbs/mux → decrypt
vs numpy), and (d) a recommendation of which real CKKS and TFHE backend to use.

**Reading the PASS/FAIL matrix:**

- **Proceed only when CKKS (openfhe) PASS and at least one TFHE backend PASS** — Concrete is
  preferred; OpenFHE binFHE is the secondary TFHE path.
- A green CKKS row + green Concrete row is the target state for the full validation.
- If individual ops fail, the hardened backends raise a single-line `RuntimeError` naming the
  op (e.g. `openfhe_tfhe.mux: ...`). Note which ops failed — you can still validate the ops
  that pass, and steer Stage A to the passing backend (e.g. `--real concrete` for TFHE).
- If a whole backend fails to import, see Troubleshooting (Step 9).

Do **not** start Stage A until the relevant rows are PASS — it just wastes VM time.

---

## 7. Staged validation

Activate the venv and set threads in the run shell first:

```bash
cd ~/acns27 && source .venv/bin/activate && export OMP_NUM_THREADS=8
```

### Stage A — validate the cost model (do this first; highest value, short)

Run the real backend and the cost model on the same kernels at matched parameters and emit the
measured-vs-predicted table + per-op recalibration factors:

```bash
python experiments/validate_cost_model.py --real openfhe  --out results/validation   # CKKS (+TFHE/conv)
python experiments/validate_cost_model.py --real concrete --out results/validation   # TFHE cross-check
```

Outputs per backend: `results/validation/table_validation_<real>.tex` +
`results/validation/validation_<real>.json` (geometric-mean model/measured ratio, median
|error|, and per-op multipliers). The console prints the suggested per-op `CALIBRATION`
multipliers.

**Recalibrate (close the loop).** Feed the measured per-op factors back so the model matches
your backend, then re-extrapolate Level-4. The override file is exactly the JSON Stage A just
wrote — `CRAG_CALIBRATION_OVERRIDE` accepts either a flat `{op: factor}` map or the validation
report's `{"recalibration_factors": {...}}` wrapper, so point it straight at the report:

```bash
export CRAG_CALIBRATION_OVERRIDE=$PWD/results/validation/validation_openfhe.json
python experiments/run_level4_scaleout.py --backend cost_model --out results/first_recal
```

The Level-4 numbers under `results/first_recal/` are now **backend-accurate**
(`crag_bench.backends.cost_model.apply_calibration_overrides` multiplies the per-op
`CALIBRATION` by your measured factors at import).

### Stage B — real medium-scale end-to-end (anchor the dominant terms)

Run Level 1 + Level 2 fully real, plus a small/medium real Level-3, via the orchestrator:

```bash
python experiments/run_hpc.py             # the staged orchestrator (kernels + components + small e2e)
```

If you'd rather drive the stages individually (same effect; useful when one backend is flaky):

```bash
python experiments/run_level1_kernels.py    --backend openfhe --out results/hpc
python experiments/run_level2_components.py  --backend openfhe --out results/hpc
python experiments/run_level3_e2e.py --backend openfhe --datasets scifact,nfcorpus --out results/hpc
# real-corpus retrieval-quality variant (modeled crypto cost, real recall):
python experiments/run_level3_real.py --quick --out results/hpc/level3_real
```

**Expected wall-clock on 8 CPU cores (start small, then scale):**

| Workload                                   | Ballpark                |
|--------------------------------------------|-------------------------|
| Single CKKS/TFHE kernel (mul, rotate, PBS) | seconds to ~1 min       |
| One CKKS **bootstrap**                      | **tens of seconds** each|
| Stage A (validate, small dimension sweep)   | a few minutes per backend |
| Small real end-to-end (Stage B)             | minutes to tens of minutes |

Start with the smallest workload that exercises each op (the preflight + Stage A already do),
confirm it finishes, *then* run Stage B. Avoid full encrypted generation end-to-end — it's
infeasible on CPU and not needed (the measured generation **block** cost anchors the model;
Stage C (scale-out) is optional.

---

## 8. Retrieve results back to Windows

Everything lands under `results/`. Tables for the paper are the `*.tex` files; aggregated
reports are under `results/**/report/`.

```powershell
# (on Windows / PowerShell) — pull the whole results tree back.
scp -r root@VM_IP:~/acns27/results "<LOCAL_REPO_PATH>\results_hpc"
```

```bash
# (Git Bash / WSL alternative)
rsync -avz root@VM_IP:~/acns27/results/ <LOCAL_REPO_PATH>/results_hpc/
```

Key artifacts to look for:

- `results/validation/table_validation_openfhe.tex` and `..._concrete.tex` — the headline
  cost-model validation tables (Stage A).
- `results/validation/validation_*.json` — geomean ratio, median |error|, recalibration factors.
- `results/validation/preflight.json` — the PASS/FAIL matrix.
- `results/hpc/**/report/*.tex` and `results/first_recal/**` — Stage B per-level tables and
  the recalibrated Level-4 numbers.

Fold these into the paper tables and validation section.

---

## 9. Troubleshooting

**OpenFHE import fails (`ImportError` / `cannot open shared object`).**
The native `.so` isn't on the loader path. After a source build, run `sudo ldconfig`; if it
still fails, `export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH`. Confirm with
`python -c "import openfhe"`. If the pip wheel never matched, do the source build in Step 4a.

**OpenFHE source build fails.** Ensure `build-essential cmake libgmp-dev autoconf` are
installed and you have free disk (`df -h`). Build the C++ core *before* the Python bindings,
and `sudo make install` + `ldconfig` the core first. A clean rebuild: `rm -rf build && mkdir
build && cd build && cmake .. && make -j$(nproc)`.

**`concrete-python` install fails.** It only ships **Linux x86-64** wheels for recent Python —
exactly this VM, so `pip install concrete-python` should work. If pip can't find a wheel,
upgrade pip (`pip install -U pip`) and check the Python version is supported by Concrete 2.x.
If Concrete still won't install, fall back to the **OpenFHE binFHE** TFHE path (run Stage A with
`--real openfhe`, which covers TFHE kernels too) — provided the preflight binFHE row passed.

**Out of memory (OOM-killed, swap thrash, `std::bad_alloc`).**
CKKS at ring `N=2^16` plus bootstrapping is the memory hog. In order of preference: lower the
CKKS ring dim / `mult_depth`, shrink the workload `|D|` and `d`, and reduce `repeats`. Use the
smaller configs (`configs/level1_kernels.yaml`, `configs/level3_small_e2e.yaml`) or pass a
smaller `--datasets`. Watch live with `free -h` / `htop` in a second SSH session. If you're
near the edge, provision the 32 GB RAM tier.

**Very slow bootstrapping.** Reduce the bootstrap `level_budget` and use smaller CKKS params
(lower depth / ring dim), and limit how many bootstraps the run does (fewer repeats, smaller
workload). A single bootstrap is tens of seconds — that's expected; just don't loop it
hundreds of times during a smoke test.

**A real backend simply won't run on this build.** Don't block the paper on it. The suite is
designed to degrade gracefully: drop that slot back to the analytical `cost_model` backend
(it's always available) and keep the validation for the backend(s) that *do* run. Validating
even one real backend (e.g. OpenFHE CKKS) against the model is the contribution; the cost-model
fallback covers the rest, anchored by whatever real block costs you did measure.

---

## 10. Cost note + teardown

An 8-vCPU CPU-only Kamatera VM is **inexpensive per hour**. Stage A is short (minutes per
backend) and Stage B is minutes-to-tens-of-minutes, so the whole validation is well under a
working session. The economical pattern:

1. Provision (Steps 1–4) — the OpenFHE source build, if needed, is the longest part (~30 min).
2. Preflight + Stage A + Stage B (Steps 6–7).
3. Copy `results/` back to Windows (Step 8).
4. **Deprovision / delete the server** in the Kamatera console so it stops billing.

If you want to pause instead of delete, *power off* the VM from the console — but a deleted
throwaway VM is cleanest since the results are already on your local machine. Snapshot first only
if you expect to re-run soon and want to skip the rebuild.
