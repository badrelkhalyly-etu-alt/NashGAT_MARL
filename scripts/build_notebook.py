"""Build notebooks/NashGAT_MARL_Research.ipynb from the package sources.

The notebook is self-contained: it writes the `nashgat` package from %%writefile
cells, so it runs in Colab without cloning this repository. Re-run this script
after changing any module so the notebook stays in sync with the code.
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/NashGAT_MARL_Research.ipynb"

MODULES = [
    ("nashgat/__init__.py", None),
    ("nashgat/utils.py", "Seeding, device selection and JSON helpers."),
    ("nashgat/games/__init__.py", None),
    ("nashgat/games/matrix_games.py", "Bimatrix games with closed-form Nash equilibria and NashConv (unit-test oracles)."),
    ("nashgat/games/polymatrix.py", "Graphical (polymatrix) games: exact exploitability and the gap / mixing / full-gradient learners."),
    ("nashgat/envs/__init__.py", None),
    ("nashgat/envs/roadnet.py", "CityFlow roadnet/flow parser and validator."),
    ("nashgat/envs/accounting.py", "Harmonised traffic metrics shared by both simulators (vehicle conservation, travel time, waiting time, spill-back)."),
    ("nashgat/envs/queue_sim.py", "**QueueSim**: the lightweight, *separate* mesoscopic simulator used when CityFlow is unavailable."),
    ("nashgat/envs/cityflow_backend.py", "CityFlow backend with the same interface (used when `import cityflow` succeeds)."),
    ("nashgat/envs/traffic_env.py", "Multi-agent environment: observations, individual rewards, edge features, robustness options."),
    ("nashgat/graph.py", "Dynamic graph $G_t=(V,E_t)$ with communication gates and link failures; graph batching."),
    ("nashgat/models.py", "Encoders (MLP / mean aggregation / GATv2 with edge features), decentralised actor, critics."),
    ("nashgat/algos/__init__.py", None),
    ("nashgat/algos/mappo.py", "Unified PPO/MAPPO trainer: IPPO, MAPPO, GNN-MAPPO, Nash-MAPPO, NashGAT-MARL and ablations."),
    ("nashgat/algos/best_response.py", "Approximate best-response learning and sampled NashConv (exploitability lower-bound estimate)."),
    ("nashgat/rule_based.py", "FixedTime and MaxPressure reference controllers."),
    ("nashgat/stats.py", "Mean, std, t-intervals, Welch / Mann-Whitney tests, Holm correction."),
    ("nashgat/experiment.py", "Single-run driver: train, evaluate (nominal + robustness + transfer), best response."),
    ("nashgat/report.py", "Aggregation into CSV tables and publication figures."),
]

cells: list = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def read_bib() -> str:
    """paper/ is git-ignored, so on a fresh clone (CI, Colab) the BibTeX is taken from
    the copy already embedded in the committed notebook."""
    p = ROOT / "paper/references.bib"
    if p.exists():
        return p.read_text(encoding="utf-8")
    nb = nbf.read(ROOT / "notebooks/NashGAT_MARL_Research.ipynb", 4)
    for c in nb.cells:
        if c.source.startswith("%%writefile references.bib\n"):
            return c.source[len("%%writefile references.bib\n"):]
    raise FileNotFoundError("references.bib not found in paper/ nor in the committed notebook")


def bib_table() -> str:
    txt = read_bib()
    rows = []
    for m in re.finditer(r"%\s*Verified:([^\n]*)\n@(\w+)\{([^,]+),(.*?)\n\}", txt, re.S):
        how, kind, key, body = m.groups()
        f = {k.lower(): v.strip() for k, v in re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*\n", body + "\n", re.S)}
        venue = f.get("journal") or f.get("booktitle") or f.get("publisher") or f.get("note", "")
        year = f.get("year", "")
        if year in ("2025", "2026"):
            doi = f.get("doi", "")
            rows.append(f"| `{key}` | {f.get('title', '').replace('{', '').replace('}', '')} | {venue} | {year} | "
                        f"{('[' + doi + '](https://doi.org/' + doi + ')') if doi else f.get('url', '')} |")
    return "\n".join(["| key | title | venue | year | DOI / URL |", "|---|---|---|---|---|"] + rows)


# --------------------------------------------------------------------------- title
md("""
# NashGAT-MARL: dynamic graph attention and exploitability-aware MARL for traffic-signal control

**Badr El Khalyly**∗ and **Zouhair Ibn Batouta**†<br>
∗ LTIM – Laboratory of Techniques of Information and Modeling, FSBM, Hassan II University, Casablanca, Morocco<br>
† RITM – ESTC/CED, ENSEM, Hassan II University, Casablanca, Morocco<br>
badrelkhalylyphd@gmail.com · Zouhair.ibnbatouta@gmail.com

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/badrelkhalyly-etu-alt/NashGAT_MARL/blob/main/notebooks/NashGAT_MARL_Research.ipynb)
Code and released results: https://github.com/badrelkhalyly-etu-alt/NashGAT_MARL

**Research notebook.** It is reproducible and self-contained. GPU is optional: the networks are small, so CPU is often as fast.

| Mode | Purpose | Budget |
|---|---|---|
| `REPRODUCE_PAPER` (default) | **reviewers: reproduces the paper's tables and figures.** Downloads the 52 released trained models and logs from GitHub, regenerates every table and figure, and independently re-runs the models and reference controllers to check them | ≈ 15–25 min on Colab CPU |
| `FAST_DEMO` | functional check of the full training pipeline | ≈ 15–30 min; 1 seed, short episodes. **Numbers are NOT research results.** |
| `FULL_EXPERIMENT` | retrains everything from scratch with the paper's protocol | many hours; 5 seeds × 250 episodes × 3,600 s. Retrained numbers differ slightly from the paper (RL training is not bit-reproducible across hardware); conclusions should hold within the confidence intervals |
| `REVISION` | **major revision (mathematics-4691211).** Everything `REPRODUCE_PAPER` does, plus the revision campaigns of Part 10 (CityFlow validation, pilots, new experiments), run from a **git checkout of a pinned commit** (`REPO_COMMIT`). Requires CityFlow (no QueueSim fallback). Storage follows `USE_DRIVE`: Google Drive (persistent; the session stops if Drive cannot be mounted and written) or local storage with automatic ZIP export; long campaigns require working Drive storage. Choose the campaigns in `REVISION_CAMPAIGNS` | per campaign; see Part 10 |

**Runtime.** Use a **CPU** runtime (high-RAM if available). The networks have 10⁴ parameters and training is simulator-bound, so a GPU brings no speed-up (measured; see `revision/COMPUTATIONAL_BUDGET.md`).

**Released artefacts.** The repository releases the logs, evaluations and best-response results of the 52 runs, but **not** their checkpoints (`*.pt` are git-ignored). Re-running the released models is therefore possible only for runs whose `model.pt` is available (Part 6 reports how many).

**What `REPRODUCE_PAPER` guarantees.** The paper's numbers come from the released run files and are regenerated here. Three checks are recomputed in this session. Greedy evaluations of the released models and the FixedTime/MaxPressure references are deterministic, so they must match the paper **exactly**. Stochastic evaluations use a new random stream, so they must agree within sampling noise. The paper's results use the **QueueSim** simulator, so this mode forces QueueSim.

**Integrity rules followed here.** Every number printed is computed in this run; nothing is typed in by hand. Literature metadata was verified against Crossref, OpenAlex, DataCite, arXiv or proceedings pages on 2026-10-19. Scopus could not be accessed, so indexing is marked *requires verification*. Results from **CityFlow** and from the fallback **QueueSim** simulator are separate experimental environments and must never be pooled.
""")
code("""
# ====== experiment mode ======
MODE = "REPRODUCE_PAPER"    # "REPRODUCE_PAPER", "FAST_DEMO", "FULL_EXPERIMENT" or "REVISION"
USE_DRIVE = False           # True: mount Google Drive (persistent results, logs, checkpoints, CityFlow wheel cache)
PREFER_CITYFLOW = True      # try to build CityFlow; fall back to QueueSim if that fails (no fallback in REVISION)
REPO_URL = "https://github.com/badrelkhalyly-etu-alt/NashGAT_MARL.git"
REPO_REF = "major-revision-mathematics-4691211"   # branch the revision code is fetched from
# ---- REVISION (Part 10)
REPO_COMMIT = ""            # full 40-character SHA to run; "" = the current head of REPO_REF (resolved and recorded)
REVISION_CAMPAIGNS = ["c02_determinism", "c02_pilot", "c02_scaling_repeat", "c03b_spillback"]  # Part 10 table
REVISION_WORKERS = 8        # parallel processes (operational only: c02_scaling, 8 vCPUs, best throughput)
DRIVE_DIR = "/content/drive/MyDrive/NashGAT_revision"   # campaign root when USE_DRIVE = True
LOCAL_DIR = "/content/NashGAT_revision"                 # campaign root otherwise (lost when the runtime is recycled)
RESTORE_ZIP = ""            # path of a ZIP exported by an earlier session, restored before running (resume without Drive)
EXPORT_ZIP = True           # write (and download) a ZIP of the selected campaigns at the end
EXPORT_CHECKPOINTS = True   # include *.pt in the ZIP (needed to resume from it; not needed for the import)
# ---- validated execution environment (checked BEFORE anything is installed, Part 3.0)
REQUIRED_PYTHON = "3.12"           # major.minor required in REVISION mode (CityFlow wheel, pinned dependencies)
VALIDATED_PYTHON = "3.12.13"       # exact version of the validated Colab runtime (2026.07); other 3.12.x: warning
VALIDATED_RUNTIME = "2026.07"      # Colab runtime version used for the revision runs (when available)
# SHA-256 of the compiled CityFlow module (deterministic-v1) that passed c02_determinism and c02_pilot at commit
# 128ae4c (Colab 2026.07, Python 3.12.13, g++ 11.4.0). In REVISION mode a different module stops the session
# before any campaign runs. "" = record the hash without checking it.
VALIDATED_CITYFLOW_MODULE_SHA256 = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
# the wheel that contains it (content-addressed in the repository: artifacts/cityflow/sha256/<wheel sha>/).
# With a validated hash set, REVISION mode installs ONLY a wheel whose module matches and never recompiles.
VALIDATED_CITYFLOW_WHEEL_SHA256 = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"

REPRODUCE = MODE in ("REPRODUCE_PAPER", "REVISION")   # released runs are downloaded and re-checked
if REPRODUCE:
    # the paper's protocol; nothing is retrained, the released runs are downloaded and re-checked
    CFG = dict(seeds=[0, 1, 2, 3, 4], episodes=250, horizon=3600, eval_episodes=3, robustness=True,
               br_agents=(0, 1, 5), br_episodes=20, br_eval_episodes=5, gg_steps=1500, gg_seeds=5,
               ablations=["nashgat_no_gnn", "nashgat_no_attention", "nashgat_no_nash",
                          "nashgat_no_comm_penalty", "nashgat_static_graph"])
    # the paper's results were produced with QueueSim: Parts 6-8 always use QueueSim in these modes.
    # REVISION still builds CityFlow, for the campaigns of Part 10 only.
    PREFER_CITYFLOW = MODE == "REVISION"
elif MODE == "FAST_DEMO":
    CFG = dict(seeds=[0], episodes=4, horizon=900, eval_episodes=1, robustness=True,
               br_agents=(0, 5), br_episodes=2, br_eval_episodes=2, gg_steps=300, gg_seeds=2,
               ablations=["nashgat_no_nash", "nashgat_static_graph"])
elif MODE == "FULL_EXPERIMENT":
    CFG = dict(seeds=[0, 1, 2, 3, 4], episodes=250, horizon=3600, eval_episodes=3, robustness=True,
               br_agents=(0, 1, 5), br_episodes=20, br_eval_episodes=5, gg_steps=1500, gg_seeds=5,
               ablations=["nashgat_no_gnn", "nashgat_no_attention", "nashgat_no_nash",
                          "nashgat_no_comm_penalty", "nashgat_static_graph"])
else:
    raise ValueError(MODE)
METHODS = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat"]
print(MODE, CFG)
""")

# --------------------------------------------------------------------------- part 1
md(f"""
## Part 1 — Scientific introduction

### 1.1 Problem and motivation
Adaptive signal control is a multi-agent problem. Each intersection controller acts on local sensor data, but its decisions change the queues of its neighbours through finite road storage and spill-back. Graph-attention MARL for traffic signal control (TSC) is mature: CoLight (2019) and many 2025–2026 variants. Almost all of it optimises a **shared** reward. If controllers optimise **their own** queues, which happens with different operators or local retraining, the system is a *general-sum* Markov game. A jointly trained plan can then be *exploitable*: one controller could improve its own reward by deviating unilaterally. This notebook measures that exploitability next to the usual congestion metrics and communication cost.

### 1.2 Recent peer-reviewed or preprint references (2025–2026), all metadata verified
Scopus record-level indexing and journal quartiles: **requires verification**. Scopus access was not available, so neither is claimed. The full list of 49 verified entries is in `references.bib`, which is written in Part 9.

{bib_table()}

### 1.3 Research gap and what survives scrutiny
* We found no verified paper that combines dynamic GAT, a MAPPO-style actor-critic, an explicit exploitability regulariser and communication-budgeted execution for TSC. Each pair has precedent, though. The closest works are `fei2026gatgame`, `alqudah2026nashhgt`, the preprint `samanta2026gatmappoeig`, and the Nash-based TSC works `zhang2023nashdqn` and `yan2024dcnpg`. Their full texts must be read before any "first" claim.
* **Key negative result (Part 2, Prop. 4):** the natural differentiable exploitability surrogate with a detached critic has *exactly* the gradient of selfish policy improvement. In that form the "Nash-aware" objective is **reward mixing** between team and individual rewards. Part 4 checks this numerically.

### 1.4 Research questions and hypotheses
* **RQ1.** Does graph attention with traffic-coupling edge features improve congestion metrics over MLP actors under an equal budget?
  *H1:* GNN-MAPPO and NashGAT reach a lower average travel time (ATT) than MAPPO.
* **RQ2.** Does the gap regulariser ($\\lambda>0$) reduce measured best-response exploitability, and at what welfare cost?
  *H2:* Nash-MAPPO has a lower sampled NashConv than MAPPO.
* **RQ3.** Can learned gates cut messages while keeping ATT?
  *H3:* NashGAT sends fewer messages than GNN-MAPPO, with no significant ATT loss.
* **RQ4.** Robustness and transfer: noise, link failures, demand shifts, failed controllers, and zero-shot transfer to Hangzhou 4×4.
""")

# --------------------------------------------------------------------------- part 2
md(r"""
## Part 2 — Mathematical foundations

### 2.1 Partially observable general-sum Markov game
$\mathcal{G}=\langle\mathcal{N},\mathcal{S},\{\mathcal{O}_i\},\{\mathcal{A}_i\},P,\{r_i\},Z,\rho,\gamma\rangle$. Its components:
* agents $i\in\mathcal{N}$ are the signalised intersections (12 in Jinan 3×4);
* actions $a_i$ are the 8 admissible light phases (a change triggers a 3 s yellow), plus a communication gate $g_i\in\{0,1\}$ for NashGAT;
* the observation $o_i\in\mathbb{R}^{32}$ holds movement queues, approaching counts and the phase one-hot;
* the reward is $r_i=-\frac1{20}\sum_{m\in\mathcal{M}_i}q_m$ (own queues only, hence **general-sum**);
* the discount is $\gamma=0.99$ per 10 s decision.

Returns are $J_i(\pi)=\mathbb{E}_\pi[\sum_t\gamma^tr_i(t)]$, and welfare is $W=\frac1n\sum_iJ_i$.

### 2.2 Graph neural networks and graph attention
Communication graph: $G_t=(V,E_t)$, with $E_t=\{j\!\to\!i\in E_0: g_{j,t-1}=1,\ \text{link up}\}$. One GATv2 round with edge features $x_{ji}$ (road occupancy, queued share) gives
$$e_{ij}=\mathbf a^\top\mathrm{LeakyReLU}(W_sz_j+W_tz_i+W_ex_{ji}),\quad \alpha_{ij}=\mathrm{softmax}_j(e_{ij}),\quad h_i=[z_i\,\|\,z_i+\mathrm{ReLU}(\textstyle\sum_j\alpha_{ij}W_sz_j)].$$

### 2.3 Multi-agent PPO
Shared-parameter actor $\pi_\theta(a_i\mid h_i)$ (decentralised execution) and a centralised critic (training only). The clipped surrogate is
$$L^{\text{PPO}}=-\mathbb{E}\big[\min(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1\!\pm\!\epsilon)\hat A_t)\big],\qquad \rho_t=\frac{\pi_\theta(a_t|h_t)}{\pi_{\theta_\text{old}}(a_t|h_t)},$$
with GAE($\lambda$) advantages computed on the team reward (MAPPO family) or the individual reward (IPPO).

### 2.4 Nash equilibrium, best response, exploitability
$\pi^\star$ is a Nash equilibrium in the policy class $\Pi$ if, for all $i$ and all $\pi_i'\in\Pi_i$, $J_i(\pi_i',\pi^\star_{-i})\le J_i(\pi^\star)$. Exploitability (NashConv) is
$$\mathcal{E}(\pi)=\sum_i\big[\max_{\pi_i'\in\Pi_i}J_i(\pi_i',\pi_{-i})-J_i(\pi)\big]\ge0.$$
On the traffic game, $\mathcal{E}$ is estimated with **approximate best responses**: PPO fine-tuning of $\pi_k$ on $r_k$ while the other agents are frozen. This gives a noisy **lower** bound.

### 2.5 Local exploitability gap (critic surrogate)
$$\mathrm{gap}_i(s)=\max_a\hat Q_i(s,a)-\textstyle\sum_a\pi_i(a|h_i)\hat Q_i(s,a)\ \ge0 .$$
* **Prop. 1.** $\max_{\pi_i'}J_i(\pi_i',\pi_{-i})-J_i(\pi)\le\frac{C_i}{1-\gamma}\mathbb{E}_{d^\pi}[\mathrm{gap}_i]$, where $C_i$ is a concentrability coefficient. The proof uses the performance-difference lemma.
* **Prop. 2.** A critic error of $\varepsilon_Q$ changes the gap by at most $2\varepsilon_Q$.
* **Prop. 3.** In stateless polymatrix games, $\mathcal{E}=\sum_i\mathrm{gap}_i$ exactly.
* **Prop. 4.** With $\hat Q$ detached, $\nabla_\theta\,\lambda\sum_i\mathrm{gap}_i=-\lambda\sum_i\mathbb{E}\sum_a\nabla\pi_i\hat Q_i$, which is the selfish policy gradient, so the regulariser amounts to reward mixing.

### 2.6 NashGAT-MARL objective (research hypothesis, not a validated result)
$$\mathcal{L}=L^{\text{PPO}}_{\text{team}-\mu c}-c_e\,\mathcal{H}(\pi)+\lambda\,\frac{\mathbb{E}[\mathrm{gap}]}{\mathrm{std}(\hat A)},\qquad c_i=g_i\,\frac{\mathrm{outdeg}(i)}{\max_j\mathrm{outdeg}(j)} .$$
**Limitations.** $\mathcal{E}$ is non-differentiable; the gap is a surrogate and is conservative under partial observability; $C_i$ can be large. There is no claim of convergence to a Nash equilibrium.
""")

# --------------------------------------------------------------------------- part 3
md("""
## Part 3 — Environment set-up
Detect the hardware, install the dependencies, try to build CityFlow, download and validate the **real** CoLight benchmark files, and set the seeds.
""")
code("""
# ---- 3.0 compatibility check, BEFORE any dependency is installed (stops immediately if incompatible)
import os, sys, platform, json, time
IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
_py = platform.python_version()
ENV_CHECK = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": MODE, "in_colab": IN_COLAB,
             "python": _py, "required_python": REQUIRED_PYTHON, "validated_python": VALIDATED_PYTHON,
             "validated_runtime": VALIDATED_RUNTIME, "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
             "cpu_count": os.cpu_count(), "platform": platform.platform(), "warnings": []}
try:
    ENV_CHECK["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
except (ValueError, OSError, AttributeError):
    ENV_CHECK["ram_gb"] = None
ENV_CHECK["gpu"] = bool(os.environ.get("COLAB_GPU")) or os.path.exists("/dev/nvidia0")
if (MODE == "REVISION" or IN_COLAB) and ".".join(_py.split(".")[:2]) != REQUIRED_PYTHON:
    raise SystemExit(
        f"INCOMPATIBLE PYTHON {_py}: this notebook requires Python {REQUIRED_PYTHON}.x (validated: {VALIDATED_PYTHON}, "
        f"Colab runtime {VALIDATED_RUNTIME}). Nothing has been installed. In Colab: Runtime > Change runtime type > "
        f"Runtime version: {VALIDATED_RUNTIME} (or the latest version whose Python is {REQUIRED_PYTHON}), hardware: CPU, "
        "High-RAM; then Runtime > Restart session and run the notebook from the top.")
if _py != VALIDATED_PYTHON:
    ENV_CHECK["warnings"].append(f"Python {_py} differs from the validated {VALIDATED_PYTHON} (same minor version: allowed)")
if ENV_CHECK["gpu"]:
    ENV_CHECK["warnings"].append("a GPU runtime is attached; the revision runs are validated on CPU (DEVICE is forced to CPU)")
if MODE == "REVISION" and (ENV_CHECK["ram_gb"] or 0) < 25:
    ENV_CHECK["warnings"].append(f"RAM {ENV_CHECK['ram_gb']} GB: the validated runtime is High-RAM (about 50 GB)")
if MODE == "REVISION" and (os.cpu_count() or 1) < REVISION_WORKERS:
    ENV_CHECK["warnings"].append(f"{os.cpu_count()} vCPUs < REVISION_WORKERS = {REVISION_WORKERS}: lower REVISION_WORKERS")
print(json.dumps(ENV_CHECK, indent=1))
for w in ENV_CHECK["warnings"]:
    print("WARNING:", w)
""")
code("""
import os, sys, subprocess, json, time, shutil, platform
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
WORK = Path("/content/nashgat_work") if IN_COLAB else Path(os.environ.get("NASHGAT_WORK", "nb_work")).resolve()
RESULTS = Path("/content/results") if IN_COLAB else WORK / "results"
DATA_ROOT = Path(os.environ.get("NASHGAT_DATA_ROOT", str(WORK)))
for p in (WORK, RESULTS):
    p.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
os.makedirs("scripts/revision", exist_ok=True)   # repository scripts are written here (Part 3, Part 5a)
sys.path.insert(0, str(WORK))
print("python", platform.python_version(), "| colab:", IN_COLAB, "| work dir:", WORK, "| results:", RESULTS)
SESSION_LOGS = RESULTS / "session_logs"   # environment check + CityFlow compilation logs; exported with the ZIP
SESSION_LOGS.mkdir(parents=True, exist_ok=True)
DRIVE_ROOT = None   # persistent storage (Google Drive): only with USE_DRIVE, and then it MUST work
if USE_DRIVE:
    if not IN_COLAB:
        raise SystemExit("USE_DRIVE = True but this is not Colab: set USE_DRIVE = False")
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE_ROOT = Path(DRIVE_DIR); DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        _probe = DRIVE_ROOT / f".write_probe_{os.getpid()}"   # a mount is not enough: Drive must be writable
        _probe.write_text("ok"); assert _probe.read_text() == "ok"; _probe.unlink()
        print("persistent storage (Google Drive, write-tested):", DRIVE_ROOT)
    except BaseException as e:
        # USE_DRIVE is respected: no silent fall-back to ephemeral storage
        raise SystemExit(f"USE_DRIVE = True but Google Drive is not usable ({e!r}). Fix the mount (authorise Drive "
                         "access, check free space) and re-run, or set USE_DRIVE = False for LIGHT campaigns only.")
PERSISTENT = DRIVE_ROOT is not None
ENV_CHECK.update(use_drive=USE_DRIVE, persistent_storage=PERSISTENT)
(SESSION_LOGS / "environment_check.json").write_text(json.dumps(ENV_CHECK, indent=1))
# REVISION campaigns: Drive if mounted, otherwise local storage (ZIP export / RESTORE_ZIP for recovery)
REVISION_ROOT = DRIVE_ROOT if PERSISTENT else Path(os.environ.get("NASHGAT_REVISION_ROOT", LOCAL_DIR if IN_COLAB else str(WORK / "revision_runs")))
WHEEL_CACHE = (DRIVE_ROOT / "wheels") if PERSISTENT else (Path("/content/wheels") if IN_COLAB else WORK / "wheels")
if MODE == "REVISION":
    REVISION_ROOT.mkdir(parents=True, exist_ok=True)
    print("REVISION campaign root:", REVISION_ROOT, "(persistent)" if PERSISTENT else "(LOCAL: lost when the runtime is recycled)")
""")
code("""
# dependencies (torch is preinstalled on Colab; PyG wheels are pure Python since 2.3)
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric", "networkx", "pandas", "scipy", "matplotlib"], check=True)
import torch, numpy as np, pandas as pd
import torch_geometric
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| PyG", torch_geometric.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
# the models are tiny (12 nodes); CPU is usually as fast as GPU and avoids host-device copies per step
DEVICE = "cpu"
""")
md("""
**CityFlow build.** There is no PyPI wheel, so CityFlow is built from the official sources at a pinned commit. Its bundled 2019 `pybind11` does not compile with Python ≥ 3.11, which is the Python of current Colab runtimes. The original notebook's build therefore failed on Colab and fell back to QueueSim. `scripts/install_cityflow.sh` replaces only that header-only binding library with pybind11 v2.13.6; the simulator code is unchanged. Full Jinan episodes were checked to give identical metrics with both bindings. With Drive mounted, the compiled wheel is cached and later sessions reinstall it in seconds.
""")
code("%%writefile scripts/install_cityflow.sh\n" + (ROOT / "scripts/install_cityflow.sh").read_text(encoding="utf-8").replace("\r\n", "\n"))
code("%%writefile scripts/patch_cityflow_determinism.py\n" + (ROOT / "scripts/patch_cityflow_determinism.py").read_text(encoding="utf-8").replace("\r\n", "\n"))
code("""
# CityFlow: pinned build (see the note above). REVISION requires it; the other modes fall back to QueueSim, loudly.
CITYFLOW_OK = False


def _cityflow_variant():
    try:
        import cityflow
        m = Path(cityflow.__file__).with_name("cityflow_build.json")
        return json.loads(m.read_text())["variant"] if m.exists() else "unknown"
    except ImportError:
        return None




def _wheel_module_sha(w):
    import hashlib, zipfile
    with zipfile.ZipFile(w) as z:
        so = [n for n in z.namelist() if n.endswith(".so")]
        return hashlib.sha256(z.read(so[0])).hexdigest() if len(so) == 1 else None


if MODE == "REVISION" and VALIDATED_CITYFLOW_MODULE_SHA256:
    # Reuse the validated binary, never a recompiled one. Candidates, in order: a wheel uploaded to /content,
    # the content-addressed copy on Drive, the content-addressed copy in the repository. A candidate is used only
    # if the module inside it has the validated SHA-256. Stored copies are never overwritten.
    import urllib.request, hashlib
    _store = (DRIVE_ROOT / "validated_builds" / VALIDATED_CITYFLOW_MODULE_SHA256) if PERSISTENT else None
    _cands = sorted(Path("/content").glob("[Cc]ity[Ff]low-*.whl")) if IN_COLAB else []
    _cands += sorted(_store.glob("*.whl")) if _store and _store.exists() else []
    _name = "CityFlow-0.1-cp312-cp312-linux_x86_64.whl"
    _repo_whl = WORK / "validated_wheel" / _name
    if not any(_wheel_module_sha(w) == VALIDATED_CITYFLOW_MODULE_SHA256 for w in _cands):
        try:
            _repo_whl.parent.mkdir(parents=True, exist_ok=True)
            _owner_repo = REPO_URL.removesuffix(".git").split("github.com/")[1]
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{_owner_repo}/{REPO_REF}/artifacts/cityflow/"
                                       f"sha256/{VALIDATED_CITYFLOW_WHEEL_SHA256}/{_name}", _repo_whl)
            _cands.append(_repo_whl)
        except Exception as e:
            print("could not fetch the validated wheel from the repository:", repr(e))
    _ok = [w for w in _cands if _wheel_module_sha(w) == VALIDATED_CITYFLOW_MODULE_SHA256]
    if not _ok:
        raise SystemExit("No wheel with the validated CityFlow module was found (upload "
                         "artifacts/cityflow/sha256/<wheel sha>/" + _name + " to /content). In REVISION mode with "
                         "VALIDATED_CITYFLOW_MODULE_SHA256 set, CityFlow is never recompiled. Nothing was run.")
    _w = _ok[0]
    print("validated CityFlow wheel:", _w, "| wheel SHA-256", hashlib.sha256(_w.read_bytes()).hexdigest())
    _cache = WHEEL_CACHE / "deterministic-v1"
    _cache.mkdir(parents=True, exist_ok=True)
    for other in _cache.glob("[Cc]ity[Ff]low-*.whl"):  # a different binary in the cache is moved aside, not used
        if _wheel_module_sha(other) != VALIDATED_CITYFLOW_MODULE_SHA256:
            q = WHEEL_CACHE / "quarantine" / hashlib.sha256(other.read_bytes()).hexdigest()
            q.mkdir(parents=True, exist_ok=True)
            shutil.move(str(other), q / other.name)
            print("moved a non-validated wheel out of the cache:", q / other.name)
    if not (_cache / _w.name).exists():
        shutil.copy2(_w, _cache / _w.name)
    if _store is not None and not any(_wheel_module_sha(x) == VALIDATED_CITYFLOW_MODULE_SHA256 for x in _store.glob("*.whl")):
        _store.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_w, _store / _w.name)  # content-addressed: written once, never replaced
    try:
        import cityflow
        if hashlib.sha256(Path(cityflow.__file__).read_bytes()).hexdigest() != VALIDATED_CITYFLOW_MODULE_SHA256:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "CityFlow"], check=True)
            raise SystemExit("A different CityFlow build was already imported in this runtime; it has been "
                             "uninstalled. Restart the runtime (Runtime > Restart session) and run all cells again.")
    except ImportError:
        pass

if PREFER_CITYFLOW:
    try:
        import cityflow  # noqa
        # REVISION requires the deterministic-v1 build (protocol v1.0, section 2a); another build is replaced
        if MODE == "REVISION" and _cityflow_variant() != "deterministic-v1":
            raise ImportError(f"installed CityFlow build is {_cityflow_variant()}, deterministic-v1 required")
        CITYFLOW_OK = True
    except ImportError:
        if IN_COLAB or MODE == "REVISION":
            WHEEL_CACHE.mkdir(parents=True, exist_ok=True)
            # a wheel uploaded to /content (e.g. session_logs/ of an earlier export) is reused instead of
            # rebuilding; install_cityflow.sh looks for it in <cache>/<variant>/ (with a validated hash, only the
            # verified wheel prepared above is used)
            for w in [] if (MODE == "REVISION" and VALIDATED_CITYFLOW_MODULE_SHA256) else (
                    Path("/content").glob("[Cc]ity[Ff]low-*.whl") if IN_COLAB else []):
                (WHEEL_CACHE / "deterministic-v1").mkdir(parents=True, exist_ok=True)
                shutil.copy2(w, WHEEL_CACHE / "deterministic-v1" / w.name)
            cache = str(WHEEL_CACHE)
            BUILD_LOG = SESSION_LOGS / f"cityflow_build_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.log"
            r = subprocess.run(["bash", "scripts/install_cityflow.sh", cache], capture_output=True, text=True,
                               env={**os.environ, "PYTHON": sys.executable, "CITYFLOW_BUILD_LOG": str(BUILD_LOG)})
            print(r.stdout[-2000:], r.stderr[-2000:])
            print("complete CityFlow build log (exported with the results):", BUILD_LOG)
            import importlib; importlib.invalidate_caches()
            try:
                import cityflow  # noqa
                CITYFLOW_OK = MODE != "REVISION" or _cityflow_variant() == "deterministic-v1"
                if not CITYFLOW_OK:
                    print("CityFlow build is", _cityflow_variant(), "- deterministic-v1 required in REVISION mode;"
                          " restart the runtime (Runtime > Restart) and run this cell again")
            except ImportError as e:
                print("CityFlow build failed:", e)
        else:
            print("CityFlow not importable outside Colab in this environment.")
if MODE == "REVISION" and not CITYFLOW_OK:
    raise RuntimeError("REVISION mode requires CityFlow; the build failed (see the log above). No QueueSim fallback.")
if MODE == "REVISION":
    # the exact binary is part of every run's identity: record it, keep the wheel with the session's exports,
    # and refuse a module other than the validated one (a checkpoint of another build would be refused anyway)
    import cityflow, hashlib
    CITYFLOW_MODULE_SHA256 = hashlib.sha256(Path(cityflow.__file__).read_bytes()).hexdigest()
    _wheels = sorted((WHEEL_CACHE / "deterministic-v1").glob("[Cc]ity[Ff]low-*.whl"))
    for w in _wheels:
        shutil.copy2(w, SESSION_LOGS / w.name)
    (SESSION_LOGS / "cityflow_module.json").write_text(json.dumps({
        "variant": _cityflow_variant(), "module": cityflow.__file__, "module_sha256": CITYFLOW_MODULE_SHA256,
        "validated_module_sha256": VALIDATED_CITYFLOW_MODULE_SHA256,
        "wheels": {w.name: hashlib.sha256(w.read_bytes()).hexdigest() for w in _wheels}}, indent=1))
    print("CityFlow module SHA-256:", CITYFLOW_MODULE_SHA256)
    if VALIDATED_CITYFLOW_MODULE_SHA256 and CITYFLOW_MODULE_SHA256 != VALIDATED_CITYFLOW_MODULE_SHA256:
        raise SystemExit(
            "The CityFlow module built in this session differs from the validated one "
            f"({VALIDATED_CITYFLOW_MODULE_SHA256[:12]}...). Nothing was run. Either upload the validated wheel "
            "(session_logs/CityFlow-*.whl of an earlier export) to /content and restart, or validate this build: "
            "use a new DRIVE_DIR, run c02_determinism and c02_pilot there, then set VALIDATED_CITYFLOW_MODULE_SHA256 "
            "to the new hash.")
    print("matches the validated build" if VALIDATED_CITYFLOW_MODULE_SHA256 else "(not checked: no validated hash set)")
# Parts 6-8 reproduce the paper, whose results come from QueueSim
BACKEND = "cityflow" if (CITYFLOW_OK and not REPRODUCE) else "queuesim"
print("CityFlow available:", CITYFLOW_OK, "| SIMULATOR BACKEND for Parts 6-8 =", BACKEND,
      "" if BACKEND == "cityflow" else "  <-- QueueSim: a SEPARATE lightweight environment; do not compare its absolute numbers with CityFlow papers")
""")
code("""
# real benchmark data from the CoLight repository (sparse checkout of data/ only)
DATA_DIR = DATA_ROOT / "data/raw/colight"
if not (DATA_DIR / "data/Jinan/3_4/roadnet_3_4.json").exists():
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    cmds = [f"git clone --depth 1 --filter=blob:none --sparse https://github.com/wingsweihua/colight.git {DATA_DIR}",
            f"git -C {DATA_DIR} sparse-checkout set data/Jinan data/Hangzhou data/NewYork/28_7"]
    for c in cmds:
        subprocess.run(c, shell=True, check=True)
commit = subprocess.run(["git", "-C", str(DATA_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("CoLight data commit:", commit)
""")
code("""
# REPRODUCE_PAPER: download the released runs (trained models, logs, evaluations) from the GitHub repository
RELEASED = WORK / "released"
if REPRODUCE:
    if not (RELEASED / "results/traffic").exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(RELEASED)], check=True)
    shutil.copytree(RELEASED / "results", RESULTS, dirs_exist_ok=True)
    runs = sorted(RESULTS.glob("traffic/*/seed*/eval.json"))
    print("released runs copied to", RESULTS, ":", len(runs), "runs, commit",
          subprocess.run(["git", "-C", str(RELEASED), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
    assert len(runs) == 52, len(runs)
else:
    print("mode", MODE, ": runs are trained in this session")
""")

# --------------------------------------------------------------------------- part 5 (package) placed before use
md("""
## Part 5a — Implementation: write the `nashgat` package
Each module is written to disk with `%%writefile`, so the code that runs is exactly the code shown. The modules are object-oriented and typed. Their sources are identical to the repository versions.
""")
# %%writefile needs existing folders
code("for d in ['nashgat/games', 'nashgat/envs', 'nashgat/algos']:\n    os.makedirs(d, exist_ok=True)")
for rel, desc in MODULES:
    src = (ROOT / rel).read_text(encoding="utf-8")
    if desc:
        md(f"**`{rel}`** — {desc}")
    code(f"%%writefile {rel}\n{src}")
code("""
import importlib, nashgat
importlib.invalidate_caches()
from nashgat.utils import set_seed
from nashgat.envs.roadnet import load_roadnet, load_flows, validate
from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config
from dataclasses import replace
set_seed(0)
print("nashgat", nashgat.__version__, "imported from", Path(nashgat.__file__).parent)
""")
md("### Dataset validation (real files)")
code("""
val = {}
for name, (rn, flows) in {
    "jinan_3x4": ("data/raw/colight/data/Jinan/3_4/roadnet_3_4.json", ["anon_3_4_jinan_real.json", "anon_3_4_jinan_real_2000.json", "anon_3_4_jinan_real_2500.json"]),
    "hangzhou_4x4": ("data/raw/colight/data/Hangzhou/4_4/roadnet_4_4.json", ["anon_4_4_hangzhou_real.json"]),
    "newyork_28x7": ("data/raw/colight/data/NewYork/28_7/roadnet_28_7.json", ["anon_28_7_newyork_real_double.json"]),
}.items():
    net = load_roadnet(DATA_ROOT / rn)
    for f in flows:
        v = validate(net, load_flows((DATA_ROOT / rn).parent / f))
        val[f] = {k: v[k] for k in ("n_signalised", "n_virtual", "n_roads", "n_phases", "n_movements", "n_vehicles",
                                     "departure_range_s", "invalid_routes")}
        assert v["invalid_routes"] == 0 and not v["issues"], (f, v["issues"])
display(pd.DataFrame(val).T)
assert val["anon_3_4_jinan_real.json"]["n_signalised"] == 12 and val["anon_3_4_jinan_real.json"]["n_vehicles"] == 6295
(RESULTS / "dataset_validation.json").write_text(json.dumps({"commit": commit, "files": val}, indent=1, default=str))
""")

# --------------------------------------------------------------------------- part 4
md("""
## Part 4 — AI patterns, demonstrated on running code
| Pattern | Kind | Role here |
|---|---|---|
| Perception–Decision–Action | architectural | `TrafficMAEnv._obs` → `Actor` → `env.step` |
| Actor–Critic | learning architecture | PPO actor + value/Q critic |
| CTDE | architectural | the critic sees global state at training; the actor sees only $h_i$ |
| Graph message passing | architectural/protocol | one GATv2 round over $E_t$ |
| Strategic best response | algorithmic | PPO best-response oracle for exploitability |
| Nash-aware optimisation | objective | gap regulariser (≡ reward mixing, Prop. 4) |
| Adaptive communication | protocol | Bernoulli gates and message penalty |

Patterns **not** used: experience replay (PPO is on-policy), BDI, Contract Net and MQTT. None has a functional role here; see `AI_PATTERNS.md`.
""")
code("""
# Perception-Decision-Action + CTDE: one decision step; the actor input contains only local + neighbour messages
from nashgat.algos.mappo import MAPPOTrainer, make_config
env = TrafficMAEnv(replace(default_env_config(DATA_ROOT, "jinan", horizon=300), backend=BACKEND))
tr = MAPPOTrainer(env, make_config("nashgat"), seed=0)
obs, _ = env.reset()                                            # perception
o = torch.as_tensor(obs).unsqueeze(0)
mask = torch.as_tensor(tr.graph.active_mask()).unsqueeze(0)
ea = torch.as_tensor(env.edge_features()).unsqueeze(0)
logits, gate_logit, att = tr._actor_forward(tr.actor, o, mask, ea, return_attention=True)   # decision
a = logits[0].argmax(-1).numpy()
obs2, r, *_ = env.step(a)                                       # action
print("obs", obs.shape, "| logits", tuple(logits.shape), "| gates", tuple(gate_logit.shape), "| reward", r.round(2))
# CTDE check: changing a NON-neighbour's observation must not change agent 0's action distribution
nbrs0 = set(env.edge_index[0][env.edge_index[1] == 0].tolist())
far = [j for j in range(env.n_agents) if j not in nbrs0 | {0}][0]
o2 = o.clone(); o2[0, far] += 5.0
l2, _ = tr._actor_forward(tr.actor, o2, mask, ea)
assert torch.allclose(logits[0, 0], l2[0, 0]), "agent 0 must only depend on its 1-hop neighbourhood"
print(f"decentralisation check passed: agent 0 is unaffected by non-neighbour {far}")
""")
code("""
# Graph message passing: attention weights of agent 5 (an edge intersection, intersection_2_3) over its neighbours
ei, alpha = att[0].numpy(), att[1].mean(-1).detach().numpy()
sel = ei[1] == 5
print(pd.DataFrame({"sender": ei[0][sel], "receiver": ei[1][sel], "alpha(head mean)": alpha[sel].round(3)}))
assert abs(alpha[sel].sum() - 1.0) < 1e-5   # attention is a distribution over the neighbourhood (incl. self-loop)
""")
code("""
# Strategic best response + Nash equilibrium on 2x2 games (closed form)
from nashgat.games.matrix_games import prisoners_dilemma, matching_pennies, battle_of_sexes, pure_nash_equilibria, mixed_nash_2x2
C, D = np.array([1., 0.]), np.array([0., 1.])
pd_game = prisoners_dilemma()
print("PD pure NE:", pure_nash_equilibria(pd_game), "| NashConv(C,C) =", pd_game.nash_conv(C, C), "| NashConv(D,D) =", pd_game.nash_conv(D, D))
x, y = mixed_nash_2x2(matching_pennies()); print("Matching pennies mixed NE:", x, y, "NashConv:", matching_pennies().nash_conv(x, y))
x, y = mixed_nash_2x2(battle_of_sexes()); print("Battle of sexes mixed NE:", x.round(3), y.round(3))
assert pd_game.nash_conv(C, C) == 4.0 and abs(matching_pennies().nash_conv(x * 0 + .5, y * 0 + .5)) < 1e-12
""")
code("""
# Nash-aware optimisation: Prop. 4 checked numerically (gap semi-gradient == reward mixing)
from nashgat.games.polymatrix import networked_prisoners_dilemma, grid_anti_coordination, train_softmax_profile
g = networked_prisoners_dilemma(2, 2)
a_ = train_softmax_profile(g, "welfare_gap", lam=0.7, steps=200, seed=3)
b_ = train_softmax_profile(g, "welfare_mix", lam=0.7, steps=200, seed=3)
print("max |x_gap - x_mix| =", np.abs(a_["x"] - b_["x"]).max())
assert np.allclose(a_["x"], b_["x"], atol=1e-10)
""")
code("""
# Adaptive communication: gates switch off a sender's out-edges at the next step; failures drop links at random
from nashgat.graph import DynamicGraphBuilder
gb = DynamicGraphBuilder(env.edge_index, env.n_agents, gated=True, fail_prob=0.0)
gb.update(np.array([1, 0] * 6))
m = gb.active_mask()
print("active messages:", int(m.sum()), "of", m.size, "| per-agent sends:", gb.comm_cost(m).astype(int))
assert gb.comm_cost(m)[1::2].sum() == 0
""")

# --------------------------------------------------------------------------- unit tests
md("### Part 5b — Unit tests (asserts) on the written package")
code("""
from nashgat.graph import batch_graphs
from nashgat.stats import holm, mean_ci
# simulator: conservation of vehicles and storage limits under random control
env_t = TrafficMAEnv(replace(default_env_config(DATA_ROOT, "jinan", horizon=600), backend="queuesim"))
env_t.reset(); rng = np.random.default_rng(0)
while True:
    _, r, _, tr_, info = env_t.step(rng.integers(0, env_t.n_actions, env_t.n_agents))
    s = env_t.sim
    assert s.next_dep == int((s.finish[:s.next_dep] >= 0).sum()) + int(s.count.sum()) + s.metrics()["entry_backlog"]
    assert (s.count <= s.cap).all() and (r <= 0).all()
    if tr_: break
# graph batching offsets
out, ea_ = batch_graphs(torch.tensor([[0, 1], [1, 0]]), 2, torch.tensor([[True, False], [True, True]]), torch.ones(2, 2, 3))
assert out.tolist() == [[0, 2, 3], [1, 3, 2]]
# NashConv of networked PD profiles
eye = np.eye(2); gpd = networked_prisoners_dilemma(2, 3)
assert gpd.pure_nash_equilibria() == [(1,) * 6] and gpd.nash_conv(eye[[1] * 6]) == 0
# every method performs one update
for mth in ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat", "nashgat_no_attention"]:
    t_ = MAPPOTrainer(TrafficMAEnv(replace(default_env_config(DATA_ROOT, "jinan", horizon=200), backend="queuesim")), make_config(mth), seed=0)
    h_ = t_.train(1)[-1]; assert np.isfinite(h_["loss_v"]) and h_["loss_gap"] >= 0
assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06] or np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
print("all unit tests passed")
""")

# --------------------------------------------------------------------------- part 6
md("""
## Part 6 — Experiments
Every method uses **the same budget**: the same episodes, horizon, evaluation episodes and best-response budget. The hyper-parameters live in `AlgoConfig` and are saved with each run (`config.json`). Shared settings: hidden 64, 4 heads, actor learning rate 5e-4, critic learning rate 1e-3, γ = 0.99, GAE λ = 0.95, clip 0.2, 4 epochs × 4 minibatches, entropy 0.01. The `nashgat` default is λ = 0.5, μ = 0.05.
""")
code("""
from nashgat.algos.mappo import PRESETS, AlgoConfig
from dataclasses import asdict
display(pd.DataFrame({m: PRESETS[m] for m in METHODS + CFG["ablations"]}).T)
(RESULTS / "configs").mkdir(exist_ok=True)
(RESULTS / "configs/experiment_config.json").write_text(json.dumps({"mode": MODE, "cfg": CFG, "backend": BACKEND,
    "defaults": asdict(AlgoConfig()), "presets": PRESETS}, indent=1, default=str))
""")
code("""
from nashgat.experiment import run_single
from nashgat.rule_based import run_rule
torch.set_num_threads(max(1, os.cpu_count() // 2))
TRAFFIC = RESULTS / "traffic"
DRIVE = None
if PERSISTENT:   # Drive was mounted in Part 3 (and only if the mount succeeded)
    DRIVE = Path("/content/drive/MyDrive/nashgat_results"); DRIVE.mkdir(parents=True, exist_ok=True)

def checkpoint_to_drive():
    if DRIVE is not None:
        shutil.copytree(RESULTS, DRIVE / RESULTS.name, dirs_exist_ok=True)

t_start = time.time()
for seed in ([] if REPRODUCE else CFG["seeds"]):   # REPRODUCE_PAPER: nothing is retrained
    for m in METHODS + CFG["ablations"]:
        if (TRAFFIC / m / f"seed{seed}" / "eval.json").exists():
            print("skip (exists)", m, seed); continue
        t0 = time.time()
        r = run_single(m, seed, DATA_ROOT, TRAFFIC, episodes=CFG["episodes"], horizon=CFG["horizon"], backend=BACKEND,
                       eval_episodes=CFG["eval_episodes"], robustness=CFG["robustness"], br_agents=CFG["br_agents"],
                       br_episodes=CFG["br_episodes"], br_eval_episodes=CFG["br_eval_episodes"], device=DEVICE,
                       log_every=max(1, CFG["episodes"] // 4))
        print(f"{m:24s} seed {seed}: ATT {r['eval']['nominal_stochastic']['avg_travel_time']:.1f} s  ({time.time()-t0:.0f}s)")
        checkpoint_to_drive()
print(f"total {time.time()-t_start:.0f}s")
""")
code("""
# non-learning references on the same simulator and scenarios
rows = []
scen = {"nominal": default_env_config(DATA_ROOT, "jinan", horizon=CFG["horizon"]),
        "transfer_hangzhou": default_env_config(DATA_ROOT, "hangzhou", horizon=CFG["horizon"])}
for sname, c in scen.items():
    for pol in ("fixed", "maxpressure"):
        rows.append({"scenario": sname, "controller": pol, **run_rule(TrafficMAEnv(replace(c, backend=BACKEND)), pol)})
rule_df = pd.DataFrame(rows)
if REPRODUCE:
    # keep the released file (it has more scenarios); the recomputed values must match it exactly (deterministic)
    rel = pd.read_csv(RESULTS / "rule_based.csv").set_index(["scenario", "controller"])
    for _, r in rule_df.iterrows():
        paper = rel.loc[(r.scenario, r.controller), "avg_travel_time"]
        print(f"{r.scenario:18s} {r.controller:12s} ATT recomputed {r.avg_travel_time:8.2f} | paper {paper:8.2f}")
        assert abs(r.avg_travel_time - paper) < 1e-6 * max(1, paper), "rule-based result does not match the paper"
    print("rule-based references: exact match with the paper")
else:
    rule_df.to_csv(RESULTS / "rule_based.csv", index=False)
display(rule_df[["scenario", "controller", "avg_travel_time", "avg_waiting_time", "throughput", "avg_queue_per_intersection"]])
""")
code("""
# REPRODUCE_PAPER: independent re-run of every released trained model (nominal Jinan scenario)
#  * greedy evaluation is deterministic  -> must equal the paper's value exactly
#  * stochastic evaluation (the paper's main metric) uses a new random stream -> must agree within sampling noise
from nashgat.algos.mappo import AlgoConfig
if REPRODUCE:
    torch.set_num_threads(1)
    chk = []
    run_dirs = sorted(TRAFFIC.glob("*/seed*"))
    with_ckpt = [d for d in run_dirs if (d / "model.pt").exists()]
    print(f"released runs: {len(run_dirs)}; with a trained checkpoint (model.pt): {len(with_ckpt)}")
    if not with_ckpt:
        print("The checkpoints of the submitted runs were not released (*.pt are git-ignored), so the trained models "
              "cannot be re-evaluated here. The released logs/evaluations are still regenerated into tables below, and "
              "the rule-based references above are re-simulated. Retrained models (FULL_EXPERIMENT, REVISION) save checkpoints.")
    for d in with_ckpt:
        c_, ev_ = json.loads((d / "config.json").read_text()), json.loads((d / "eval.json").read_text())
        seed_ = int(d.name[4:])
        env_c = TrafficMAEnv(replace(default_env_config(DATA_ROOT, "jinan", "real", horizon=CFG["horizon"], seed=seed_), backend=BACKEND))
        tr_c = MAPPOTrainer(env_c, AlgoConfig(**c_["algo"]), seed=seed_); tr_c.load(d / "model.pt")
        set_seed(seed_); g_ = tr_c.evaluate(1, greedy=True)
        set_seed(seed_); s_ = tr_c.evaluate(CFG["eval_episodes"])
        chk.append({"run": d.parent.name, "seed": seed_,
                    "greedy_ATT_paper": ev_["nominal_greedy"]["avg_travel_time"], "greedy_ATT_rerun": g_["avg_travel_time"],
                    "stoch_ATT_paper": ev_["nominal_stochastic"]["avg_travel_time"], "stoch_ATT_rerun": s_["avg_travel_time"]})
    chk = pd.DataFrame(chk, columns=["run", "seed", "greedy_ATT_paper", "greedy_ATT_rerun", "stoch_ATT_paper", "stoch_ATT_rerun"])
if REPRODUCE and len(chk):
    chk["greedy_exact"] = np.isclose(chk.greedy_ATT_paper, chk.greedy_ATT_rerun, rtol=1e-6)
    chk["stoch_diff_%"] = 100 * (chk.stoch_ATT_rerun - chk.stoch_ATT_paper) / chk.stoch_ATT_paper
    chk.to_csv(RESULTS / "reproduction_check.csv", index=False)
    display(chk.round(2))
    print(f"greedy evaluations matching the paper exactly: {chk.greedy_exact.sum()} / {len(chk)}")
    print(f"stochastic ATT, re-run vs paper: median |diff| {chk['stoch_diff_%'].abs().median():.2f}%, max {chk['stoch_diff_%'].abs().max():.2f}%")
    if not chk.greedy_exact.all():
        print("NOTE: a non-exact greedy value means a different floating-point platform changed an action somewhere; "
              "check the size of the difference.")
""")
code("""
# exact graphical-game study (closed-form exploitability; independent of the simulator)
if REPRODUCE:
    # released profiles (scripts/run_graphical_games.py); Prop. 4 was re-checked numerically in Part 4
    gg = pd.read_csv(RESULTS / "graphical_games/final_profiles.csv")
else:
    gg_rows = []
    for gname, gm in {"npd_3x4": networked_prisoners_dilemma(3, 4), "anticoord_3x4": grid_anti_coordination(3, 4)}.items():
        for obj, lam in [("independent", 0.), ("welfare", 0.)] + [(o, l) for o in ("welfare_gap", "welfare_mix", "welfare_fullgap") for l in (0.25, 1.0, 4.0)]:
            for s in range(CFG["gg_seeds"]):
                res = train_softmax_profile(gm, obj, lam=lam, steps=CFG["gg_steps"], seed=s, init_scale=1.0)
                gg_rows.append({"game": gname, "objective": obj, "lambda": lam, "seed": s, "welfare": res["welfare"],
                                "nash_conv": res["nash_conv"], "p_action0_mean": float(res["x"][:, 0].mean())})
    (RESULTS / "graphical_games").mkdir(exist_ok=True)
    gg = pd.DataFrame(gg_rows); gg.to_csv(RESULTS / "graphical_games/final_profiles.csv", index=False)
display(gg.groupby(["game", "objective", "lambda"])[["welfare", "nash_conv"]].mean().round(3))
""")

# --------------------------------------------------------------------------- part 7
md("""
## Part 7 — Visualisations
Every figure is generated from the CSV/JSON files written above. The figures are training curves (team return, ATT, exploitability gap), congestion bars with per-seed points, welfare against measured exploitability, communication against congestion, robustness, ablations, best-response gains, learned attention on the real Jinan geometry, and the graphical-game frontier.
""")
code("""
from nashgat import report
FIGS = RESULTS / "figures"
report.configure(RESULTS, FIGS, DATA_ROOT)
report.main()
from IPython.display import Image, display as _d
for f in ["training_curves", "congestion_comparison", "tradeoffs", "best_response_gains", "robustness", "ablations",
          "attention_graph", "graphical_games_frontier"]:
    p = FIGS / f"{f}.png"
    if p.exists():
        print(f); _d(Image(filename=str(p), width=900))
""")
code("""
# REPRODUCE_PAPER: the tables regenerated in this session must equal the released (paper) tables
if REPRODUCE:
    for t in ["summary_all_methods.csv", "stat_tests_nashgat_vs_baselines.csv", "robustness.csv"]:
        new, old = pd.read_csv(RESULTS / "tables" / t), pd.read_csv(RELEASED / "results/tables" / t)
        num = [c for c in old.select_dtypes("number").columns if c in new]
        assert new.shape == old.shape and np.allclose(new[num].to_numpy(float), old[num].to_numpy(float), equal_nan=True, rtol=1e-9), t
        print(f"{t:40s} identical to the released table ({len(old)} rows)")
    S_ = pd.read_csv(RESULTS / "tables/summary_all_methods.csv")
    print("\\nPaper main table (QueueSim, Jinan 3x4, 5 seeds, stochastic evaluation):")
    display(S_[S_.method.isin(METHODS)][["name", "n", "avg_travel_time_mean", "avg_travel_time_ci_lo", "avg_travel_time_ci_hi",
                                         "nash_conv_sampled_mean", "comm_per_agent_step_mean"]].round(2))
""")
code("""
# agent communication graph actually used by NashGAT over one evaluation episode (message frequency per edge)
import matplotlib.pyplot as plt, networkx as nx
from nashgat.algos.mappo import MAPPOTrainer
cks = sorted(TRAFFIC.glob("nashgat/seed*/model.pt"))
if not cks:
    print("no NashGAT checkpoint available in this session (released runs ship without *.pt): figure skipped")
else:
    env_v = TrafficMAEnv(replace(default_env_config(DATA_ROOT, "jinan", horizon=CFG["horizon"]), backend=BACKEND))
    trv = MAPPOTrainer(env_v, make_config("nashgat"), seed=0); trv.load(cks[0])
    b = trv.rollout()
    freq = b["mask"].mean(0)
    raw = json.loads((DATA_ROOT / "data/raw/colight/data/Jinan/3_4/roadnet_3_4.json").read_text())
    xy = {it["id"]: (it["point"]["x"], it["point"]["y"]) for it in raw["intersections"]}
    pos = {k: xy[a] for k, a in enumerate(env_v.agents)}
    G = nx.DiGraph(); G.add_nodes_from(pos)
    for (s_, d_), f_ in zip(env_v.edge_index.T, freq): G.add_edge(int(s_), int(d_), f=float(f_))
    fig, ax = plt.subplots(figsize=(5, 4))
    nx.draw_networkx(G, pos, ax=ax, node_color="#e87ba4", node_size=300, font_size=7, width=[0.3 + 4 * G[u][v]["f"] for u, v in G.edges],
                     edge_color="#2a78d6", connectionstyle="arc3,rad=0.15")
    ax.set_title(f"Message frequency per directed edge (mean {freq.mean():.2f}; one episode, {cks[0].parent.name})", fontsize=9); ax.set_axis_off()
    fig.savefig(FIGS / "communication_graph.png", dpi=200, bbox_inches="tight"); plt.show()
""")

# --------------------------------------------------------------------------- part 8
md("""
## Part 8 — Scientific analysis (computed automatically)
The interpretation below is **generated from the numbers in this run**. In `FAST_DEMO` mode (1 seed, a handful of episodes) no statistical claim is warranted, and the code says so.
""")
code("""
S = pd.read_csv(RESULTS / "tables/summary_all_methods.csv")
cols = ["name", "n", "avg_travel_time_mean", "avg_travel_time_ci_lo", "avg_travel_time_ci_hi", "avg_waiting_time_mean",
        "throughput_mean", "J_sum_mean", "nash_conv_sampled_mean", "comm_per_agent_step_mean", "train_time_s_mean"]
display(S[[c for c in cols if c in S]].round(2))
st_path = RESULTS / "tables/stat_tests_nashgat_vs_baselines.csv"
ST = pd.read_csv(st_path) if st_path.exists() else pd.DataFrame()
if len(ST): display(ST.round(4))
""")
code("""
def interpret(S, ST, n_seeds):
    out = []
    main = S[S.method.isin(METHODS)].set_index("method")
    best = main.avg_travel_time_mean.idxmin()
    out.append(f"Lowest mean ATT: {main.loc[best, 'name']} ({main.loc[best, 'avg_travel_time_mean']:.1f} s, n={int(main.loc[best, 'n'])}).")
    if "nashgat" in main.index:
        for m in main.index:
            if m == "nashgat": continue
            rel = (main.loc["nashgat", "avg_travel_time_mean"] - main.loc[m, "avg_travel_time_mean"]) / main.loc[m, "avg_travel_time_mean"] * 100
            out.append(f"NashGAT vs {main.loc[m, 'name']}: ATT {rel:+.1f}% (negative = NashGAT better).")
    if "nash_conv_sampled_mean" in main:
        nc = main.nash_conv_sampled_mean.dropna()
        if len(nc): out.append("Sampled BR NashConv (lower = less exploitable): " + ", ".join(f"{main.loc[k, 'name']} {v:.2f}" for k, v in nc.items()) + ".")
    if "comm_per_agent_step_mean" in main:
        out.append("Messages/agent/step: " + ", ".join(f"{main.loc[k, 'name']} {v:.2f}" for k, v in main.comm_per_agent_step_mean.items()) + ".")
    if n_seeds < 3:
        out.append(f"CAUTION: only {n_seeds} seed(s) per method; no significance test is meaningful. Differences above are anecdotal.")
    elif len(ST):
        sig = ST[ST.p_welch_holm < 0.05]
        out.append(f"{len(sig)} of {len(ST)} NashGAT-vs-baseline comparisons are significant at 0.05 after Holm correction (Welch t-test).")
        for _, r in sig.iterrows():
            out.append(f"  - {r.metric} vs {r.vs}: {r['rel_change_%']:+.1f}% ({'better' if r.ref_better else 'worse'}), p_Holm={r.p_welch_holm:.3g}")
    return "\\n".join(out)

analysis = interpret(S, ST, len(CFG["seeds"]))
print(analysis)
(RESULTS / "analysis.txt").write_text(analysis)
""")

# --------------------------------------------------------------------------- part 9
md("""
## Part 9 — Research paper export
This part writes the verified BibTeX, the configuration files and an IEEE-style LaTeX draft whose result tables are filled from this run's CSV files. Every interpretive sentence in the draft is marked for author revision. The repository's full manuscript is in `paper/manuscript.tex`.
""")
BIB = read_bib()
code("%%writefile references.bib\n" + BIB)
code(r'''
shutil.copy("references.bib", RESULTS / "references.bib")
main_tab = S[S.method.isin(METHODS)]
def fmt(r, c):
    m, lo, hi = r.get(c + "_mean"), r.get(c + "_ci_lo"), r.get(c + "_ci_hi")
    if pd.isna(m): return "--"
    return f"{m:.1f}" if pd.isna(lo) else f"{m:.1f} [{lo:.1f}, {hi:.1f}]"
rows_tex = "\n".join(f"{r['name']} & {fmt(r, 'avg_travel_time')} & {fmt(r, 'avg_waiting_time')} & {fmt(r, 'throughput')} & "
                     f"{fmt(r, 'nash_conv_sampled')} & {fmt(r, 'comm_per_agent_step')} \\\\" for _, r in main_tab.iterrows())
tex = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage{{amsmath,amssymb,graphicx,booktabs}}
\begin{{document}}
\title{{Exploitability-Aware Graph-Attention MARL for Traffic-Signal Control: Draft generated from run ({MODE}, backend={BACKEND})}}
\author{{Badr El Khalyly and Zouhair Ibn Batouta}}
\maketitle
\begin{{abstract}}
AUTHOR: write from the analysis below. Auto-generated facts: {len(CFG['seeds'])} seed(s), {CFG['episodes']} episodes, horizon {CFG['horizon']} s, simulator {BACKEND}.
\end{{abstract}}
\section{{Results}}
\begin{{table}}[t]\centering\caption{{Nominal Jinan 3$\times$4 results (mean [95\% CI] over seeds; simulator: {BACKEND}).}}
\resizebox{{\columnwidth}}{{!}}{{\begin{{tabular}}{{lccccc}}\toprule
Method & ATT (s) & Wait (s) & Throughput & BR NashConv & Msgs/agent \\ \midrule
{rows_tex}
\bottomrule\end{{tabular}}}}\end{{table}}
\begin{{figure}}[t]\centering\includegraphics[width=\columnwidth]{{figures/training_curves.pdf}}\caption{{Training curves.}}\end{{figure}}
\noindent Auto-generated analysis (verify before use): \begin{{verbatim}}
{analysis}
\end{{verbatim}}
\bibliographystyle{{IEEEtran}}\nocite{{wei2019colight,yu2022mappo,velickovic2018gat,zhang2019cityflow}}\bibliography{{references}}
\end{{document}}
"""
(RESULTS / "manuscript_draft.tex").write_text(tex, encoding="utf-8")
print("wrote", RESULTS / "manuscript_draft.tex")
''')
code("""
# bundle every artefact (figures, CSV tables, configs, checkpoints, BibTeX, LaTeX draft) and download
archive = shutil.make_archive(str(RESULTS.parent / "nashgat_results"), "zip", RESULTS)
print("archive:", archive, f"({Path(archive).stat().st_size / 1e6:.1f} MB)")
checkpoint_to_drive()
if IN_COLAB:
    from google.colab import files
    files.download(archive)
""")
# --------------------------------------------------------------------------- part 10 (major revision)
md("""
## Part 10 — Major revision campaigns (`MODE = "REVISION"`)
Manuscript mathematics-4691211. This part runs **only in `REVISION` mode** and never modifies the results of Parts 6–9.

* **Provenance.** The campaigns do **not** run the code written by the `%%writefile` cells above. They run from a `git` checkout of one immutable commit of `REPO_URL`: `REPO_COMMIT` if set, otherwise the head of `REPO_REF`, resolved to its SHA once and printed. The checkout must be clean, and every campaign manifest records the commit. `scripts/revision/import_colab_results.py` refuses results whose commit is unknown to the repository, whose code fingerprint does not match that commit, or that come from a modified checkout.
* **Selective execution.** The campaigns listed in `REVISION_CAMPAIGNS` are run, in that order. A job is complete only when its marker `markers/<job>.json` exists. The runner writes the marker atomically after the job succeeded and produced its output. Interrupted jobs are resumed (training from `training_state.pt`; the 12-agent best response at the next agent). Completed jobs are never repeated.
* **Storage.** With `USE_DRIVE = True`, results go to `DRIVE_DIR` and survive disconnections. Without Drive, they go to `LOCAL_DIR`, which is lost when the runtime is recycled. Every session therefore ends with a ZIP export (`EXPORT_ZIP`), which is downloaded automatically. Uploading that ZIP and setting `RESTORE_ZIP` resumes the campaigns in a later session. `light` campaigns (≤ about 1 h) may run on local storage. `long` campaigns require working Google Drive storage (`USE_DRIVE = True`; the notebook stops if Drive cannot be mounted and written). The environment check and the complete CityFlow compilation log of the session are written to `session_logs/` and included in the ZIP.
* **Classes.** `gated` campaigns (confirmatory c04/c06 and exploratory c05, c07–c11) run only if two conditions hold:
  1. the commit contains `revision/PROTOCOL_FROZEN.json` matching `revision/EXPERIMENTAL_PROTOCOL.md` (frozen v1.1: v1.0 after the c02/c03 analysis, plus the reviewer-coverage additions);
  2. the **technical gate** passed at the same commit, in the same results directory: `c02_determinism` (deterministic CityFlow build) and `c02_pilot` (bit-identical repeat and resume).

  Put the gate campaigns first in `REVISION_CAMPAIGNS`. If they fail, the gated campaigns are refused with an explicit message.
  **Current instruction:** run only the four technical/diagnostic campaigns (`c02_determinism`, `c02_pilot`, `c02_scaling_repeat`, `c03b_spillback`) and send the ZIP back. `c04_cityflow_main` is added only after these results have been reviewed, even if the code gate passes.
* **CityFlow build.** REVISION mode installs the `deterministic-v1` build. Without the patch, CityFlow breaks ties between vehicles entering a lane by memory address, which made a resumed run diverge (`revision/ANALYSIS_C02_C03.md` §1). Every run records the build, and runs of different builds are never combined.
* **Integrity.** Each code commit gets its own results directory (`.../commit_<sha12>`). A job is skipped only if its marker, output hash, commit and command all match and, for a `DONE.json` output, every artefact it lists still exists with its recorded SHA-256; a job whose output is missing, truncated or corrupted is never marked complete and its dependants are blocked; a checkpoint is restored only if its hash and identity match; a ZIP is restored only if it was produced by the same commit. Any mismatch stops with an explicit message instead of mixing results.
* **Use a CPU runtime**, High-RAM, Colab runtime version 2026.07 (Python 3.12.13), which is the validated environment. Cell 3.0 checks the Python version before anything is installed and stops with instructions if it is not 3.12.x. Training is simulator-bound.

| Campaign | Class | What it establishes | Expected cost (8 vCPUs) |
|---|---|---|---|
| `c02_scaling` | light | throughput with 1/2/4/8 concurrent CityFlow processes (**done** at 8035f7e) | ≈ 5 min |
| `c02_scaling_repeat` | light | 1/2/4/6/8 processes × 4 episodes × 3 repeats, random order; steady-state and end-to-end throughput | ≈ 25–40 min |
| `c02_determinism` | light | **technical gate**: builds the stock CityFlow privately (complete compilation log kept) and replays open-loop episodes with the stock and the installed `deterministic-v1` build across processes and heap layouts, comparing the vehicle-level state at every decision; also reports the patch's impact on aggregate metrics (3 open-loop seeds; the c03 FixedTime/MaxPressure runs repeated with the patched build) | ≈ 30–45 min |
| `c02_pilot` | light | **technical gate**: CityFlow training, two independent runs and an interrupted/resumed run must be bit-identical (6 episodes), evaluation suite, 12-agent best response, markers, export/restore | ≈ 20–35 min |
| `c03_simulator_validation` | light | harmonised-metric validation, FixedTime/MaxPressure on 6 demands in both simulators, frozen QueueSim-trained policies evaluated in both simulators (**done** at 8035f7e) | ≈ 30–60 min |
| `c03b_spillback` | light | spill-back diagnostics: road- and lane-level blocking, blocked discharge, entry backlog split into storage-blocked / rate-limited | ≈ 10–20 min |
| `c04_cityflow_main` | long, gated | confirmatory CityFlow comparison (5 methods + 2 reward-mixing controls × 10 seeds) | see `revision/COMPUTATIONAL_BUDGET.md` |
| `c06_full_br` | long, gated | 12-agent best response of every c04 model | see the budget |
| `c05_reward_mixing`, `c07_br_sensitivity`, `c08_ablations`, `c09_conflict`, `c10_communication`, `c11_scalability` | long, gated | exploratory mechanism, best-response budget, ablation, conflict, communication and scalability studies | see the budget (≈ 510 CPU-h remaining, ≈ 128–207 h at 8 processes) |
| `c12_operating_regimes` | long, derived | **exploratory, evaluation only**: the frozen c04 policies of NashGAT-MARL, IPPO, MAPPO, Mix-MAPPO and Mix-GAT-MAPPO (10 seeds) and MaxPressure/FixedTime under observation noise (E1), controller failures (E3), heavy and directional demand (E4); 153 jobs, 10,400 episodes (`revision/C12_PREREGISTRATION.md`) | ≈ 28 process-h, ≈ 3.5–5 h |

**`c12_operating_regimes` (derived campaign).** It runs at a commit later than the one that trained the policies (128ae4c), so it reads them from that commit's results directory next to its own: `DRIVE_DIR/commit_128ae4c022a4/c04_cityflow_main/runs`. It therefore needs `USE_DRIVE = True` and the same `DRIVE_DIR` as c04. Before anything runs, the campaign checks four things:
1. the frozen protocol is unchanged;
2. the pre-registration is the pinned one;
3. `c02_determinism` and `c02_pilot` passed at 128ae4c in that directory;
4. for every job, before its policy is loaded, the following match `revision/C12_SOURCE_MANIFEST.json`: the `nashgat` package (file by file), the Jinan data, the CityFlow module, and the run's commit, `model.pt` and `config.json`.

Its results go to the new commit's own directory, and nothing is written under the 128ae4c directory. Run it only after `c07_br_sensitivity` has finished.
""")
code("""
# ---- 10.1 fetch the code to run: one immutable commit, verified
import re
SRC = WORK / "repo"
def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd or SRC, check=True, capture_output=True, text=True).stdout.strip()
if MODE == "REVISION":
    if not (SRC / ".git").exists():
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", REPO_URL, str(SRC)], check=True)
    git("fetch", "-q", "origin", f"+refs/heads/{REPO_REF}:refs/remotes/origin/{REPO_REF}")
    COMMIT = REPO_COMMIT.strip() or git("rev-parse", f"origin/{REPO_REF}")
    if not re.fullmatch(r"[0-9a-f]{40}", COMMIT):
        raise ValueError("REPO_COMMIT must be a full 40-character SHA, got " + repr(COMMIT))
    git("checkout", "-q", "--detach", COMMIT)
    assert git("rev-parse", "HEAD") == COMMIT, "checkout does not match the requested commit"
    assert git("status", "--porcelain", "--untracked-files=no") == "", "the checkout has modified tracked files"
    on_branch = subprocess.run(["git", "merge-base", "--is-ancestor", COMMIT, f"origin/{REPO_REF}"], cwd=SRC).returncode == 0
    print("code commit:", COMMIT, "|", git("log", "-1", "--format=%cd %s", "--date=iso"))
    print("commit is on", REPO_REF + ":", on_branch)
    # the repository scripts read the benchmark data under their own root
    if not (SRC / "data/raw/colight").exists():
        (SRC / "data/raw").mkdir(parents=True, exist_ok=True)
        os.symlink(DATA_DIR, SRC / "data/raw/colight")
    os.environ.update(NASHGAT_REPO_REF=REPO_REF, NASHGAT_EXPECTED_COMMIT=COMMIT)
    # one results directory per code commit: results of different commits can never be mixed
    if not REVISION_ROOT.name.startswith("commit_"):
        REVISION_ROOT = REVISION_ROOT / f"commit_{COMMIT[:12]}"
    REVISION_ROOT.mkdir(parents=True, exist_ok=True)
    print("results directory:", REVISION_ROOT)
else:
    print("Part 10 runs only with MODE = 'REVISION' (current mode:", MODE + ")")
""")
code("""
# ---- 10.2 storage policy, optional restore, campaign table
if MODE == "REVISION":
    sys.path.insert(0, str(SRC / "scripts/revision"))
    import importlib, run_campaign as RC
    importlib.reload(RC)
    unknown = [c for c in REVISION_CAMPAIGNS if c not in RC.CAMPAIGNS]
    if unknown:
        raise ValueError(f"unknown campaigns {unknown}; available: {list(RC.CAMPAIGNS)}")
    long_ = [c for c in REVISION_CAMPAIGNS if RC.CAMPAIGNS[c][0] == "long"]
    if long_ and not PERSISTENT:
        raise RuntimeError(f"{long_} are long campaigns: they need working persistent storage (USE_DRIVE = True). "
                           "Checkpoints would otherwise be lost with the runtime. Nothing was run.")
    if RESTORE_ZIP:
        subprocess.run([sys.executable, "scripts/revision/export_results.py", "restore", RESTORE_ZIP,
                        "--root", str(REVISION_ROOT)], cwd=SRC, check=True)
    subprocess.run([sys.executable, "scripts/revision/run_campaign.py", "--list", "--root", str(REVISION_ROOT)],
                   cwd=SRC, check=True)
""")
code("""
# ---- 10.3 run the selected campaigns (one process per job, one torch thread each)
CAMPAIGN_RC = {}
if MODE == "REVISION":
    for camp in REVISION_CAMPAIGNS:
        cmd = [sys.executable, "scripts/revision/run_campaign.py", camp, "--root", str(REVISION_ROOT)]
        if REVISION_WORKERS:
            cmd += ["--workers", str(REVISION_WORKERS)]
        print(">>", " ".join(cmd), flush=True)
        CAMPAIGN_RC[camp] = subprocess.run(cmd, cwd=SRC).returncode
        st = REVISION_ROOT / camp / "CAMPAIGN_STATUS.json"
        print(f"campaign {camp}:", json.loads(st.read_text())["counts"] if st.exists() else "not run",
              "" if CAMPAIGN_RC[camp] == 0 else f"-> INCOMPLETE (logs in {REVISION_ROOT / camp / 'logs'})", flush=True)
""")
code("""
# ---- 10.4 summaries (read from the files just written; nothing typed by hand)
if MODE == "REVISION":
    R = REVISION_ROOT
    p = R / "c02_scaling/scaling.json"
    if p.exists():
        sc = json.loads(p.read_text())
        print("parallel scaling:", sc["cpu_count"], "vCPUs,", sc["cpu_model"], "| recommended REVISION_WORKERS =", sc.get("recommended_workers"))
        display(pd.DataFrame(sc["levels"]).round(3))
    p = R / "c02_scaling_repeat/scaling_repeat.json"
    if p.exists():
        sc = json.loads(p.read_text())
        print("repeated scaling (medians over repeats) | recommended REVISION_WORKERS =", sc.get("recommended_workers"))
        display(pd.DataFrame(sc["levels"]).round(3))
    p = R / "c02_determinism/determinism_probe.json"
    if p.exists():
        dp = json.loads(p.read_text())
        print("DETERMINISM PROBE (technical gate):", "PASSED" if not dp["failures"] else "FAILED", dp["failures"])
        display(pd.DataFrame([{"build": b, **t, "trajectory": k} for b, v in dp["builds"].items()
                              for k, t in v["trajectories"].items()]))
        print("aggregate impact (open loop):", json.dumps({k: v for k, v in dp.get("aggregate_impact", {}).items()
                                                          if k != "rows"}, indent=1))
        print("probe limits:", *dp.get("limits", []), sep="\\n - ")
    p = R / "c02_determinism/patch_impact.json"
    if p.exists():
        pi = json.loads(p.read_text())
        print("deterministic-v1 vs stock on the c03 rule runs:", {k: v for k, v in pi.items() if k not in ("rows", "open_loop_probe")})
        display(pd.DataFrame(pi["rows"])[["backend", "demand", "controller", "avg_travel_time_stock",
                                          "avg_travel_time_patched", "avg_travel_time_diff", "n_completed_diff"]].round(3))
    p = R / "c02_pilot/resume/resume_report.json"
    if p.exists():
        rr = json.loads(p.read_text())
        print("resume / repeat checks:", rr["checks"], {k: v for k, v in rr.items() if k.startswith("first_divergence")})
    p = R / "c03b_spillback/spillback.json"
    if p.exists():
        display(pd.DataFrame(json.loads(p.read_text())["rows"]).round(4))
    p = R / "c02_pilot/pilot_report.json"
    if p.exists():
        pr = json.loads(p.read_text())
        print("PILOT (technical validation only):", "PASSED" if pr["passed"] else "FAILED", pr["failures"])
        display(pd.DataFrame([{**{k: v for k, v in r.items() if k != "br_cost"}, **r["br_cost"]} for r in pr["runs"]]).round(3))
    p = R / "c03_simulator_validation/validate_metrics.json"
    if p.exists():
        vm = json.loads(p.read_text())
        print("metric validation failures:", vm["failures"] or "none")
    p = R / "c03_simulator_validation/rules.json"
    if p.exists():
        display(pd.DataFrame(json.loads(p.read_text())["rows"])[
            ["backend", "demand", "controller", "avg_travel_time", "delay_completed", "avg_wait_all", "n_completed",
             "n_in_network", "n_entry_backlog", "spillback_frac", "conservation_ok"]].round(2))
    p = R / "c03_simulator_validation/summary.json"
    if p.exists():
        print("ranking agreement across simulators:", json.dumps(json.loads(p.read_text())["ranking"], indent=1))
    p = R / "c00_cityflow_smoke/cityflow_smoke.json"
    if p.exists():
        display(pd.DataFrame(json.loads(p.read_text())["runs"])[["backend", "controller", "avg_travel_time", "throughput",
                                                                 "total_queue", "wall_s"]].round(2))
    p = R / "c12_operating_regimes/CAMPAIGN_STATUS.json"
    if p.exists():  # progress and raw per-condition means only; the pre-registered analysis is analyse_c12.py
        print("c12_operating_regimes (EXPLORATORY):", json.loads(p.read_text())["counts"])
        _rows = []
        for f in sorted((R / "c12_operating_regimes").glob("*/seed*/E*/results.json")):
            for c, rec in json.loads(f.read_text())["conditions"].items():
                _rows.append({"method": f.parts[-4], "condition": c,
                              "ATT": float(np.mean([e["avg_travel_time"] for e in rec["episodes"]]))})
        for f in sorted((R / "c12_operating_regimes/rules").glob("E*/results.json")):
            for c, rec in json.loads(f.read_text())["conditions"].items():
                for pol in rec["episodes"][0]:
                    _rows.append({"method": pol, "condition": c,
                                  "ATT": float(np.mean([e[pol]["avg_travel_time"] for e in rec["episodes"]]))})
        if _rows:
            display(pd.DataFrame(_rows).pivot_table(index="condition", columns="method", values="ATT").round(1))
    rd = R / "c01_reproduction_seed0"
    if any(rd.glob("*/seed0/eval.json")):
        subprocess.run([sys.executable, "scripts/revision/compare_reproduction.py", str(rd), "--orig", str(RESULTS / "traffic"),
                        "--out", str(rd / "comparison.csv")], cwd=SRC, check=True)
""")
code("""
# ---- 10.5 export: one ZIP with every selected campaign (manifests verified first), downloaded automatically
if MODE == "REVISION" and EXPORT_ZIP:
    ran = [c for c in REVISION_CAMPAIGNS if (REVISION_ROOT / c / "MANIFEST.json").exists()]
    if ran:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        ZIP = Path("/content" if IN_COLAB else str(WORK)) / f"NashGAT_revision_{COMMIT[:10]}_{stamp}.zip"
        (SESSION_LOGS / "campaign_return_codes.json").write_text(json.dumps(CAMPAIGN_RC, indent=1))
        cmd = [sys.executable, "scripts/revision/export_results.py", "export", "--root", str(REVISION_ROOT),
               "--campaigns", *ran, "--out", str(ZIP), "--session-dir", str(SESSION_LOGS)] + \
              ([] if EXPORT_CHECKPOINTS else ["--no-checkpoints"])
        subprocess.run(cmd, cwd=SRC, check=True)
        if PERSISTENT:
            shutil.copy2(ZIP, REVISION_ROOT / ZIP.name)
            shutil.copytree(SESSION_LOGS, REVISION_ROOT / "session_logs", dirs_exist_ok=True)
        if IN_COLAB:
            from google.colab import files
            files.download(str(ZIP))
    else:
        print("nothing to export")
""")
md("""
**Bringing results back for analysis.** Download the ZIP written by the cell above (it is also copied to `DRIVE_DIR` when Drive is used). Then, in the repository, run:
```
git fetch origin
python scripts/revision/import_colab_results.py NashGAT_revision_<commit>_<time>.zip --no-checkpoints
```
For each campaign, the import verifies the SHA-256 of every file, the producing commit and its code fingerprint, a clean checkout, and the execution logs. It then copies the files to `results/revision/colab/commit_<sha10>/<campaign>/` (one directory per producing commit). To **resume** an interrupted campaign without Drive, upload the same ZIP (with checkpoints) to `/content` in a new session, set `RESTORE_ZIP = "/content/<name>.zip"`, and run the notebook again.
""")

md("""
### Cells needing Colab-only resources
* The CityFlow build cell needs Linux, cmake and a C++ compiler. Outside Colab it reports that CityFlow is unavailable and falls back to **QueueSim**.
* Google Drive mounting (`USE_DRIVE=True`) and `files.download` exist only in Colab. Elsewhere they are skipped.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"},
               # CPU runtime: measured simulator-bound training with 1e4-parameter networks (no GPU speed-up)
               "colab": {"provenance": [], "name": "NashGAT_MARL_Research.ipynb"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.validate(nb)
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
