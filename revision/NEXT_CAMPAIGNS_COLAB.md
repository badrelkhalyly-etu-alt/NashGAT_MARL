# Next Colab campaigns: c09 only (updated 2026-12-07; complete configuration in Section 2; nothing run)

**Status.**
- **Completed and audited at commit 128ae4c:** c04–c08, c10 and c11.
- **Completed and audited at commit f8a7a5d:** c12_operating_regimes (153/153 jobs, 2026-12-07; `SCIENTIFIC_AUDIT.md` §P). Its first attempt stopped at the Jinan data check (line endings, §P2) before loading any policy; the second ran in full.
- **Reviewer comments:** all 39 are resolved (`REVIEWER_TRACEABILITY_MATRIX.csv`).
- **Remaining campaign:** c09 only (exploratory, frozen protocol §9; demand-stress training, a complement to R2-23). It is not needed to answer a comment.
- **Authorisation:** nothing below may be run without the author's authorisation. **The author pushes the branch.**

c11 and c12 are done (`SCIENTIFIC_AUDIT.md` §O, §P). Section 1 (c12) and the c11 appendix are kept for the record.

## 1. c12_operating_regimes — configuration used (done 2026-12-07)

### 1.1 Commit to use

```
REPO_COMMIT = "f8a7a5dd2149ccb17baed82a0c06ae218d0ecd65"
```

**Why this commit.**
- f8a7a5d is the commit that imported c05/c08/c10. It contains, unchanged since 794f11f (the commit that prepared c12; `git diff 794f11f f8a7a5d` on these paths is empty):
  - `scripts/revision/regime_eval.py`, `regimes_design.py`, `run_campaign.py`, `common.py`, `manifest.py`, `export_results.py`, `make_c12_manifest.py` and `analyse_c12.py`;
  - `revision/C12_PREREGISTRATION.md` and `revision/C12_SOURCE_MANIFEST.json`;
  - `revision/EXPERIMENTAL_PROTOCOL.md` and `revision/PROTOCOL_FROZEN.json`;
  - the notebook and the `nashgat` package.
- `git diff 128ae4c f8a7a5d -- nashgat/` is empty.
- The commit that adds c11 (made after f8a7a5d) changes none of these files either, so it would be equivalent. f8a7a5d is pinned because its SHA is fixed now and has been checked.

**Push requirement.**
- Colab clones `REPO_URL` and checks out `REPO_COMMIT`. The notebook clones the full history (`--filter=blob:none`, no depth limit) and fetches `REPO_REF`, so f8a7a5d is available as soon as the branch `major-revision-mathematics-4691211` is pushed with any descendant of it.
- `origin` is currently at 73f4d87, so f8a7a5d is not yet on GitHub.

**Checks after the push** (local, before opening Colab):
```
git fetch origin
git merge-base --is-ancestor f8a7a5dd2149ccb17baed82a0c06ae218d0ecd65 origin/major-revision-mathematics-4691211 && echo OK
git diff --quiet 794f11f f8a7a5d -- scripts/revision/regime_eval.py scripts/revision/regimes_design.py scripts/revision/run_campaign.py scripts/revision/common.py scripts/revision/manifest.py scripts/revision/export_results.py scripts/revision/import_colab_results.py scripts/revision/make_c12_manifest.py scripts/revision/analyse_c12.py scripts/run_traffic.py revision/C12_PREREGISTRATION.md revision/C12_SOURCE_MANIFEST.json revision/EXPERIMENTAL_PROTOCOL.md revision/PROTOCOL_FROZEN.json nashgat notebooks && echo unchanged
```
Both commands must print their message (verified locally for the second on 2026-12-06). Between 794f11f and f8a7a5d, the only changes under `scripts/revision` are two new analysis scripts (`analyse_c07.py`, `analyse_c05_c08_c10.py`) and `build_traceability.py`; c12 uses none of them.

### 1.2 Notebook parameters (first cell; everything else at its default)

```python
MODE = "REVISION"
USE_DRIVE = True
PREFER_CITYFLOW = True
REPO_URL = "https://github.com/badrelkhalyly-etu-alt/NashGAT_MARL.git"
REPO_REF = "major-revision-mathematics-4691211"
REPO_COMMIT = "f8a7a5dd2149ccb17baed82a0c06ae218d0ecd65"
REVISION_CAMPAIGNS = ["c12_operating_regimes"]
REVISION_WORKERS = 8
DRIVE_DIR = "/content/drive/MyDrive/NashGAT_revision"   # the SAME directory as c04-c11: it holds commit_128ae4c022a4/
RESTORE_ZIP = ""
EXPORT_ZIP = True
EXPORT_CHECKPOINTS = True        # c12 writes no checkpoints; the value is irrelevant
REQUIRED_PYTHON = "3.12"
VALIDATED_PYTHON = "3.12.13"
VALIDATED_RUNTIME = "2026.07"
VALIDATED_CITYFLOW_MODULE_SHA256 = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
VALIDATED_CITYFLOW_WHEEL_SHA256 = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"
```

**Runtime.** A CPU runtime with 8 vCPUs, like the previous sessions; no GPU is needed.

**`PYTHONPATH`.** Not needed: `regime_eval.py` adds the repository root itself. Setting it as for c10 is harmless:
```python
import os; os.environ["PYTHONPATH"] = "/content/nashgat_work/repo"
```

**Session.** c12 needs its own session, because its checkout differs from 128ae4c. Do not list another campaign with it.

**Results** go to `DRIVE_DIR/commit_f8a7a5dd2149/c12_operating_regimes/`. Nothing is written under `commit_128ae4c022a4/`.

### 1.3 Provenance of the c04 models

`regime_eval.py` enforces these controls before any policy is loaded. They are fixed by `revision/C12_PREREGISTRATION.md` §7 and `revision/C12_SOURCE_MANIFEST.json`.

| Control | Pinned value | Checked locally on 2026-12-06 |
|---|---|---|
| Frozen protocol | SHA-256 `c66da5b4a55f53ca…` = `PROTOCOL_FROZEN.json` | yes |
| Pre-registration | SHA-256 `458b19e30d7c0f2e402009984f3c7ce8f68755a558e163ac4e0e93a482eb858d` | yes (unchanged since 794f11f) |
| `nashgat` package | 21 files, SHA-256 of each file at 128ae4c (LF-normalised); added or removed files refused | yes (`check_code`) |
| Jinan data | roadnet `93e6dfd1…`, flow `73d19e34…` | yes (`check_environment`) |
| Simulator | `deterministic-v1`, module `a48c3476…` | checked in Colab |
| Source runs | 50 runs `DRIVE_DIR/commit_128ae4c022a4/c04_cityflow_main/runs/<method>/seed<k>` for NashGAT-MARL, IPPO, MAPPO, Mix-MAPPO and Mix-GAT-MAPPO (`regimes_design.METHODS`; GNN-MAPPO and Nash-MAPPO are not evaluated in the reduced variant), seeds 0–9. Each needs a `DONE.json` naming 128ae4c and that build, and `model.pt` and `config.json` with the manifest's SHA-256. | 50/50 consistent with the imported `DONE.json` and `config.json`. The `model.pt` files exist only on Drive and are checked there. |
| Source gate | `c02_determinism` and `c02_pilot` passed at 128ae4c in `DRIVE_DIR/commit_128ae4c022a4/` | yes (imported results) |
| Isolation | nothing written under the 128ae4c directory | by construction |

**Local tests.** `tests/test_c12_regimes.py` has 11 tests and passes; none steps an environment.

**Mismatches.** If any control fails, the job stops with `ProvenanceError` before a policy is loaded. A failure in Colab means the Drive copy differs from the audited one. **Do not bypass it**: report it.

### 1.4 Jobs, cost, interruption

**Jobs.** 153 in all:
- 150 model jobs: 5 methods (NashGAT-MARL, IPPO, MAPPO, Mix-MAPPO, Mix-GAT-MAPPO) × 10 seeds × E1, E3 and E4, ordered E1 → E3 → E4;
- 3 rule jobs: MaxPressure and FixedTime for each experiment.

**Episodes.** 10,000 learned-policy episodes and 400 rule-based episodes.

**Cost.** About 31 process-hours, that is about 4–5 h with 8 workers.

**Interruption.** Each job saves every completed condition, so an interruption loses at most one condition. Re-running the same cell (same `REPO_COMMIT`, same `DRIVE_DIR`) skips every verified condition and job.

**Export.** Use the automatic ZIP. Then import it locally with `import_colab_results.py` and analyse it with `analyse_c12.py`. The analysis refuses to run if the pre-registration changed; its families are P (120 tests) and S (114), each Holm-adjusted.

**Interpretation note** (does not change the pre-registration). c12 evaluates the 250-episode c04 Jinan policies. Its findings therefore concern that budget and that network:
- c05 showed that the team-reward methods change most with budget;
- c11 showed that results on larger networks do not follow from those on Jinan.

## 2. c09_conflict (protocol campaign, gated; exploratory) — complete configuration (2026-12-07)

### 2.1 Parameter cell (replace the whole "experiment mode" cell of the notebook)

```python
# ====== experiment mode ======
MODE = "REVISION"
USE_DRIVE = True
PREFER_CITYFLOW = True
REPO_URL = "https://github.com/badrelkhalyly-etu-alt/NashGAT_MARL.git"
REPO_REF = "major-revision-mathematics-4691211"
# ---- REVISION (Part 10)
REPO_COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"   # the frozen-protocol commit of c04-c11
REVISION_CAMPAIGNS = ["c09_conflict"]
REVISION_WORKERS = 8
DRIVE_DIR = "/content/drive/MyDrive/NashGAT_revision"   # the SAME directory as c04-c12
LOCAL_DIR = "/content/NashGAT_revision"
RESTORE_ZIP = ""
EXPORT_ZIP = True
EXPORT_CHECKPOINTS = True        # c09 writes 20 model.pt (and training checkpoints): keep them for resume and audit
# ---- validated execution environment (checked BEFORE anything is installed, Part 3.0)
REQUIRED_PYTHON = "3.12"
VALIDATED_PYTHON = "3.12.13"
VALIDATED_RUNTIME = "2026.07"
VALIDATED_CITYFLOW_MODULE_SHA256 = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
VALIDATED_CITYFLOW_WHEEL_SHA256 = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"

REPRODUCE = MODE in ("REPRODUCE_PAPER", "REVISION")   # released runs are downloaded and re-checked
if REPRODUCE:
    CFG = dict(seeds=[0, 1, 2, 3, 4], episodes=250, horizon=3600, eval_episodes=3, robustness=True,
               br_agents=(0, 1, 5), br_episodes=20, br_eval_episodes=5, gg_steps=1500, gg_seeds=5,
               ablations=["nashgat_no_gnn", "nashgat_no_attention", "nashgat_no_nash",
                          "nashgat_no_comm_penalty", "nashgat_static_graph"])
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
```

**`CFG` and `METHODS`** are the notebook's own values, reproduced verbatim; they configure Parts 6–8 (re-checks of the released QueueSim paper runs) and are **not** read by the c09 campaign. The c09 methods (IPPO, MAPPO, NashGAT-MARL, Mix-MAPPO), seeds (0–4), episodes (250), demand and best-response settings come from `run_campaign.py` at 128ae4c; nothing in the notebook can change them. Do not edit `CFG` or `METHODS`.

**`PYTHONPATH`** (as for c10/c11, harmless):
```python
import os; os.environ["PYTHONPATH"] = "/content/nashgat_work/repo"
```

### 2.2 Checks (done locally on 2026-12-07)
- The c09 job block and its helpers (`_traffic`, `_br`, `EVAL_SHORT`, `SEEDS5`) are byte-identical at 128ae4c and at HEAD.
- 128ae4c is on GitHub (pushed with the c04-c11 work).
- The notebook last changed in 794f11f; it is the version that ran c11 at 128ae4c.
- The technical gate (`c02_determinism`, `c02_pilot`) passed at 128ae4c in `DRIVE_DIR/commit_128ae4c022a4/` (imported).
- `run_br.py` rebuilds the environment from each run's `config.json`, so the best response is computed under the same ×1.5 demand and jitter.
- The analysis plan is fixed before the run: `revision/C09_ANALYSIS_PLAN.md`.

### 2.3 Jobs, episodes, dependencies
- **40 jobs:** 20 trainings `cityflow_<m>_dx1.5_s<k>` (IPPO, MAPPO, NashGAT-MARL, Mix-MAPPO × seeds 0–4; 250 episodes; CRN evaluation 20 episodes) and 20 best responses `br_<m>_s<k>` (12 agents, budget 20, 20 paired evaluation episodes), each starting after its own training.
- **Episodes (simulated):** training 5,000; evaluation 400; best response about 20 × (20 baseline + 12 × (20 + 20)) = 10,000; total about 15,400.
- **Dependencies:** none on earlier results at run time (no c04 policy is loaded). The analysis compares with c04 (seeds 0–4) and c06 (budget 20), already imported.
- **Outputs:** `DRIVE_DIR/commit_128ae4c022a4/c09_conflict/runs/<m>_dx1.5/seed<k>/` and `.../br/<m>/seed<k>/`.

### 2.4 Checkpoints and resume
- Training saves a verified checkpoint every 10 episodes; a restart resumes bit-exactly from the last one (identity and hash checked).
- The best response saves after every agent (`br_state.json`) and resumes at the next agent.
- The runner skips every job whose `DONE.json` and artifacts verify. After a disconnection, re-run the same cell with the same `REPO_COMMIT` and `DRIVE_DIR`.
- Keep `EXPORT_CHECKPOINTS = True` so that the ZIP carries the 20 models for the audit.

### 2.5 Cost (updated with measured rates)
- c04, nominal demand, 8 parallel workers: training plus evaluation 0.6–0.8 h per run (IPPO 0.80, MAPPO 0.80, NashGAT-MARL 0.70, Mix-MAPPO 0.60).
- c06, budget 20, 12 agents, 8 workers: 0.9–1.4 h per job (IPPO 1.17, MAPPO 0.91, NashGAT-MARL 1.37, Mix-MAPPO 1.39).
- Heavy demand: in c12, a ×1.5 evaluation episode took 1.51 times as long as a nominal one (100.1 vs 66.1 s per 10 episodes, median).
- Estimate: trainings 20 × (0.9–1.2) h ≈ 18–24 process-h; best responses 20 × (1.4–2.1) h ≈ 27–42 process-h; **≈ 45–66 process-h, ≈ 6–9 h wall-clock with 8 workers** (conservative ≈ 10.5 h, including the tail of the last best responses). c11 and c12 ran faster than forecast.

### 2.6 Interpretation limits
- Best-response sums at budget 20 are conservative lower estimates (c07); they are compared only at equal budget with c06.
- c09 is not part of F1–F4 and cannot change the answers already given; the resubmission does not depend on it.

**Session.** c09 cannot share a session with another commit's campaign.

## 3. Recommended order

| Order | Session | `REPO_COMMIT` | `REVISION_CAMPAIGNS` | Expected wall-clock | Push needed |
|---|---|---|---|---|---|
| done | B | `f8a7a5dd2149ccb17baed82a0c06ae218d0ecd65` | `["c12_operating_regimes"]` | 2.8 h (measured) | pushed |
| 1 | C | `128ae4c022a4c14313676ca47ef672388c274d5b` | `["c09_conflict"]` | 6–10.5 h | no |

## Appendix: c11_scalability (done)

c11 ran at 128ae4c with `REVISION_CAMPAIGNS = ["c11_scalability"]`, 40/40 jobs, on 2026-12-06 (13:35–17:50Z). It was imported from `NashGAT_revision_128ae4c022_20261206T175050Z.zip` and audited in `SCIENTIFIC_AUDIT.md` §O.
