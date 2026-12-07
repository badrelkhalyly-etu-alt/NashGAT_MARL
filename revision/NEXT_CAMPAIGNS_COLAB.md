# Next Colab campaigns: c09 only (updated 2026-12-07 after c12; nothing run)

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

## 2. c09_conflict (protocol campaign, gated; exploratory)

```python
REPO_COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
REVISION_CAMPAIGNS = ["c09_conflict"]
# other parameters as in 1.2 (same DRIVE_DIR, same validated CityFlow module and wheel)
```

**Jobs.** 40 in all:
- 20 trainings: IPPO, MAPPO, NashGAT-MARL and Mix-MAPPO × seeds 0–4, at demand × 1.5 with ±30 s jitter, 250 episodes;
- 20 best responses: 12 agents, budget 20, 20 paired evaluation episodes, each after its own training job.

**Provenance.** The models are produced in the same campaign at the same commit, and no c04 policy is used. The campaign is gated like c04–c11.

**Cost.** About 48 process-hours, that is about 6–10.5 h with 8 workers. c11 ran faster than its forecast (4.3 h against 8–14 h), so this estimate is probably conservative.

**Interpretation.** The best-response values are comparisons at an equal small budget, which c07 showed to give strongly conservative lower estimates.

**Session.** c09 cannot share a session with c12 (different commit).

## 3. Recommended order

| Order | Session | `REPO_COMMIT` | `REVISION_CAMPAIGNS` | Expected wall-clock | Push needed |
|---|---|---|---|---|---|
| done | B | `f8a7a5dd2149ccb17baed82a0c06ae218d0ecd65` | `["c12_operating_regimes"]` | 2.8 h (measured) | pushed |
| 1 | C | `128ae4c022a4c14313676ca47ef672388c274d5b` | `["c09_conflict"]` | 6–10.5 h | no |

## Appendix: c11_scalability (done)

c11 ran at 128ae4c with `REVISION_CAMPAIGNS = ["c11_scalability"]`, 40/40 jobs, on 2026-12-06 (13:35–17:50Z). It was imported from `NashGAT_revision_128ae4c022_20261206T175050Z.zip` and audited in `SCIENTIFIC_AUDIT.md` §O.
