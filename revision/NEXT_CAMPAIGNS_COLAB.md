# Next Colab campaigns: c11, c12, c09 (prepared 2026-12-06; nothing run)

Status after c04–c08 and c10 (all at commit 128ae4c, audited):
- **c11** is the only campaign still needed for open reviewer comments: R2-22 and R2-24 are partially
  resolved, R2-25 is remaining.
- **c12** (exploratory, pre-registered) and **c09** (exploratory) answer no open comment directly; they
  strengthen R2-15 and R2-23.
- Nothing below may be run without authorisation, and no push is made without authorisation.

Common settings, identical to the c04–c10 sessions:
- `MODE = "REVISION"`;
- `USE_DRIVE = True`, with the **same `DRIVE_DIR`**, which holds `commit_128ae4c022a4/`;
- 8 workers;
- the CityFlow `deterministic-v1` wheel from the Drive cache (`59d87f03…`, module `a48c3476…`).

`PYTHONPATH` is not needed by any script of these three campaigns. They all add the repository root to
`sys.path` themselves, unlike `comm_eval.py` (see `SCIENTIFIC_AUDIT.md` §N9). Setting it, as was done for c10,
is harmless and may be kept:
```python
import os; os.environ["PYTHONPATH"] = "/content/nashgat_work/repo"
```

## 1. c11_scalability (protocol campaign, gated; required for R2-22, R2-24, R2-25)

```python
REPO_COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
REVISION_CAMPAIGNS = ["c11_scalability"]          # optionally ["c11_scalability", "c09_conflict"], see §4
```

**Jobs (40):**
- 3 `bench_<city>` (Jinan, Hangzhou, New York). They time one episode and the inference of the joint actor
  (median forward pass per decision and per agent, CPU, one thread). They run **exclusively** (no other job
  in parallel), so the timings are not contaminated.
- 25 `hz_<method>_s<seed>`: Hangzhou 4×4 training of the 5 original methods × seeds 0–4, 250 episodes, with
  the short evaluation.
- 6 `transfer_<method>_<city>`: zero-shot transfer of the c04 actors of IPPO, MAPPO and NashGAT-MARL (10
  seeds × 5 episodes) to Hangzhou and New York.
- 6 `ny_ft_<method>_s<seed>`: New York fine-tuning of IPPO and NashGAT-MARL from the c04 actors, seeds 0–2,
  50 episodes.

**Provenance constraints:**
- *Transfer and New York fine-tuning* load the c04 policies `DRIVE_DIR/commit_128ae4c022a4/c04_cityflow_main/runs/<method>/seed<k>/model.pt`
  through `verify_run`, which requires three things:
  - the producing commit equals the running commit, hence `REPO_COMMIT = 128ae4c` exactly;
  - `model.pt` and `config.json` match their `DONE.json`;
  - the same CityFlow build.
- *Checkpoint location:* the `*.pt` files exist only on Drive, not in the repository, so the Drive
  directory of c04 must be the one mounted.
- *Gate:* the campaign is gated. It requires the frozen protocol hash and `c02_determinism` / `c02_pilot`
  passed at 128ae4c in the same results root, which they did.
- *Hangzhou and New York data:* the notebook's sparse checkout of the CoLight repository (`data/Hangzhou`,
  `data/NewYork/28_7`) supplies them.

**Cost:** about 8–14 h of wall-clock. The Hangzhou and New York per-episode costs are assumed (budget v0.9);
the bench jobs measure them first.

**Analysis to write after import:** `analyse_c11.py`, following protocol §9:
- exploratory, CIs only;
- transfer reported per method against the c04 Jinan values of the same runs;
- timings descriptive, not compared statistically.

## 2. c12_operating_regimes (exploratory, evaluation only, pre-registered; derived campaign)

```python
REPO_COMMIT = "<full SHA of a pushed commit at or after 794f11f>"   # see the constraint below
REVISION_CAMPAIGNS = ["c12_operating_regimes"]
```

**Commit requirement:**
- c12 runs at a commit **later** than 128ae4c that contains `scripts/revision/regime_eval.py`, the
  pre-registration and `C12_SOURCE_MANIFEST.json`, i.e. 794f11f or any later commit of this branch that
  keeps those files unchanged.
- Colab clones from GitHub, so that commit **must be pushed first**. The local branch is currently ahead of
  `origin`, and no push has been made.
- Pin the full SHA, and use the same commit for the whole campaign: results go to
  `DRIVE_DIR/commit_<sha12>/c12_operating_regimes`, and a second commit would start a separate directory.
- It needs its own session, because the checkout differs from c11/c09 (128ae4c).

**Provenance constraints** (cross-commit; `revision/C12_PREREGISTRATION.md` §7, enforced by
`regime_eval.py` before any policy is loaded):
- `revision/EXPERIMENTAL_PROTOCOL.md` has the frozen hash, and `revision/C12_PREREGISTRATION.md` has the
  hash pinned in `C12_SOURCE_MANIFEST.json`. Neither has changed since 794f11f; verified 2026-12-06, and the
  c12 tests pass.
- Every file of the `nashgat` package has its 128ae4c SHA-256: `git diff 128ae4c -- nashgat/` is empty at
  the current head.
- The Jinan road network and flow files have their 128ae4c SHA-256, and the CityFlow module is `a48c3476…`.
- Each source run (`DRIVE_DIR/commit_128ae4c022a4/c04_cityflow_main/runs/<method>/seed<k>`) has a `DONE.json`
  naming 128ae4c and that build, and `model.pt` and `config.json` hashes equal to the manifest.
- `c02_determinism` and `c02_pilot` passed at 128ae4c in that directory.
- Nothing is written under the 128ae4c directory.

**Jobs:**
- 153 jobs: 150 model jobs (5 methods × 10 seeds × E1/E3/E4) and 3 rule jobs.
- Episodes: 10,000 learned and 400 rule-based.
- Each job saves every completed condition, so an interruption loses at most one condition.

**Cost:** about 31 process-hours, about 4–5 h with 8 workers.

**Analysis:**
- `scripts/revision/analyse_c12.py`, already written and pinned to the pre-registration. It refuses to run
  if the pre-registration changed.
- Families: P (120 tests) and S (114 tests), each Holm-corrected; practical threshold −5 s; MAPPO
  attribution rule.

**Interpretation note (does not change the pre-registration):**
- c12 evaluates the 250-episode c04 policies.
- c05 showed that MAPPO and NashGAT-MARL change most with the training budget (−31 and −24 s at 1000
  episodes, greedy fragility gone).
- c12 conclusions are therefore stated for the 250-episode budget.

## 3. c09_conflict (protocol campaign, gated; exploratory)

```python
REPO_COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
REVISION_CAMPAIGNS = ["c09_conflict"]
```

**Jobs (40):**
- 20 trainings: IPPO, MAPPO, NashGAT-MARL and Mix-MAPPO × seeds 0–4, at demand × 1.5 with ±30 s jitter
  (`--env-set demand_scale=1.5 departure_jitter=30`), 250 episodes, short evaluation.
- 20 best responses: each depends on its own training job (`after`), budget 20, all 12 agents, 20 paired
  evaluation episodes.

**Provenance:**
- The models are produced in the same campaign at the same commit, and the best-response jobs load them
  through `verify_run` (same commit, same build).
- No c04 policy is used.
- Gated like c04–c11.

**Cost:**
- About 48 process-hours: c08 measured 8.1 s per training episode per process, heavy demand is assumed at
  × 1.3, and the best response runs at the c06 rate.
- That is about 6–10.5 h with 8 workers.

**Interpretation:** c07 showed that a 20-episode best response gives strongly conservative lower estimates
(6–12 × smaller than at 200 episodes, no plateau). c09 exploitability values are comparisons at an equal small
budget, as in c06.

## 4. Recommended order and sessions

| Order | Session | `REPO_COMMIT` | `REVISION_CAMPAIGNS` | Expected wall-clock | Push needed |
|---|---|---|---|---|---|
| 1 | A | 128ae4c (full SHA above) | `["c11_scalability"]` (or `["c11_scalability", "c09_conflict"]`, ≈ 14–24 h) | 8–14 h | no |
| 2 | B | pushed commit ≥ 794f11f | `["c12_operating_regimes"]` | 4–5 h | **yes** (authorisation required) |
| 3 | A or C | 128ae4c | `["c09_conflict"]` | 6–10.5 h | no |

c11 and c09 share the commit, so they can be chained. If the session ends, re-running the same cell skips
every verified complete job. Export with the notebook's automatic ZIP. The archive is imported here with
`import_colab_results.py`, which refuses any file whose hash, commit or execution log does not match.
