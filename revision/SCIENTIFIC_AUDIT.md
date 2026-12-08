# Scientific audit — mathematics-4691211 (Phase 0)

Status: **in progress** — started 2026-12-01 on branch `major-revision-mathematics-4691211`.
Submitted version preserved as annotated tag `submitted-mathematics-4691211` → commit `e2f419d4779d45a19a500627278f87770069160f` (2026-10-28).

Every item below states what was *checked* and *how*. Items marked **OPEN** are not resolved yet.

---

## A. Reproduction of the submitted artefacts

| # | Check | Method | Result |
|---|---|---|---|
| A1 | Benchmark data identical to the paper | `scripts/fetch_data.sh` | CoLight commit `04440b722e7f…` = commit 04440b7 cited in §6 ✔ |
| A2 | Dataset validation | `scripts/validate_dataset.py` re-run | Output identical to the committed `results/dataset_validation.json` (only CRLF/LF differs) ✔ |
| A3 | Unit + mathematical tests | `pytest` (Windows, Python 3.14, torch 2.11 CPU) | **26 / 26 passed** ✔ |
| A4 | Rule-based rows of Table 1 | `scripts/revision/cityflow_smoke.py` (QueueSim part) | FixedTime ATT 384.90 s, MaxPressure 265.05 s, throughput 5511 / 5816 — identical to Table 1 ✔ |
| A5 | 68 % message reduction | recomputed from `results/traffic/{nashgat,gnn_mappo}/seed*/eval.json` | NashGAT per-seed 0.805, 0.502, 0.818, 1.405, 0.986 msgs/agent/decision (mean 0.903) vs 2.833 → **68.1 %** ✔ |
| A6 | 6,295 vehicles | departures of `anon_3_4_jinan_real.json` | 6,295 vehicles, last departure at t = 3597 s, none removed by the 3600 s cut ✔ |
| A7 | Learned-controller results | **OPEN** — retraining one seed of each method on Colab (notebook 01) and comparing with `results/traffic/*/seed0/eval.json` |
| A8 | Figures/tables regenerable from raw results | `nashgat/report.py`, `scripts/make_tables.py` exist. **OPEN**: regenerate and diff against the manuscript values |
| A10 | Trained checkpoints released? | `git ls-files` → **0 `*.pt` files** (git-ignored), and none were found on the authors' machine. The submitted notebook nevertheless claimed to download "the 52 released trained models", and its re-run cell would raise `FileNotFoundError` in `REPRODUCE_PAPER` mode. **Fixed:** the notebook now states this, re-runs only runs that have a checkpoint, and the communication-graph figure is skipped when no checkpoint exists. Training reproducibility is checked instead by retraining (campaign `c01_reproduction_seed0`). New runs save checkpoints to Drive. |
| A9 | Submitted Colab notebook in sync with the package (the CI check) | regenerated with `scripts/build_notebook.py` | **Not in sync at submission.** The embedded `report.py` lacks `ablation_figures` and the per-panel ablation plots that produce Figures 11–13. In addition, `build_notebook.py` read the git-ignored `paper/references.bib`, so the CI step could not run on a fresh clone. **Fixed** in the revision branch (fallback to the embedded BibTeX; notebook regenerated). |

## B. CityFlow

| # | Check | Result |
|---|---|---|
| B1 | Build from the official sources | Built in Docker (`docker/Dockerfile.cityflow`, Debian bookworm, Python 3.10.x, CityFlow commit `81ee0f4`) ✔ (local smoke test only; Colab is the execution platform) |
| B2 | **Real episode** on the original Jinan files through `nashgat/envs/cityflow_backend.py` | FixedTime and MaxPressure, 3600 s / 360 decisions each, ≈ 3.3–3.8 s wall per episode ✔ (`results/revision/cityflow_smoke.json`) |
| B3 | First cross-simulator reading (rule-based, one deterministic episode) | ATT FixedTime 477.2 s (CityFlow) vs 384.9 s (QueueSim); MaxPressure 280.0 s vs 265.1 s. Ranking preserved; absolute levels differ. **Not yet interpretable**: see B4 |
| B4 | Metric definitions are **not harmonised** between backends | CityFlow ATT comes from `eng.get_average_travel_time()` (engine definition), QueueSim ATT averages over *all scheduled* vehicles incl. un-inserted ones; CityFlow backend reports `avg_waiting_time = NaN`, no `vehicles_departed`, no entry backlog; throughput counted from disappearing vehicle ids. **Must be fixed before any comparison** (Phase 2.2) |
| B5 | Yellow timing | QueueSim switches phase in the same second the yellow counter reaches 0; the CityFlow backend calls `next_step()` before decrementing → potential 1 s offset. **OPEN** (unit test to add) |
| B7 | **CityFlow on current Colab Python** | The pinned CityFlow bundles pybind11 `a8ee79d` (2019), which **does not compile with Python 3.11, 3.12 or 3.13** (`PyFrameObject` is opaque since 3.11). This was tested in clean containers. The submitted notebook's CityFlow cell therefore fails on Colab and **silently falls back to QueueSim**, which is consistent with the original "CityFlow could not be built". **Fix:** `scripts/install_cityflow.sh` keeps the simulator at commit 81ee0f4 and replaces only the header-only binding library with pybind11 v2.13.6. It builds and imports on 3.11, 3.12 and 3.13. **Equivalence check:** full Jinan episodes give **identical** metrics with the original binding (Python 3.10) and the new one (Python 3.12): FixedTime ATT 477.23574265289915 s, MaxPressure ATT 280.0004765687053 s, with identical throughput and queues. |
| B6 | Queue definition | QueueSim: point-queue length per movement; CityFlow: vehicles with speed < 0.1 m/s on the movement's start lanes (CoLight convention), lanes shared by several movements are counted for each. **OPEN**: document and test |

## C. Paper ↔ code consistency (reviewer-relevant)

**C1 — Phases (R1-1).** Each Jinan intersection has 9 light phases; `n_actions = len(phases) − 1 = 8`; action k ↦ light phase k+1; light phase 0 is used only during the 3 s transition and its links (right turns in the CoLight files) are the only ones that discharge then (`queue_sim.py` l. 177–186). Observation = 12 queues + 12 approaching counts + 8-way one-hot = 32 ✔. *Text to clarify; no code change.*

**C2 — Horizon and terminal handling (R1-2).** 3600 s, decision interval 10 s → exactly 360 decisions; the 360th action is applied for the full last 10 s; the reward is read at the end of every interval, including the last. There is no terminal state: the episode is *truncated* and GAE bootstraps with V(s_360) (`mappo.py::_returns`). Vehicles still in the network (or waiting to enter) at 3600 s are included in ATT with their elapsed time (`queue_sim.py::metrics`). Discounted returns J_i = Σ_{t<360} γ^t r_i with γ = 0.99 (so γ^360 ≈ 0.027). *Text to clarify; residual-vehicle counts to be reported.*

**C3 — Communication accounting (R1-3, R1-4).**
- Counted quantity = number of *active directed out-edges* per agent and decision, averaged over agents and decisions (`graph.py::comm_cost`). Static graph: 34 edges / 12 agents = 2.83 ✔.
- Self-loops are added inside GATv2 and are **not** counted ✔.
- Under link failures, `comm_cost` is computed **after** dropping failed links → it counts *delivered* messages, not attempts. Attempts, failures and deliveries must be logged separately. **Code change needed.**
- There is no retransmission mechanism, so "repeated transmissions" are always 0 (to state explicitly).
- The gate chosen at decision t controls the edges at t+1; all gates are 1 at reset, so the first decision always uses the full graph.
- The penalty c_i uses the gate bit (an *attempt*), while the reported metric counts delivered edges — same thing without failures; to be stated.
- Figures 6–8 are single-seed (seed 0) snapshots → multi-seed analysis required.

**C4 — The gap ignores the communication action.** The deviation class Π_i in §3 includes the gate g_i, but the implemented gap (`mappo.py` l. 268) is computed on the phase distribution only, and Q̂_i(s,·) is indexed by phase only. Proposition 1 as stated therefore does not cover the implemented quantity for gated variants. **Mathematical text to amend.**

**C5 — "State" in the critics.** Q̂_i is a function of the *joint observation + time feature* (graph or MLP critic), not of the simulator state s (vehicle positions, routes, yellow timers, previous gates are not all observed). The analysis of Prop. 1–2 is stated on s. Additional approximation (state aliasing at the critic level) to be acknowledged.

**C6 — Finite horizon vs. Proposition 1.** The proof uses the infinite-horizon performance-difference lemma with normalised discounted occupancy, but returns are truncated at T = 360 with time-varying demand. A correct statement needs a time-augmented state (s, t) and the finite-horizon PDL: J(π′) − J(π) = Σ_{t<T} γ^t E_{s_t∼P^{π′}_t}[Σ_a π′(a|·) A^π_t(s_t,a)], giving the factor (1−γ^T)/(1−γ) ≈ 97.3 instead of 1/(1−γ) = 100 when written with the normalised finite-horizon occupancy. **Rewrite in Phase 1.**

**C7 — Proposition 4 at implementation level.** In the code the actor loss is
`PPO-clip(team advantage normalised by σ_A) − c_e H + λ · mean_{t,i} gap_i / σ_A`, followed by global-norm gradient clipping (0.5) and Adam.
- The identity ∇_θ gap = −Σ_a ∇_θ π_θ(a|h_i) Q̂_i(s,a) holds exactly for every θ because Q̂ is detached ✔ (true at the *semi-gradient* level).
- It is an *all-action, unclipped* individual policy gradient on Q̂_i, evaluated on states of the behaviour policy θ_old without importance weighting, whereas the team term is a *clipped, sampled* surrogate. A PPO run on the mixed reward (1−α) r̄ + α r_i would clip both parts, use GAE instead of Q̂_i, and normalise the mixed advantage jointly.
- Global-norm clipping and Adam are nonlinear in the summed gradient, so the effective mixing weight is not λ after the optimiser step.
⇒ The equivalence must be stated as an identity of **expected semi-gradients at a given iterate**, not as an identity of training trajectories. A gradient-matched control and a plain reward-mixing baseline are both needed (Phase 3B).

**C8 — Shared parameters.** All agents share θ. The selfish semi-gradient of agent i therefore also moves the policies of agents j ≠ i. This is an *indirect* effect through parameter sharing, not a differentiation through the dependence of Q_i on π_{−i}. To be formalised in Phase 1.4.

**C9 — Best-response protocol (R2).**
- The deviating actor is a deep copy; only agent k's logits and gate are replaced in the rollout, so non-deviating agents are untouched ✔ (`best_response.py`, `mappo.py::rollout`). To be covered by a regression test.
- J_base and J_br are estimated on 5 **unpaired** episodes each, and the BR training uses the same simulator randomness (policy sampling only; QueueSim is deterministic given actions).
- Ê_BR = Σ max(δ̂_k, 0) over 3 agents: the clipping makes it **upward-biased** for noisy δ̂_k with zero mean, while the approximate optimiser makes the population quantity a **lower** bound. The two biases act in opposite directions; the paper only mentions the second. Only 3 of 12 agents are evaluated.

**C10 — Statistics.** n = 5 (main) and n = 3 (ablations) Student-t intervals; Table 3 contains physically impossible bounds (ATT lower bound −157.4 s, negative exploitability bounds). Welch tests on 5 vs 5. Ablation family Holm-corrected — but some text statements ("removing the regulariser has the largest effect") are not significant after correction. **Moderate claims; add bounded/bootstrap intervals and more seeds.**

**C11 — Paper text issues already found.**
- H1, H2, H3 are used in §7 but never defined in the paper (they are defined in `docs/EXPERIMENTS.md`).
- Affiliation 1 carries the co-author's e-mail address.
- `pyproject.toml` lists an author e-mail different from the manuscript.

## D. References

| Ref | Check | Result |
|---|---|---|
| [11] (revision v5) | Crossref + OpenAlex, DOI 10.1109/ACCESS.2023.3345448 | The former reference [11] (Ji et al., Applied Soft Computing vol. 204; issue dated after the manuscript date, which Reviewer 1 queried, R1-06) is **replaced** at the authors' request by Shen et al., IEEE Access 11, 145085-145100 (2023), an earlier network-wide MARL traffic-signal study with a hierarchical Nash-Stackelberg game; its abstract was checked (OpenAlex) and supports the sentence that cites it. |
| others | **OPEN** — systematic Crossref/arXiv check of all 50 entries (Phase 11) |

## E. Environment notes

- Windows host: Python 3.14, torch 2.11 CPU; CityFlow cannot be built natively (no C++ toolchain), but builds in Docker/Linux.
- Measured cost (original logs, QueueSim, 1 CPU thread): ≈ 4.1–4.2 s/episode for MLP-actor methods, 7.4 s (GNN-MAPPO) and 8.1 s (NashGAT) → 0.24–0.50 h per 250-episode run.
- CityFlow adds ≈ 3.3–3.8 s of simulation per episode for rule-based control (learned control: to be benchmarked in notebook 01).

## F. Revision v2 (2026-12-02): first real Colab execution and the defects it revealed

Evidence: `results/revision/colab/c00_cityflow_smoke/`, `results/revision/colab/c01_benchmark/`. These come from the first Colab Pro execution (Python 3.12.13, torch 2.11.0+cpu, 8 logical CPUs) and were imported with `import_colab_results.py`. All six SHA-256 hashes were verified, the execution logs are present, and the code fingerprint matches commit `76336bd`. They are **preliminary execution evidence** (smoke test and cost benchmark), not confirmatory results. The compiled CityFlow wheel delivered with them (`CityFlow-0.1-cp312-cp312-linux_x86_64.whl`, SHA-256 `330afaaa…7a9f48`) is not committed; it can be uploaded to `/content` to skip the build.

| # | Finding | Consequence | Resolution | Verified by |
|---|---|---|---|---|
| F1 | Both manifests had `"git_commit": "unknown"`: the notebook executed code written by `%%writefile` cells, outside any git checkout | Provenance rested only on the code fingerprint | Part 10 now clones `REPO_URL`, checks out one commit (`REPO_COMMIT`, or the head of `REPO_REF` resolved once), verifies `HEAD` and a clean tree, and runs every campaign from that checkout. Manifests record `git_commit`, `git_dirty` and `expected_commit`. The import requires the commit to exist and its code fingerprint to match, and refuses dirty checkouts | `tests/test_revision.py`, notebook cell 10.1 |
| F2 | CityFlow `avg_waiting_time` = NaN | No waiting-time comparison was possible | Harmonised waiting time: Σ_t (#halted on road lanes + #entry backlog) / #generated. This equals the per-vehicle sum by construction. In QueueSim it equals the legacy per-vehicle value exactly (test). In CityFlow the lane count omits vehicles halted inside intersection boxes, which was 0.16–0.25 % of halted vehicle-seconds measured by speed in a short local Docker check (provisional; recomputed on Colab by `validate_metrics.py --speed-check` in c03) | `validate_metrics.py`, tests |
| F3 | CityFlow FixedTime: 5110 completed + 999 in network against 6295 scheduled; 186 unaccounted | Vehicle conservation could not be checked | Accounted for exactly: **the 186 vehicles were generated but still waiting for insertion** (entry lane blocked; CityFlow keeps them in its insertion buffer, and `get_vehicle_count` excludes them). 5110 + 999 + 186 = 6295. Conservation, with the simulator's own in-network counter as an independent check, now holds in every episode of both simulators | `validate_metrics.py`, `accounting.py` |
| F4 | CityFlow's ATT definition was undocumented | Simulator comparisons were ambiguous | Reconstructed per vehicle: CityFlow's `get_average_travel_time` = mean over generated vehicles of (arrival or horizon) − scheduled departure, **including the insertion backlog**. Reproduced to 1e-6 (477.2357… on FixedTime). QueueSim uses the same definition, so ATT was already comparable | `validate_metrics.py` |
| F5 | **The CityFlow backend ignored `demand_scale` and `departure_jitter`**: the `demand_x1.3` robustness condition silently simulated the nominal demand in CityFlow (QueueSim was correct) | Any CityFlow robustness result for that condition would have been wrong. No such result has been reported; the submitted paper used QueueSim only | The transformed vehicle list is written to a per-vehicle flow file, so both simulators get the same vehicles (8265 on the ×1.3 demand, checked) | `validate_metrics.py`, test |
| F6 | Completion defect: a run was "done" once `eval.json` existed, which was written *before* the best response | An interrupted best response would have been skipped | `run_traffic.py` writes `DONE.json` atomically **last**, with the SHA-256 of every output. Every stage is resumable, and the runner writes its own atomic marker after a job succeeds. `CAMPAIGN_STATUS.json` records complete, failed and blocked jobs | tests (cross-process stop at status 75 and resume; dependency/marker test) |
| F7 | REVISION mode forced `USE_DRIVE = True`; Drive authentication failed in the user's session | The notebook could not run without Drive | `USE_DRIVE` is respected. Drive mount failures fall back to local storage, loudly. Light campaigns may run locally; long campaigns need Drive or `ALLOW_EPHEMERAL_LONG_RUNS`. An automatic ZIP export (`export_results.py`) and `RESTORE_ZIP` resume work without Drive | notebook cells 10.2–10.5; `pilot_check.py` export/restore round trip |
| F8 | CityFlow build failed on Colab's Python 3.13 runtime (the Python 3.12 runtime worked). The same build succeeds locally on 3.13 | The failure log was not kept | `install_cityflow.sh` now installs `setuptools`/`wheel` before building, since 3.12+ environments may lack them (likely cause, **unconfirmed**). The recommended runtime is Python 3.12, which was validated on Colab | re-test on Colab |
| F9 | Evaluation episodes were unseeded; best-response evaluation was unpaired, on 3 sampled agents | Large evaluation noise, and no paired comparison | Revision protocol (`--eval-protocol crn`): seeded evaluation episodes (common random numbers across methods), network-wide best response with paired per-agent intervals, resumable per agent. The legacy protocol is kept for reproduction | tests |
| F10 | Prop. 1 used the infinite-horizon factor 1/(1−γ) for a T = 360 problem, and a single concentrability coefficient. Its partial-observability caveat was informal | Mathematical imprecision (R2) | Finite-horizon Lemma + Prop. 1 (factor Z_T = 97.3), an additive total-variation bound without concentrability, C_t ≤ π_min^(−t), and two exact counterexamples (state-level gap conservative; observation-level gap not an upper bound). Prop. 4 is restated at the objective, estimator and update levels. The gradient-matched control is identical by construction | `nashgat/games/finite_horizon.py`, `tests/test_revision_math.py` (24 exact tests); manuscript §5 |

**Execution policy (2026-12-02).** From now on, every simulation and training run is executed only by the author on Colab Pro. The local checks behind F2–F5 (8 rule-based episodes in Docker) and an interrupted local Docker run of `c02_pilot` were made before this policy. They are not results. The pilot run revealed one defect, now fixed: the history comparison in `pilot_resume.py` depended on the per-process hash order of vehicle IDs, which changed a float in its last digit, so the vehicle IDs are now sorted. Its directory is not committed. Every number above that comes from those local checks is provisional until c02/c03 run on Colab.

## G. Revision v3 (2026-12-02): integrity, manuscript audit, remaining campaigns

| # | Issue | Resolution | Evidence |
|---|---|---|---|
| G1 | Completed jobs were skipped on the existence of DONE.json/markers alone | `run_traffic.py` re-verifies DONE identity (commit, dirty flag, config SHA-256) and every output hash; `run_campaign.py` checks marker, output hash, commit and command before skipping, and stops the whole campaign on any mismatch | `test_run_traffic_refuses_tampered_outputs_other_configs_and_corrupt_checkpoints`, `test_campaign_runner_rejects_stale_markers_and_mixed_commits` |
| G2 | Checkpoints were restored without identity/integrity checks; ZIP restore could merge commits | checkpoint SHA-256 file + identity stored inside the checkpoint; best-response state bound to the model hash; ZIP restore through a staging directory, same-commit only, no overwrite; one results directory per commit in the notebook; frozen policies loaded only from verified same-commit runs | `test_restore_refuses_other_commits_and_conflicting_files`, `test_network_best_response_refuses_state_of_another_model` |
| G3 | Zero-gap ⇒ equilibrium stated without coverage | coverage assumption explicit after Prop. 1, with a counterexample | `test_zero_gap_without_coverage_is_not_an_equilibrium` |
| G4 | Informativeness of the TV bound unknown | bound capped at min(1, δ_t); exact comparison with the data-free bound: valid, below it for local deviations, 2.7–106× the true gain, vacuous at T = 360 in the worst case beyond 1.4·10⁻⁴ TV/step | `scripts/revision/tv_informativeness.py`, `results/revision/math/tv_informativeness.json` |
| G5 | Shared-actor effects could be read as cross-agent NashConv gradients | Prop. 4(e) | manuscript §5 |
| G6 | Abstract/introduction/discussion/conclusion over-stated the gap and the reward-mixing evidence | rewritten: exact state-level gap only, observation-level gap certifies nothing, mixing equivalence "in expectation, up to estimator", traffic mixing comparison marked `\revpending` (red, must not remain at submission) | `latex/manuscript.tex` (compiles, 21 pages) |
| G7 | Reviewer 3 editorial items | applied (7 items) from the author-brief paraphrase | traceability matrix R3-1…R3-7 |
| G8 | c05, c07–c11 not implemented | defined and gated on the freeze; new options `--city`, `--env-set`, `--init-state` (bit-exact continuation), `--init-actor`, `--dev-seed-offset`; new scripts `comm_eval.py`, `transfer_eval.py`; nothing executed | `test_gated_campaigns_refuse_before_freeze_and_have_unique_outputs`, `test_init_state_continuation_equals_a_longer_run_and_is_verified` |

Still blocked: the verbatim reviewer reports (not on this machine). Not implemented: heterogeneous-priority conflict scenario.

## H. Findings from the first Colab results (commit 8035f7e; revision v4)

| Id | Finding | Evidence | Action | Status |
|---|---|---|---|---|
| H1 | Cross-process resume on CityFlow diverged at episode 3. Episodes 0–2 were identical and the BR resume was identical. | `results/revision/colab/c02_pilot/resume/` | Root cause in CityFlow: an unstable sort of `pushBuffer` by distance only, fed in heap-address order (`std::set<Vehicle*>`), so ties are broken by memory layout. Fix: `deterministic-v1` patch, build provenance in run identities, repeat+resume pilot, determinism probe, technical gate (ANALYSIS_C02_C03 §1). | fixed in code; **Colab verification pending** (c02_determinism, c02_pilot) |
| H2 | Road-level spill-back is 0 in CityFlow, while the entry backlog reaches 590–623 vehicles. | c03 rules | The metric is road-level; CityFlow blocks per lane. The metric is kept unchanged and declared non-comparable across simulators; lane-level diagnostics are added (c03b). | limitation stated; diagnostics pending |
| H3 | Jittered demands clip departures to t = 3599 s, placing 10–21 vehicles at the last second in both simulators. | local count (no simulation) | Documented. The end-of-episode backlog is reported together with the time-averaged backlog. The transform is unchanged. | documented |
| H4 | The c03 bootstrap resampled seeds independently per method. With 3 seeds per method it is coarse, and it ignores matched seed blocks. | `scripts/revision/analyse_c03.py` | Matched seed-block bootstrap and exact permutation test, used in the manuscript and in protocol F4. | done |
| H5 | The c02 scaling measurement was a single run of 3 episodes per process; the 4-worker level is anomalous. | `c02_scaling/scaling.json` | Both throughput definitions reported; conservative budget; `c02_scaling_repeat`. | done; repeat pending |

## I. Revision v5 (original reviewer comments; protocol v1.1)

| Id | Finding | Action | Status |
|---|---|---|---|
| I1 | The 39 original comments (6/26/7) became available; v1.0 had been built from paraphrases. | Matrix and draft response rebuilt from the verbatim file by `scripts/revision/build_traceability.py`; coverage checked (protocol §12). Four requests not explicitly covered (R1-04, R2-17, R2-25, R2-26) added as exploratory outputs; protocol re-frozen as v1.1. | done |
| I2 | The runner skipped a job on the hash of its output only; for a `DONE.json` the listed artefacts were not re-checked, and a job exiting 0 with a truncated output could be marked complete. | `artifacts_ok`: JSON must parse, every artefact listed in a `DONE.json` must exist with its hash; such a job is recorded as failed and its dependants blocked; `run_br.py` re-checks before skipping. Regression test. | done |
| I3 | The determinism probe compared lane counts only. | Vehicle-level digest (lane order, speed, distance, waiting set, clock); limits written into the report; patch impact on aggregate metrics (open-loop seeds; c03 rule runs repeated with the patched build, QueueSim as control). | done; **Colab result pending** |
| I4 | CityFlow compilation output was suppressed (`pip -q`). | `CITYFLOW_BUILD_LOG`: toolchain, source commits, applied patch diff, verbose compiler output, wheel and module SHA-256; kept next to cached wheels; exported in `session_logs/`. | done |
| I5 | Messages: only delivered messages were counted (SCIENTIFIC_AUDIT C3). | `attempt_cost`; evaluate() reports attempted, delivered and failed messages; manuscript defines the counting conventions (R1-03). | done |
| I6 | The submitted text said the method ranking was unchanged under every perturbation; at demand ×1.3 MAPPO (313.1 s) and Nash-MAPPO (313.8 s) are ahead of NashGAT-MARL (315.5 s). | Corrected in the manuscript; Table 2 now shows SDs. | done |
| I7 | Reference [11] carried an issue year later than the manuscript (R1-06). | Replaced at the authors' request by Shen et al., IEEE Access 11 (2023), verified on Crossref and OpenAlex (abstract supports the citing sentence). | done |
| I8 | Notebook: Drive mount failure fell back to local storage; no early Python check. | Cell 3.0 stops before any installation unless Python 3.12.x (validated 3.12.13, runtime 2026.07); `USE_DRIVE=True` now requires a mounted, write-tested Drive; long campaigns require Drive (override removed). | done |


## J. Technical validation at commit 128ae4c (Colab, 2026-12-02; revision v6)

Archive `NashGAT_revision_128ae4c022_20261202T131207Z.zip` (SHA-256 `8d895f75ab6601e2676f5b0ab815190b6a2bbabc6a6b55a50de336142ec98f8b`, 98 files incl. 12 checkpoints). Imported with `import_colab_results.py`: every file hash, the producing commit (128ae4c022a4c14313676ca47ef672388c274d5b, clean checkout, code fingerprint) and the execution logs verified. Results are stored under `results/revision/colab/commit_128ae4c022/` (one directory per producing commit, so the c02_pilot of 8035f7e is kept unchanged next to it; the importer now refuses to overwrite results of another commit). Checkpoints are not committed (they stay in the ZIP). Environment: Colab release 2026-07-15, Python 3.12.13, 8 vCPUs, 51 GB RAM, no GPU, g++ 11.4.0, cmake 3.31.10; no environment warning.

| # | Check | Result | Evidence |
|---|---|---|---|
| J1 | Jobs | 10/10 exit 0 (c02_determinism 3, c02_pilot 5, c02_scaling_repeat 1, c03b_spillback 1) | `session_logs/.../campaign_return_codes.json`, markers |
| J2 | Determinism probe, open loop | Stock (module `52a9c23e…`) and deterministic-v1 (module `a48c3476…`) builds: 360 decisions, vehicle-level state identical in all 6 conditions per build (2 processes × fresh, fresh, interleaved engine); `failures = []` | `c02_determinism/determinism_probe.json` |
| J3 | Patch impact, open loop | 3 further action seeds: patched − stock = 0 for ATT and throughput; stock cross-process difference = 0 | same, `aggregate_impact` |
| J4 | Patch impact, c03 rule runs | 12 CityFlow runs (FixedTime/MaxPressure × 6 demands): identical ATT and completed trips (max abs difference 0); 12 QueueSim controls unchanged | `c02_determinism/patch_impact.json` |
| J5 | Closed loop | Two independent training runs and an interrupted/resumed run: histories and final weights bit-identical (the three `model.pt` have the same SHA-256); 12-agent best-response resume identical; `pilot_report.passed = true`, `export_restore_ok = true` | `c02_pilot/resume/resume_report.json`, `pilot_report.json` |
| J6 | Scaling | Median steady state 272 / 524 / 980 / 1198 / 1964 episodes/h for 1/2/4/6/8 processes; 8 processes: efficiency 0.90, end to end 1379 episodes/h | `c02_scaling_repeat/scaling_repeat.json`; budget v0.6 |
| J7 | Spill-back diagnostics | 24 runs; ATT identical to c03; blocked discharge 0 everywhere; see manuscript Sec. 7.2 | `c03b_spillback/spillback.json` |

**What J2–J5 do and do not show.** The open-loop probe did **not** reproduce the cross-process divergence that the stock build showed in the closed-loop resume test of 8035f7e: under the probe's conditions the stock build was also deterministic. The probe therefore does not demonstrate that the patch removes a divergence that it observed; that evidence remains the 8035f7e resume failure (stock) against the bit-identical closed-loop results of J5 (patched). Neither shows determinism in general (one demand, one environment seed, CityFlow's internal RNG state not compared). The equality of aggregate metrics (J3, J4) covers rule-based and open-loop runs; for learned policies only the patched build will be used, so no pooling question arises.

**Gate re-check (local, no simulation).** The ZIP was restored with `export_results.py restore` into an empty root at commit 128ae4c (git worktree): integrity and commit checks passed; `protocol_frozen()` → frozen (v1.1, hash `c66da5b4…` unchanged); `technical_validation()` → passed; all jobs of the four campaigns are recognised as complete except `patch_impact`, whose command contains the absolute repository path of the Colab checkout (`/content/nashgat_work/repo`); its recorded command hash matches that path exactly, so it is complete on Colab, and it is not part of the gate. `campaign_jobs("c04_cityflow_main")` is accepted by the gate (77 jobs, 70 training runs).

**Commits 6adc198 and 128ae4c.** Identical trees (`a232e346…`); 128ae4c differs only by the commit messages rewritten before the push. The protocol, code and data validated at 128ae4c are therefore those described for 6adc198.

**Editorial corrections after 128ae4c (not experiment-producing).** (a) Notebook Part 10.4: an escaped newline in the generator became a real newline inside a string literal (unterminated string); fixed, and `test_every_generated_notebook_code_cell_is_valid_python` parses every generated code cell. (b) Notebook: the validated CityFlow module hash is pinned (`VALIDATED_CITYFLOW_MODULE_SHA256`); the wheel and `cityflow_module.json` are written to `session_logs/` and exported; an uploaded wheel is now placed where `install_cityflow.sh` looks for it (`<cache>/deterministic-v1/`). (c) Importer: one results directory per producing commit. Campaigns keep running from `REPO_COMMIT = 128ae4c…` (the notebook clones and checks out that commit; the notebook cells themselves are not experiment code), so the validation artefacts stay attributable to 128ae4c.

**Open point.** The validated wheel itself was not exported in this session (it was built into ephemeral `/content/wheels`). Its module SHA-256 is recorded; whether a rebuild from the same pinned sources and toolchain reproduces it bit for bit is not known. The pinned hash makes the first c04 session stop before any run if it does not; once built on Drive, the wheel is cached there and reused unchanged by later sessions, and every run's identity contains the module hash (a checkpoint of another build is refused).

## K. c04_cityflow_main (commit 128ae4c; Colab 2026-12-02/03; revision v7)

Archive `NashGAT_revision_128ae4c022_20261203T003622Z.zip` (SHA-256 `bbec520959b534f0479d8dda8db5756df5b6bf70030478649d3fd8fe8947ef31`, 760 files incl. 140 checkpoints). Imported with `import_colab_results.py --no-checkpoints` into `results/revision/colab/commit_128ae4c022/c04_cityflow_main/` (613 files): manifest hashes, producing commit, clean checkout, code fingerprint and execution logs verified; session files (incl. the wheel) verified against `EXPORT_INDEX.json`. 77/77 jobs complete, 70 `DONE.json`, 70 × 250 = 17,500 training episodes, 7 cross-evaluation files. All 70 run identities record the module `a48c3476…` (deterministic-v1).

| # | Finding | Evidence / action |
|---|---|---|
| K1 | Checkpoint recovery in production: six Mix-GAT-MAPPO runs (seeds 4–7 at episode 250, seeds 8–9 at episode 160) and two cross-evaluations were restarted after a disconnection and completed; no campaign restart. Bit-exactness of these particular resumes cannot be checked (no uninterrupted twin); the path was shown bit-exact in c02_pilot at the same commit and build. | logs `cf_mix_gat_mappo_s4..9.log` (`resumed_at_episode`) |
| K2 | A non-validated wheel (module `41dfff24…`) had been placed in the Drive cache at some point; it was not used by any c04 run (all 70 identities `a48c3476…`). | notebook record `results/revision/colab/notebook_executed_128ae4c_c04.ipynb` (user cells 13–17) |
| K3 | The validated wheel (wheel `59d87f03…`, module `a48c3476…`) is the binary compiled in the technical-validation session. It is now stored content-addressed in `artifacts/cityflow/sha256/<wheel sha>/` with `VALIDATED_BUILDS.json`; the notebook installs only a wheel whose module hash matches (upload, Drive `validated_builds/<module sha>/`, repository), moves other cached wheels to a quarantine directory, never overwrites a stored copy and never recompiles in REVISION mode when the hash is set. Test: `test_validated_cityflow_wheel_is_stored_content_addressed_and_pinned_in_the_notebook`. | notebook generator; tests |
| K4 | Analysis follows protocol v1.1 §6 exactly (`scripts/revision/analyse_c04.py`): per-seed means, Welch + Holm within F1 (6) and F2 (2), Mann–Whitney, Hedges' g with bootstrap CI, TOST ±5 s, F4 exact permutation + matched seed-block bootstrap (10,000, seed 0). The paired-permutation analysis supplied with the archive is not the pre-registered test; its conclusions (better than MAPPO and GNN-MAPPO, not different from Nash-MAPPO, worse than IPPO and both mixing controls) agree with the pre-registered one. | `results/revision/analysis/c04_analysis.json` |
| K5 | Negative confirmatory result: in F2 both gap-regularised methods are 26–29 s slower than the matched plain-mixing controls. Reported as such in the abstract, results, discussion and conclusions; hypotheses were not changed. | manuscript Sec. "Training in CityFlow" |
| K6 | Greedy execution degrades every team-reward and gap-regularised method (+124 to +250 s; greedy ATT above FixedTime for 2–7 of 10 seeds per method) but not IPPO or the mixing controls. Reported as exploratory, with the entropy association and without a tested mechanism; the primary measure (stochastic evaluation) was fixed in advance. | `greedy_exploratory` in the analysis JSON |
| K7 | `rules_patched.json` (deterministic build, 128ae4c) is the source of the CityFlow FixedTime/MaxPressure references (477.2 s / 280.0 s), identical to the stock-build values of c03. | c02_determinism |

## L. c06_full_br (commit 128ae4c; Colab 2026-12-03; revision v8)

Archive `NashGAT_revision_128ae4c022_20261203T201322Z.zip` (SHA-256 `055ce4daa42d369ff973342079af9ac6cf2f17c723e540a623bfd0538e54c3b4`, 359 entries, no checkpoints). Imported with `import_colab_results.py --no-checkpoints` into `results/revision/colab/commit_128ae4c022/c06_full_br/` (352 files) and `session_logs/2026-12-03T201322Z/`. Independent audit `scripts/revision/analyse_c06.py` → `results/revision/analysis/c06_audit.json`:

| # | Check | Result |
|---|---|---|
| L1 | Manifest (352 files), producing commit, clean checkout, campaign status | all hashes match; 70/70 complete, 0 failed/blocked; commit 128ae4c022a4…; final status 2026-12-03T20:13:06Z |
| L2 | Run outputs and markers | 140/140 `DONE.json` output hashes; 70/70 markers (rc 0, commit, output hash) |
| L3 | Source models | 70/70: `DONE.json` model hash = `nashconv.json` source hash = c04 `DONE.json` `model.pt` hash = SHA-256 of the `model.pt` bytes re-hashed from the c04 archive (`…20261203T003622Z.zip`) |
| L4 | Protocol parameters | `network_br_v1`, 12 agents, 20 deviation episodes, 20 evaluation episodes, seeds 50000–50019 for every model, dev-seed offset 0; 840 agent records; `br_state.json` identical to `nashconv.json` per agent; raw and clipped sums recompute |
| L5 | Simulator | every source identity `deterministic-v1`, module `a48c3476…`; session module `a48c3476…`; session wheel `59d87f03…` = content-addressed copy in `artifacts/cityflow/`; build log: "wheel from cache" (no recompilation) |
| L6 | Recovery | one session loss at ≈ 14:30 UTC (new session build log 14:33:44, restart 14:41:21–24). The 8 NashGAT-MARL jobs running at that time (started 13:48–13:56) were restarted once and resumed at the next unfinished agent from `br_state.json` (≈ 1,640 s of completed work kept per job; the interrupted agent recomputed from scratch). Each agent's result is a pure function of (model, agent, seeds) under the deterministic build (cross-process bit-exactness shown in c02_pilot at the same commit), so the resumed jobs are equivalent to uninterrupted ones; there is no uninterrupted twin to compare bit for bit. The other 62 jobs ran once. |
| L7 | Statistics | protocol v1.1 §4/§6 exactly: raw sum Ŝ per run (unit = training run), Welch + Holm; F2 Holm over 2 (Holm over 4 incl. the ATT tests as sensitivity: unchanged); F3 read as all 21 pairs (Holm 21), NashGAT-vs-6 (Holm 6) as sensitivity; Mann–Whitney; Hedges' g with bootstrap CI (10,000, seed 0); TOST ±0.5 per agent (±6 on Ŝ); clipped sums secondary. |
| L8 | Ambiguity recorded | §6 says "F3: exploitability between the methods of RQ1" without listing the pairs. Both readings are reported; the only conclusion that depends on the reading (NashGAT-MARL less exploitable than MAPPO: p_Holm21 = 0.10, p_Holm6 = 0.029) is **not claimed**. |
| L9 | Factual error in the submitted manuscript | Agent order = sorted intersection ids (`RoadNet.agents`). Corners {0, 2, 9, 11}, edges {1, 3, 5, 6, 8, 10}, interior {4, 7}. The submitted subset {0, 1, 5} is corner/edge/edge, not corner/edge/interior as written. Corrected in Sec. 4 and in the notebook comment on agent 5; regression test `test_jinan_intersection_types_and_submitted_subset`. |

**Results (confirmatory).** Mean raw Ŝ (clipped): Mix-MAPPO −4.15 (2.04), Mix-GAT-MAPPO −2.39 (3.50), IPPO 0.07 (4.33), NashGAT-MARL 15.37 (18.70), Nash-MAPPO 24.85 (28.74), MAPPO 34.36 (37.26), GNN-MAPPO 56.04 (56.85). F2: NashGAT-MARL − Mix-GAT-MAPPO +17.76 [11.17, 24.35], Nash-MAPPO − Mix-MAPPO +29.00 [19.35, 38.64], both p_Holm2 = 9.6e-5 (MW 1.8e-4). F3 (Holm 21): NashGAT-MARL lower than GNN-MAPPO, higher than IPPO, Mix-MAPPO, Mix-GAT-MAPPO; not different from MAPPO or Nash-MAPPO. 21/21 pairs have the same significance with clipped sums. These figures reproduce the user's independent analysis exactly.

**Interpretation limits.** Negative raw sums (Mix-MAPPO 9/10 runs, Mix-GAT-MAPPO 7/10) mean the 20-episode deviation learner made deviating agents worse; true per-agent exploitability terms are ≥ 0. No profile is certified as an equilibrium. Estimates compare what an equal small budget can extract; c07 tests budget sensitivity for IPPO/MAPPO/NashGAT-MARL only (mixing controls not in the frozen design).

**Exploratory.** Subset {0, 1, 5} has a mean gain per agent 0.54 [0.34, 0.74] below the 12-agent mean (70 runs pooled, descriptive) and underestimates Ŝ for every method with positive Ŝ; method order nearly preserved (τ = 0.90). Gains differ little by intersection type; within-run Spearman (baseline queue cost vs gain) −0.54 … 0.13. Externality (sum over deviations of the change in others' return): −7.2 NashGAT-MARL, −7.3 GNN-MAPPO, −2.0 … −0.2 other team/mixing methods, +2.6 IPPO. Welfare: Spearman(Ŝ, ATT) = 0.87 over 70 runs; within-method r = 0.48 (p = 2e-5); no welfare–stability trade-off.

## M. c07_br_sensitivity (commit 128ae4c; Colab 2026-12-03/05; revision v9)

Archive `NashGAT_revision_128ae4c022_20261205T063805Z.zip` (SHA-256 `ba9a49f0f9197ce8f7024fdc6f3de33296cce4d8af9ec1fc5359f23092a7ab55`, 279 entries, no checkpoints). Imported with `import_colab_results.py` into `results/revision/colab/commit_128ae4c022/c07_br_sensitivity/` (272 files) and `session_logs/2026-12-05T063805Z/`. Independent audit `scripts/revision/analyse_c07.py` → `results/revision/analysis/c07_audit.json`:

| # | Check | Result |
|---|---|---|
| M1 | Manifest, producing commit, clean checkout, campaign status | 272/272 hashes match; commit 128ae4c022a4…, `git_dirty` false; 54/54 complete, 0 failed/blocked; final status 2026-12-05T06:37:29Z; session return code 0 |
| M2 | Run outputs and markers | 108/108 `DONE.json` output hashes (plus the 18 c06 reference outputs re-verified); 54/54 markers (rc 0, commit, output hash) |
| M3 | Source models | 63/63 (54 c07 + 9 c06 references): `DONE.json` model hash = `nashconv.json` source hash = c04 `DONE.json` `model.pt` hash |
| M4 | Protocol parameters | design of protocol §4 exactly: IPPO, MAPPO, NashGAT-MARL × seeds 0–2; b20 init 1, b50 init 0/1, b100 init 0/1, b200 init 0; job arguments (`--episodes`, `--dev-seed-offset`, 20 evaluation episodes, seed base 50000, all agents) match the directory; training-curve length = budget for every agent; `br_state.json` = `nashconv.json` per agent; raw and clipped sums and every gain (J_br − J_base) recompute; 648 c07 deviations, 56,160 deviation-training episodes |
| M5 | Pairing across budgets | the 12 baseline returns J_base of each model are bit-identical in all 6 c07 conditions and in c06 (54/54): every gain is paired on the same evaluation episodes across budgets and initialisations |
| M6 | Simulator | every source identity `deterministic-v1`, module `a48c3476…`; last-session module `a48c3476…`; session wheel `59d87f03…` = content-addressed copy in `artifacts/cityflow/`; build log: "wheel from cache" (no recompilation) |
| M7 | Recovery | two Colab sessions (first start 2026-12-03T23:24:30Z; second session environment check 2026-12-04T23:17:07Z). 16 jobs started twice and resumed at the next unfinished agent from `br_state.json`; the interrupted agent was recomputed from its own seed (deterministic build, as for c06 L6). 31.2 h elapsed; 189.8 process-hours summed over jobs (forecast v0.8: 167 median, 188 p90). |
| M8 | Statistics | protocol §9: exploratory, CIs only, no Holm family; unit = training run (3 per method, t-intervals with 2 df); agents and episodes never replicates. Agent-level z for initialisation differences uses the two paired SEs combined as if independent (overstates noise; labelled). Training-curve slope tests are descriptive. |
| M9 | Not imported | `nashgat_results.zip` (SHA-256 `b6482ed6…`, 377 entries) in the same folder is the Part 9 bundle of the original pipeline (QueueSim, seeds 0–4, no manifest, no commit identity). It is not a protocol campaign and was not imported or used. |

**Results (exploratory).** Mean raw Ŝ at 20/50/100/200 episodes (initialisation 0; budget 20 = c06): IPPO −0.8/3.9/12.2/20.3, MAPPO 29.1/76.0/123.0/174.4, NashGAT-MARL 11.3/50.4/90.2/134.8. Every one of the 9 models increased at every step; R² of Ŝ on log₂(budget) ≥ 0.91 per run; increment per doubling 50→100 vs 100→200: 47.1 vs 51.4 (MAPPO), 39.9 vs 44.6 (NashGAT-MARL), 8.3 vs 8.1 (IPPO), i.e. **no levelling off at 200 episodes**. All 72 MAPPO/NashGAT-MARL deviations gained more at 200 than at 100; 35/36 deviating agents per method still had a rising training return over the second half at 200 (descriptive). IPPO: 11.0 of 12 agents per run with CI > 0 at 200, Ŝ = 20.3 [13.1, 27.4]. Method order IPPO < NashGAT-MARL < MAPPO in all 7 conditions; NashGAT-MARL − MAPPO never separated (Welch CI includes 0); ratio of means 0.39 (b20) → 0.77 (b200). Initialisation: at b20 the between-initialisation share of the variance of Ŝ is 14 % (MAPPO), 26 % (NashGAT-MARL), and NashGAT-MARL per-agent gains are negatively correlated across initialisations in 2 of 3 runs; from b50 the share is 1–5 % and per-agent gains correlate 0.86–0.89 (NashGAT-MARL, b100). No method mean moved by more than 8.3 between initialisations.

**Consequences for the manuscript.** The c06 values are strongly conservative lower estimates of what a deviating agent can gain; IPPO is exploitable but the least exploitable of the three; the comparisons of c06 (F2, F3) are comparisons at an equal 20-episode budget and remain so. Nothing in c07 bears on the mixing controls (not in the frozen design).

## N. c05_reward_mixing, c08_ablations, c10_communication (commit 128ae4c; Colab 2026-12-05/06; revision v10)

Archive `NashGAT_revision_128ae4c022_20261206T020433Z.zip` (SHA-256 `3fdf8498fcf0bbd02f1a148d0bc9aaa40644ff4c1e32fff5f687e3944e0efeb1`, 1,244 entries, 230 checkpoints). Imported with `import_colab_results.py` (manifest and commit verified) into `results/revision/colab/commit_128ae4c022/{c05_reward_mixing, c08_ablations, c10_communication}/` (417 + 752 + 66 files) and `session_logs/2026-12-06T020433Z/`. The 230 `*.pt` checkpoints are kept locally and verified, but not versioned (`.gitignore`). Independent audit `scripts/revision/analyse_c05_c08_c10.py` → `results/revision/analysis/c05_c08_c10_audit.json` (752 checks, 0 failures):

| # | Check | Result |
|---|---|---|
| N1 | Manifest, producing commit, clean checkout, campaign status | 3/3 manifests (every hash matches); commit 128ae4c022a4…, `git_dirty` false; c05 40/40, c08 70/70, c10 8/8 jobs complete, 0 failed or blocked; session return codes 0 |
| N2 | Markers and run outputs | 118/118 markers (rc 0, commit, output hash); 115/115 training runs: `DONE.json` identity (commit, clean, `deterministic-v1`, module `a48c3476…`, `crn` evaluation), every listed output hash (230 checkpoints verified locally), `RUN_IDENTITY.json` = `DONE.json` |
| N3 | Scientific configuration | for every run, the flattened `config.json` differs from the c04 run of the same base method and seed **only** in the intended entries: `nash_lambda` (0, 0.25, 1.0), `actor_encoder`/`edge_features`/`comm_gate`/`comm_mu` (ablations, μ sweep), `critic=central`, `mix_alpha` (0.1, 0.5), `episodes=1000`, `comm_fail_prob=0.3`. Labels, output paths and the evaluation-suite switch are excluded from the comparison. |
| N4 | Evaluation | 20 stochastic CRN episodes + 1 greedy episode per run, on the c04 evaluation seeds; conservation identity holds in every evaluation; 6,295 scheduled vehicles |
| N5 | Budget continuation (c05) | 15/15: `init_state_sha256` = the c04 `training_state.sha256` of the same method and seed; episodes 0–249 of `history.csv` bit-identical to c04 (all columns except timings); 1,000 episodes |
| N6 | Frozen-policy evaluation (c10) | The 30 evaluated runs are the c04 runs (same `DONE.json` identity). Design: p ∈ {0, 0.1, 0.3, 0.5, 1}, seeds 70000–70009. **The p = 0 results are bit-identical** (ATT, completed trips, ΣJ, messages) to the c04 cross-evaluation in CityFlow of the same policies on the same seeds. The c06 baseline costs used post hoc come from the same `model.pt`. |
| N7 | Simulator | last-session module `a48c3476…`, wheel `59d87f03…` installed from the content-addressed cache (no recompilation); every run identity records the same build |
| N8 | Recovery | c05: 7 continuation jobs (MAPPO s3, s4; NashGAT-MARL s0–s4) were interrupted by the end of the Colab session and resumed from verified checkpoints at episodes 820–970 (bit-exact resume path, c02_pilot). c08: no interruption. Elapsed time and summed final-attempt time: c05 10.2 h and 26.7 process-h; c08 5.1 h and 39.4 process-h; c10 6.7 process-h (comm_eval ≈ 1 h per method). |
| N9 | **c10 PYTHONPATH correction** | First attempt of `comm_gnn_mappo`, `comm_nashgat`, `comm_mix_gat_mappo` (2026-12-05T09:57Z): rc 1 after 3.4 s, `ModuleNotFoundError: No module named 'nashgat'`, raised in `common.verify_run` before any policy was loaded or any episode simulated. *Cause:* at 128ae4c, `comm_eval.py` adds only `scripts/revision` to `sys.path`, and `verify_run` imports `nashgat.envs.cityflow_backend` before `load_run` adds the repository root. *Correction:* in the next Colab session (environment check 2026-12-05T19:08Z), `PYTHONPATH` was set to the repository checkout (`/content/nashgat_work/repo`) before the campaign cell. The three jobs then re-ran unchanged (same `cmd_sha256` in the markers, 19:30–20:31Z). *Provenance:* this changed an environment variable only. The manifest records commit 128ae4c, `git_dirty` false and that commit's code fingerprint, and N6 shows the p = 0 outputs identical to c04. *Other campaigns:* the scripts of c09, c11 and c12 (`run_traffic.py`, `run_br.py`, `transfer_eval.py`, `benchmark.py`, `regime_eval.py`) add the repository root themselves, so they do not need the variable; setting it is harmless. The code at 128ae4c is not changed, since that commit is frozen. |
| N10 | Statistics (protocol §9 vs §12, R1-05) | §9 makes c05, c08 and c10 exploratory: no confirmatory test, no Holm family, CIs. §12 maps R1-05 to "c08 (10 seeds), Holm within the ablation family, per-seed values shown". Both are applied, and the choice does not depend on the results. The five ablations of the submitted paper, each against the full model on nominal stochastic ATT, are Holm-adjusted over these 5 tests: a family-wise safeguard, still exploratory and not part of F1–F4. Sweeps (λ, μ; 5 seeds) and all secondary quantities (greedy ATT, ΣJ, messages) get CIs only. Equivalence only by TOST ±5 s (§6). The unit is the training run. Within-run changes (budget, message loss) use paired t-intervals; comparisons between configurations use Welch, with Mann–Whitney and Hedges' g as sensitivity. The c10 edge-stability statistic and its seed-permutation reference (10,000, seed 0) are those of protocol v1.1. The decomposition of the activation pattern and its relation to the c06 local costs are **post hoc and descriptive**, added after seeing a near-zero mean correlation with pairwise values of ±0.99. |

**Results (exploratory).**
- **c08 ablations** (10 seeds each).
  - *Without the regulariser (λ = 0):* +15.1 s [7.9, 22.4], p_Holm = 0.005, Mann–Whitney p = 2×10⁻⁴, g = 2.0; all 10 runs slower than every full-model run; ΣJ −84 [−122, −46]; not different from GNN-MAPPO (+2.1 [−5.4, 9.7]).
  - *The other four ablations* are equivalent to the full model within ±5 s (TOST p ≤ 0.006, p_Holm = 1): w/o attention +1.1 s, w/o GNN (MLP actor) −0.5 s, static graph +1.4 s, μ = 0 −0.7 s.
  - *Sweeps (5 seeds):* λ = 0.25 and λ = 1 are equivalent to λ = 0.5. μ = 0.01, 0.05 and 0.2 give 1.67, 1.29–1.34 and 0.68 messages per agent and decision at equivalent ATT. The static graph sends 2.83 messages, so the gates cut messages by 54 %.
  - *Greedy (secondary, one episode per run):* w/o attention 668 s against 436 s (+232 [90, 374], uncorrected p = 0.003; 9/10 runs above FixedTime against 3/10). The preliminary statement "removing graph attention strongly degrades greedy performance" holds for greedy execution only; it is not a stochastic-ATT effect.
- **c05** (5 seeds).
  - *Budget 250 → 1000 episodes:* IPPO 284.3 → 278.1 (−6.2 [−7.6, −4.8]), MAPPO 317.2 → 286.2 (−31.0 [−38.3, −23.6]), NashGAT-MARL 311.8 → 287.8 (−24.1 [−26.8, −21.3]); every run improved. The preliminary 311.83 → 287.77 s is confirmed.
  - *Between methods:* NashGAT-MARL − MAPPO goes from −5.4 [−12.6, 1.9] at 250 episodes to +1.5 [0.4, 2.7] at 1000; NashGAT-MARL − IPPO from 27.5 to 9.7 [8.6, 10.9]. At 1000 episodes greedy execution no longer harms MAPPO (283 s) or NashGAT-MARL (286 s).
  - *Critic vs reward:* IPPO with a central critic 280.5 s (−3.8 [−5.5, −2.1] vs IPPO); MAPPO − IPPO-central +36.7 [29.4, 44.0].
  - *α sweep:* Mix-MAPPO 292.5/283.7/281.7 s and Mix-GAT-MAPPO 295.3/285.7/284.8 s at α = 0.1/(1/3)/0.5. Each is faster than its gap-regularised counterpart at every α, by 16.5–30.5 s. Second matched pair, λ = 1 vs α = 0.5: NashGAT-MARL +28.4 [26.4, 30.5] s.
- **c10** (10 runs per method).
  - *Removing all messages (p = 1):* NashGAT-MARL −0.30 [−0.69, 0.10], Mix-GAT-MAPPO −0.55 [−0.70, −0.41], GNN-MAPPO −1.03 [−1.67, −0.39] s. Every p and method is equivalent to 0 within ±5 s (TOST p < 10⁻⁶); ΣJ rises by 2.5 to 5.9. The preliminary "no substantial degradation" is confirmed; for two methods it is in fact a small improvement.
  - *Retraining with loss:* NashGAT-MARL trained with 30 % message loss: +1.2 [−1.8, 4.2] s under that loss.
  - *Gates (R2-26):* NashGAT-MARL transmits at 46 % of decisions, independently of the local queue (quintiles 0.47 → 0.45; r = −0.01 [−0.05, 0.03]). Mix-GAT-MAPPO transmits at 20 %, less when its queue is long (0.26 → 0.15; r = −0.08, negative in 10/10 runs).
  - *Phase switching with vs without received messages:* 0.928 vs 0.931 (NashGAT-MARL); 0.873 vs 0.897 (Mix-GAT-MAPPO, lower in 10/10 runs).
  - *Stability (R1-04):* mean pairwise Spearman of the 34 edge-activation rates is 0.89 for Mix-GAT-MAPPO (permutation 95 % reference [−0.05, 0.06]) and 0.02 for NashGAT-MARL (p = 0.20).
  - *Post hoc:* one spatial axis carries 89 % (NashGAT-MARL) and 94 % (Mix-GAT-MAPPO) of the within-run variance of agent rates. This axis is the network's load pattern (c06 local costs, Spearman 0.98 between runs). In Mix-GAT-MAPPO, busy intersections transmit less in 10/10 runs (ρ = −0.84). NashGAT-MARL's rates track load with |ρ| ≥ 0.6 in 8/10 runs, but with a run-dependent sign (5 positive, 5 negative). Between-agent differences are small (within-run SD 0.03).

**Practical advantages actually demonstrated.** *Within NashGAT-MARL:*
- λ > 0 (any value in 0.25–1) lowers ATT by about 15 s relative to λ = 0;
- the gates with the μ penalty cut messages by 54 % relative to a static graph at equivalent ATT.

*Against baselines (confirmatory F1–F3 at 250 episodes):*
- faster than GNN-MAPPO and MAPPO, and less exploitable than GNN-MAPPO;
- slower and more exploitable than IPPO and both mixing controls;
- slower than MaxPressure.

The exploratory campaigns weaken the remaining advantages:
- the MAPPO advantage disappears at 1000 episodes;
- plain mixing supplies the regulariser's benefit more effectively at every coefficient tested;
- the messages saved have no measurable control value.

**Consequences for the manuscript.**
- The ablation, mechanism and communication paragraphs, Tables `cf_ablations`, `cf_mechanisms` and `cf_comm` and Figures `cf_ablations`, `cf_budget` and `cf_comm` were added to Sec. 7, all labelled exploratory.
- The c05/c08/c10 `\revpending` markers were removed; only c11 remains pending.
- Discussion, Conclusions and Abstract were updated, each with one or two sentences.
- No confirmatory conclusion changes.
- c12 evaluates the 250-episode c04 policies, as pre-registered, so its findings concern that budget. c05 shows that the team-reward methods change most with budget.

## O. c11_scalability (commit 128ae4c; Colab 2026-12-06; revision v11)

Archive `NashGAT_revision_128ae4c022_20261206T175050Z.zip` (SHA-256 `dc236afec003b2039bfbfb8a3085167f41650a36cfddb168fea20c42d46e33c2`, 359 entries, 62 checkpoints). Imported with `import_colab_results.py` (manifest and commit verified) into `results/revision/colab/commit_128ae4c022/c11_scalability/` (352 files) and `session_logs/2026-12-06T175051Z/` (5 files). The 62 `*.pt` checkpoints are kept locally and verified, but not versioned (`.gitignore`). Independent audit `scripts/revision/analyse_c11.py` → `results/revision/analysis/c11_audit.json` (232 checks, 0 failures).

| # | Check | Result |
|---|---|---|
| O1 | Manifest, producing commit, campaign status | Every manifest hash matches; commit 128ae4c022a4…, `git_dirty` false. 40/40 jobs complete, 0 failed or blocked. One attempt per job: no failure, interruption or resume. Session return code 0. |
| O2 | Markers | 40/40 (rc 0, commit, output hash). |
| O3 | Hangzhou training (25 runs) | `DONE.json` identity: commit, clean checkout, `deterministic-v1`, module `a48c3476…`, `crn` evaluation, 250 episodes. Every listed output hash matches (checkpoints verified locally). `RUN_IDENTITY.json` = `DONE.json`. Each `config.json` equals the c04 run of the same method and seed **except** the network (`args.city`, roadnet and flow files `Hangzhou/4_4`). Evaluation: 20 stochastic + 1 greedy episode, conservation holds, 2,983 scheduled vehicles. |
| O4 | New York fine-tuning (6 runs) | Same identity checks. The config equals c04 except network (`NewYork/28_7`, flow `anon_28_7_newyork_real_double.json`), 50 episodes and 5 evaluation episodes. `init_actor_sha256` equals the `model.pt` hash in the `DONE.json` of the c04 run of the same method and seed (3/3 IPPO, 3/3 NashGAT-MARL). Evaluation seeds 20000–20004 (crn, condition 0) and 21000 (greedy). 10,675 scheduled vehicles. |
| O5 | Zero-shot transfer (6 files) | Each file holds the 10 c04 runs of its method. Each run's identity equals its c04 `DONE.json` identity (loaded through `verify_run`). Seeds 80000–80004 for every run, method and city. 5 episodes per run, conservation holds. |
| O6 | Benchmarks (3) | CityFlow, one torch thread, CPU, 5 methods. The three bench jobs ran one after the other **before** any other job (13:35–13:45Z, no overlap), as `exclusive` requires. |
| O7 | Demand | Same scheduled vehicles within each city across training, transfer and fine-tuning: Hangzhou 2,983; New York 10,675. |
| O8 | Simulator | Session module `a48c3476…`, wheel `59d87f03…` installed from the content-addressed cache (no recompilation). |
| O9 | **Comparability of the New York evaluation seeds** | By construction at 128ae4c, the fine-tuned runs are evaluated on seeds 20000–20004 (`run_traffic.py --eval-protocol crn`), the zero-shot transfer on 80000–80004 (`transfer_eval.py`). The c04 Hangzhou transfer used 28000–28009. Fine-tuned and zero-shot values therefore start from the same model but are **not** paired by episode. The size of a pure seed-set effect was estimated rather than assumed. (i) The same 30 c04 models on Hangzhou, seeds 28000–28009 (c04) vs 80000–80004 (c11), paired by model: mean changes −0.22, −0.14 and +0.56 s (IPPO, MAPPO, NashGAT-MARL), at most 0.6 s. (ii) The first training episode of each fine-tuning run is collected with the unmodified c04 actor, before any update, on a third seed. Its ATT differs from the zero-shot value of the same model by +4.6 s [−24, 33] (IPPO) and +2.9 s [−41, 47] (NashGAT-MARL). The New York episode-to-episode SD is 7–9 s. The fine-tuning changes (−68 and +331 s) exceed these effects by one to two orders of magnitude. The comparison is reported as unpaired by episode, paired by model. |
| O10 | Statistics | Protocol §9: exploratory, CIs only, no Holm family. The unit is the training run (Hangzhou 5, transfer 10, fine-tuning 3 per method). Between independent groups: Welch, plus Mann–Whitney and Hedges' g (bootstrap 10,000, seed 0) for the Hangzhou comparisons with NashGAT-MARL. Within the same model: paired t-intervals. TOST ±5 s only for equivalence. The hypotheses on generalisation are stated as hypotheses; none was tested by intervention. |
| O11 | Costs | Single-episode, single-run benchmarks (Colab CPU, one thread). Inference is the median of 200 joint actor forward passes on one real observation, excluding the simulator. The memory value (`rss_mb`) is the process resident set size after each method, with methods run in sequence in one process: it is an upper bound and is not attributable exactly per method, so it is not interpreted. |

**Results (exploratory).**
- **Hangzhou training** (5 runs per method).
  - *Means:* IPPO 311.5 s [310.7, 312.2], GNN-MAPPO 325.8, MAPPO 326.2, NashGAT-MARL 327.1 [322.1, 332.1], Nash-MAPPO 330.1.
  - *NashGAT-MARL comparisons:*
    - vs IPPO: +15.6 [10.6, 20.6] (Mann–Whitney p = 0.008, g = 4.9);
    - vs MAPPO: +0.9 [−4.0, 5.9] (TOST p = 0.044, equivalent);
    - vs GNN-MAPPO: +1.2 [−3.7, 6.2];
    - vs Nash-MAPPO: −3.0 [−7.9, 1.9].
  - *Gap to IPPO:* the NashGAT-MARL − IPPO gap is smaller than on Jinan for the same seeds (27.5 s).
  - *Variability:* between-run SD on Hangzhou 0.6–1.9 s for four methods and 4.0 s for NashGAT-MARL, the only method more variable than on Jinan (1.5 s, seeds 0–4).
  - *Greedy (one episode per run):* IPPO 309, NashGAT-MARL 338, GNN-MAPPO 372, MAPPO 402, Nash-MAPPO 549 s; between-run SD up to 109 s.
  - *Convergence:* every method still improved by 0.9–1.9 s between training episodes 200–224 and 225–249, so training had not fully converged.
- **Zero-shot transfer** (10 c04 runs per method, 5 episodes).
  - *Hangzhou:* IPPO 330.3, MAPPO 349.4, NashGAT-MARL 345.0 s. Transfer gap (transferred − trained on Hangzhou): IPPO 18.8 [16.8, 20.8], MAPPO 23.2 [19.7, 26.8], NashGAT-MARL 17.9 [11.3, 24.6] s. The graph actor does not transfer better than the MLP actors.
  - *New York:* IPPO 1240.8 [1204.9, 1276.8], MAPPO 1312.3, NashGAT-MARL 1312.4 s. NashGAT-MARL − IPPO is +71.5 [34.0, 109.1]; NashGAT-MARL − MAPPO is 0.1. The network is heavily oversaturated: 25–27 % of the scheduled vehicles complete their trip, and about 1,900 are still waiting to enter at the end.
- **New York fine-tuning** (3 runs per method, 50 episodes).
  - *IPPO:* −68.3 s [−123.5, −13.1], 3/3 runs improved; completed trips 2,873 → 3,349.
  - *NashGAT-MARL:* +330.8 s [193.7, 467.8], 3/3 runs degraded; completed trips 2,661 → 678.
  - *NashGAT-MARL training curves:* ATT left the zero-shot value by more than 50 s at episodes 4, 4 and 8. The approximate KL per update reached 0.06–0.5, against at most 0.004 for IPPO. Logged entropy is not used as evidence: IPPO's also rose during fine-tuning (0.6–0.9 → 1.4–1.5), and NashGAT-MARL's includes the gate.
- **Costs** (Table `cf_cost`).
  - *Inference* per network decision: NashGAT-MARL 0.77 / 0.69 / 1.26 ms (Jinan / Hangzhou / New York); GNN-MAPPO 0.66 / 0.53 / 0.94; MLP actors 0.11–0.19. From 12 to 196 intersections the time grows ×1.4–1.8, so it falls per agent. Against the 10 s decision interval it is negligible.
  - *Parameters:* the MAPPO/Nash-MAPPO centralised critic grows by exactly 4,224 per intersection (59,785 / 76,681 / 837,001). The graph critic (36,361), the IPPO local critic (6,921) and every actor are independent of N.
  - *Update time on New York:* IPPO 0.87, GNN-MAPPO 7.9, NashGAT-MARL 8.2, MAPPO 19.9 s per episode.
  - *Simulator share:* 74–95 % of the episode time.
  - *Training time:* 0.43–0.54 h per 250-episode Hangzhou run and 1.2–1.4 h per 50-episode New York fine-tuning, with 8 parallel workers.
- **Architecture: specific or shared.**
  - *Shared by all five methods:* a parameter-shared actor whose size is independent of the network, hence transfer to any topology.
  - *Shared by GNN-MAPPO and NashGAT-MARL:* the constant-size graph critic, and message passing (without control value, c10).
  - *Specific to NashGAT-MARL:* the gates (Hangzhou 0.51 vs 3.00 messages per agent and decision for GNN-MAPPO) and the regulariser.
  - *Cost specific to NashGAT-MARL:* the largest actor (27,785 parameters) and the slowest inference (×1.35 GNN-MAPPO, ×7 IPPO on New York).
  - *Not demonstrated:* a performance advantage of any graph component on the larger networks, or a smaller transfer gap.

**Possible reasons for the poor generalisation (hypotheses, not tested).**
1. Out-of-distribution observations: the fixed observation scale, with New York queues far beyond those seen on Jinan.
2. Messages without control value (c10, c08), so a graph actor has no route to a transfer advantage.
3. Dilution of team-reward credit over 196 agents (c05: the team reward costs 37 s on Jinan).
4. Fine-tuning with an untrained critic and gap term (`--init-actor` copies the actor only).

Hypotheses 3 and 4 are confounded with the architecture because MAPPO was not fine-tuned. Separating these explanations would need new runs outside the frozen protocol: a demand-matched New York, message removal on Hangzhou, MAPPO fine-tuning and critic pre-training.

**Operations.** First start 13:35Z, last end 17:50Z: 4.26 h elapsed and 26.0 process-hours with 8 workers. Process-hours by part: benchmarks 0.16, Hangzhou training 13.2, transfer 4.1, New York fine-tuning 8.4.

**Consequences.**
- *Manuscript.* The c11 `\revpending` markers are replaced:
  - Sec. 5 Complexity gives the measured costs;
  - Robustness and Transfer points to the new paragraph;
  - Sec. 7 has the new paragraph "Larger networks, transfer and fine-tuning", Tables `cf_scal` and `cf_cost` and Figure `cf_scal`;
  - the practical-advantage paragraph, Discussion, Conclusions and Abstract each gain one or two sentences.
- *Leftover marker.* A c05 `\revpending` left in the QueueSim "Congestion" paragraph (missed in v10) is replaced with the c05 results.
- *Pending markers.* No `\revpending` remains.
- *Reviewer matrix.* R2-21, R2-22, R2-24 and R2-25 are resolved: 39/39 comments resolved.
- *Confirmatory conclusions.* No confirmatory conclusion changes.

## P. c12_operating_regimes (commit f8a7a5d; evaluation of frozen c04 policies; Colab 2026-12-07; revision v12)

Pre-registered, exploratory and post-confirmatory (`revision/C12_PREREGISTRATION.md`, SHA-256 `458b19e3…`, unchanged). Not one of the protocol campaigns c04–c11; F1–F4 are not affected.

**Archives.**
- Final: `NashGAT_revision_f8a7a5dd21_20261207T030608Z.zip` (SHA-256 `99842686c97beb8492a3ce7c26753551654ae037f4b968941b0fa38d0f6db6db`, 1,641 entries). Imported with `import_colab_results.py` (manifest and commit verified) into `results/revision/colab/commit_f8a7a5dd21/c12_operating_regimes/` (1,634 files) and `session_logs/2026-12-07T030608Z/` (5 files).
- First attempt (failed): `NashGAT_revision_f8a7a5dd21_20261207T000648Z.zip` (SHA-256 `bc0b0182f6a1a02d57863551f569e21eb023cd14689af792dab55976f313f165`, 162 entries, no result). Kept as a record in `results/revision/colab/commit_f8a7a5dd21/c12_attempt1_failed_20261207T000648Z/`.

Independent audit `scripts/revision/audit_c12.py` → `results/revision/analysis/c12_audit.json` (22 checks, 0 failures). Pre-registered analysis `scripts/revision/analyse_c12.py` → `c12_analysis.json`. Descriptive companions → `c12_supplementary.json`.

| # | Check | Result |
|---|---|---|
| P1 | Status, manifest, markers | 153/153 jobs complete, 0 failed or blocked; every one of the 1,634 manifest hashes matches; commit f8a7a5dd2149…, `git_dirty` false. 153 markers with rc 0, the commit and the hash of their `DONE.json`. Session return code 0. |
| P2 | **First attempt and Jinan line endings** | See P2 below. Every job log holds exactly two attempts. Attempt 1 (00:02–00:07Z) ended rc 1 with `ProvenanceError: …/Jinan/3_4/roadnet_3_4.json differs from the file used at commit 128ae4c022`, raised by `check_environment` **before any policy was loaded**; no episode was simulated. Attempt 2 (00:20–03:06Z) ended rc 0 in every job. The attempt-1 archive (0/153 complete, 153 failed) has the same commit, a clean checkout and the same code fingerprint, and its logs equal the first block of the final logs. |
| P3 | Source models | For the 50 runs: `model_sha256` in every result = `C12_SOURCE_MANIFEST.json` = `model.pt` hash in the imported c04 `DONE.json` (50/50). Every result names source commit 128ae4c, CityFlow `deterministic-v1` / `a48c3476…`, the pinned pre-registration and the manifest hash. |
| P4 | Evaluation seeds and conditions | Every condition of every controller: seeds 90000–90009, 10 episodes, definition and `condition_sha256` equal to `regimes_design.py`. |
| P5 | Same vehicles | For each of the 200 (condition, episode) pairs, the vehicle list (SHA-256) is identical for the 50 models and both rules. E1/E3: 6,295 vehicles, one list for all episodes. E4: a different realisation per episode, mean volume ×1.149, ×1.297, ×1.500, ×1.220 (W–E), ×1.276 (N–S), as pre-registered. |
| P6 | Conservation | 10,400 episodes, all conserved, no schedule mismatch. See deviation D1. |
| P7 | Reproduction of c04 | At `noise_0`, FixedTime 477.23574265289915 s and MaxPressure 280.0004765687053 s in all 10 episodes, **bit-identical** to the c04 references computed at 128ae4c in Colab. The 50 learned models at `noise_0` differ from their c04 nominal value (other seeds, 20000–20009) by −0.57 to +0.03 s on average per method; at σ = 0.1 and at the failure pair {4, 7}, by at most 0.6 s. At ×1.3 demand the c12 values are 3.1–4.4 s lower for every method (other demand realisations). |
| P8 | Perturbation levels | MaxPressure `detector_noise_sd_vehicles` = 20σ in every E1 episode and 0 elsewhere; FixedTime reads nothing. |
| P9 | Simulator | Session module `a48c3476…`, wheel `59d87f03…` (validated build, no recompilation). |

**P2. Jinan data: line endings (correction made in Colab by the author, documented here).**
- *Cause.* The pinned data hashes in `C12_SOURCE_MANIFEST.json` (`roadnet 93e6dfd1…`, `flow 73d19e34…`) were taken by `make_c12_manifest.py` from `results/dataset_validation.json`. That file was produced on the Windows working copy, where Git (`core.autocrlf = true`) had converted the CoLight files to CRLF. The CoLight repository (commit `04440b72…`) stores them with LF, and the Colab notebook clones them with LF (`roadnet 55abc036…`, `flow 23373963…`). The c12 check therefore compared LF bytes with CRLF hashes and refused, correctly, to run. The error was in the preparation of the manifest (2026-12-04), not in Colab.
- *Correction.* Before attempt 2, the author converted the two Jinan files of the Colab data directory from LF to CRLF. No JSON value was changed, the data check was not disabled or relaxed, and the manifest and pre-registration were not modified (both unchanged at f8a7a5d; the `nashgat` package and the checkout are clean). The data directory is outside Git (`data/raw/`), so the checkout stayed clean.
- *Verification (local, reproducible).* Converting the upstream LF blobs to CRLF gives exactly the pinned hashes, and both versions parse to identical JSON (`c12_audit.json`, check "Jinan data"). The simulations are unaffected: the deterministic rule controllers reproduce the c04 values bit for bit (P7), and the learned models reproduce their c04 nominal travel times within 0.6 s.
- *Limit.* The conversion itself was made by hand in the Colab session and is not logged in the archive; it is established by the author's account, by the attempt-1 error and by the bit-identical reproduction.
- *Prevention.* For future manifests, data hashes should be taken with line endings normalised, or from the Colab session.

**Deviation D1 (analysis script, 2026-12-07; pre-registration unchanged).** The pre-registered analysis stopped at its integrity check "an episode reports a vehicle schedule mismatch or a conservation failure". All 10,400 episodes were conserved. The learned-policy episodes store the conservation flag as the float 1.0 (the evaluator averages per-episode metrics), the rule episodes as the boolean `True`, and the script tested `is not True`. The test now requires the flag to equal exactly 1 (and the mismatch to equal 0), whatever its type. The rule itself (no episode may fail), every family, test, threshold and decision rule are unchanged; `analyse_c12.py` is not pinned by the manifest, and the change is marked in the code. c04 stored the same flag as 1.0.

**Statistics.** As pre-registered: unit = training run (10 per method); Welch against learned comparators; one-sample t against rules (rule = fixed reference on the same episodes); families P (120 tests) and S (114), each Holm; practical threshold −5 s; attribution to NashGAT-MARL only if it is also "better, practical" than MAPPO in the same condition; crossover along E1, E3 (every placement of a k) and E4. Companion analyses (claims check, c04 consistency, noise comparability, secondary outcomes) are descriptive and outside P and S.

**Results.**
- **Counts (P, 120 tests):** 23 better-practical, 1 better below threshold, 25 not significant, 71 worse. Of the 23: 20 against FixedTime, 2 against MaxPressure (σ = 0.3, 0.5), 1 against MAPPO (failure pair {4, 7}).
- **Rank:** NashGAT-MARL is never first among the 7 controllers. Best rank 4/7 (σ = 0.2, 0.3, 0.5); 5/7 in every failure condition, at the reference and at ×1.15; 6/7 at ×1.3, ×1.5 and both directional demands.
- **E1, observation noise.**
  - Against IPPO, Mix-MAPPO, Mix-GAT-MAPPO: worse at σ = 0, 0.1, 0.2 (+9 to +29 s); not significant at σ = 0.3 and 0.5 (+3.1 to +8.3 s), but not equivalent either (TOST p 0.36–0.89). No crossover.
  - Against MAPPO: −2.1 to −6.1 s, never significant. No crossover.
  - Against MaxPressure with detector noise: +31.9, +13.0, −2.8 (n.s.), **−12.0 [−17.3, −6.7]** (p_Holm 0.017), **−21.9 [−32.8, −11.0]** (p_Holm 0.037). Pre-registered crossover at **σ = 0.3** (6 vehicles SD per reading); interpolated sign change σ = 0.18 [0.17, 0.20]. **Not specific**: MAPPO is also below MaxPressure (−7.0 and −19.8 s), and IPPO and both mixing controls are further below it, already from σ = 0.1 (IPPO 294.8 vs 300.3 s).
  - Degradation at σ = 0.5: NashGAT-MARL 28.8, MAPPO 25.8, Mix-GAT-MAPPO 46.8, IPPO 48.4, Mix-MAPPO 54.2, MaxPressure 82.5 s. S family: smaller than IPPO's (−19.6 [−30.2, −9.0], p_Holm 0.040) and Mix-MAPPO's, not different from MAPPO's (+3.0 [−8.3, 14.3]).
- **E3, controller failures.** NashGAT-MARL − IPPO by number of failed intersections (mean over placements): 27.8 (k = 0), 21.9, 18.1, 17.3, 10.2 s (k = 6), significantly worse in all 10 placements; the same pattern against both mixing controls and MaxPressure. No crossover. Against MAPPO: better-practical only at the c04 pair {4, 7} (−7.2 [−10.9, −3.4]) and better below threshold at one k = 6 placement (−2.8). S family: degradation significantly smaller than IPPO's in all 10 placements (by ≥ 5 s in 8: −7.9 to −20.9 s; −4.4 and −2.0 s at the single failures 10 and 6); against MAPPO, not different in 8 placements and slightly larger in 2 ({6}: +1.3 s; {0, 1, 5, 6, 9, 11}: +3.6 s).
- **E4, demand.** Worse than IPPO, both mixing controls and MaxPressure in all 5 conditions; the gap to IPPO grows with demand (38.8, 54.8, 79.6 s at ×1.15, ×1.3, ×1.5; +51.2 W–E, +50.8 N–S). At ×1.5 its entry backlog is the largest of the learned methods (161 vehicles vs 102 for IPPO). S family: it degrades more than IPPO, both mixing controls and MaxPressure in all 5 conditions (+6.5 to +51.9 s), not differently from MAPPO.
- **Dominance on means** (descriptive; reference, mean and worst-condition ATT, c06 exploitability, messages): IPPO, Mix-MAPPO and Mix-GAT-MAPPO dominate NashGAT-MARL on every criterion; NashGAT-MARL and MAPPO do not dominate each other.

**Comparability of the noise models (E1).**
- The noise SD per reading is the same in vehicles (20σ), Gaussian, unclipped and independent, for the learned observations and for MaxPressure's detectors.
- Asymmetries: (i) MaxPressure takes an unfiltered argmax of a sum of noisy readings at every decision, and its outgoing-road counts enter as occupancy ×10/capacity; (ii) **the graph actors with edge features (NashGAT-MARL, Mix-GAT-MAPPO) also read the edge features (occupancy of the connecting road, queued share), which E1 does not perturb**; the MLP actors have no such channel.
- Descriptive contrasts (each confounds the channel with the actor): under the same mixed reward, Mix-GAT-MAPPO degrades 3.6–7.4 s less than Mix-MAPPO; NashGAT-MARL degrades like MAPPO, which has no edge channel. The smaller degradation goes mainly with the team-reward component, but the asymmetry is not negligible and is a limitation of E1. It was part of the pre-registered design and is not corrected retrospectively.

**Consequences.**
- Pre-registered interpretation (§6): no crossover against any learned comparator in E1, E3 or E4. The advantage over MaxPressure at σ ≥ 0.3 is not specific to NashGAT-MARL; it is an advantage of the learned controllers over an unfiltered MaxPressure under this sensor model. The smaller degradation is an effect of team-reward training (shared with MAPPO), not of the regulariser, and never turns into an absolute advantage.
- c12 is limited to Jinan 3×4, the 250-episode c04 policies and these perturbation models.

**Operations.** Attempt 2: first start 00:20Z, last end 03:06Z, 2.77 h elapsed and 21.7 process-hours with 8 workers (estimate 31). Attempt 1 cost about 5 min.

## Q. c09_conflict (commit 128ae4c; Colab 2026-12-07; revision v13)

**Source.** The archive is `c09_conflict-20261208T060240Z-1-001.zip`, SHA-256 `90958942…`, downloaded directly from the Drive campaign folder (not the notebook's export ZIP, so there are no session logs).
- `import_colab_results.py` accepted it: 307/307 files match `MANIFEST.json`; the producing commit is 128ae4c, identified by commit with a matching code fingerprint; `git_dirty` false; logs present.
- Imported into `results/revision/colab/commit_128ae4c022/c09_conflict/`. The 40 checkpoints `*.pt` stay local (git-ignored); their hashes are in the manifest.
- Analysis plan: `revision/C09_ANALYSIS_PLAN.md`, committed before the run (d3e37ad). Analysis: `scripts/revision/analyse_c09.py`, which writes `c09_analysis.json`, `c09_table.tex` and `figures/c09_conflict.{pdf,png}`.

| # | Check | Result |
|---|---|---|
| Q1 | Campaign status | 40/40 complete, 0 failed, 0 blocked, commit 128ae4c |
| Q2 | Output hashes (`DONE.json`) | 185/185 verified |
| Q3 | Markers (rc 0, commit, output hash) | 40/40 |
| Q4 | Run identity | commit 128ae4c, clean, CityFlow deterministic-v1, module `a48c3476…` (validated), 250 episodes, CRN evaluation over 20 episodes |
| Q5 | Configuration against c04 (same method and seed) | 20/20 differ only in `demand_scale` 1.5, `departure_jitter` 30, robustness skipped, label/tag/output directory and the derived config hash |
| Q6 | Each best response bound to its own c09 model | 20/20: `model_sha256` = `source_model_sha256` = the run's `model.pt` hash; the source config hash and `source_run` path match |
| Q7 | Best-response protocol | 20/20: network_br_v1, 12 agents, budget 20, 20 paired evaluation episodes (seeds 50000–50019), offset 0; raw and clipped sums recompute from the 240 per-agent records |
| Q8 | Conservation, schedule | 0 mismatches, conservation in every run |
| Q9 | Scheduled vehicles | identical across the four methods for each seed (9,438 / 9,375 / 9,477 / 9,458 / 9,470 for seeds 0–4; 1.5 × 6,295 = 9,442) |

**Finding Q9 (property of the frozen code, not an error).**
- The ×1.5/jitter transformation is drawn once when the environment is built, from `cfg.seed` = the run seed. `env.reset()` is never called with a seed, so the demand is not redrawn (`nashgat/envs/traffic_env.py`, `_departures`, `reset`).
- `load_run` rebuilds the environment with the same seed, so the best response faces the same realisation.
- Consequently:
  - each seed index has one demand realisation, shared by the four methods, their evaluation and their best responses, so the comparison between methods is matched;
  - evaluation uses the training realisation; the 20 CRN episodes vary the policies' and the simulator's random streams, not the vehicles. This is as at nominal demand, where the real flow file is fixed;
  - the ±30 s jitter is a per-seed perturbation, not per-episode noise;
  - the variance between runs includes the variance between the five demand realisations.
- This is stated in the manuscript.

**Operations.**
- First start 12:06Z, last end 23:03Z on 2026-12-07: 10.9 h elapsed.
- Process time: trainings 14.5 h, best responses 27.5 h, ≈ 42 process-h. The estimate was 45–66 process-h and 6–9 h wall-clock (conservatively 10.5 h).
- 28 `KeyboardInterrupt` session stops; 24 jobs had 2–3 starts.
  - Trainings resumed from verified checkpoints (e.g. `resumed_at_episode: 240`).
  - Best responses resumed at the next agent, and the interrupted agent was recomputed.
- Final outputs are hash-verified; bit-exact resume was validated in c02 (J5).

**Results (exploratory; 5 runs per method; 95 % intervals; NashGAT-MARL minus the other method).**

| | IPPO | Mix-MAPPO | NashGAT-MARL | MAPPO |
|---|---|---|---|---|
| ATT ×1.5 (s) | 378.8 [369.6, 388.0] | 383.5 [375.6, 391.5] | 447.5 [434.1, 460.9] | 508.9 [482.8, 534.9] |
| ATT nominal, c04 seeds 0–4 | 284.3 | 283.7 | 311.8 | 317.2 |
| Raw BR sum ×1.5 (primary) | −4.8 [−38.3, 28.6] | −34.9 [−65.0, −4.8] | −9.6 [−75.8, 56.6] | 140.1 [53.8, 226.4] |
| Clipped BR sum ×1.5 (secondary) | 21.2 | 7.7 | 57.1 | 149.2 |
| Raw BR sum nominal, c06 seeds 0–4 | −0.1 | −5.9 | 13.5 | 29.4 |
| Agents with CI > 0 (of 12) | 2–7 | 1–3 | 4–6 | 7–11 |
| Worst-agent return | −179.1 | −166.3 | −217.5 | −237.6 |
| Gini of per-agent queue | 0.244 | 0.274 | 0.222 | 0.255 |
| Entry backlog at horizon | 149 | 254 | 324 | 768 |

- **ATT, NashGAT-MARL minus each method:**
  - MAPPO −61.4 [−87.2, −35.6];
  - IPPO +68.7 [54.9, 82.5];
  - Mix-MAPPO +64.0 [50.5, 77.4].
  - Rank 3 of 4.
- **Raw BR sum (primary):**
  - MAPPO −149.7 [−241.1, −58.3];
  - Mix-MAPPO +25.3 [−39.9, 90.6];
  - IPPO −4.7 [−70.3, 60.8].
- **Clipped BR sum (secondary):**
  - MAPPO −92.1 [−166.3, −17.9];
  - Mix-MAPPO +49.5 [19.9, 79.0];
  - IPPO +35.9 [6.5, 65.3].
  - The clipped sum is biased upwards; noisy per-agent gains (median raw-sum SE 5–9) inflate it most for the least exploitable profiles.
- **Plan reading rule (§4):** better than MAPPO on ATT and on the raw sum; not better than Mix-MAPPO on either. **No specific benefit**: the advantage over MAPPO is the benefit of individual credit, which Mix-MAPPO supplies more effectively.
- **Change from nominal:**
  - ATT: every method is slower — IPPO +94.5, Mix-MAPPO +99.8, NashGAT-MARL +135.7, MAPPO +191.7 s.
  - Raw BR sum: it rose only for MAPPO (+110.7 [25.1, 196.3]); the others' intervals include 0.
- **Does the relative advantage over MAPPO grow? (post hoc, requested after the preliminary results; difference-in-differences, unpaired):**
  - The ATT gap to MAPPO widens by 56.0 s [30.1, 81.9]; in relative terms it goes from 1.7 % to 12.1 %.
  - The raw-BR gap widens by −133.8 [−225.6, −42.0].
  - Over the same change, the deficit to IPPO grows by 41.1 s [27.3, 54.9] and to Mix-MAPPO by 35.9 s [22.4, 49.3].
  - The share of the MAPPO-to-Mix-MAPPO ATT gap that NashGAT-MARL closes rises from 16 % to 49 %.
  - Reading: heavy congestion magnifies the value of individual credit. NashGAT-MARL, whose regulariser supplies individual credit in expectation (Proposition 5), captures part of it; plain mixing and IPPO capture more. The growth of the advantage over MAPPO is therefore not a NashGAT-specific effect.
- **Caveats for the nominal comparison:**
  - different trainings (unpaired);
  - c04 has 10 seeds and only 0–4 are used;
  - one fixed demand realisation per seed at ×1.5 against the single real flow at nominal;
  - BR estimates at budget 20 are strongly conservative lower estimates (c07), compared only at equal budget.
- **Welfare–stability:** Spearman ρ(ATT, raw BR sum) over the 20 models is 0.67 [0.17, 0.91] at ×1.5, against 0.85 [0.58, 0.95] for the same methods and seeds at nominal demand. The relation persists; the intervals overlap.
- **Equity (descriptive):**
  - The worst-served intersection is worse under NashGAT-MARL than under IPPO (−38.4 [−62.2, −14.5]) and Mix-MAPPO (−51.2 [−61.5, −40.8]), and better than under MAPPO (+20.1 [8.8, 31.4]).
  - Its Gini is lowest (−0.05 against Mix-MAPPO), but on higher queues; it is not a fairer allocation in absolute terms.
- **Mechanism:** congestion appears as entry backlog (149–768 vehicles still waiting at the horizon) and lower throughput. The evaluator's spill-back fraction is 0 in every run, as at nominal demand, and is not interpreted.
- **Communication:** NashGAT-MARL sent 1.67 messages per agent and decision, against 1.34 at nominal (static graph 2.83).
- **Convergence:** the mean ATT of training episodes 225–249 minus 200–224 has an interval including 0 for IPPO, NashGAT-MARL and MAPPO; Mix-MAPPO was still improving (−4.8 [−8.3, −1.3]).

**Consequence.** c09 does not change F1–F4 or the practitioner guidance. Under heavy congestion NashGAT-MARL beats MAPPO by more than at nominal demand, on travel time and on exploitability, but stays slower than IPPO and Mix-MAPPO and is not less exploitable than either. c09 is a demand-stress test: all controllers keep the same reward, so it says nothing about controllers with genuinely different objectives.

**Timing of the c09 analysis plan.** `revision/C09_ANALYSIS_PLAN.md` (SHA-256 `8b3dbd11…`) was committed locally in d3e37ad at 2026-12-07T07:55:45Z, about four hours before the first c09 job started (12:06Z). That commit was not pushed before the run, so its timestamp is the author's local record and is not certified by a third party. The plan is therefore described as "written before the campaign ran", not as a public pre-registration; the only publicly pre-registered campaign of the revision is c12.

**Number check of the manuscript (2026-12-08).** About 310 quantitative claims in the CityFlow parts of the manuscript were checked against `results/revision/analysis/*.json`. There were no errors of sign, direction or confirmatory/exploratory status. Ten rounding or wording discrepancies were corrected in the text only, with no result changed: 27.6→27.5 s (twice), 24.8→24.7 s, TOST p≤0.006→≤0.007, 1.8–1.9→1.7–1.9, "1–2 s"→"0.9–1.9 s", μ=0.05 message rate 1.29→1.34 (seeds 0–4), the increment-per-doubling statement restricted to MAPPO and NashGAT-MARL, the IPPO/Mix-GAT-MAPPO swap in the order of Ŝ stated, "5–7"→"6–7 on average" negative gains, and the nominal Spearman ρ attributed to the same 20 models.
