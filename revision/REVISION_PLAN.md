# Revision plan — mathematics-4691211 (Major Revision)

Branch `major-revision-mathematics-4691211`, forked from tag `submitted-mathematics-4691211` (`e2f419d`).

## Execution infrastructure (one notebook)
The existing `notebooks/NashGAT_MARL_Research.ipynb` (Colab badge in the README) is the only notebook. It is generated from the repository by `scripts/build_notebook.py`, and the CI checks that the two are in sync.
- Existing modes (`REPRODUCE_PAPER`, `FAST_DEMO`, `FULL_EXPERIMENT`) are kept.
- A new mode, `REVISION`, does everything `REPRODUCE_PAPER` does and then runs **Part 10 — Major revision campaigns**: selective execution through `REVISION_CAMPAIGNS`, persistence on Google Drive, resumable jobs, manifests.
- Part 3 now builds CityFlow with the pinned, validated procedure (`scripts/install_cityflow.sh`). `REVISION` mode refuses to fall back to QueueSim.
- Since revision v2, Part 10 runs the campaigns from a **git checkout of one pinned commit** (`REPO_COMMIT`), not from notebook cells. Manifests record the commit. Storage follows `USE_DRIVE`: Drive, or local storage with an automatic ZIP export and `RESTORE_ZIP`.
- Campaign job lists live in `scripts/revision/run_campaign.py`. Jobs have dependencies, atomic completion markers and `CAMPAIGN_STATUS.json`. Local import goes through `scripts/revision/import_colab_results.py`, which accepts the exported ZIP.
- The two separate notebooks created briefly on 2026-12-01 were merged into this notebook and removed.

## Principles
- Scientific validity comes before positive results. The paper's positioning follows the evidence: formal reduction, validated negative results, and cross-simulator measurement.
- Notebooks only orchestrate the repository scripts. All computation lives in `nashgat/` and `scripts/`.
- Each claim in the revised manuscript must trace to a raw artefact (CSV/JSON) and to a generating script.
- No result is reported unless it was executed. Colab results enter the repository only through the import script, together with their execution logs.

## Work packages and status

| WP | Content | Where it runs | Status |
|---|---|---|---|
| 0 | Preservation tag and branch; audit; reproduction of data, tests, rule-based rows, 68% figure | local | **done** (see SCIENTIFIC_AUDIT.md §A) |
| 0b | Reviewer traceability matrix | local | **blocked: full reviewer reports needed** (skeleton in place) |
| 1 | Mathematics: finite-horizon Prop. 1, total-variation (additive) bound, observation-level gap, rigorous Prop. 4 at objective, estimator and update levels, shared-parameter effects | local (cheap) | **drafted in the manuscript (§5)**; exact tests in `tests/test_revision_math.py`; finite-difference tests on exact games still to extend |
| 2.1 | CityFlow build and real Jinan episode | local Docker (smoke) and notebook Part 10 (c00) | **done on Colab** (2026-12-02, imported: `results/revision/colab/c00_cityflow_smoke`) |
| 2.1b | Cost benchmark on Colab | notebook Part 10 (c01) | **done on Colab** (imported: `results/revision/colab/c01_benchmark`); budget v0.2 |
| 2.2 | Harmonised metrics across backends (conservation, censored ATT = CityFlow definition, waiting time, delay, entry backlog, spill-back) | local | **code done** (audit F2–F5); definitions checked in a short local Docker CityFlow run made before the Colab-only policy. Confirmation on Colab is part of c03 (`validate_metrics`) |
| 2.2b | Parallel scaling (1/2/4/8 processes) and end-to-end pilot | notebook Part 10 (c02_scaling, c02_pilot) | **implemented**; a local Docker pilot (run before the Colab-only policy, interrupted) revealed one defect, now fixed (resume history compared a hash-order-dependent float). **Colab run pending** |
| 2.3 | QueueSim–CityFlow validation (rule-based policies on 6 demands, frozen policies, ranking) | notebook Part 10 (c03) | **implemented**; Colab run pending |
| 2.4 | Main CityFlow comparison (5 methods + 2 reward-mixing controls × 10 seeds) | notebook Part 10 (c04) | **implemented, gated** until the protocol freeze |
| 3 | Mechanisms behind the IPPO result: budget, reward mixing (plain and gradient-matched), critic, graph attention | notebook Part 10 (c05/c08) | code next |
| 4 | Full-network best response, best-response budget sensitivity, estimator validation on exact games, paired evaluation | code local, run on notebook Part 10 (c06/c07) | **network BR + paired evaluation implemented** (c06 gated); c07 and the estimator validation pending |
| 5 | Strategic-conflict scenarios (conflict index defined beforehand) | notebook Part 10 (c09) | design |
| 6 | Ablations with 10 seeds | notebook Part 10 (c08) | after the freeze |
| 7 | Communication: attempts, deliveries and failures logged separately; multi-seed analysis; interventions (no messages, shuffled content, random edges, matched random gates) | code local, run on notebook Part 10 (c10) | code next |
| 8 | Scalability: Hangzhou and New York, timing, latency | notebook Part 10 (c11) | later |
| 9 | Optional genuine NashConv-gradient extension (exact games first) | local | only if justified |
| 10 | Statistical analysis plan frozen before confirmatory runs | local | draft v0 |
| 11–13 | Reviewer 1, 2 and 3 specific items (R1-6 reference [11] resolved through Crossref) | local | partial |
| 15–18 | Manuscript (LaTeX `paper_mdpi/` and Word), response letter, cover letter, audit, SHA-256 manifest | local | at the end |

## Decisions required from the authors
1. Full text of the three reviewer reports, and the revision deadline. (`mathematics-4691211-peer-review.pdf` in the project folder is the manuscript as reviewed, not the reports.)
2. Pushes are done by the author.
3. Google Drive folder for persistent results (default `MyDrive/NashGAT_revision/`).
4. Colab Pro is used (8 logical CPUs, Python 3.12 runtime). Drive authentication failed in the first session, so light campaigns run on local storage with ZIP export.
