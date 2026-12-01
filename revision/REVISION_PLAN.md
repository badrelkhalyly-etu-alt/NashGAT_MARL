# Revision plan — mathematics-4691211 (Major Revision)

Branch `major-revision-mathematics-4691211`, forked from tag `submitted-mathematics-4691211` (`e2f419d`).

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
| 1 | Mathematics: finite-horizon Prop. 1, total-variation (additive) bound, observation-level gap, rigorous Prop. 4 at objective, semi-gradient and PPO-update levels, shared-parameter effects; extended exact games with finite-difference tests | local (cheap) | next |
| 2.1 | CityFlow build and real Jinan episode | local Docker (smoke) and Colab nb 00 | **smoke done locally**; Colab run pending |
| 2.2 | Harmonised metrics across backends (per-vehicle accounting, residual and uninserted vehicles, waiting time, throughput, spill-back); yellow-timing test | local | next |
| 2.3 | QueueSim–CityFlow validation (rule-based policies and frozen policies) | Colab nb 03 | after 2.2 |
| 2.4 | Main CityFlow comparison (9 methods × 10 seeds) | Colab nb 04 | after the protocol freeze |
| 3 | Mechanisms behind the IPPO result: budget, reward mixing (plain and gradient-matched), critic, graph attention | Colab nb 05/08 | code next |
| 4 | Full-network best response, best-response budget sensitivity, estimator validation on exact games, paired evaluation | code local, run on Colab nb 06/07 | code next |
| 5 | Strategic-conflict scenarios (conflict index defined beforehand) | Colab nb 09 | design |
| 6 | Ablations with 10 seeds | Colab nb 08 | after the freeze |
| 7 | Communication: attempts, deliveries and failures logged separately; multi-seed analysis; interventions (no messages, shuffled content, random edges, matched random gates) | code local, run on Colab nb 10 | code next |
| 8 | Scalability: Hangzhou and New York, timing, latency | Colab nb 11 | later |
| 9 | Optional genuine NashConv-gradient extension (exact games first) | local | only if justified |
| 10 | Statistical analysis plan frozen before confirmatory runs | local | draft v0 |
| 11–13 | Reviewer 1, 2 and 3 specific items (R1-6 reference [11] resolved through Crossref) | local | partial |
| 15–18 | Manuscript (LaTeX `paper_mdpi/` and Word), response letter, cover letter, audit, SHA-256 manifest | local | at the end |

## Decisions required from the authors
1. Full text of the three reviewer reports, and the revision deadline.
2. Authorisation to push this branch to GitHub. Colab clones a pinned commit, so the notebooks cannot run before the push.
3. Google Drive folder for persistent results (default `MyDrive/NashGAT_revision/`).
4. Colab tier (free or Pro), or authorisation to run part of the campaign locally (14 CPUs; see COMPUTATIONAL_BUDGET.md).
