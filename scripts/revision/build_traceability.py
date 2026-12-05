"""Build the reviewer traceability matrix and the draft response to reviewers from ONE source.

    python scripts/revision/build_traceability.py

Inputs: revision/reviewers/original_reviewer_comments.txt (the 39 comments, verbatim) and the
per-comment assessment below. Outputs: revision/REVIEWER_TRACEABILITY_MATRIX.csv and
revision/RESPONSE_TO_REVIEWERS_DRAFT.md. The comment text is copied from the file, never
retyped; the script fails if the file does not contain exactly 6 + 26 + 7 comments.
Status vocabulary: RESOLVED (nothing left for this comment), PARTIALLY RESOLVED (text or
analysis done, an experiment of the frozen protocol still to run), REMAINING (the answer
depends on an experiment that has not run yet; it is implemented and scheduled).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "revision/reviewers/original_reviewer_comments.txt"
PEND = "not yet run (implemented; protocol v1.1 frozen; technical gate passed at commit 128ae4c)"

# id: (status, corrections completed, existing evidence, experiments required, manuscript changes still required,
#      remaining limitations, manuscript location)
A = {
    "R1-01": ("RESOLVED", "Action space defined as a in {0..7} selecting controllable light phases 1-8; phase 0 = automatic 3 s transition, not an action; 7 s of new phase after a change.",
              "Code check (SCIENTIFIC_AUDIT C1): n_actions = len(phases) - 1, action k -> light phase k+1.", "none", "none", "none",
              "Sec. 3 (Game, action item); Sec. 6 (Data)"),
    "R1-02": ("RESOLVED", "Paragraph 'Episode end': 360 x 10 s, last decision at 3590 s applies to the full interval; time-limit truncation with value bootstrapping; censored ATT; 492-546 of 6295 vehicles still in the network at the horizon.",
              "SCIENTIFIC_AUDIT C2; nashgat/envs/accounting.py (conservation checked every episode); released throughput (results/tables).",
              "none", "none", "none", "Sec. 3 (Episode end)"),
    "R1-03": ('RESOLVED', "Paragraph 'Counting messages': delivered vs attempted, self-loops never counted, failed links not delivered (penalty charged on the gate), no retransmission, one count per edge and decision.", 'Code: graph.attempt_cost / comm_cost; evaluate() reports attempted, delivered and failed messages; test_message_accounting_separates_attempted_delivered_and_failed. c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): under 30% link failure, attempted vs delivered per agent and decision reported (GNN-MAPPO 2.83 vs 1.98; NashGAT-MARL 1.30 vs 0.90; Mix-GAT-MAPPO 0.57 vs 0.39).', 'none', 'none', 'none', 'Sec. 3 (Counting messages); Sec. 7 (Training in CityFlow, Communication)'),
    "R1-04": ("PARTIALLY RESOLVED", "Text and captions state that Figs. 6-8 are single-run illustrations that cannot establish stability.",
              "comm_eval.py --traffic-analysis records per-edge activation rates per run (test_communication_traffic_analysis_is_consistent).",
              f"c10_communication: edge-activation stability across 10 training runs ({PEND}).",
              "Replace or complement Figs. 6-8 with the multi-seed stability result after c10.", "Stability is measured on CityFlow-trained policies, not on the submitted QueueSim runs.",
              "Sec. 7 Communication; captions of Figs. 6-8"),
    "R1-05": ("PARTIALLY RESOLVED", "Text: patterns 'indicative only', wide intervals cannot support a ranking; Nash-MAPPO lambda=2.0 interval declared uninformative (one collapsed seed).",
              "Table 3 per-seed values; Figs. 11-13.", f"c08_ablations: 5 ablations x 10 seeds, lambda/mu sweeps x 5 seeds ({PEND}).",
              "Report c08 with Holm correction within the ablation family.", "Until c08, ablation conclusions rest on 3 seeds.", "Sec. 7.1"),
    "R1-06": ("RESOLVED", "Reference [11] (Applied Soft Computing vol. 204, issue dated after the manuscript) replaced by an earlier equivalent: Shen et al., IEEE Access 11 (2023) 145085-145100, hierarchical Nash-Stackelberg game with MARL for network-wide signal control.",
              "Crossref record of the new reference (DOI 10.1109/ACCESS.2023.3345448) and OpenAlex abstract, checked 2026-12-02; SCIENTIFIC_AUDIT D.",
              "none", "none", "Full texts of the closest works still not read (only abstracts and metadata).", "Introduction; reference [11]"),
    "R2-01": ("RESOLVED", "Paragraph 'What Propositions 1 and 2 add': the inequality is a direct consequence of the performance-difference lemma (not claimed as new); contributions are the finite-horizon form (Z_T), the explicit coverage condition with counterexample, and the delimitation of what a critic gap can certify.",
              "Exact tests: tests/test_revision_math.py (PDL identity, bounds, counterexamples).", "none", "none",
              "Proposition 1 is not a usable certificate.", "Sec. 5"),
    "R2-02": ("RESOLVED", "Stated that C_i cannot be estimated on-policy and may be infinite (C_t <= pi_min^-t); no numerical use; additive bound without density ratios with an exact informativeness study.",
              "tv_informativeness.py (200 exact models; traffic worst case eta* = 1.4e-4); test_concentrability_grows_at_most_like_pi_min_power_t.",
              "none", "none", "The bounds are not practically informative for the traffic controllers.", "Sec. 5"),
    "R2-03": ("RESOLVED", "New Corollary (mixing dynamics): with Dobrushin coefficients kappa_t of the deviated kernel, TV(d', d) <= sum eps_k prod kappa_m; horizon-independent if kappa < 1. Quantified: median factor 0.97/0.79/0.71 at eps = 0.01/0.1/0.3; traffic eta* rises to 2.4e-4 (kappa 0.99) or 1.2e-3 (kappa 0.9).",
              "test_mixing_refinement_of_the_additive_bound (20 exact models, both deviation types); results/revision/math/tv_informativeness.json.",
              "none", "none", "kappa of the traffic game cannot be computed; a practically informative bound remains open (stated).", "Sec. 5, Corollary 1"),
    "R2-04": ("RESOLVED", "Paragraph 'Estimating versus optimising exploitability': best responses only for estimation after training; the critic gap is the only training quantity and is never reported as an estimate.",
              "Sec. 4 (best-response protocol); Proposition 5.", "none", "none", "none", "Sec. 5"),
    "R2-05": ("RESOLVED", "Explicit statement: NashGAT-MARL as implemented is reward shaping (critic-based reward mixing + communication budget), not a Nash-equilibrium learning algorithm; no convergence claim.",
              "Proposition 5 (a)-(e); bit-exact regression test of (c); exact polymatrix games.", "none", "none", "none", "Sec. 5 (after Prop. 5); Discussion"),
    "R2-06": ("RESOLVED", "Paragraph on the consequences of Proposition 5 (Proposition 4 of the submitted version): reward shaping, no advantage over explicit mixing in expectation, lower exploitability not attributable to equilibrium selection.",
              "test_prop4_gap_term_equals_matched_selfish_pg_in_full_training; polymatrix experiments (Figs. 9-10).", "none", "none", "none", "Sec. 5"),
    "R2-07": ('RESOLVED', 'Theory: no advantage in expectation over explicit team/individual mixing; differences only through the estimator (Prop. 5(b)). Empirical answer in CityFlow (confirmatory F2, ATT and exploitability): the explicit weighted combination is better on both.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): Nash-MAPPO 29.0 s slower than Mix-MAPPO [24.1, 33.8], NashGAT-MARL 26.1 s slower than Mix-GAT-MAPPO [25.0, 27.1], both p_Holm < 1e-6. c06_full_br (Colab, commit 128ae4c, 70/70 jobs, 840 agent deviations; results/revision/analysis/c06_analysis.json): best-response sum higher by 29.0 [19.4, 38.6] (Nash-MAPPO vs Mix-MAPPO) and 17.8 [11.2, 24.3] (NashGAT-MARL vs Mix-GAT-MAPPO), both p_Holm = 1e-4. Exact games: semi-gradient gap and reward mixing coincide.', 'none (c05 alpha sweep is exploratory and only adds coefficient sensitivity)', 'none', 'Exploitability compared at a 20-episode best-response budget. c07 (IPPO, MAPPO, NashGAT-MARL) shows that absolute values grow several-fold up to 200 episodes without changing the order of those methods; the mixing controls were not in c07, so whether their near-zero sums persist at larger budgets is unknown.', 'Sec. 5; Sec. 7 Training in CityFlow; Discussion; Conclusions'),
    "R2-08": ('RESOLVED', 'QueueSim is kept only as the original reference condition, with its limits stated; all seven methods were retrained in CityFlow under the frozen protocol and are the confirmatory results of the revision.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json); c03_simulator_validation (8035f7e); technical validation of the deterministic CityFlow build (128ae4c: c02_determinism, c02_pilot).', 'none (c05-c11 add further CityFlow evidence)', 'none', 'One network (Jinan 3x4) for training; QueueSim results kept as reference.', 'Intro limitation; Sec. 6 Simulator; Sec. 7.2; Sec. 7 Training in CityFlow'),
    "R2-09": ("RESOLVED", "Validation with identical network, demand and controllers: rule-based controllers on 6 demands, 15 frozen policies in both simulators, harmonised metrics (ATT identical to CityFlow's get_average_travel_time).",
              "Tables 4-6, Fig. 14; results/revision/analysis/c03_analysis.json; analyse_c03.py. c02_determinism (128ae4c): the 12 rule-based CityFlow runs give identical ATT and completed trips with the stock and the patched build; QueueSim control unchanged.", "none (c04 adds CityFlow-trained policies)", "none",
              "3 training seeds per method; stock CityFlow build for the frozen-policy re-evaluation (aggregate equality with the patched build shown for rule-based runs only); QueueSim optimistic under congestion.", "Sec. 6 Simulator; Sec. 7.2"),
    "R2-10": ("RESOLVED", "Travel time, completed trips (throughput), halting vehicles (queues) and entry backlog reported for both simulators; spill-back decomposed into road-level saturation, lane-level blocking, insertion backlog (storage-blocked vs rate-limited bounds) and blocked discharge (Sec. 7.2, 'Lane-level diagnostics').",
              "Tables 4-6 (completed trips and halting vehicles); c03b_spillback (Colab, commit 128ae4c, 24 runs): road-level saturation 0 in CityFlow, 0.55-0.67% (QueueSim, FixedTime +30%); lane-start blocking 1.37-1.43% of lane-seconds (CityFlow, FixedTime +30%); backlog 0.83-0.88 M veh-s (CityFlow) vs 0.022-0.031 M (QueueSim), storage-blocked share 0-77% (CityFlow, bounds) vs 82-84% (QueueSim); blocked discharge 0 in all runs.",
              "none (c04 reports throughput, queues and backlog for CityFlow-trained methods with the same accounting)", "none",
              "Diagnostics cover rule-based controllers on one network; learned controllers not instrumented; CityFlow does not expose the lane of a waiting vehicle (bounds only); blocked discharge never observed, so its effect cannot be assessed in these scenarios.", "Sec. 7.2"),
    "R2-11": ('RESOLVED', 'Confirmatory F4: the seven CityFlow-trained methods ranked identically in CityFlow and QueueSim; submitted QueueSim-trained comparison (tau = 0.8) kept as exploratory.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): Kendall tau = 1.0, exact one-sided permutation p = 1/5040; matched seed-block bootstrap 95% range [0.81, 1], P(tau = 1) = 0.49; pairs not separated in CityFlow: IPPO-Mix-MAPPO, Nash-MAPPO-NashGAT-MARL; QueueSim 10.5-24.8 s faster for every method.', 'none', 'none', 'Ranking of method means on one network and demand; no claim of absolute equivalence or of equivalence under heavier congestion.', 'Abstract; Sec. 7.2; Sec. 7 Training in CityFlow; Conclusions'),
    "R2-12": ('PARTIALLY RESOLVED', 'Credit-dilution explanation labelled a hypothesis; CityFlow training did not remove the IPPO advantage, and plain reward mixing (alpha = 1/3) closed the gap to IPPO, consistent with the credit-assignment reading.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): IPPO 284.3 s, Mix-MAPPO 283.4 s (not different, p_Holm21 = 0.21), MAPPO 317.6 s; training curves; exact-game equivalence with reward mixing.', 'c05 (reward alpha 0.1/0.5, IPPO + central critic, 1000 episodes) (not yet run (implemented; protocol v1.1 frozen; technical gate passed at commit 128ae4c)).', 'Mechanism analysis after c05.', 'Mechanism not demonstrated; associations only.', 'Sec. 7 Congestion; Sec. 7 Training in CityFlow'),
    "R2-13": ('PARTIALLY RESOLVED', 'Graph attention gave no measured advantage in QueueSim or CityFlow; message loss barely matters (<= 0.4 s), suggesting the messages carry little decision-relevant information here.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): GNN-MAPPO 7.5 s slower than MAPPO (exploratory, p_Holm21 = 0.012); Mix-GAT-MAPPO 2.6 s slower than Mix-MAPPO; 30% message loss changes ATT by <= 0.4 s. Ablations (3 seeds, QueueSim).', 'c08 (10-seed ablations incl. w/o GNN, w/o attention), c10 (p = 1, no messages; traffic analysis) (not yet run (implemented; protocol v1.1 frozen; technical gate passed at commit 128ae4c)).', 'Report after c08/c10.', 'Explanation not established.', 'Sec. 7 Training in CityFlow; Discussion'),
    "R2-14": ('PARTIALLY RESOLVED', "Simulator factor answered (same pattern after training in CityFlow); reward factor partly answered (matched plain mixing reaches IPPO's level); budget and critic still open.", 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json).', 'c05 (budget 1000, alpha sweep, IPPO + central critic) (not yet run (implemented; protocol v1.1 frozen; technical gate passed at commit 128ae4c)).', 'Results on budget and critic after c05.', 'Budget and critic not yet tested.', 'Sec. 7 Congestion; Sec. 7 Training in CityFlow; Discussion'),
    "R2-15": ('RESOLVED', 'Stated explicitly in the Abstract, Discussion and Conclusions: the only measured advantage is bandwidth relative to an always-on graph controller (68% fewer messages in QueueSim, 54% in CityFlow, with lower ATT and lower estimated exploitability); no advantage over MAPPO in QueueSim, 5.5 s in CityFlow; slower and more exploitable than IPPO and both plain mixing controls; the matched gated mixing control is faster, sends fewer messages and is less exploitable.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): messages per agent and decision 2.83 / 1.29 / 0.56 (GNN-MAPPO / NashGAT-MARL / Mix-GAT-MAPPO). c06_full_br (Colab, commit 128ae4c, 70/70 jobs, 840 agent deviations; results/revision/analysis/c06_analysis.json): raw best-response sums 56.0 / 15.4 / -2.4 for the same three methods.', 'none', 'none', 'No efficiency or stability advantage over simpler alternatives was found.', 'Abstract; Sec. 7 Training in CityFlow; Discussion; Conclusions'),
    "R2-16": ('RESOLVED', 'Answered directly: the three agents were not chosen by a statistical design. The submitted description was also wrong: in the agent order used by the code, {0, 1, 5} are one corner and two edge intersections, not a corner, an edge and an interior intersection; corrected in Sec. 4. The revision replaces the subset by all 12 agents in CityFlow.', 'c06_full_br (Colab, commit 128ae4c, 70/70 jobs, 840 agent deviations; results/revision/analysis/c06_analysis.json); intersection types from the Jinan road network (4 corner {0,2,9,11}, 6 edge {1,3,5,6,8,10}, 2 interior {4,7}).', 'none', 'none', 'QueueSim results (reference condition) still use the 3-agent subset.', 'Sec. 4 Measuring Exploitability; Sec. 7 Training in CityFlow'),
    "R2-17": ('RESOLVED', 'Answered with all 12 agents: the subset {0, 1, 5} is not representative. Its mean gain per agent is 0.54 [0.34, 0.74] below the 12-agent mean (pooled over 70 runs, descriptive), so the scaled subset underestimates the network sum for every method with a positive sum (NashGAT-MARL 9.6 vs 15.4), while ordering the method means almost identically (Kendall tau = 0.90). Gains differ little by intersection type and are not larger at more congested intersections.', 'c06_full_br (Colab, commit 128ae4c, 70/70 jobs, 840 agent deviations; results/revision/analysis/c06_analysis.json): Table cf_agents (gains by corner/edge/interior, subset vs full); within-run Spearman between baseline queue cost and gain from -0.54 to 0.13.', 'none', 'none', "Local congestion measured by the agent's baseline return (queue-based), not by a separate queue log.", 'Sec. 4; Sec. 7 Training in CityFlow'),
    "R2-18": ('RESOLVED', 'Exploitability evaluated across all 12 agents of every CityFlow-trained model (confirmatory F2/F3).', 'c06_full_br (Colab, commit 128ae4c, 70/70 jobs, 840 agent deviations; results/revision/analysis/c06_analysis.json): raw sums Mix-MAPPO -4.1, Mix-GAT-MAPPO -2.4, IPPO 0.1, NashGAT-MARL 15.4 [9.2, 21.6], Nash-MAPPO 24.8, MAPPO 34.4, GNN-MAPPO 56.0; F3 (Holm over 21 pairs): NashGAT-MARL less exploitable than GNN-MAPPO, more exploitable than IPPO and both mixing controls, not different from MAPPO and Nash-MAPPO.', 'none', 'none', 'Estimates are lower bounds within the policy class at a 20-episode budget, strongly conservative by c07 (6-12x larger at 200 episodes for MAPPO and NashGAT-MARL, no plateau); no equilibrium certificate.', 'Sec. 4; Sec. 7 Training in CityFlow'),
    "R2-19": ('RESOLVED', 'Budget sensitivity measured for IPPO, MAPPO and NashGAT-MARL (seeds 0-2, all 12 agents) at 20, 50, 100 and 200 episodes, with the same paired evaluation episodes. The estimates did not converge: every run rose at every step, close to linearly in log(budget), with no shrinking increment per doubling; 200 episodes gave 6x (MAPPO) and 12x (NashGAT-MARL) the 20-episode sums, and IPPO went from about 0 to 20.3 [13.1, 27.4]. The order IPPO < NashGAT-MARL < MAPPO was the same at every budget. The manuscript now calls the 20-episode values strongly conservative lower estimates and states that IPPO is exploitable too.', 'c07_br_sensitivity (Colab, commit 128ae4c, 54/54 jobs, 648 agent deviations, 56,160 deviation-training episodes; results/revision/analysis/c07_analysis.json, audit c07_audit.json): mean S at 20/50/100/200 episodes: IPPO -0.8/3.9/12.2/20.3, MAPPO 29.1/76.0/123.0/174.4, NashGAT-MARL 11.3/50.4/90.2/134.8; increment 100->200 vs 50->100: 51.4 vs 47.1 (MAPPO), 44.6 vs 39.9 (NashGAT-MARL); all 72 MAPPO/NashGAT-MARL deviations gained more at 200 than at 100; Table cf_br_budget, Figure br_budget.', 'none', 'none', 'Exploratory, 3 runs per method (2 df); no plateau reached, so even 200-episode values are lower estimates of unknown distance to the true terms; the mixing controls and the other 3 methods were not in the frozen design, so their near-zero 20-episode sums are not checked at larger budgets.', 'Sec. 4; Sec. 7 Training in CityFlow (Best-response budget and initialisation); Abstract; Conclusions'),
    "R2-20": ('RESOLVED', 'Both sources of uncertainty are now reported. Evaluation: per-agent paired t-intervals over 20 common evaluation episodes, number of agents with intervals above/below zero, between-run t-intervals and Welch tests with runs as units (c06). Optimisation: a second independent initialisation of the deviation learner at 20, 50 and 100 episodes (c07). At 20 episodes it accounts for 14% (MAPPO) and 26% (NashGAT-MARL) of the variance of S over runs and initialisations, and NashGAT-MARL per-agent gains are not reproducible (negatively correlated across initialisations in 2 of 3 runs); from 50 episodes the share is 1-5% and the differences are of the order of the evaluation noise. No method mean moved by more than 8.3, and the method order never changed.', 'c06_full_br (Colab, commit 128ae4c, 70/70 jobs, 840 agent deviations; results/revision/analysis/c06_analysis.json): Tables cf_exploit and cf_exploit_tests. c07_br_sensitivity (Colab, commit 128ae4c, 54/54 jobs, 648 agent deviations, 56,160 deviation-training episodes; results/revision/analysis/c07_analysis.json, audit c07_audit.json): initialisation analysis (between-initialisation SD, agent-level z, correlation of per-agent gains).', 'none', 'none', 'One initialisation per run in the confirmatory tests (c06); the agent-level z ignores the positive correlation of paired evaluations, so it overstates evaluation noise; 3 runs per method.', 'Sec. 4; Sec. 7 Training in CityFlow (What the estimates do and do not show; Best-response budget and initialisation)'),
    "R2-21": ("RESOLVED", "Paragraph distinguishing architectural scalability (holds by construction) from performance generalisation (not observed).",
              "Table 2 (Hangzhou); New York results.", "none (c11 adds data)", "none", "none", "Sec. 7 Robustness and Transfer"),
    "R2-22": ('PARTIALLY RESOLVED', 'Hangzhou 4x4: zero-shot transfer now evaluated for all 70 CityFlow-trained models, 10 episodes each.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): Hangzhou ranking Mix-MAPPO 325.5, Mix-GAT-MAPPO 330.0, IPPO 330.5, NashGAT-MARL 344.5, Nash-MAPPO 346.4, MAPPO 349.5, GNN-MAPPO 350.7 s (between-seed SD 1.2-7.5 s).', 'c11: New York repeated transfer and fine-tuning, Hangzhou training (not yet run (implemented; protocol v1.1 frozen; technical gate passed at commit 128ae4c)).', 'Add New York results after c11.', 'New York still one episode per QueueSim-trained actor.', 'Sec. 7 Robustness and Transfer; Sec. 7 Training in CityFlow'),
    "R2-23": ('RESOLVED', 'Variability across demand conditions reported with between-seed SD for 10 seeds in CityFlow (two other Jinan flow files, +30% demand) and for 5 seeds in QueueSim (Table 2); the submitted claim of an unchanged ranking was corrected.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): robustness table (SD 0.9-13.8 s); NashGAT-MARL fourth under both flow files, sixth under +30% demand. results/tables/robustness.csv (QueueSim).', 'none (c09 adds a x1.5 stress scenario, exploratory)', 'none', 'Three demand variants on one network.', 'Sec. 7 Robustness and Transfer; Table 2; Sec. 7 Training in CityFlow'),
    "R2-24": ('PARTIALLY RESOLVED', 'Plausible explanation stated as untested hypothesis (Jinan-specific queue scales and phase timings); in CityFlow, the graph methods again gained nothing from communication after transfer to Hangzhou.', 'c04_cityflow_main (Colab, commit 128ae4c, 70/70 runs; results/revision/analysis/c04_analysis.json): Hangzhou transfer, 10 seeds x 10 episodes per method.', 'c11 (Hangzhou training, New York fine-tuning) (not yet run (implemented; protocol v1.1 frozen; technical gate passed at commit 128ae4c)).', 'Report after c11.', 'Explanation untested.', 'Sec. 7 Robustness and Transfer; Sec. 7 Training in CityFlow'),
    "R2-25": ("REMAINING", "Complexity paragraph announces measured training and inference times.", "Jinan training cost measured (c01 benchmark; c02_scaling_repeat at 128ae4c: 272 episodes/h with 1 process, 1964 with 8, parallel efficiency 0.90; COMPUTATIONAL_BUDGET.md); inference timing implemented in benchmark.py.",
              f"c11 timing on Jinan, Hangzhou, New York ({PEND}).", "Timing table after c11.", "Depends on c11.", "Sec. 5 Complexity"),
    "R2-26": ("REMAINING", "Text announces the analysis.", "comm_eval.py --traffic-analysis implemented and tested.",
              f"c10 ({PEND}).", "Communication-traffic-decision analysis after c10.", "Associations only, not causal effects.", "Sec. 7 Communication"),
    "R3-01": ("RESOLVED", "'jointly learned policy' (abstract, introduction).", "manuscript.tex", "none", "none", "none", "Abstract"),
    "R3-02": ("RESOLVED", "'penalised for message transmission' (British spelling, as in the rest of the paper).", "manuscript.tex", "none", "none", "none", "Abstract"),
    "R3-03": ("RESOLVED", "'; thus, this form of Nash-aware training ...'", "manuscript.tex", "none", "none", "none", "Abstract"),
    "R3-04": ("RESOLVED", "'real-world-derived' (abstract, introduction, conclusions); hyphenated as a compound modifier before the noun.", "manuscript.tex", "none", "none", "none", "Abstract; Introduction; Conclusions"),
    "R3-05": ("RESOLVED", "'However, it did not outperform team-reward MAPPO, nor did it outperform independent PPO ...'", "manuscript.tex", "none", "none", "none", "Conclusions"),
    "R3-06": ("RESOLVED", "'reduced message transmission by 68% relative to an always-on graph-attention baseline' (abstract, conclusions).", "manuscript.tex", "none", "none", "none", "Abstract; Conclusions"),
    "R3-07": ("RESOLVED", "'requires two conditions: regularisers that act through the other agents' policies, and benchmarks in which ...'", "manuscript.tex", "none", "none", "none", "Conclusions"),
}


def comments() -> dict:
    out = {}
    for line in SRC.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(R[123]-\d\d) (.*)", line.strip())
        if m:
            out[m.group(1)] = m.group(2).strip()
    n = {r: sum(k.startswith(r) for k in out) for r in ("R1", "R2", "R3")}
    assert n == {"R1": 6, "R2": 26, "R3": 7}, n
    return out


def main() -> None:
    C = comments()
    assert set(C) == set(A), set(C) ^ set(A)
    fields = ["reviewer", "comment_id", "original_comment", "status", "corrections_completed", "existing_evidence",
              "experiments_required", "manuscript_changes_required", "remaining_limitations", "manuscript_location"]
    with open(ROOT / "revision/REVIEWER_TRACEABILITY_MATRIX.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for k in sorted(C, key=lambda x: (x[:2], int(x[3:]))):
            w.writerow([k[:2], k, C[k], *A[k]])
    counts = {s: sum(v[0] == s for v in A.values()) for s in ("RESOLVED", "PARTIALLY RESOLVED", "REMAINING")}
    L = ["# Response to the reviewers — DRAFT (mathematics-4691211)", "",
         "Generated by `scripts/revision/build_traceability.py` from `revision/reviewers/original_reviewer_comments.txt` "
         "(comments copied verbatim). **Draft:** experiments marked *not yet run* have no results; nothing below claims them.",
         "", f"Status: {counts['RESOLVED']} resolved, {counts['PARTIALLY RESOLVED']} partially resolved, "
         f"{counts['REMAINING']} remaining (awaiting experiments of the frozen protocol v1.1).", "",
         "We thank the reviewers for their careful reading. Proposition numbers refer to the revised manuscript; "
         "Proposition 4 of the submitted version is Proposition 5 of the revision (a new Proposition 2 was inserted).", ""]
    for r, title in (("R1", "Reviewer 1"), ("R2", "Reviewer 2"), ("R3", "Reviewer 3")):
        L += [f"## {title}", ""]
        for k in sorted((x for x in C if x.startswith(r)), key=lambda x: int(x[3:])):
            st, done, ev, exp, todo, lim, loc = A[k]
            L += [f"### {k}", "", f"> {C[k]}", "", f"**Response ({st.lower()}).** {done}", "",
                  f"*Where:* {loc}. *Evidence:* {ev}"]
            if exp != "none" and not exp.startswith("none "):
                L += ["", f"*Still to be done:* {exp}" + ("" if todo == "none" else f" Manuscript: {todo}")]
            if lim != "none":
                L += ["", f"*Remaining limitation:* {lim}"]
            L.append("")
    (ROOT / "revision/RESPONSE_TO_REVIEWERS_DRAFT.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(counts)


if __name__ == "__main__":
    main()
