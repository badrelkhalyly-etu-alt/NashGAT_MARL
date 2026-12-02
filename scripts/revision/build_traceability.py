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
    "R1-03": ("RESOLVED", "Paragraph 'Counting messages': delivered vs attempted, self-loops never counted, failed links not delivered (penalty charged on the gate), no retransmission, one count per edge and decision.",
              "Code: graph.attempt_cost / comm_cost, evaluate() now reports attempted, delivered and failed messages; test_message_accounting_separates_attempted_delivered_and_failed.",
              "none (counts for the link-failure test will be reported from c04/c10 runs)", "none", "none", "Sec. 3 (Counting messages)"),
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
    "R2-07": ("PARTIALLY RESOLVED", "Theory: no advantage in expectation over explicit team/individual mixing; differences only through the estimator (Prop. 5(b)).",
              "Exact games: semi-gradient gap and reward mixing coincide.", f"c04: mix_mappo and mix_gat_mappo (alpha = 1/3) x 10 seeds, confirmatory family F2; c05 alpha sweep ({PEND}).",
              "Report F2 (gap regulariser vs matched mixing) after c04.", "Traffic comparison not available yet (\\revpending in the text).", "Sec. 5; Discussion"),
    "R2-08": ("PARTIALLY RESOLVED", "Simulator section states why QueueSim was used, its limits, and that all current CityFlow results use the stock build; QueueSim validated against CityFlow (Sec. 7.2).",
              "c03_simulator_validation (Colab, commit 8035f7e, SHA-256 verified). Technical validation of the patched CityFlow build for training (Colab, commit 128ae4c): open-loop determinism probe passed for both builds; two independent CityFlow training runs and an interrupted/resumed run bit-identical (history and weights); 12-agent best-response resume identical (c02_determinism, c02_pilot).", f"c04_cityflow_main: all 7 methods trained in CityFlow x 10 seeds ({PEND}).",
              "Replace QueueSim-trained headline results by CityFlow-trained results after c04.", "All trained results in the current text are QueueSim-trained.", "Intro limitation; Sec. 6 Simulator; Sec. 7.2"),
    "R2-09": ("RESOLVED", "Validation with identical network, demand and controllers: rule-based controllers on 6 demands, 15 frozen policies in both simulators, harmonised metrics (ATT identical to CityFlow's get_average_travel_time).",
              "Tables 4-6, Fig. 14; results/revision/analysis/c03_analysis.json; analyse_c03.py. c02_determinism (128ae4c): the 12 rule-based CityFlow runs give identical ATT and completed trips with the stock and the patched build; QueueSim control unchanged.", "none (c04 adds CityFlow-trained policies)", "none",
              "3 training seeds per method; stock CityFlow build for the frozen-policy re-evaluation (aggregate equality with the patched build shown for rule-based runs only); QueueSim optimistic under congestion.", "Sec. 6 Simulator; Sec. 7.2"),
    "R2-10": ("RESOLVED", "Travel time, completed trips (throughput), halting vehicles (queues) and entry backlog reported for both simulators; spill-back decomposed into road-level saturation, lane-level blocking, insertion backlog (storage-blocked vs rate-limited bounds) and blocked discharge (Sec. 7.2, 'Lane-level diagnostics').",
              "Tables 4-6 (completed trips and halting vehicles); c03b_spillback (Colab, commit 128ae4c, 24 runs): road-level saturation 0 in CityFlow, 0.55-0.67% (QueueSim, FixedTime +30%); lane-start blocking 1.37-1.43% of lane-seconds (CityFlow, FixedTime +30%); backlog 0.83-0.88 M veh-s (CityFlow) vs 0.022-0.031 M (QueueSim), storage-blocked share 0-77% (CityFlow, bounds) vs 82-84% (QueueSim); blocked discharge 0 in all runs.",
              "none (c04 reports throughput, queues and backlog for CityFlow-trained methods with the same accounting)", "none",
              "Diagnostics cover rule-based controllers on one network; learned controllers not instrumented; CityFlow does not expose the lane of a waiting vehicle (bounds only); blocked discharge never observed, so its effect cannot be assessed in these scenarios.", "Sec. 7.2"),
    "R2-11": ("PARTIALLY RESOLVED", "Not claimed as preserved: Kendall tau = 0.8, exact permutation p = 0.042, matched seed-block bootstrap; the swapped pair is unresolved in both simulators.",
              "c03 re-analysis (analyse_c03.py).", f"c04 + cross-evaluation: confirmatory F4 on 7 CityFlow-trained methods x 10 seeds ({PEND}).",
              "Report F4 after c04.", "Exploratory (3 seeds per method).", "Abstract; Sec. 7.2; Conclusions"),
    "R2-12": ("PARTIALLY RESOLVED", "Credit-dilution explanation labelled a hypothesis; the candidate causes and the experiments that separate them are stated.",
              "Training curves (Figs. 1-3); exact-game equivalence with reward mixing.", f"c04 (simulator), c05 (reward alpha, IPPO + central critic, 1000 episodes) ({PEND}).",
              "Analysis of c04/c05 in Results and Discussion.", "Mechanism not demonstrated yet.", "Sec. 7 Congestion"),
    "R2-13": ("PARTIALLY RESOLVED", "Discussion states that graph attention gave no measured advantage and lists possible reasons, tested by the revised protocol.",
              "Ablations (w/o GNN, w/o attention) with 3 seeds; message-loss robustness.", f"c04 (GNN-MAPPO vs MAPPO; mix_gat vs mix_mlp), c08 (10-seed ablations), c10 (p = 1, no messages) ({PEND}).",
              "Report after c04/c08/c10.", "Explanation not established.", "Discussion"),
    "R2-14": ("REMAINING", "Factors listed in the text and mapped to experiments.", "none yet",
              f"c04 (simulator), c05 (budget 1000, reward alpha, critic architecture) ({PEND}).", "Results section on the four factors after c04/c05.",
              "Answer depends on c04/c05.", "Sec. 7 Congestion"),
    "R2-15": ("PARTIALLY RESOLVED", "Explicit statement: the only measured practical advantage is bandwidth (68% fewer messages than always-on graph attention); no advantage over MAPPO; worse than IPPO and MaxPressure.",
              "Table 1; Fig. 5.", f"c04 mixing controls and CityFlow training ({PEND}).", "Update after c04.", "none beyond c04", "Discussion"),
    "R2-16": ("PARTIALLY RESOLVED", "Text states that agents {0,1,5} cover the three intersection types but were not chosen by a statistical design and cannot show representativeness.",
              "Released per-agent best-response gains.", f"c06: all 12 agents for all c04 models ({PEND}).", "Replace E_NB by the 12-agent estimate after c06.",
              "Submitted estimate covers 3 of 12 agents.", "Sec. 4 Measuring Exploitability"),
    "R2-17": ("REMAINING", "Question acknowledged in the text.", "none yet", f"c06 with gains grouped by intersection type and local queue (protocol v1.1 section 4) ({PEND}).",
              "Representativeness analysis after c06.", "Depends on c06.", "Sec. 4"),
    "R2-18": ("REMAINING", "Protocol: best responses for all 12 agents.", "network_best_response implemented, resumable per agent; tested (test_network_best_response_resumes_per_agent_identically).",
              f"c06_full_br ({PEND}).", "Network-wide exploitability results after c06.", "Depends on c06.", "Sec. 4; Sec. 7 Exploitability"),
    "R2-19": ("REMAINING", "Protocol: budgets 20/50/100/200 episodes.", "Implemented (c07).", f"c07_br_sensitivity: 54 jobs, all 12 agents ({PEND}).",
              "Sensitivity figure after c07.", "Depends on c07.", "Sec. 4"),
    "R2-20": ("REMAINING", "Protocol: paired CRN evaluation with per-agent t-intervals; two independent initialisations.", "Implemented (c06/c07).",
              f"c06, c07 ({PEND}).", "Uncertainty reporting after c06/c07.", "Depends on c06/c07.", "Sec. 4"),
    "R2-21": ("RESOLVED", "Paragraph distinguishing architectural scalability (holds by construction) from performance generalisation (not observed).",
              "Table 2 (Hangzhou); New York results.", "none (c11 adds data)", "none", "none", "Sec. 7 Robustness and Transfer"),
    "R2-22": ("REMAINING", "Protocol and text announce repeated evaluations.", "Submitted: one episode per trained actor on New York.",
              f"c11: transfer of 10 c04 seeds x 5 episodes to Hangzhou and New York; Hangzhou training x 5 seeds ({PEND}).", "Report after c11.", "Depends on c11.", "Sec. 7 Robustness and Transfer"),
    "R2-23": ("PARTIALLY RESOLVED", "Table 2 now gives mean and SD over 5 seeds for every demand condition; SD 0.4-4.3 s; corrected the submitted claim that the whole ranking was unchanged (MAPPO/Nash-MAPPO/NashGAT order changes at x1.3).",
              "results/tables/robustness.csv (released).", f"c04 robustness suite (3 demand variants x 10 seeds x 10 episodes), c09 (x1.5) ({PEND}).",
              "Update with CityFlow results after c04.", "QueueSim only so far.", "Sec. 7 Robustness and Transfer; Table 2"),
    "R2-24": ("PARTIALLY RESOLVED", "Plausible explanation stated as untested hypothesis (Jinan-specific queue scales and phase timings).",
              "Table 2 (Hangzhou).", f"c11 (repeated transfer, Hangzhou training, New York fine-tuning) ({PEND}).", "Report after c11.", "Explanation untested.", "Sec. 7 Robustness and Transfer"),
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
