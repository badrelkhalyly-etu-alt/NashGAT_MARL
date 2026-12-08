"""Build the Supplementary Materials (LaTeX) from the imported results; no simulation, no hand-typed result.

    python scripts/revision/build_supplementary.py [out.tex]

Default output: ../latex/supplementary/Supplementary_Materials.tex (compile with pdflatex).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / "results/revision/colab"
C128 = COLAB / "commit_128ae4c022"
AN = ROOT / "results/revision/analysis"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "latex/supplementary/Supplementary_Materials.tex"
METHODS7 = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat", "mix_mappo", "mix_gat_mappo"]
LABEL = {"ippo": "IPPO", "mappo": "MAPPO", "gnn_mappo": "GNN-MAPPO", "nash_mappo": "Nash-MAPPO", "nashgat": "NashGAT-MARL",
         "mix_mappo": "Mix-MAPPO", "mix_gat_mappo": "Mix-GAT-MAPPO"}
MODULE = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
WHEEL = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"


def jl(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def num(x: float, d: int = 1) -> str:
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def tt(s: str) -> str:
    return "\\texttt{" + s.replace("_", "\\_") + "}"


def longtable(cols: str, head: str, rows: list[str], caption: str, label: str) -> str:
    return ("\\begin{longtable}{" + cols + "}\n\\caption{" + caption + "\\label{" + label + "}}\\\\\n\\toprule\n" + head
            + " \\\\\n\\midrule\n\\endfirsthead\n\\toprule\n" + head + " \\\\\n\\midrule\n\\endhead\n"
            + "\n".join(r + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{longtable}\n")


def s1_provenance() -> str:
    rows = []
    for camp, status, commit, unit in [
        ("c02, c03b", "technical gate; spill-back diagnostics", "128ae4c", "--"),
        ("c04 CityFlow training, 7 methods", "confirmatory (F1, F2, F4)", "128ae4c", "70 runs"),
        ("c06 best responses, 12 agents", "confirmatory (F2, F3)", "128ae4c", "70 models"),
        ("c05 reward mixing", "exploratory", "128ae4c", "40 jobs (audit N)"),
        ("c07 best-response budget", "exploratory", "128ae4c", "audit M"),
        ("c08 ablations", "exploratory (ablation family Holm)", "128ae4c", "audit N"),
        ("c10 communication", "exploratory", "128ae4c", "audit N"),
        ("c11 larger networks", "exploratory", "128ae4c", "audit O"),
        ("c09 heavy congestion", "exploratory; plan fixed before the run", "128ae4c", "20 runs, 20 BR jobs"),
        ("c12 operating regimes", "exploratory; pre-registered", "f8a7a5d", "153 jobs"),
    ]:
        rows.append(f"{camp} & {status} & {tt(commit)} & {unit}")
    t = longtable("p{4.6cm}p{5.2cm}p{1.5cm}p{2.6cm}", "\\textbf{Campaign} & \\textbf{Status} & \\textbf{Commit} & \\textbf{Size}",
                  rows, "CityFlow campaigns of the revision. All were run on Google Colab (CPU, 8 workers) and imported with "
                  "manifest, commit and code-fingerprint verification; none was run locally.", "tab:s_campaigns")
    proto = jl(ROOT / "revision/PROTOCOL_FROZEN.json")
    pins = [
        ("Frozen protocol v1.1", tt("revision/EXPERIMENTAL_PROTOCOL.md"), tt(proto["protocol_sha256"][:16] + "...")),
        ("c12 pre-registration", tt("revision/C12_PREREGISTRATION.md"), tt(sha(ROOT / "revision/C12_PREREGISTRATION.md")[:16] + "...")),
        ("c09 analysis plan", tt("revision/C09_ANALYSIS_PLAN.md") + " (as committed in d3e37ad)", "--"),
        ("CityFlow module (deterministic-v1)", "validated build", tt(MODULE[:16] + "...")),
        ("CityFlow wheel", "content-addressed store", tt(WHEEL[:16] + "...")),
        ("Benchmark data", "CoLight repository, commit 04440b7", "see " + tt("revision/SCIENTIFIC_AUDIT.md")),
    ]
    t2 = longtable("p{4.0cm}p{6.4cm}p{3.6cm}", "\\textbf{Item} & \\textbf{Source} & \\textbf{SHA-256 (prefix)}",
                   [" & ".join(p) for p in pins], "Pinned artefacts. Full hashes are in the repository.", "tab:s_pins")
    return "\\section{Provenance and reproducibility}\n" + t + t2 + (
        "Execution: Python 3.12.13 on Colab runtime 2026.07. Every job directory stores its configuration, the producing commit, "
        "and the SHA-256 of each output in \\texttt{DONE.json}; every campaign has a \\texttt{MANIFEST.json}. Interrupted jobs "
        "resume from verified checkpoints (training: every 10 episodes, bit-identical resume validated in c02; best responses: "
        "after every agent). The audit of each campaign is in \\texttt{revision/SCIENTIFIC\\_AUDIT.md} (sections K--Q).\n\n"
        "The c09 analysis plan was committed locally at 07:55~UTC on 7 December 2026, about four hours before the first c09 "
        "job started (12:06~UTC). The commit was not pushed before the run, so its time is recorded by the authors' repository "
        "and not certified by a third party.\n\n")


def s2_c04_c06() -> str:
    rows = []
    for m in METHODS7:
        for s in range(10):
            e = jl(C128 / "c04_cityflow_main/runs" / m / f"seed{s}" / "eval.json")["nominal_stochastic"]
            n = jl(C128 / "c06_full_br" / m / f"seed{s}" / "nashconv.json")
            rows.append(f"{LABEL[m] if s == 0 else ''} & {s} & {num(e['avg_travel_time'])} & {num(e['throughput'], 0)} & "
                        f"{num(e['comm_per_agent_step'], 2)} & {num(n['sum_gain_raw'])} & {num(n['sum_gain_clipped'])} & "
                        f"{int(n['n_agents_ci_above_zero'])}")
    return "\\section{Per-run results of the confirmatory campaigns (c04, c06)}\n" + longtable(
        "lrrrrrrr", "\\textbf{Method} & \\textbf{Seed} & \\textbf{ATT (s)} & \\textbf{Throughput} & \\textbf{Msgs} & "
        "\\textbf{Raw BR} & \\textbf{Clipped BR} & \\textbf{CI$>$0}", rows,
        "Nominal Jinan demand, CityFlow, 250 training episodes. ATT, throughput and messages per agent and decision: mean of "
        "the 20 common evaluation episodes. Raw / clipped BR: network-wide best-response sums over the 12 agents (budget 20, "
        "20 paired episodes); CI$>$0: agents whose 95\\% interval of the gain is above zero.", "tab:s_c04")


def s3_c09() -> str:
    rows = []
    for m in ["ippo", "mix_mappo", "nashgat", "mappo"]:
        for s in range(5):
            d = C128 / "c09_conflict"
            e = jl(d / "runs" / f"{m}_dx1.5" / f"seed{s}" / "eval.json")["nominal_stochastic"]
            n = jl(d / "br" / m / f"seed{s}" / "nashconv.json")
            q = -np.asarray(e["J_per_agent"], float)
            rows.append(f"{LABEL[m] if s == 0 else ''} & {s} & {int(e['n_scheduled_total'])} & {num(e['avg_travel_time'])} & "
                        f"{num(e['throughput'], 0)} & {num(e['n_entry_backlog'], 0)} & {num(n['sum_gain_raw'])} & "
                        f"{num(n['sum_gain_clipped'])} & {int(n['n_agents_ci_above_zero'])} & {num(-q.max(), 0)}")
    o = jl(AN / "c09_analysis.json")
    conv = ", ".join(f"{LABEL[m]} {num(o['per_method'][m]['conv_last25_minus_prev25']['mean'])} s"
                     for m in ["ippo", "mix_mappo", "nashgat", "mappo"])
    return "\\section{Per-run results of the heavy-congestion campaign (c09)}\n" + longtable(
        "lrrrrrrrrr", "\\textbf{Method} & \\textbf{Seed} & \\textbf{Vehicles} & \\textbf{ATT} & \\textbf{Thr.} & "
        "\\textbf{Backlog} & \\textbf{Raw BR} & \\textbf{Clip. BR} & \\textbf{CI$>$0} & \\textbf{Worst}", rows,
        "Demand $\\times1.5$ with $\\pm30$~s jitter, drawn once per seed and shared by the four methods, their evaluation and "
        "their best responses (Vehicles: scheduled vehicles of that realisation). Backlog: vehicles still waiting to enter at "
        "the horizon. Worst: return of the worst-served intersection.", "tab:s_c09") + (
        "Convergence (mean ATT of training episodes 225--249 minus 200--224, mean over runs): " + conv + ". "
        "The interval includes zero for every method except Mix-MAPPO, which was still improving.\n\n")


def s4_reproduce() -> str:
    items = [
        ("Tables and figures of c04 (F1, F2, F4)", "scripts/revision/analyse_c04.py"),
        ("c06 (F2 exploitability, F3)", "scripts/revision/analyse_c06.py"),
        ("c07 budget sensitivity", "scripts/revision/analyse_c07.py"),
        ("c05, c08, c10", "scripts/revision/analyse_c05_c08_c10.py"),
        ("c11 larger networks and costs", "scripts/revision/analyse_c11.py"),
        ("c12 operating regimes (pre-registered analysis, audit, figure)", "scripts/revision/analyse_c12.py, audit_c12.py"),
        ("c09 heavy congestion (audit, analysis, table, figure)", "scripts/revision/analyse_c09.py"),
        ("Additive-bound informativeness study", "scripts/revision/tv_informativeness.py"),
        ("Counterexamples, Lemma 1, Propositions 1--2, Corollary 1", "tests/test_revision_math.py"),
        ("Proposition 5(c): bit-identical runs of the gradient-matched control", "tests/test_revision.py"),
        ("Reviewer traceability matrix and draft response", "scripts/revision/build_traceability.py"),
        ("These Supplementary Materials", "scripts/revision/build_supplementary.py"),
    ]
    return "\\section{Regenerating the results without simulation}\n" + longtable(
        "p{7.2cm}p{6.8cm}", "\\textbf{Output} & \\textbf{Script or test}", [f"{a} & {tt(b)}" for a, b in items],
        "Every CityFlow table and figure is regenerated from the imported result files; no script below runs a simulation "
        "except the exact computations of the theory checks.", "tab:s_repro")


def s5_theory_code() -> str:
    rows = [
        ("Reward $r_i=-\\frac{1}{20}\\sum_m q_m$", "\\texttt{nashgat/envs/traffic\\_env.py}", "--"),
        ("Message cost $c_i=g_i\\,\\mathrm{outdeg}(i)/\\max_j\\mathrm{outdeg}(j)$", "\\texttt{nashgat/algos/mappo.py}, \\texttt{nashgat/graph.py}", "--"),
        ("Detached gap $\\max_a\\widehat Q_i-\\sum_a\\pi\\widehat Q_i$ divided by $\\sigma_{\\widehat A}$", "\\texttt{nashgat/algos/mappo.py} (\\texttt{nash\\_term=\"gap\"})", "Prop.~5(a)--(b)"),
        ("Gradient-matched control", "\\texttt{nash\\_term=\"matched\\_pg\"}", "Prop.~5(c), bit-identical test"),
        ("Reward mixing $\\alpha=1/3$", "\\texttt{reward\\_mode=\"mixed\"}, \\texttt{mix\\_alpha}", "Prop.~5(a)"),
        ("$\\widehat Q_i$ targets, TD($\\lambda_{\\mathrm{GAE}}=0.95$)", "\\texttt{nashgat/algos/mappo.py}", "Sec.~3"),
        ("Network-wide best response, paired CRN evaluation", "\\texttt{scripts/revision/run\\_br.py}", "Eq.~(1), lower estimates"),
    ]
    return "\\section{Correspondence between theory and implementation}\n" + longtable(
        "p{5.6cm}p{5.6cm}p{2.8cm}", "\\textbf{Quantity} & \\textbf{Code} & \\textbf{Result}", [" & ".join(r) for r in rows],
        "Where each quantity of Sections 2--4 is implemented. The full audit of the mathematical section is in "
        "\\texttt{revision/MATHEMATICAL\\_AUDIT.md}.", "tab:s_code")


def s6_notation() -> str:
    rows = [
        ("$n$, $\\mathcal N$", "number and set of agents (signalised intersections)"),
        ("$o_i$, $h_i$", "local observation; graph embedding after one round of gated communication"),
        ("$g_i$, $E_t$", "transmission gate; active directed graph at decision $t$"),
        ("$r_i$, $J_i$, $W$", "individual reward, discounted return, welfare $\\frac1n\\sum_iJ_i$"),
        ("$\\gamma$, $T$, $Z_T$", "discount 0.99, horizon 360 decisions, $(1-\\gamma^T)/(1-\\gamma)=97.3$"),
        ("$\\mathcal E(\\pi)$", "exploitability (NashConv), Eq.~(1)"),
        ("$\\mathrm{gap}_{i,t}^\\pi$, $G_i$", "exact state-level gap; its normalised discounted average"),
        ("$\\gaphat_i$", "critic-based (observation-level) gap used in training"),
        ("$C_{i,t}$, $C_i$", "concentrability factors (density ratios)"),
        ("$\\delta_t$, $\\delta_t^\\kappa$, $\\varepsilon_k$, $\\kappa_k$", "accumulated and contracted policy change; Dobrushin coefficient"),
        ("$\\varepsilon_Q$", "sup-norm critic error (Proposition 3)"),
        ("$\\omega$", "mixture weight of the deviations in the informativeness study"),
        ("$\\lambda$, $\\mu$", "weight of the gap regulariser (0.5); weight of the message cost (0.05)"),
        ("$\\lambda_{\\mathrm{GAE}}$", "GAE and TD($\\lambda$) parameter, 0.95"),
        ("$\\alpha$", "reward-mixing weight, $\\alpha=\\lambda'/(1+\\lambda')=1/3$; $\\alpha_{ij}$: attention weights"),
        ("$\\hat\\delta_k$", "estimated best-response gain of agent $k$ (lower estimate)"),
        ("$\\nu$", "signed measure of total mass zero (proof of Corollary 1)"),
    ]
    return "\\section{Notation}\n" + longtable("p{4.2cm}p{9.8cm}", "\\textbf{Symbol} & \\textbf{Meaning}",
                                               [" & ".join(r) for r in rows], "Symbols used in Sections 2--4.", "tab:s_notation")


def main() -> None:
    doc = ("\\documentclass[11pt]{article}\n\\usepackage[margin=2.2cm]{geometry}\n\\usepackage{booktabs,longtable,amsmath,amssymb}\n"
           "\\usepackage[hidelinks]{hyperref}\n\\setlength{\\LTcapwidth}{\\textwidth}\n\\newcommand{\\gaphat}{\\widehat{\\mathrm{gap}}}\n"
           "\\renewcommand{\\thetable}{S\\arabic{table}}\n\\renewcommand{\\thesection}{S\\arabic{section}}\n"
           "\\title{Supplementary Materials\\\\[4pt]\\large Exploitability-Aware Graph-Attention Multi-Agent Reinforcement Learning "
           "for Traffic-Signal Control: A Formal Reduction and a Measurement Study}\n\\author{Badr El Khalyly and Zouhair Ibn Batouta}\n"
           "\\date{Mathematics, manuscript mathematics-4691211 (revision)}\n\\begin{document}\n\\maketitle\n"
           "These materials add per-run data, provenance and reproduction details to the revised manuscript. They contain no "
           "result that is not in the manuscript or in the public repository, and they are generated automatically from the "
           "imported result files by \\texttt{scripts/revision/build\\_supplementary.py}.\n\n"
           + s1_provenance() + s2_c04_c06() + s3_c09() + s4_reproduce() + s5_theory_code() + s6_notation()
           + "\\end{document}\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
