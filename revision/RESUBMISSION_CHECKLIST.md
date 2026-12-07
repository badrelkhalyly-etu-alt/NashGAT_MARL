# Resubmission checklist (mathematics-4691211, major revision)

State on 2026-12-07 after c12. ✅ = done and verified; ⬜ = to do by the authors; ⚠️ = decision needed.

## A. Experiments and provenance
- ✅ Confirmatory campaigns c04 and c06 run under the frozen protocol v1.1 and audited (`SCIENTIFIC_AUDIT.md` §K, §L).
- ✅ Exploratory campaigns c05, c07, c08, c10, c11 run and audited (§M–§O).
- ✅ c12 (pre-registered) run 153/153 and audited: 22/22 checks; source-model hashes, seeds, common vehicles, conservation and bit-identical rule references verified (§P).
- ✅ Protocol (`PROTOCOL_FROZEN.json`) and c12 pre-registration (SHA-256 `458b19e3…`) unchanged.
- ✅ Operational events documented: N9 (c10 `PYTHONPATH`), P2 (Jinan line endings), D1 (c12 analysis type test).
- ⚠️ c09_conflict (exploratory, ≈ 6–10.5 h) not run. Not needed for any comment. Decide whether to run it before resubmission or state it as future work (the manuscript does not cite c09 results).
- ⬜ Push the local commits (the author pushes) and check that GitHub shows the c12 results and analysis.
- ⬜ Optional: tag the revision commit and archive it (e.g. Zenodo DOI) so that the Data Availability statement points to a fixed version.

## B. Reviewer response
- ✅ 39/39 comments RESOLVED in `REVIEWER_TRACEABILITY_MATRIX.csv`; automatic cross-check passed: every cited file exists, the 57 cited LaTeX labels are in the manuscript, no experiment or manuscript change pending.
- ✅ R2-07 and R2-15 updated with c12.
- ⬜ Turn `RESPONSE_TO_REVIEWERS_DRAFT.md` into the final response letter: remove the word "DRAFT" and the generator note; add page and line numbers of the revised PDF for each change; check the tone of every answer.
- ⬜ Cover letter to the editor summarising the main changes: CityFlow training under a frozen protocol, confirmatory families, the reward-mixing reduction confirmed, the pre-registered operating-regime study, and the explicit negative findings.

## C. Manuscript (`latex/manuscript.tex`, compiles without error, 45 pages)
- ✅ c12 paragraph, Tables `tab:cf_regimes`, `tab:cf_regimes_tests`, Figure `fig:cf_regimes`; "Which practical advantages are demonstrated", Discussion, new **Limitations** paragraph, Conclusions and Abstract updated.
- ✅ No `\revpending` left in the text.
- ⚠️ **Abstract length: 564 words.** MDPI asks for about 200 words at most. Shortening it is an editorial decision of the authors; the content to keep is listed in `FINAL_SCIENTIFIC_SUMMARY.md` §7.
- ⬜ Length: 20 tables and 20 figures. Consider moving detailed tables (c11 cost, c12 tests, ablation details) to an appendix or supplementary material.
- ⬜ Two pre-existing overfull boxes (source lines 199 and 533–544).
- ⬜ Marked-up version for the reviewers: `latexdiff manuscript_submitted_v1.tex manuscript.tex > manuscript_diff.tex` (latexdiff is installed with MiKTeX), compile and check.
- ⬜ Final read-through: numbers in text vs tables (spot-check done for c11 and c12), consistent method names, units, British spelling, references formatted to MDPI style.
- ⬜ Author contributions, funding, data availability and conflicts of interest: confirm they are still accurate; the data statement should name the final commit or DOI.
- ⬜ Word version (`mathematics-4691211.docx`) only if the journal requests it for the revision.

## D. Code and data
- ✅ Analysis scripts with tests that do not simulate: `tests/test_c11_analysis.py`, `tests/test_c12_analysis.py`, `tests/test_c12_regimes.py` pass.
- ⬜ For future manifests: take data hashes with normalised line endings or in Colab (lesson of P2).
- ✅ Checkpoints (`*.pt`) kept locally and on Drive, not versioned; their hashes are in the imported manifests.

## E. Claims to keep consistent everywhere
- No general superiority; no regime of absolute advantage over IPPO or plain reward mixing.
- Advantages over GNN-MAPPO (confirmatory) and over MAPPO at 250 episodes only.
- Smaller degradation under noise and failures is a team-reward effect, shared with MAPPO.
- The advantage over MaxPressure exists only under unfiltered detector noise σ ≥ 0.3 and is shared by all learned methods.
- All campaigns after c04 and c06 are exploratory; c12 is pre-registered and exploratory.
