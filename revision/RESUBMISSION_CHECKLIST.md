# Resubmission checklist (mathematics-4691211, major revision)

State on 2026-12-07, final-revision phase. ✅ = done and verified; ⬜ = to do; ⚠️ = decision needed by the authors.

## A. Experiments and provenance
- ✅ Confirmatory campaigns c04 and c06 run under the frozen protocol v1.1 and audited (`SCIENTIFIC_AUDIT.md` §K, §L).
- ✅ Exploratory campaigns c05, c07, c08, c10, c11 run and audited (§M–§O).
- ✅ c12 (pre-registered) run 153/153 and audited: 22/22 checks (§P).
- ✅ Protocol (`PROTOCOL_FROZEN.json`) and c12 pre-registration (SHA-256 `458b19e3…`) unchanged.
- ✅ Operational events documented: N9, P2, D1.
- ✅ c09_conflict prepared, not run:
  - complete Colab cell, 40 jobs, ≈ 15,400 episodes, ≈ 6–9 h with 8 workers (`NEXT_CAMPAIGNS_COLAB.md` §2);
  - analysis plan fixed before the run (`C09_ANALYSIS_PLAN.md`, commit d3e37ad).
- ⚠️ c09 is a demand-stress test (×1.5, ±30 s); it does not create diverging objectives. The resubmission does not depend on it. If it runs in time: import, audit, analyse with the fixed plan, and report its results whatever they are (exploratory). Otherwise state it as not run.
- ⬜ The author pushes the local commits (none pushed since 8a864c7) and creates the tag named in the Data Availability statement (`revision-mathematics-4691211-v2`); see §F.
- ⬜ Optional: archive the tag on Zenodo and add its DOI to the Data Availability statement.

## B. Reviewer response
- ✅ 39/39 comments RESOLVED in `REVIEWER_TRACEABILITY_MATRIX.csv`; automatic cross-check passed.
- ✅ R2-07/R2-15: new Table `tab:practitioner` (specific vs generic advantages, recommendations) and "Lessons that generalise" paragraph.
- ⬜ Final response letter with page and line numbers of the frozen revised PDF. Line numbers are taken last, after the text is frozen.
- ⬜ Cover letter to the Academic Editor.

## C. Manuscript (`latex/manuscript.tex`, 47 pages, 0 errors, 0 undefined references)
- ✅ Abstract: 198 words (was 564). The previous version is kept in the scratchpad backup.
- ✅ Mathematical audit (`MATHEMATICAL_AUDIT.md`):
  - no result changed;
  - Proposition 5(a), (b) and (d) wording corrected;
  - Lemma 1 cited (Kakade & Langford);
  - notation de-duplicated (λ_GAE, ν, ε_Q, ω).
- ✅ Bibliography: all 50 entries verified against Crossref, DataCite, OpenAlex, arXiv and PMLR. Six corrected: one dead DOI, two incomplete entries, three preprints replaced by their published versions. None added.
- ✅ Contributions: item 5 added (pre-registered CityFlow replication).
- ✅ QueueSim/CityFlow consistency:
  - "All training … ran in QueueSim" now reads "All training of the original study…";
  - "All CityFlow results … stock build" is restricted to the validation runs (c03, stock build, confirmed in the audit);
  - "our simulator" / "lightweight simulator" now name QueueSim.
- ✅ Data Availability statement rewritten: branch, tag, protocol hash file, campaign commits, hashes, CoLight source commit. Every claim was checked in the repository.
- ✅ Tracked-changes PDF: `latex/make_tracked_changes.sh` builds both PDFs. It uses latexdiff-so, and the abstract markup is added explicitly because MDPI puts the abstract in the preamble.
- ⚠️ **Affiliation 1** carries the e-mail `z.ibnbatouta@umi.ac.ma`, which looks like the co-author's address, attached to the first author's affiliation. Inherited from the Word file; the authors must confirm or correct it.
- ⚠️ ORCID identifiers are commented out in the template; add them if available.
- ⚠️ MDPI asks authors to disclose any use of generative AI tools in preparing the manuscript (in Methods or Acknowledgments). The authors decide and write this statement.
- ⬜ Length: 21 tables and 20 figures. Candidates for Supplementary Materials: c11 cost table, c12 test table, ablation details.
- ⬜ Two pre-existing overfull boxes (preamble/title area and one wide table).
- ⬜ Final read-through of numbers (text against tables), method names, units and spelling.

## D. Code and data
- ✅ Analysis tests (no simulation) pass: c11, c12 analysis and regimes.
- ⚠️ The repository has no LICENSE file. Without one, the public code is not formally reusable. The choice of licence (e.g. MIT, Apache-2.0) is the authors'.
- ✅ Checkpoints kept locally and on Drive; their hashes are in the imported manifests.

## E. Claims to keep consistent everywhere
- No general superiority; no regime of absolute advantage over IPPO or plain reward mixing.
- Advantages over GNN-MAPPO (confirmatory) and over MAPPO at 250 episodes only.
- The only NashGAT-specific measured advantage is bandwidth relative to always-on graph attention, and it comes from the gates, not the exploitability penalty. The messages had no measurable control value.
- Smaller degradation under noise and failures is a team-reward effect, shared with MAPPO.
- The advantage over MaxPressure exists only under unfiltered detector noise σ ≥ 0.3 and is shared by all learned methods.
- All campaigns after c04 and c06 are exploratory; c12 is pre-registered and exploratory; c09 (if run) is exploratory.

## F. Git commands for the authors (not executed)
```bash
cd NashGAT_MARL
git status                       # must be clean
git log --oneline origin/major-revision-mathematics-4691211..HEAD   # commits to be pushed
git push origin major-revision-mathematics-4691211
git tag -a revision-mathematics-4691211-v2 -m "Revised manuscript mathematics-4691211: code, frozen protocol v1.1, campaigns c02-c12 and analyses"
git push origin revision-mathematics-4691211-v2
```
Create the tag on the final commit, after c09 has been imported (or deliberately left out), so that the tag matches the Data Availability statement.
