# Resubmission checklist (mathematics-4691211, major revision)

State on 2026-12-08, after the c09 import; all campaigns have run. ✅ = done and verified; ⬜ = to do; ⚠️ = decision needed by the authors.

## A. Experiments and provenance
- ✅ Confirmatory campaigns c04 and c06 run under the frozen protocol v1.1 and audited (`SCIENTIFIC_AUDIT.md` §K, §L).
- ✅ Exploratory campaigns c05, c07, c08, c10, c11 run and audited (§M–§O).
- ✅ c12 (pre-registered) run 153/153 and audited: 22/22 checks (§P).
- ✅ Protocol (`PROTOCOL_FROZEN.json`) and c12 pre-registration (SHA-256 `458b19e3…`) unchanged.
- ✅ Operational events documented: N9, P2, D1.
- ✅ c09_conflict run (40/40 jobs, commit 128ae4c), imported 307/307 files against the manifest, audited (§Q) and analysed with the plan written before the run (`C09_ANALYSIS_PLAN.md`, local commit d3e37ad at 07:55Z, run from 12:06Z; not pushed before the run, stated in §Q and in the Supplementary Materials). Exploratory; results reported in Section 7.3, Table 21, Figure 21.
- ✅ c09 is a demand-stress test (×1.5, ±30 s); it does not create diverging objectives, and the manuscript says so.
- ⬜ The author pushes the local commits and creates the tag named in the Data Availability statement (`revision-mathematics-4691211-v2`); see §F.
- ⬜ Optional: archive the tag on Zenodo and add its DOI to the Data Availability statement.

## B. Reviewer response
- ✅ 39/39 comments RESOLVED in `REVIEWER_TRACEABILITY_MATRIX.csv`; automatic cross-check passed.
- ✅ R2-07/R2-15: new Table `tab:practitioner` (specific vs generic advantages, recommendations) and "Lessons that generalise" paragraph.
- ✅ Final response letter: `revision/final/Response_to_Reviewers.{md,docx,pdf}`, 39 comments, each with the verbatim comment, the response, the changes, page and line numbers resolved automatically from the compiled PDF (`scripts/revision/build_response_letter.py`; fails if an anchor or label is missing), the tables/figures/propositions concerned and the remaining limitations.
- ✅ Cover letter: `revision/final/Cover_Letter.{md,docx,pdf}`.
- ⚠️ If the manuscript text changes again, rerun `build_response_letter.py` so that page and line numbers stay valid.

## C. Manuscript (`latex/manuscript.tex`, 48 pages, 0 errors, 0 undefined references)
- ✅ Abstract: 198 words (≤ 200; the submitted abstract had 232). Reviewer 3's wording kept. The previous version is kept in the scratchpad backup.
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
- ✅ Data Availability statement: repository URL and release tag, protocol and its hash file, C12 pre-registration, per-run configurations and output hashes, analysis scripts and tests, CoLight data with version and hashes recorded in `docs/DATASET_CARD.md`. No branch, commit, Colab or session-log details in the manuscript (author request, 2026-12-08); that provenance stays in the repository and the Supplementary Materials.
- ✅ Tracked-changes PDF: `latex/make_tracked_changes.sh` builds both PDFs. It uses latexdiff-so, and the abstract markup is added explicitly because MDPI puts the abstract in the preamble.
- ⚠️ **Affiliation 1** carries the e-mail `z.ibnbatouta@umi.ac.ma`, which looks like the co-author's address, attached to the first author's affiliation. Inherited from the Word file; the authors must confirm or correct it.
- ⚠️ ORCID identifiers are commented out in the template; add them if available.
- ⚠️ MDPI asks authors to disclose any use of generative AI tools in preparing the manuscript (in Methods or Acknowledgments). The authors decide and write this statement.
- ✅ Supplementary Materials: `latex/supplementary/Supplementary_Materials.{tex,pdf}` (6 pages: provenance, per-run c04/c06 and c09 values, regeneration scripts, theory–code correspondence, notation), built by `scripts/revision/build_supplementary.py`.
- ✅ Length: 22 tables and 21 figures, 48 pages; no table moved out of the main text.
- ✅ Overfull boxes: the wide frozen-policy table fixed (column spacing); one 2 pt box in a display equation remains (not visible).
- ✅ Number check: about 310 quantitative CityFlow claims checked against `results/revision/analysis/*.json`; no error of sign, direction or status; ten rounding/wording discrepancies corrected in the text (listed in `SCIENTIFIC_AUDIT.md`, end of §Q). QueueSim-only numbers were checked in the first revision round.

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
- All campaigns after c04 and c06 are exploratory; c12 is pre-registered and exploratory; c09 is exploratory with a plan written before it ran.
- Under heavy congestion (c09) NashGAT-MARL's advantage over MAPPO grows, but it stays 64–69 s slower than IPPO and Mix-MAPPO and is not less exploitable than either: an individual-credit effect, not a NashGAT-specific benefit.

## F. Git commands for the authors (not executed)
```bash
cd NashGAT_MARL
git status                       # must be clean
git log --oneline origin/major-revision-mathematics-4691211..HEAD   # commits to be pushed
git push origin major-revision-mathematics-4691211
git tag -a revision-mathematics-4691211-v2 -m "Revised manuscript mathematics-4691211: code, frozen protocol v1.1, campaigns c02-c12 and analyses"
git push origin revision-mathematics-4691211-v2
```
Create the tag on the final commit (c09 is imported), so that the tag matches the Data Availability statement. Push before submitting, because the manuscript cites the tag.
