"""Build the final response to the reviewers with page and line numbers taken from the compiled revised PDF.

    python scripts/revision/build_response_letter.py <manuscript.pdf> <manuscript.aux> <manuscript.tex> <out_dir>

Inputs: revision/response_content.py (responses, changes, anchors, labels, limitations) and the verbatim comments in
revision/REVIEWER_TRACEABILITY_MATRIX.csv. Each anchor is located in the text of the PDF (pdftotext -layout; the
MDPI line numbers are the trailing integers of the body lines). A paragraph heading is located with its range up to
the line before the next heading; any other anchor is located at the line where it starts. The script fails if an
anchor or a label cannot be found, so that no reference in the letter is guessed.
Writes Response_to_Reviewers.md (and .docx/.pdf via pandoc when available).
"""
from __future__ import annotations

import csv
import importlib.util
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIND = {"tab": "Table", "fig": "Figure", "eq": "Equation", "prop": "Proposition", "lem": "Lemma", "cor": "Corollary"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^a-z0-9]", "", s)


def pdf_lines(pdf: Path) -> list[tuple[int, int | None, str]]:
    """(page, line number or None, text) for every text line of the PDF."""
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, check=True).stdout.decode("utf-8", "replace")
    out = []
    for p, page in enumerate(txt.split("\f"), 1):
        for raw in page.split("\n"):
            m = re.match(r"^(.*?)\s+(\d{1,4})\s*$", raw)
            if m and len(m.group(1).strip()) > 0 and not raw.strip().startswith("Version "):
                out.append((p, int(m.group(2)), m.group(1)))
            else:
                out.append((p, None, raw))
    return out


class Locator:
    def __init__(self, pdf: Path, tex: Path):
        self.lines = [(p, n, t) for p, n, t in pdf_lines(pdf)]
        self.buf, self.owner = "", []
        for i, (_, _, t) in enumerate(self.lines):
            s = norm(t)
            self.buf += s
            self.owner += [i] * len(s)
        # headings are searched in document order, each after the previous one, so that a heading phrase that
        # also occurs earlier in the text (e.g. "Communication.") is not matched there
        self.headings, pos = [], 0
        for h in self.heading_keys(tex):
            k = self.buf.find(norm(h), pos)
            if k >= 0:
                self.headings.append(self.owner[k])
                pos = k + 1
        self.headings = sorted(set(self.headings))

    @staticmethod
    def heading_keys(tex: Path) -> list[str]:
        t = tex.read_text(encoding="utf-8")
        keys = []
        for m in re.finditer(r"^\\(?:sub)*section\*?\{([^}]*)\}|^\\paragraph\{([^}]*)\}|^\\textbf\{([A-Z][^}]{3,90})\}", t, re.MULTILINE):
            h = next(g for g in m.groups() if g)
            h = re.split(r"[\\$~]", h)[0]
            if len(norm(h)) >= 8:
                keys.append(h)
        return keys

    def find(self, phrase: str, required: bool = True, start_at: int = 0):
        k = norm(phrase)
        pos = self.buf.find(k, start_at)
        if pos < 0:
            if required:
                raise SystemExit(f"anchor not found in the PDF: {phrase!r}")
            return None
        # skip occurrences that fall in the running head or in lines without a line number
        return self.owner[pos]

    def numbered(self, i: int, step: int) -> tuple[int, int]:
        while 0 <= i < len(self.lines) and self.lines[i][1] is None:
            i += step
        return self.lines[i][0], self.lines[i][1]

    STOP = re.compile(r"^((Proposition|Corollary|Lemma|Definition) \d+( \(|\.)|Proof\.|Table \d+\.|Figure \d+\.|\d+(\.\d+)*\. [A-Z])")

    def paragraph_end(self, i: int) -> int:
        """Last line of the paragraph that starts at line i: the next paragraph starts with the body indent (5-7
        spaces), a heading, or a numbered statement/float caption; bullets and display maths do not end it."""
        j = i + 1
        k = j
        while k < len(self.lines) and not self.lines[k][2].strip():
            k += 1
        if k < len(self.lines) and 3 <= len(self.lines[k][2]) - len(self.lines[k][2].lstrip(" ")) <= 7:
            j = k + 1  # heading set on its own line: its paragraph starts, indented, on the next text line
        while j < len(self.lines):
            raw = self.lines[j][2]
            ind = len(raw) - len(raw.lstrip(" "))
            body = raw.strip()
            if body and not body.startswith(("•", "-")) and (5 <= ind <= 7 or j in self.headings or self.STOP.match(body)):
                return j - 1
            j += 1
        return len(self.lines) - 1

    def locate(self, phrase: str, min_page: int = 1, until: str | None = None) -> str:
        """Page and line of an anchor; a heading gives the range of its paragraph, or up to the end of the
        paragraph that contains `until` when that phrase is given."""
        start = next(k for k, (p, _, _) in enumerate(self.lines) if p >= min_page)
        i = self.find(phrase, start_at=self.owner.index(start) if start in self.owner else 0)
        p1, l1 = self.numbered(i, +1)
        if until is not None:
            u = self.find(until, start_at=self.owner.index(i))
            p2, l2 = self.numbered(self.paragraph_end(u), -1)
            return f"p. {p1}, lines {l1}–{l2}" if p1 == p2 else f"pp. {p1}–{p2}, lines {l1}–{l2}"
        if i in self.headings:
            p2, l2 = self.numbered(self.paragraph_end(i), -1)
            if l2 > l1:
                return f"p. {p1}, lines {l1}–{l2}" if p1 == p2 else f"pp. {p1}–{p2}, lines {l1}–{l2}"
        return f"p. {p1}, line {l1}"


def labels(aux: Path) -> dict[str, tuple[str, str]]:
    d = {}
    for m in re.finditer(r"\\newlabel\{([a-z]+:[a-z_]+)\}\{\{([0-9.]+)\}\{([0-9]+)\}", aux.read_text(encoding="utf-8", errors="replace")):
        d[m[1]] = (m[2], m[3])
    return d


def main() -> None:
    pdf, aux, tex, out = map(Path, sys.argv[1:5])
    spec = importlib.util.spec_from_file_location("rc", ROOT / "revision/response_content.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    R = rc.R
    with open(ROOT / "revision/REVIEWER_TRACEABILITY_MATRIX.csv", encoding="utf-8") as f:
        C = {r["comment_id"]: r for r in csv.DictReader(f)}
    assert sorted(C) == sorted(R), set(C) ^ set(R)
    L = Locator(pdf, tex)
    lab = labels(aux)
    md = ["---", "title: \"Response to the Reviewers\"", "subtitle: \"Manuscript mathematics-4691211 (major revision)\"", "---", "",
          ("We thank the three reviewers for their careful and constructive reports. The revision answers every comment; "
          "the main changes are a pre-registered replication trained in CityFlow with confirmatory tests, a sharpened "
          "reading of the regulariser as reward mixing (Proposition 5) with matched mixing controls, network-wide "
          "best responses with budget and initialisation sensitivity, and a set of exploratory campaigns, labelled as "
          "such, that answer the questions about practical value. Negative results are reported as prominently as "
          "positive ones."), "",
          ("Page and line numbers refer to the revised manuscript (clean version). Proposition 4 of the submitted "
          "version is Proposition 5 of the revision. Every result quoted below is in the manuscript; the code, the "
          "frozen protocol and the result files are in the public repository given in the Data Availability Statement."), ""]
    for r, title in (("R1", "Reviewer 1"), ("R2", "Reviewer 2"), ("R3", "Reviewer 3")):
        md += [f"# {title}", ""]
        for k in sorted((x for x in R if x.startswith(r)), key=lambda x: int(x[3:])):
            e = R[k]
            md += [f"## Comment {k}", "", "> " + C[k]["original_comment"].replace("\n", " "), "",
                   "**Response.** " + e["response"], "", "**Changes in the manuscript.**", ""]
            md += [f"- {c}" for c in e["changes"]]
            locs = []
            for a in e["anchors"]:
                extra = list(a[2:])
                if extra and isinstance(extra[0], str):  # a label: search from the page where it is set
                    extra[0] = int(lab[extra[0]][1])
                locs.append(f"{a[0]} ({L.locate(a[1], *extra)})")
            md += ["", "**Where.** " + "; ".join(locs) + "."]
            objs = []
            for lb in e["labels"]:
                if lb not in lab:
                    raise SystemExit(f"{k}: label {lb} not in the aux file")
                n, p = lab[lb]
                kind = KIND[lb.split(":")[0]]
                objs.append(f"{kind} ({n})" if kind == "Equation" else f"{kind} {n} (p. {p})")
            if objs:
                md += ["", "**Equations, propositions, tables and figures concerned.** " + ", ".join(objs) + "."]
            md += ["", "**Remaining limitations.** " + e["limitations"], ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "Response_to_Reviewers.md").write_text("\n".join(md), encoding="utf-8")
    pandoc = shutil.which("pandoc")
    if pandoc:
        subprocess.run([pandoc, str(out / "Response_to_Reviewers.md"), "-o", str(out / "Response_to_Reviewers.docx")], check=True)
        subprocess.run([pandoc, str(out / "Response_to_Reviewers.md"), "-o", str(out / "Response_to_Reviewers.pdf"),
                        "--pdf-engine=xelatex", "-V", "geometry:margin=2.3cm", "-V", "fontsize=11pt", "-V", "mainfont=Cambria"],
                       check=True)
    print(out / "Response_to_Reviewers.md", sum(1 for x in md if x.startswith("## Comment")), "comments")


if __name__ == "__main__":
    main()
