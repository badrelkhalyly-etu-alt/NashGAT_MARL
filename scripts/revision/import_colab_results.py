"""Import a Colab campaign directory (downloaded from Google Drive) into the repository.

    python scripts/revision/import_colab_results.py <downloaded_campaign_dir> [--no-checkpoints]

Checks, in order, and refuses the import on any failure:
  1. MANIFEST.json exists and every file matches its SHA-256 (no partial downloads);
  2. the producing commit exists in this repository (results are traceable to code);
  3. at least one execution log (logs/*.log) is present (no result without execution trace).
Files are copied to results/revision/colab/<campaign>/ ; *.pt checkpoints are skipped
with --no-checkpoints (they are large and git-ignored anyway).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import fingerprint, verify  # noqa: E402


def find_producing_commit(m: dict, max_commits: int = 300) -> str | None:
    """A campaign is traceable if its git commit exists here, or (notebook runs, where the
    code is written from cells and there is no git checkout) if its code fingerprint equals
    the fingerprint of the same files at some commit of the current history."""
    c = m.get("git_commit", "unknown")
    if c not in ("", "unknown") and subprocess.run(["git", "cat-file", "-e", f"{c}^{{commit}}"], cwd=ROOT,
                                                   capture_output=True).returncode == 0:
        return c
    files, target = m.get("code_files", []), m.get("code_fingerprint")
    if not files or not target:
        return None
    revs = subprocess.run(["git", "rev-list", f"--max-count={max_commits}", "--all"], cwd=ROOT,
                          capture_output=True, text=True).stdout.split()
    for rev in revs:
        texts = {}
        for f in files:
            r = subprocess.run(["git", "show", f"{rev}:{f}"], cwd=ROOT, capture_output=True)
            if r.returncode:
                break
            texts[f] = r.stdout
        else:
            if fingerprint(texts) == target:
                return rev
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--no-checkpoints", action="store_true")
    a = ap.parse_args()
    src = Path(a.src)
    m = json.loads((src / "MANIFEST.json").read_text())
    bad = verify(src)
    if bad:
        sys.exit("integrity check failed:\n" + "\n".join(bad[:20]))
    c = find_producing_commit(m)
    if c is None:
        sys.exit("the code that produced these results matches no commit of this repository "
                 "(git fetch first; otherwise the results come from modified code and are refused)")
    if not any(k.startswith("logs/") and k.endswith(".log") for k in m["files"]):
        sys.exit("no execution log in the campaign: refusing to import results without an execution trace")
    dst = ROOT / "results/revision/colab" / m["campaign"]
    n = 0
    for rel in m["files"]:
        if a.no_checkpoints and rel.endswith(".pt"):
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst / rel)
        n += 1
    shutil.copy2(src / "MANIFEST.json", dst / "MANIFEST.json")
    print(f"imported {n} files from campaign '{m['campaign']}' (commit {c[:10]}) into {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
