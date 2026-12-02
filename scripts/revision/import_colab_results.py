"""Import Colab campaign results into the repository.

    python scripts/revision/import_colab_results.py <export.zip | campaign_dir | dir_of_campaigns> [--no-checkpoints]

Accepts the ZIP written by export_results.py (the notebook's automatic export), a single
campaign directory, or a directory containing several. For every campaign it checks, in
order, and refuses the import on any failure:
  1. MANIFEST.json exists and every file matches its SHA-256 (no partial downloads; *.pt
     may be absent when the export left checkpoints out);
  2. the producing commit exists in this repository (git fetch first), the code files at
     that commit have the manifest's code fingerprint, and the checkout was clean
     (git_dirty false). Older manifests without a commit (first Colab runs, code written
     from notebook cells) are accepted only if their fingerprint matches some commit;
  3. at least one execution log (logs/*.log) is present (no result without execution trace).
Files are copied to results/revision/colab/<campaign>/; *.pt are skipped with --no-checkpoints.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import fingerprint, verify  # noqa: E402


def _fingerprint_at(rev: str, files: list[str]) -> str | None:
    texts = {}
    for f in files:
        r = subprocess.run(["git", "show", f"{rev}:{f}"], cwd=ROOT, capture_output=True)
        if r.returncode:
            return None
        texts[f] = r.stdout
    return fingerprint(texts)


def find_producing_commit(m: dict, max_commits: int = 300) -> tuple[str | None, str]:
    c = m.get("git_commit", "unknown")
    files, target = m.get("code_files", []), m.get("code_fingerprint")
    if c not in ("", "unknown"):
        if subprocess.run(["git", "cat-file", "-e", f"{c}^{{commit}}"], cwd=ROOT, capture_output=True).returncode:
            return None, f"commit {c[:10]} is not in this repository (git fetch first)"
        if m.get("git_dirty"):
            return None, "the Colab checkout had modified tracked files (git_dirty): results come from uncommitted code"
        if files and target and _fingerprint_at(c, files) != target:
            return None, f"code fingerprint does not match commit {c[:10]}"
        return c, "commit"
    if not files or not target:
        return None, "no commit and no code fingerprint"
    revs = subprocess.run(["git", "rev-list", f"--max-count={max_commits}", "--all"], cwd=ROOT,
                          capture_output=True, text=True).stdout.split()
    for rev in revs:
        if _fingerprint_at(rev, files) == target:
            return rev, "fingerprint"
    return None, "the code fingerprint matches no commit of this repository"


def import_campaign(src: Path, no_checkpoints: bool) -> str:
    m = json.loads((src / "MANIFEST.json").read_text())
    bad = verify(src, allow_missing_checkpoints=True)
    if bad:
        raise SystemExit(f"{src.name}: integrity check failed:\n" + "\n".join(bad[:20]))
    c, how = find_producing_commit(m)
    if c is None:
        raise SystemExit(f"{src.name}: refused: {how}")
    if not any(k.startswith("logs/") and k.endswith(".log") for k in m["files"]):
        raise SystemExit(f"{src.name}: no execution log: refusing results without an execution trace")
    # one directory per producing commit: results of another commit are never overwritten
    # (legacy imports of 8035f7e live directly under results/revision/colab/<campaign>)
    dst = ROOT / "results/revision/colab" / f"commit_{c[:10]}" / m["campaign"]
    if dst.exists() and (dst / "MANIFEST.json").exists() and             json.loads((dst / "MANIFEST.json").read_text()).get("git_commit") != c:
        raise SystemExit(f"{dst} holds results of another commit: refusing to overwrite")
    n = 0
    for rel in m["files"]:
        if rel.endswith(".pt") and (no_checkpoints or not (src / rel).exists()):
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst / rel)
        n += 1
    shutil.copy2(src / "MANIFEST.json", dst / "MANIFEST.json")
    return f"imported {n} files from campaign '{m['campaign']}' (commit {c[:10]}, identified by {how}) into " \
           f"{dst.relative_to(ROOT)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--no-checkpoints", action="store_true")
    a = ap.parse_args()
    src = Path(a.src)
    with tempfile.TemporaryDirectory() as td:
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                if any(n.startswith("/") or ".." in Path(n).parts for n in z.namelist()):
                    raise SystemExit("unsafe paths in archive")
                z.extractall(td)
            src = Path(td)
        camps = [src] if (src / "MANIFEST.json").exists() else sorted(p.parent for p in src.glob("*/MANIFEST.json"))
        if not camps:
            raise SystemExit(f"no campaign (MANIFEST.json) found in {a.src}")
        for c in camps:
            print(import_campaign(c, a.no_checkpoints))
        import_session_logs(src)


def import_session_logs(src: Path) -> None:
    """Session logs (environment check, CityFlow compilation logs) listed with their SHA-256 in
    EXPORT_INDEX.json are copied, after verification, to results/revision/colab/session_logs/<commit12>/."""
    import hashlib
    import shutil

    idx_p, sess = src / "EXPORT_INDEX.json", src / "session_logs"
    if not (idx_p.exists() and sess.exists()):
        return
    idx = json.loads(idx_p.read_text())
    files = idx.get("session_files", {})
    bad = [f for f, h in files.items() if not (sess / f).exists() or hashlib.sha256((sess / f).read_bytes()).hexdigest() != h]
    if bad:
        raise SystemExit(f"session logs do not match EXPORT_INDEX.json: {bad[:5]}")
    commits = {c.get("git_commit") for c in idx.get("campaigns", {}).values()} - {None}
    sub = f"commit_{commits.pop()[:10]}" if len(commits) == 1 else "mixed_commits"
    dst = ROOT / "results/revision/colab" / sub / "session_logs" / idx.get("created_utc", "unknown").replace(":", "")
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sess / f, dst / f)
    (dst / "SESSION_FILES.json").write_text(json.dumps(files, indent=1))
    print("session logs:", dst, f"({len(files)} files)")


if __name__ == "__main__":
    main()
