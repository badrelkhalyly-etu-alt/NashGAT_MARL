"""Write / verify a SHA-256 manifest of a result directory.

    python scripts/revision/manifest.py write  <dir> [--campaign NAME]
    python scripts/revision/manifest.py verify <dir>

The manifest (<dir>/MANIFEST.json) records the git commit that produced the files,
the environment, and one SHA-256 per file. Checkpoints (*.pt) are hashed too but can
be excluded from import with --no-checkpoints in import_colab_results.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).resolve().parents[2]).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool | None:
    """True if a TRACKED file differs from the commit (untracked result/data folders do not count)."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True,
                                      stderr=subprocess.DEVNULL, cwd=Path(__file__).resolve().parents[2])
        return bool(out.strip())
    except Exception:
        return None


ROOT = Path(__file__).resolve().parents[2]
# code that produces results. Since revision v2 the notebook runs the campaigns from a git
# checkout of a pinned commit (git_commit); the fingerprint is kept as a second, independent
# identification (and for the first Colab runs, made from %%writefile cells)
CODE_GLOBS = ["nashgat/**/*.py", "scripts/run_traffic.py", "scripts/revision/*.py"]


def code_files(root: Path = ROOT) -> list[str]:
    out = set()
    for g in CODE_GLOBS:
        out.update(str(p.relative_to(root)).replace("\\", "/") for p in root.glob(g) if p.is_file())
    return sorted(out)


def fingerprint(texts: dict[str, bytes]) -> str:
    """SHA-256 over (path, content) pairs; line endings and trailing newlines are normalised
    (notebook %%writefile cells drop the file's final newline)."""
    h = hashlib.sha256()
    for rel in sorted(texts):
        h.update(rel.encode() + b"\0" + texts[rel].replace(b"\r\n", b"\n").rstrip(b"\n") + b"\0")
    return h.hexdigest()


def code_fingerprint(root: Path = ROOT) -> tuple[str, list[str]]:
    files = code_files(root)
    return fingerprint({f: (root / f).read_bytes() for f in files}), files


def write(d: Path, campaign: str) -> dict:
    import os

    files = {str(p.relative_to(d)).replace("\\", "/"): sha256(p)
             for p in sorted(d.rglob("*")) if p.is_file() and p.name != "MANIFEST.json" and not p.name.endswith(".tmp")}
    fp, cfiles = code_fingerprint()
    m = {"campaign": campaign, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "git_commit": git_commit(), "git_dirty": git_dirty(), "repo_ref": os.environ.get("NASHGAT_REPO_REF", ""),
         "expected_commit": os.environ.get("NASHGAT_EXPECTED_COMMIT", ""),
         "code_fingerprint": fp, "code_files": cfiles,
         "python": platform.python_version(), "platform": platform.platform(),
         "n_files": len(files), "files": files}
    (d / "MANIFEST.json").write_text(json.dumps(m, indent=1))
    return m


def verify(d: Path, allow_missing_checkpoints: bool = False) -> list[str]:
    m = json.loads((d / "MANIFEST.json").read_text())
    bad = []
    for rel, h in m["files"].items():
        p = d / rel
        if not p.exists():
            if not (allow_missing_checkpoints and rel.endswith(".pt")):
                bad.append(f"missing {rel}")
        elif sha256(p) != h:
            bad.append(f"hash mismatch {rel}")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["write", "verify"])
    ap.add_argument("dir")
    ap.add_argument("--campaign", default="")
    a = ap.parse_args()
    d = Path(a.dir)
    if a.action == "write":
        m = write(d, a.campaign or d.name)
        print(f"manifest: {m['n_files']} files, commit {m['git_commit'][:10]}")
    else:
        bad = verify(d)
        print("OK" if not bad else "\n".join(bad))
        sys.exit(1 if bad else 0)
