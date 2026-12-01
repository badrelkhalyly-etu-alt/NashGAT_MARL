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
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parents[2]).strip()
    except Exception:
        return "unknown"


def write(d: Path, campaign: str) -> dict:
    files = {str(p.relative_to(d)).replace("\\", "/"): sha256(p)
             for p in sorted(d.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    m = {"campaign": campaign, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "git_commit": git_commit(), "python": platform.python_version(), "platform": platform.platform(),
         "n_files": len(files), "files": files}
    (d / "MANIFEST.json").write_text(json.dumps(m, indent=1))
    return m


def verify(d: Path) -> list[str]:
    m = json.loads((d / "MANIFEST.json").read_text())
    bad = []
    for rel, h in m["files"].items():
        p = d / rel
        if not p.exists():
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
