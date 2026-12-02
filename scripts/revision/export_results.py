"""Export revision campaigns to one ZIP (and restore them), with integrity checks.

    python scripts/revision/export_results.py export --root <root> --campaigns c02_pilot c03_simulator_validation \
        --out NashGAT_revision_results.zip [--no-checkpoints]
    python scripts/revision/export_results.py restore <zip> --root <root>

export: every campaign directory must have a MANIFEST.json whose SHA-256 entries all match
(written by run_campaign.py at the end of each invocation); the ZIP gets an EXPORT_INDEX.json
listing, per campaign, the manifest's own SHA-256, the producing commit and the campaign
status (complete or not). With --no-checkpoints, *.pt files are left out (smaller archive;
the import does not need them), otherwise the archive can also restore an interrupted
campaign on ephemeral storage (restore), which is the checkpoint-recovery path when Google
Drive is not used.
restore: extracts into a staging directory, checks every manifest and the producing commit,
and refuses to merge into a campaign of another commit or to overwrite differing files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import git_commit, verify  # noqa: E402


SESSION = "session_logs"  # environment check and CityFlow compilation logs of the session (not a campaign)


def export(root: Path, campaigns: list[str], out: Path, checkpoints: bool, session_dir: Path | None = None) -> dict:
    index = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "campaigns": {}}
    sess = sorted(p for p in Path(session_dir).rglob("*") if p.is_file()) if session_dir and Path(session_dir).exists() else []
    index["session_files"] = {str(p.relative_to(session_dir)).replace(os.sep, "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sess}
    for c in campaigns:
        d = root / c
        if not (d / "MANIFEST.json").exists():
            raise SystemExit(f"{c}: no MANIFEST.json (campaign never run in {root})")
        bad = verify(d)
        if bad:
            raise SystemExit(f"{c}: integrity check failed before export: {bad[:5]}")
        m = json.loads((d / "MANIFEST.json").read_text())
        status = json.loads((d / "CAMPAIGN_STATUS.json").read_text()) if (d / "CAMPAIGN_STATUS.json").exists() else {}
        index["campaigns"][c] = {"manifest_sha256": hashlib.sha256((d / "MANIFEST.json").read_bytes()).hexdigest(),
                                 "git_commit": m.get("git_commit"), "n_files": m.get("n_files"),
                                 "complete": status.get("complete"), "jobs": status.get("counts")}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for c in campaigns:
            d = root / c
            m = json.loads((d / "MANIFEST.json").read_text())
            for rel in list(m["files"]) + ["MANIFEST.json"]:
                if not checkpoints and rel.endswith(".pt"):
                    continue
                z.write(d / rel, f"{c}/{rel}")
        for p in sess:
            z.write(p, f"{SESSION}/{p.relative_to(session_dir).as_posix()}")
        z.writestr("EXPORT_INDEX.json", json.dumps(index, indent=1))
    tmp.replace(out)
    return index


def _campaign_commit(d: Path) -> str | None:
    p = d / "CAMPAIGN_IDENTITY.json"
    if p.exists():
        return json.loads(p.read_text()).get("commit")
    m = d / "MANIFEST.json"
    return json.loads(m.read_text()).get("git_commit") if m.exists() else None


def restore(zp: Path, root: Path, expected_commit: str | None = None) -> list[str]:
    """Extract into a staging directory, verify every campaign there, then move it into <root>.

    Refused (nothing is moved) if: a path is unsafe; a manifest does not match its files; a
    campaign was produced by a commit other than `expected_commit` (default: the current code);
    or <root>/<campaign> already exists with another commit or with a file whose content
    differs. Results of different commits are therefore never mixed, and a restored checkpoint
    can only be resumed by the code that wrote it (run_traffic.py re-checks its hash and identity).
    """
    import shutil

    expected = expected_commit or git_commit()
    stage = root / f".restore_{int(time.time())}"
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        bad = [n for n in names if n.startswith("/") or ".." in Path(n).parts or ":" in n]
        if bad:
            raise SystemExit(f"unsafe paths in archive: {bad[:3]}")
        z.extractall(stage)
    try:
        camps = sorted({n.split("/", 1)[0] for n in names if "/" in n} - {SESSION})
        for c in camps:
            problems = verify(stage / c, allow_missing_checkpoints=True)
            if problems:
                raise SystemExit(f"{c}: integrity check failed after extraction: {problems[:5]}")
            got = _campaign_commit(stage / c)
            if got != expected:
                raise SystemExit(f"{c}: produced by commit {got}, the code here is {expected}; check out that "
                                 "commit (REPO_COMMIT) to resume it. Nothing restored.")
            dst = root / c
            if dst.exists():
                if _campaign_commit(dst) not in (None, got):
                    raise SystemExit(f"{dst} already holds results of commit {_campaign_commit(dst)}; "
                                     "use another --root. Nothing restored.")
                for f in (stage / c).rglob("*"):
                    g = dst / f.relative_to(stage / c)
                    if f.is_file() and g.exists() and f.name not in ("MANIFEST.json", "CAMPAIGN_STATUS.json")                             and g.read_bytes() != f.read_bytes():
                        raise SystemExit(f"{g} differs from the archived copy; use another --root. Nothing restored.")
        for c in camps:
            for f in sorted((stage / c).rglob("*")):
                if f.is_file():
                    g = root / c / f.relative_to(stage / c)
                    g.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(f, g)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return camps


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("export")
    e.add_argument("--root", required=True)
    e.add_argument("--campaigns", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--no-checkpoints", action="store_true")
    e.add_argument("--session-dir", default=None, help="environment check and build logs added under session_logs/")
    r = sp.add_parser("restore")
    r.add_argument("zip")
    r.add_argument("--root", required=True)
    r.add_argument("--expected-commit", default=None, help="default: the commit of the code that runs this")
    a = ap.parse_args()
    if a.cmd == "export":
        idx = export(Path(a.root), a.campaigns, Path(a.out), not a.no_checkpoints,
                     Path(a.session_dir) if a.session_dir else None)
        print(json.dumps(idx, indent=1))
        print("wrote", a.out, f"({Path(a.out).stat().st_size / 1e6:.2f} MB)")
    else:
        print("restored:", restore(Path(a.zip), Path(a.root), a.expected_commit))


if __name__ == "__main__":
    main()
