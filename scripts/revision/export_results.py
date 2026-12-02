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
restore: extracts the archive into <root> after checking every manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import verify  # noqa: E402


def export(root: Path, campaigns: list[str], out: Path, checkpoints: bool) -> dict:
    index = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "campaigns": {}}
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
        z.writestr("EXPORT_INDEX.json", json.dumps(index, indent=1))
    tmp.replace(out)
    return index


def restore(zp: Path, root: Path) -> list[str]:
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        bad = [n for n in names if n.startswith("/") or ".." in Path(n).parts]
        if bad:
            raise SystemExit(f"unsafe paths in archive: {bad[:3]}")
        z.extractall(root)
    camps = sorted({n.split("/", 1)[0] for n in names if "/" in n})
    for c in camps:
        problems = verify(root / c, allow_missing_checkpoints=True)
        if problems:
            raise SystemExit(f"{c}: integrity check failed after restore: {problems[:5]}")
    return camps


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("export")
    e.add_argument("--root", required=True)
    e.add_argument("--campaigns", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--no-checkpoints", action="store_true")
    r = sp.add_parser("restore")
    r.add_argument("zip")
    r.add_argument("--root", required=True)
    a = ap.parse_args()
    if a.cmd == "export":
        idx = export(Path(a.root), a.campaigns, Path(a.out), not a.no_checkpoints)
        print(json.dumps(idx, indent=1))
        print("wrote", a.out, f"({Path(a.out).stat().st_size / 1e6:.2f} MB)")
    else:
        print("restored:", restore(Path(a.zip), Path(a.root)))


if __name__ == "__main__":
    main()
