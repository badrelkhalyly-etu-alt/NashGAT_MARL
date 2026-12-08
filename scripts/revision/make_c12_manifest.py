"""Write revision/C12_SOURCE_MANIFEST.json: what c12 must find before it evaluates a c04 policy.

    python scripts/revision/make_c12_manifest.py

Sources (no simulation): the `nashgat` package as stored by git at the source commit, the imported
and verified c04 results (DONE.json, config.json of the 50 runs), the Jinan data files (checked
against results/dataset_validation.json), the frozen protocol and the c12 pre-registration.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import regimes_design as D  # noqa: E402

C04 = ROOT / "results/revision/colab" / f"commit_{D.SOURCE_COMMIT[:10]}" / D.SOURCE_CAMPAIGN / "runs"


def git(*a) -> bytes:
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True).stdout


def code_at_source() -> dict[str, str]:
    files = [f for f in git("ls-tree", "-r", "--name-only", D.SOURCE_COMMIT, "nashgat").decode().split()
             if f.endswith(".py")]
    return {f: hashlib.sha256(git("show", f"{D.SOURCE_COMMIT}:{f}").replace(b"\r\n", b"\n")).hexdigest()
            for f in sorted(files)}


def main() -> None:
    runs, envs, sims = {}, [], set()
    for m in D.METHODS:
        for s in D.SEEDS:
            d = C04 / m / f"seed{s}"
            done = json.loads((d / "DONE.json").read_text())
            assert done["identity"]["commit"] == D.SOURCE_COMMIT, d
            assert D.file_sha256(d / "config.json") == done["outputs"]["config.json"], d
            runs[f"{m}/seed{s}"] = {"model.pt": done["outputs"]["model.pt"], "config.json": done["outputs"]["config.json"]}
            sims.add(json.dumps(done["identity"]["simulator"], sort_keys=True))
            env = json.loads((d / "config.json").read_text())["env"]
            envs.append({k: v for k, v in env.items() if k not in ("roadnet", "flow", "seed")})
    assert len(sims) == 1 and all(e == envs[0] for e in envs), "c04 runs disagree on simulator or environment"
    dv = json.loads((ROOT / "results/dataset_validation.json").read_text())["networks"]["jinan_3x4"]
    data = {"roadnet": dv["roadnet_sha256"], "flow": dv["flows"]["anon_3_4_jinan_real.json"]["sha256"]}
    frozen = json.loads((ROOT / "revision/PROTOCOL_FROZEN.json").read_text())["protocol_sha256"]
    man = {"campaign": D.CAMPAIGN, "label": "EXPLORATORY, evaluation of frozen c04 policies",
           "source_commit": D.SOURCE_COMMIT, "source_campaign": D.SOURCE_CAMPAIGN,
           "simulator": json.loads(sims.pop()), "env_config": envs[0], "data_sha256": data,
           "code_sha256": code_at_source(), "protocol_sha256": frozen,
           "preregistration_sha256": D.file_sha256(ROOT / "revision/C12_PREREGISTRATION.md", normalise_eol=True),
           "runs": runs}
    out = ROOT / "revision/C12_SOURCE_MANIFEST.json"
    out.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out, "|", len(runs), "runs |", len(man["code_sha256"]), "package files")


if __name__ == "__main__":
    main()
