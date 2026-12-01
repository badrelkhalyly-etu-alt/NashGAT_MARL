"""Execute the Colab notebook locally in an isolated work directory.

    python scripts/execute_notebook.py [work_dir] [--mode MODE] [--campaigns c00_cityflow_smoke,c01_benchmark]

--mode / --campaigns override the first parameter cell (default: the notebook's own MODE).
"""
import argparse
import os
import re
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("work", nargs="?", default=str(ROOT / "scratch/nb_run"))
ap.add_argument("--mode", default="")
ap.add_argument("--campaigns", default="")
ap.add_argument("--out", default=str(ROOT / "notebooks/NashGAT_MARL_Research.executed_local.ipynb"))
a = ap.parse_args()
src = ROOT / "notebooks/NashGAT_MARL_Research.ipynb"
work = Path(a.work).resolve()
work.mkdir(parents=True, exist_ok=True)
os.environ["NASHGAT_WORK"] = str(work)
os.environ.setdefault("NASHGAT_DATA_ROOT", str(ROOT))
nb = nbformat.read(src, 4)
p = next(c for c in nb.cells if c.cell_type == "code" and "# ====== experiment mode ======" in c.source)
if a.mode:
    p.source = re.sub(r'^MODE = "[A-Z_]+"', f'MODE = "{a.mode}"', p.source, count=1, flags=re.M)
if a.campaigns:
    lst = ", ".join(f'"{c}"' for c in a.campaigns.split(","))
    p.source = re.sub(r"^REVISION_CAMPAIGNS = \[.*?\]", f"REVISION_CAMPAIGNS = [{lst}]", p.source, count=1, flags=re.M)
t0 = time.time()
client = NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(work)}})
try:
    client.execute()
    status = "OK"
except Exception as e:  # keep the partially executed notebook for inspection
    status = f"FAILED: {type(e).__name__}: {str(e)[:2000]}"
nbformat.write(nb, a.out)
print(status, f"{time.time() - t0:.0f}s ->", a.out)
