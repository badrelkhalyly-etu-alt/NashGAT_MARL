#!/usr/bin/env bash
# Prepare a Colab (or any Debian/Ubuntu) runtime for the revision experiments.
#
#   bash scripts/revision/colab_bootstrap.sh <persistent_dir>
#
# * creates an isolated Python 3.10 environment with uv (CityFlow's pinned pybind11 is
#   only validated on 3.10; Colab's default interpreter may be newer), at /content/venv
# * builds CityFlow from the pinned commit ONCE and caches the wheel in
#   <persistent_dir>/wheels (Google Drive), so later sessions reinstall in seconds
# * installs the pinned Python dependencies (same pins as docker/Dockerfile.cityflow)
# * downloads and validates the CoLight data, runs a real CityFlow import check
# * writes <persistent_dir>/env/<timestamp>_environment.json (diagnostics)
set -euo pipefail
PERSIST="${1:?usage: colab_bootstrap.sh <persistent_dir>}"
CITYFLOW_COMMIT=81ee0f47659ca66177a71f81676691c58ee89184
VENV=/content/venv
PY="$VENV/bin/python"
mkdir -p "$PERSIST/wheels" "$PERSIST/env" "$PERSIST/logs"
LOG="$PERSIST/logs/bootstrap_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1
echo "== bootstrap $(date -u) commit=$(git rev-parse HEAD)"

if [ ! -x "$PY" ]; then
  pip install -q uv
  uv python install 3.10
  uv venv --seed --python 3.10 "$VENV"
fi
export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"

WHEEL=$(ls "$PERSIST"/wheels/[Cc]ity[Ff]low-*cp310*.whl 2>/dev/null | head -1 || true)
if ! "$PY" -c "import cityflow" 2>/dev/null; then
  if [ -z "$WHEEL" ]; then
    echo "== building CityFlow $CITYFLOW_COMMIT from source (first session only)"
    command -v cmake >/dev/null || (apt-get -qq update && apt-get -qq install -y cmake build-essential)
    rm -rf /content/CityFlow
    git clone -q https://github.com/cityflow-project/CityFlow /content/CityFlow
    git -C /content/CityFlow checkout -q "$CITYFLOW_COMMIT"
    git -C /content/CityFlow submodule update -q --init --recursive
    uv pip install -q wheel setuptools
    (cd /content/CityFlow && "$PY" -m pip wheel --no-deps -w "$PERSIST/wheels" .)
    WHEEL=$(ls "$PERSIST"/wheels/[Cc]ity[Ff]low-*cp310*.whl | head -1)
  fi
  uv pip install -q "$WHEEL"
fi
"$PY" -c "import cityflow; print('cityflow import OK')"

uv pip install -q "torch==2.4.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install -q torch_geometric==2.6.1 "numpy<2.1" pandas==2.2.3 scipy==1.14.1 matplotlib==3.9.2 \
  networkx==3.3 pytest==8.3.3 nbformat==5.10.4 pyyaml==6.0.2 psutil==6.1.0

bash scripts/fetch_data.sh
"$PY" scripts/validate_dataset.py > /dev/null && echo "dataset validation OK"
"$PY" - "$PERSIST" <<'EOF'
import json, os, platform, subprocess, sys, time
import torch, cityflow  # noqa: F401
out = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
       "python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
       "torch": torch.__version__, "cuda": torch.cuda.is_available(),
       "cityflow_commit": "81ee0f47659ca66177a71f81676691c58ee89184",
       "colight_data_commit": subprocess.check_output(["git", "-C", "data/raw/colight", "rev-parse", "HEAD"], text=True).strip()}
p = os.path.join(sys.argv[1], "env", out["utc"].replace(":", "") + "_environment.json")
open(p, "w").write(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
EOF
echo "== bootstrap done; use $PY for every script"
