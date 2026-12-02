#!/usr/bin/env bash
# Build and install CityFlow for the current Python interpreter (Linux; used by the
# Colab notebook and by docker/Dockerfile.cityflow).
#
#   bash scripts/install_cityflow.sh [wheel_cache_dir]
#
# * CityFlow simulator sources: official repository, pinned commit (unchanged).
# * The bundled pybind11 submodule (a8ee79d, 2019) does not compile with Python >= 3.11
#   (PyFrameObject became opaque), which is the Python of current Colab runtimes. Only
#   this header-only *binding* library is replaced by upstream pybind11 v2.13.6; the
#   simulator code is untouched. Equivalence with the original binding was checked on
#   full Jinan episodes (identical metrics; see revision/SCIENTIFIC_AUDIT.md, B7).
# * With a cache dir (e.g. on Google Drive) the wheel is built once per Python version
#   and reinstalled in seconds in later sessions.
set -euo pipefail
CITYFLOW_COMMIT=81ee0f47659ca66177a71f81676691c58ee89184
PYBIND11_TAG=v2.13.6
PY="${PYTHON:-python}"
CACHE="${1:-}"
TAG=$("$PY" -c "import sys; print(f'cp{sys.version_info[0]}{sys.version_info[1]}')")

if "$PY" -c "import cityflow" 2>/dev/null; then
  echo "cityflow already importable"; exit 0
fi
if [ -n "$CACHE" ]; then
  mkdir -p "$CACHE"
  WHEEL=$(ls "$CACHE"/[Cc]ity[Ff]low-*-"$TAG"-*.whl 2>/dev/null | head -1 || true)
  if [ -n "$WHEEL" ]; then
    "$PY" -m pip install -q --no-deps "$WHEEL" && "$PY" -c "import cityflow" && echo "cityflow installed from cache $WHEEL" && exit 0
  fi
fi
command -v cmake >/dev/null && command -v g++ >/dev/null || \
  (apt-get -qq update && apt-get -qq install -y cmake build-essential >/dev/null)
SRC=$(mktemp -d)/CityFlow
git clone -q https://github.com/cityflow-project/CityFlow "$SRC"
git -C "$SRC" checkout -q "$CITYFLOW_COMMIT"
git -C "$SRC" submodule -q update --init --recursive
git -C "$SRC/extern/pybind11" fetch -q --depth 1 https://github.com/pybind/pybind11 "refs/tags/$PYBIND11_TAG"
git -C "$SRC/extern/pybind11" checkout -q FETCH_HEAD
echo "CityFlow $CITYFLOW_COMMIT, pybind11 $PYBIND11_TAG ($(git -C "$SRC/extern/pybind11" rev-parse --short HEAD)), $TAG"
OUTW=${CACHE:-$(mktemp -d)}
# Python >= 3.12 environments may lack setuptools/wheel, which the CityFlow setup.py needs
"$PY" -m pip install -q setuptools wheel
"$PY" -m pip wheel -q --no-deps -w "$OUTW" "$SRC"
"$PY" -m pip install -q --no-deps "$(ls "$OUTW"/[Cc]ity[Ff]low-*-"$TAG"-*.whl | head -1)"
"$PY" -c "import cityflow; print('cityflow import OK')"
