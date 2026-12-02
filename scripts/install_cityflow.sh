#!/usr/bin/env bash
# Build and install CityFlow for the current Python interpreter (Linux; used by the
# Colab notebook and by docker/Dockerfile.cityflow).
#
#   bash scripts/install_cityflow.sh [wheel_cache_dir]
#   CITYFLOW_VARIANT=stock CITYFLOW_TARGET=/some/dir bash scripts/install_cityflow.sh
#
# * CityFlow simulator sources: official repository, pinned commit.
# * Variant `deterministic-v1` (default since revision v4): scripts/patch_cityflow_determinism.py
#   breaks ties in two sorts by the seeded vehicle priority instead of heap addresses (root
#   cause of the cross-process resume divergence of c02_pilot at 8035f7e; see that script).
#   Variant `stock` builds the unmodified sources (used only by the determinism probe).
# * A marker cityflow_build.json (variant, commits) is written next to the installed module;
#   run identities include it and the module's SHA-256, so results of different builds
#   are never mixed.
# * CITYFLOW_TARGET: install into that directory (pip --target) instead of the environment.
# * The bundled pybind11 submodule (a8ee79d, 2019) does not compile with Python >= 3.11
#   (PyFrameObject became opaque), which is the Python of current Colab runtimes. Only
#   this header-only *binding* library is replaced by upstream pybind11 v2.13.6 (the
#   binding change alone leaves the simulator code untouched). Equivalence with the original binding was checked on
#   full Jinan episodes (identical metrics; see revision/SCIENTIFIC_AUDIT.md, B7).
# * With a cache dir (e.g. on Google Drive) the wheel is built once per Python version
#   and reinstalled in seconds in later sessions.
# * CITYFLOW_BUILD_LOG=<file>: the COMPLETE log is kept there (toolchain versions, source
#   commits, the applied patch as a git diff, the verbose compiler output, wheel and module
#   SHA-256). The log of a cached wheel's original compilation is stored next to the wheel and
#   appended when the wheel is reused.
set -euo pipefail
CITYFLOW_COMMIT=81ee0f47659ca66177a71f81676691c58ee89184
PYBIND11_TAG=v2.13.6
PY="${PYTHON:-python}"
VARIANT="${CITYFLOW_VARIANT:-deterministic-v1}"
TARGET="${CITYFLOW_TARGET:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="${1:-}"
[ -n "$CACHE" ] && CACHE="$CACHE/$VARIANT"   # one wheel cache per variant (never reuse a stock wheel)
TAG=$("$PY" -c "import sys; print(f'cp{sys.version_info[0]}{sys.version_info[1]}')")
case "$VARIANT" in deterministic-v1|stock) ;; *) echo "unknown CITYFLOW_VARIANT $VARIANT"; exit 2;; esac
PIPT=(); [ -n "$TARGET" ] && { mkdir -p "$TARGET"; PIPT=(--target "$TARGET" --upgrade); }
LOG="${CITYFLOW_BUILD_LOG:-}"
if [ -n "$LOG" ]; then
  mkdir -p "$(dirname "$LOG")"
  exec > >(tee -a "$LOG") 2>&1
  echo "=== install_cityflow.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) variant=$VARIANT python=$("$PY" -c 'import sys; print(sys.version.split()[0])') $(uname -srm)"
fi
VERB=(-q); [ -n "$LOG" ] && VERB=(-v)
module_sha() {
  PYTHONPATH="${TARGET:+$TARGET:}${PYTHONPATH:-}" "$PY" -c "import cityflow,hashlib; print('module', cityflow.__file__, hashlib.sha256(open(cityflow.__file__,'rb').read()).hexdigest())"
}

write_marker() {  # cityflow_build.json next to the installed module
  PYTHONPATH="${TARGET:+$TARGET:}${PYTHONPATH:-}" "$PY" - "$VARIANT" "$CITYFLOW_COMMIT" "$PYBIND11_TAG" <<'PYEOF'
import json, sys, pathlib, cityflow
p = pathlib.Path(cityflow.__file__).with_name("cityflow_build.json")
p.write_text(json.dumps({"variant": sys.argv[1], "cityflow_commit": sys.argv[2], "pybind11": sys.argv[3]}))
print("cityflow build marker:", p, p.read_text())
PYEOF
  module_sha
}
installed_variant() {
  PYTHONPATH="${TARGET:+$TARGET:}${PYTHONPATH:-}" "$PY" -c "import json,pathlib,cityflow; p=pathlib.Path(cityflow.__file__).with_name('cityflow_build.json'); print(json.loads(p.read_text())['variant'] if p.exists() else 'unknown')" 2>/dev/null || echo none
}

if [ -z "$TARGET" ] && [ "$(installed_variant)" = "$VARIANT" ]; then
  echo "cityflow ($VARIANT) already importable"; exit 0
fi
if [ -n "$CACHE" ]; then
  mkdir -p "$CACHE"
  WHEEL=$(ls "$CACHE"/[Cc]ity[Ff]low-*-"$TAG"-*.whl 2>/dev/null | head -1 || true)
  if [ -n "$WHEEL" ]; then
    echo "wheel from cache: $WHEEL sha256=$(sha256sum "$WHEEL" | cut -d' ' -f1)"
    if [ -n "$LOG" ] && [ -f "$WHEEL.build.log" ]; then
      echo "--- original compilation log of this wheel ($WHEEL.build.log) ---"; cat "$WHEEL.build.log"; echo "--- end ---"
    fi
    "$PY" -m pip install -q --no-deps --force-reinstall "${PIPT[@]}" "$WHEEL" && write_marker       && echo "cityflow ($VARIANT) installed from cache $WHEEL" && exit 0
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
if [ "$VARIANT" = "deterministic-v1" ]; then
  "$PY" "$HERE/patch_cityflow_determinism.py" "$SRC"
fi
echo "toolchain: $(g++ --version | head -1) | $(cmake --version | head -1)"
echo "source diff against CityFlow $CITYFLOW_COMMIT (empty for stock):"; git -C "$SRC" diff --stat; git -C "$SRC" diff
echo "CityFlow $CITYFLOW_COMMIT ($VARIANT), pybind11 $PYBIND11_TAG ($(git -C "$SRC/extern/pybind11" rev-parse --short HEAD)), $TAG"
OUTW=${CACHE:-$(mktemp -d)}
# Python >= 3.12 environments may lack setuptools/wheel, which the CityFlow setup.py needs
"$PY" -m pip install -q setuptools wheel
BSTART=$(date +%s)
"$PY" -m pip wheel "${VERB[@]}" --no-deps -w "$OUTW" "$SRC"
NEWW="$(ls "$OUTW"/[Cc]ity[Ff]low-*-"$TAG"-*.whl | head -1)"
echo "compiled in $(( $(date +%s) - BSTART )) s: $NEWW sha256=$(sha256sum "$NEWW" | cut -d' ' -f1)"
[ -n "$LOG" ] && [ -n "$CACHE" ] && cp "$LOG" "$NEWW.build.log"
"$PY" -m pip install -q --no-deps --force-reinstall "${PIPT[@]}" "$NEWW"
write_marker
PYTHONPATH="${TARGET:+$TARGET:}${PYTHONPATH:-}" "$PY" -c "import cityflow; print('cityflow import OK')"
