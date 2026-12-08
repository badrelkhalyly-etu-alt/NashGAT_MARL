"""Make CityFlow's vehicle ordering independent of heap addresses (deterministic-v1).

    python scripts/patch_cityflow_determinism.py <CityFlow source dir>

Root cause (CityFlow 81ee0f4, src/engine/engine.cpp, verified by reading the source):
* every worker thread iterates its vehicles as a std::set<Vehicle *> (engine.h,
  threadVehiclePool), i.e. in increasing *memory-address* order, and appends the vehicles
  that move to a new lane / lane link to `pushBuffer` in that order (threadGetAction);
* Engine::updateLocation then sorts pushBuffer with
      std::sort(pushBuffer.begin(), pushBuffer.end(), vehicleCmp);
  where vehicleCmp compares only the distance already travelled on the new drivable
  (`return a.second > b.second;`). Vehicles that enter the same drivable in the same step
  with equal distances (common in a grid: vehicles accelerating from rest under the same
  signal timing) are tied, so their order -- which vehicle becomes the leader on the new
  lane -- is decided by heap addresses passed through an unstable sort;
* the same pattern exists in Engine::scheduleLaneChange (all urgencies equal to 1); it is
  inactive here (laneChange = false) but patched for completeness.
Heap addresses differ between processes and between Engine instances of one process, so a
run resumed in a new process can follow a different trajectory although every random
stream is restored (c02_pilot, commit 8035f7e: identical episodes 0-2, divergence at 3).

Fix: ties are broken by the vehicle priority, a unique integer drawn from the engine's
seeded std::mt19937 (Vehicle constructor / Flow::nextStep, uniqueness enforced by
Engine::checkPriority). The comparators become strict total orders, so the sorted order no
longer depends on the input order. Nothing else in the simulator changes. The patch is
applied by scripts/install_cityflow.sh (default variant) and asserts an exact match.
"""
from __future__ import annotations

import sys
from pathlib import Path

VARIANT = "deterministic-v1"

EDITS = {
    "src/engine/engine.cpp": [
        (b"std::sort(pushBuffer.begin(), pushBuffer.end(), vehicleCmp);",
         b"std::sort(pushBuffer.begin(), pushBuffer.end(), [](const std::pair<Vehicle *, double> &a, "
         b"const std::pair<Vehicle *, double> &b) { if (a.second != b.second) return a.second > b.second; "
         b"return a.first->getPriority() > b.first->getPriority(); });  // " + VARIANT.encode()),
        (b"[](Vehicle *a, Vehicle *b){return a->laneChangeUrgency() > b->laneChangeUrgency();});",
         b"[](Vehicle *a, Vehicle *b){ if (a->laneChangeUrgency() != b->laneChangeUrgency()) "
         b"return a->laneChangeUrgency() > b->laneChangeUrgency(); return a->getPriority() > b->getPriority(); });"
         b"  // " + VARIANT.encode()),
    ],
}


def apply(src: Path) -> None:
    for rel, edits in EDITS.items():
        p = src / rel
        s = p.read_bytes()
        for old, new in edits:
            n = s.count(old)
            if n != 1:
                raise SystemExit(f"{rel}: expected exactly one occurrence of {old[:60]!r}, found {n}; "
                                 "the CityFlow sources are not the pinned commit")
            s = s.replace(old, new)
        p.write_bytes(s)
    print(f"CityFlow patched: {VARIANT}")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
