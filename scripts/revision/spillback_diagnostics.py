"""Spill-back, blocked discharge and insertion backlog, measured separately (campaign c03b_spillback).

    python scripts/revision/spillback_diagnostics.py --out <dir>/spillback.json [--backends queuesim,cityflow]

Why: in c03 (commit 8035f7e) CityFlow reported spillback_frac = 0 in every configuration
while its entry backlog reached 615 vehicles (QueueSim: 62) under FixedTime at +30 % demand.
`spillback_frac` (nashgat/envs/accounting.py) is ROAD-level: the vehicles on a road reach
90 % of length * lanes / 7.5 m. It is kept unchanged (no retrospective redefinition). It
cannot see CityFlow's blocking, which happens per LANE: in CityFlow (pinned 81ee0f4) every
lane of a Jinan approach serves one turning movement, a vehicle may enter a lane only if
the lane's last vehicle is far enough from the lane start (Lane::canEnter: distance > 10 m
or speed >= 2 m/s; Lane::available, used for insertion at the boundary: distance > 7.5 m),
and Engine::handleWaiting inserts at most one vehicle per lane per second. QueueSim has no
lanes: storage, entry and discharge are limited per road.

This script replays the same rule-based controllers as c03 (FixedTime, MaxPressure, six
demands) and records, every simulated second, quantities defined in the same way for both
simulators wherever the model allows it:

  physical spill-back
    road_full_frac   (both)  share of (road, s) with road occupancy >= 0.9 (= spillback_frac)
    lane_start_blocked_frac (CityFlow) share of (lane, s) where the lane's last vehicle is within
                     10 m of the lane start at < 2 m/s, i.e. no upstream vehicle can enter it
    lane_full90_frac (CityFlow) share of (lane, s) with lane occupancy >= 0.9 (lane length / 7.5 m)
  blocked discharge (comparable definition)
    blocked_green_frac (both) among green movement-seconds with a queue, the share in which
                     the movement cannot discharge because its downstream storage is full:
                     QueueSim: count(out road) >= storage; CityFlow: every target lane of the
                     movement is start-blocked (as above)
  insertion backlog, decomposed (vehicle-seconds)
    backlog_vs               total entry-backlog vehicle-seconds (= mean_backlog * 3600)
    backlog_vs_storage_blocked  QueueSim: the entry road is at storage;
                     CityFlow, lower/upper bound: ALL / ANY lane of the entry road is
                     start-blocked by a halted vehicle (the lane a waiting vehicle was assigned
                     to is not exposed by CityFlow's API, hence the two bounds)
    backlog_vs_rate_limited  the remainder: entry limited by insertion rate or by moving
                     traffic near the lane start, not by a standing queue at the boundary
Lane-level quantities have no QueueSim counterpart (null). Diagnostic only: no number from
here replaces a metric of the main comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, atomic_json  # noqa: E402

sys.path.insert(0, str(ROOT))
from nashgat.envs.roadnet import load_flows  # noqa: E402
from nashgat.rule_based import run_rule  # noqa: E402
from sim_validation import DEMANDS, env_for  # noqa: E402

LANE_ENTER_DIST = 10.0  # Lane::canEnter: tail distance > tail length (5) + entering length (5)
LANE_ENTER_SPEED = 2.0  # ... or tail speed >= 2 m/s
HALT_SPEED = 0.1


class Recorder:
    def __init__(self, env):
        self.env, self.sim = env, env.sim
        s = self.sim
        self.nA = len(s.agents)
        self.n = {k: 0.0 for k in ("seconds", "road_full", "road_s", "lane_start_blocked", "lane_full90", "lane_s",
                                   "green_queued", "green_blocked", "backlog_vs", "backlog_storage_lo",
                                   "backlog_storage_hi")}
        self.is_cf = env.cfg.backend == "cityflow"
        net = env.net
        self.entry_roads = sorted(r for r, rd in net.roads.items() if net.intersections[rd.start].virtual)
        if self.is_cf:
            raw = json.load(open(env.cfg.roadnet, encoding="utf-8"))
            self.end_lanes = []
            links = {it["id"]: it.get("roadLinks", []) for it in raw["intersections"]}
            for a in s.agents:
                for m in net.intersections[a].movements:
                    rl = links[a][m.index]
                    self.end_lanes.append(sorted({f"{rl['endRoad']}_{ll['endLaneIndex']}" for ll in rl["laneLinks"]}))
            self.lanes = sorted(f"{r}_{k}" for r, rd in net.roads.items() for k in range(rd.n_lanes))
            self.lane_len = {f"{r}_{k}": net.roads[r].length for r, rd in net.roads.items() for k in range(rd.n_lanes)}
            conf = json.loads(Path(s._conf_path).read_text())
            self.first_road = [f["route"][0] for f in load_flows(conf["flowFile"])]
        orig = s.step_second

        def wrapped():
            orig()
            self.record()

        s.step_second = wrapped

    def _active(self, a):
        s = self.sim
        return [] if s.yellow_left[a] > 0 else s.agent_phases[a][s.phase[a]]

    def record(self) -> None:
        s, n = self.sim, self.n
        n["seconds"] += 1
        occ = s.count / s.cap if not self.is_cf else self.sim.count / self.sim.cap
        n["road_full"] += float((occ >= 0.9).sum())
        n["road_s"] += len(occ)
        if not self.is_cf:
            for a in range(self.nA):
                for m in self._active(a):
                    if s.queues[m]:
                        n["green_queued"] += 1
                        if s.count[s.mov_key[m][1]] >= s.cap[s.mov_key[m][1]]:
                            n["green_blocked"] += 1
            for r, buf in s.entry.items():
                if buf:
                    n["backlog_vs"] += len(buf)
                    if s.count[r] >= s.cap[r]:
                        n["backlog_storage_lo"] += len(buf)
                        n["backlog_storage_hi"] += len(buf)
            return
        eng = s.eng
        lv = eng.get_lane_vehicles()
        dist, speed = eng.get_vehicle_distance(), eng.get_vehicle_speed()
        blocked, halted_block = {}, {}
        for lane in self.lanes:
            vs = lv.get(lane, [])
            n["lane_s"] += 1
            if not vs:
                blocked[lane] = halted_block[lane] = False
                continue
            tail = min(vs, key=lambda v: dist[v])
            b = dist[tail] <= LANE_ENTER_DIST and speed[tail] < LANE_ENTER_SPEED
            blocked[lane] = b
            halted_block[lane] = b and speed[tail] < HALT_SPEED
            n["lane_start_blocked"] += b
            n["lane_full90"] += len(vs) >= 0.9 * self.lane_len[lane] / 7.5
        for a in range(self.nA):
            for m in self._active(a):
                if s._q[m] > 0:
                    n["green_queued"] += 1
                    if all(blocked.get(l, False) for l in self.end_lanes[m]):
                        n["green_blocked"] += 1
        waiting = set(eng.get_vehicles(include_waiting=True)) - set(eng.get_vehicles(include_waiting=False))
        per_road: dict[str, int] = {}
        for v in waiting:
            r = self.first_road[int(v.rsplit("_", 2)[1])]
            per_road[r] = per_road.get(r, 0) + 1
        for r, k in per_road.items():
            hb = [halted_block.get(f"{r}_{i}", False) for i in range(self.env.net.roads[r].n_lanes)]
            n["backlog_vs"] += k
            n["backlog_storage_lo"] += k if all(hb) else 0
            n["backlog_storage_hi"] += k if any(hb) else 0

    def summary(self) -> dict:
        n = self.n
        f = lambda a, b: (n[a] / n[b]) if n[b] else None  # noqa: E731
        return {"road_full_frac": f("road_full", "road_s"),
                "lane_start_blocked_frac": f("lane_start_blocked", "lane_s") if self.is_cf else None,
                "lane_full90_frac": f("lane_full90", "lane_s") if self.is_cf else None,
                "blocked_green_frac": f("green_blocked", "green_queued"),
                "green_queued_movement_s": n["green_queued"],
                "backlog_vs": n["backlog_vs"],
                "backlog_vs_storage_blocked_lower": n["backlog_storage_lo"],
                "backlog_vs_storage_blocked_upper": n["backlog_storage_hi"],
                "backlog_vs_rate_limited_lower": n["backlog_vs"] - n["backlog_storage_hi"],
                "backlog_vs_rate_limited_upper": n["backlog_vs"] - n["backlog_storage_lo"],
                "seconds": n["seconds"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--backends", default="queuesim,cityflow")
    ap.add_argument("--controllers", default="fixed,maxpressure")
    ap.add_argument("--demands", default=",".join(d[0] for d in DEMANDS))
    ap.add_argument("--horizon", type=int, default=0, help="testing only (0 = the demand's default)")
    a = ap.parse_args()
    rows = []
    for backend in a.backends.split(","):
        for name, flow, ps in DEMANDS:
            if name not in a.demands.split(","):
                continue
            for pol in a.controllers.split(","):
                t0 = time.perf_counter()
                env = env_for(backend, flow, ps)
                if a.horizon:
                    from dataclasses import replace

                    from nashgat.envs.traffic_env import TrafficMAEnv

                    env = TrafficMAEnv(replace(env.cfg, horizon=a.horizon))
                rec = Recorder(env)
                m = run_rule(env, pol)
                row = {"backend": backend, "demand": name, "controller": pol, **rec.summary(),
                       "spillback_frac": m["spillback_frac"], "mean_backlog": m["mean_backlog"],
                       "n_entry_backlog": m["n_entry_backlog"], "avg_travel_time": m["avg_travel_time"],
                       "wall_s": round(time.perf_counter() - t0, 1)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    atomic_json({"rows": rows, "definitions": __doc__}, Path(a.out))


if __name__ == "__main__":
    main()
