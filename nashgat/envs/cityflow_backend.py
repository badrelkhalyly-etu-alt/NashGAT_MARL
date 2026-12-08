"""CityFlow backend exposing the same interface as QueueSim.

Requires the `cityflow` Python package (built from https://github.com/cityflow-project/CityFlow).
It could not be built in the local development environment (Windows, no C++ toolchain),
so this module is exercised in the Colab notebook and in docker/Dockerfile.cityflow.
Queue = number of vehicles with speed < 0.1 m/s on the movement's start lane(s), as in
CoLight/PressLight. Episode metrics come from nashgat/envs/accounting.py, shared with
QueueSim.

Demand: with the original flow file CityFlow reads that file directly (bit-identical to the
published benchmark). When the environment transforms the demand (demand_scale,
departure_jitter) the transformed vehicle list is written to a per-vehicle flow file, so
both backends always simulate exactly the same vehicles (this was silently ignored before).
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .accounting import Accumulators, jam_storage, route_free_flow_time, summarise
from .roadnet import RoadNet, load_flows


REQUIRED_VARIANT = "deterministic-v1"


def simulator_build() -> dict:
    """Identity of the installed CityFlow build: variant from the marker written by
    scripts/install_cityflow.sh (unknown if absent) and SHA-256 of the compiled module."""
    import hashlib

    import cityflow

    f = Path(cityflow.__file__)
    marker = f.with_name("cityflow_build.json")
    variant = json.loads(marker.read_text()).get("variant", "unknown") if marker.exists() else "unknown"
    return {"cityflow_variant": variant, "cityflow_module_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}


class CityFlowBackend:
    def __init__(self, net: RoadNet, cfg, departures: list[tuple[int, list[str]]] | None = None):
        import cityflow  # noqa: F401  (ImportError is the signal that the backend is unavailable)

        self.net, self.cfg = net, cfg
        self.agents = net.agents
        self.road_ids = sorted(net.roads)
        self.ridx = {r: k for k, r in enumerate(self.road_ids)}
        self.cap = np.array([max(1, int(net.roads[r].length * net.roads[r].n_lanes // 7.5)) for r in self.road_ids])
        self.mov_key, self.mov_lanes, self.agent_movs, self.agent_phases = [], [], [], []
        self.start_lanes: list[list[str]] = []
        raw = json.load(open(cfg.roadnet, encoding="utf-8"))
        rl_lanes = {}
        for it in raw["intersections"]:
            for k, rl in enumerate(it.get("roadLinks", [])):
                rl_lanes[(it["id"], k)] = sorted({f"{rl['startRoad']}_{ll['startLaneIndex']}" for ll in rl["laneLinks"]})
        for a in self.agents:
            it = net.intersections[a]
            ids = []
            for m in it.movements:
                ids.append(len(self.mov_key))
                self.mov_key.append((self.ridx[m.start_road], self.ridx[m.end_road]))
                self.mov_lanes.append(m.n_lanes)
                self.start_lanes.append(rl_lanes[(a, m.index)])
            self.agent_movs.append(ids)
            self.agent_phases.append([[ids[k] for k in p] for p in it.phases])
        self.n_mov = len(self.mov_key)
        self.n_phases = [len(p) - 1 for p in self.agent_phases]
        self.failed_agents: set[int] = set()
        self._tmp = tempfile.mkdtemp(prefix="cityflow_")
        flows = load_flows(cfg.flow)
        flow_file = os.path.abspath(cfg.flow)
        if departures is not None:  # transformed demand: one flow entry per vehicle
            vehicle = flows[0]["vehicle"]
            flows = [{"vehicle": vehicle, "route": rt, "interval": 1.0, "startTime": int(t), "endTime": int(t)}
                     for t, rt in departures]
            flow_file = str(Path(self._tmp) / "flow.json")
            Path(flow_file).write_text(json.dumps(flows))
        # vehicle id "flow_<i>_<k>" -> scheduled departure and route free-flow time
        self._flow_start = np.array([float(f["startTime"]) for f in flows])
        self._flow_iv = np.array([float(f.get("interval", 1.0)) for f in flows])
        self._flow_fft = np.array([route_free_flow_time(net, f["route"]) for f in flows])
        h = int(cfg.horizon)
        self.n_scheduled_total = int(sum(
            0 if f["startTime"] >= h else
            (1 if f["endTime"] == f["startTime"] else
             int(np.floor((min(f["endTime"], h - 1e-9) - f["startTime"]) / max(f.get("interval", 1.0), 1e-9))) + 1)
            for f in flows))
        self.acc = Accumulators(jam_storage(net, self.road_ids))
        conf = {"interval": 1.0, "seed": int(cfg.seed), "dir": "", "roadnetFile": os.path.abspath(cfg.roadnet),
                "flowFile": flow_file, "rlTrafficLight": True, "saveReplay": False,
                "roadnetLogFile": "", "replayLogFile": "", "laneChange": False}
        self._conf_path = Path(self._tmp) / "config.json"
        self._conf_path.write_text(json.dumps(conf))
        self.reset()

    def reset(self) -> None:
        import cityflow

        self.eng = cityflow.Engine(str(self._conf_path), thread_num=1)
        nA = len(self.agents)
        self.t = 0
        self.phase = np.ones(nA, dtype=np.int64)
        self.pending_phase = np.ones(nA, dtype=np.int64)
        self.yellow_left = np.zeros(nA, dtype=np.int64)
        self._fixed_timer = np.zeros(nA, dtype=np.int64)
        self._wait_accum = 0.0
        self._prev_vehicles: set[str] = set()
        self._finished = 0
        self._seen: dict[str, int] = {}  # vehicle -> time it was first observed (= scheduled departure + 1)
        self._fin: dict[str, int] = {}  # vehicle -> time it was first observed gone
        self.acc.reset()
        for a, aid in enumerate(self.agents):
            self.eng.set_tl_phase(aid, 1)
        self._refresh()

    def set_phases(self, phases: np.ndarray) -> None:
        for a, p in enumerate(phases):
            if a in self.failed_agents:
                continue
            lp = int(p) + 1
            if lp != self.phase[a] and self.yellow_left[a] == 0:
                self.yellow_left[a] = self.cfg.yellow_time
                self.pending_phase[a] = lp
                self.eng.set_tl_phase(self.agents[a], 0)
            elif self.yellow_left[a] > 0:
                self.pending_phase[a] = lp

    def step_second(self) -> None:
        for a in self.failed_agents:
            self._fixed_timer[a] += 1
            if self._fixed_timer[a] >= 30 and self.yellow_left[a] == 0:
                self._fixed_timer[a] = 0
                self.yellow_left[a] = self.cfg.yellow_time
                self.pending_phase[a] = (self.phase[a] % self.n_phases[a]) + 1
                self.eng.set_tl_phase(self.agents[a], 0)
        self.eng.next_step()
        self.t += 1
        for a in range(len(self.agents)):
            if self.yellow_left[a] > 0:
                self.yellow_left[a] -= 1
                if self.yellow_left[a] == 0:
                    self.phase[a] = self.pending_phase[a]
                    self.eng.set_tl_phase(self.agents[a], int(self.phase[a]))
        self._refresh()
        halted = int(sum(self._lane_wait.values()))
        self._wait_accum += float(halted)
        self.acc.add(halted, len(self._prev_vehicles) - int(self.eng.get_vehicle_count()), self.count)

    def _refresh(self) -> None:
        self._lane_wait = self.eng.get_lane_waiting_vehicle_count()
        self._lane_cnt = self.eng.get_lane_vehicle_count()
        cur = set(self.eng.get_vehicles(include_waiting=True))
        gone = self._prev_vehicles - cur
        self._finished += len(gone)  # vehicles that left the network this second
        for v in cur - self._prev_vehicles:
            self._seen[v] = self.t
        for v in gone:
            self._fin[v] = self.t
        self._prev_vehicles = cur
        self.count = np.zeros(len(self.road_ids), dtype=np.int64)
        for lane, c in self._lane_cnt.items():
            road = lane.rsplit("_", 1)[0]
            if road in self.ridx:
                self.count[self.ridx[road]] += c
        q = np.zeros(self.n_mov, dtype=np.int64)
        app = np.zeros(self.n_mov, dtype=np.int64)
        for m, lanes in enumerate(self.start_lanes):
            q[m] = sum(self._lane_wait.get(l, 0) for l in lanes)
            app[m] = sum(self._lane_cnt.get(l, 0) for l in lanes) - q[m]
        self._q = q
        self.approach = app

    def queue_lengths(self) -> np.ndarray:
        return self._q

    def _vehicle_arrays(self):
        """Per generated vehicle: scheduled departure, arrival (-1), backlog flag, free-flow time.
        A vehicle observed for the first time after the step ending at second s was created
        during that step, i.e. at its scheduled departure s - 1; same convention for arrivals.
        This reproduces CityFlow's get_average_travel_time exactly (validate_metrics.py)."""
        ids = sorted(self._seen)  # fixed order: set order depends on the per-process string hash seed
        idx = np.array([[int(x) for x in v.rsplit("_", 2)[1:]] for v in ids], dtype=np.int64).reshape(-1, 2)
        depart = np.array([self._seen[v] - 1 for v in ids], dtype=np.int64)
        sched = self._flow_start[idx[:, 0]] + idx[:, 1] * self._flow_iv[idx[:, 0]] if len(ids) else np.zeros(0)
        finish = np.array([self._fin[v] - 1 if v in self._fin else -1 for v in ids], dtype=np.int64)
        running = set(self.eng.get_vehicles(include_waiting=False))
        backlog = np.array([(v not in self._fin) and (v not in running) for v in ids], dtype=bool)
        fft = self._flow_fft[idx[:, 0]] if len(ids) else np.zeros(0)
        return depart, finish, backlog, fft, sched

    def metrics(self) -> dict:
        depart, finish, backlog, fft, sched = self._vehicle_arrays()
        h = summarise(self.t, depart, finish, backlog, fft, self.acc, int(self._q.sum()), self.n_scheduled_total,
                      int(self.eng.get_vehicle_count()))
        h["schedule_mismatch"] = int((np.abs(depart - sched) > 1e-6).sum())  # must be 0
        return {
            **h,
            "time": self.t,
            "avg_travel_time": float(self.eng.get_average_travel_time()),
            "vehicles_in_network": int(self.eng.get_vehicle_count()),
            "avg_waiting_time": h["avg_wait_all"],  # harmonised definition, see accounting.py
            "total_waiting_vehicle_seconds": self._wait_accum,
            "total_queue": int(self._q.sum()),
            "throughput": int(self._finished),
        }
