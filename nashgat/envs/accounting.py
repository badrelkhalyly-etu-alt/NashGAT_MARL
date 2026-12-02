"""Harmonised traffic metrics shared by the QueueSim and CityFlow backends.

Both backends fill the same per-vehicle arrays and per-second accumulators, and
`summarise` turns them into one dictionary. A difference between simulators in a
metric from this module is therefore a difference in the simulated dynamics, not in
how the number was computed. The definitions (checked against CityFlow's own
`get_average_travel_time` and by the conservation identity in
`scripts/revision/validate_metrics.py`) are:

Vehicle states at time t (seconds since the start of the episode)
  generated   scheduled departure < t (the simulator created the vehicle)
  backlog     generated, waiting to be inserted on its first road (entry blocked)
  in_network  inserted and not yet arrived
  completed   left the network at its destination
  conservation: generated = completed + in_network + backlog (checked; must hold exactly)

Travel time (s), per generated vehicle
  completed vehicles: arrival - scheduled departure
  other vehicles: t - scheduled departure (censored at the episode end)
  att_all is the mean over all generated vehicles. CityFlow's get_average_travel_time
  uses exactly this definition (same number, checked to 1e-9 on Jinan),
  and it is the `avg_travel_time` of both backends.
  att_completed is the mean over completed vehicles only (survivor-biased; reported for
  completeness, never alone).

Delay (s), completed vehicles: travel time - free-flow time of the route, with the
  free-flow time sum(length / maxSpeed) over the route's roads (intersections and
  acceleration are not included, so CityFlow delays are slightly larger by construction).

Waiting time (s), per generated vehicle
  = seconds spent halted on a road lane + seconds spent in the entry backlog.
  "Halted" is speed < 0.1 m/s on a road lane in CityFlow (its lane waiting count) and "in
  a movement queue" in QueueSim (the point-queue model has no speeds). CityFlow vehicles
  halted inside an intersection box (internal lanes) are not counted: on Jinan this is
  0.16-0.25 % (provisional local check; recomputed on Colab in c03) of the halted vehicle-seconds measured by speed (validate_metrics.py
  --speed-check); querying every vehicle's speed each second would cost ~20 % more
  simulator time. The sum over vehicles is
  accumulated as sum_t (#halted(t) + #backlog(t)), which is identical to summing the
  per-vehicle times. avg_wait_all = that sum / #generated.

Queues
  mean_halting: time average of #halted vehicles in the network.
  mean_backlog: time average of the entry backlog.
  final_movement_queue: vehicles queued on signalised movements at the end (the
  quantity the agents' reward is built from).

Spill-back
  spillback_frac: fraction of (road, second) pairs where the vehicles on a road
  reach SPILLBACK_OCC of its jam storage length * lanes / 7.5 m (vehicle length 5 m +
  minimum gap 2.5 m in the CoLight flow files); max_occupancy is the largest
  vehicles/storage ratio observed on any road. Blocking at the network boundary shows
  up as entry backlog instead.
"""
from __future__ import annotations

import numpy as np

SPILLBACK_OCC = 0.9
JAM_SPACING_M = 7.5


def route_free_flow_time(net, route: list[str]) -> float:
    return float(sum(net.roads[r].length / net.roads[r].max_speed for r in route))


def jam_storage(net, road_ids: list[str]) -> np.ndarray:
    return np.array([max(1, int(net.roads[r].length * net.roads[r].n_lanes // JAM_SPACING_M)) for r in road_ids])


class Accumulators:
    """Per-second sums; `add` is called once after every simulated second."""

    def __init__(self, cap: np.ndarray):
        self.cap = cap
        self.reset()

    def reset(self) -> None:
        self.seconds = 0
        self.halt = 0.0
        self.backlog = 0.0
        self.spill = 0.0
        self.max_occ = 0.0

    def add(self, halted: int, backlog: int, road_count: np.ndarray) -> None:
        self.seconds += 1
        self.halt += halted
        self.backlog += backlog
        occ = road_count / self.cap
        self.spill += float((occ >= SPILLBACK_OCC).sum())
        self.max_occ = max(self.max_occ, float(occ.max()))


def summarise(t: int, depart: np.ndarray, finish: np.ndarray, in_backlog: np.ndarray, fft: np.ndarray,
              acc: Accumulators, final_movement_queue: int, n_scheduled_total: int, n_in_network: int) -> dict:
    """depart, finish (-1 if not completed), in_backlog (bool), fft: one entry per generated vehicle;
    n_in_network is the simulator's own count of vehicles on roads (independent of the per-vehicle
    bookkeeping), so that the conservation identity is a real check."""
    n = len(depart)
    done = finish >= 0
    tt = np.where(done, finish - depart, t - depart).astype(float)
    n_done, n_back = int(done.sum()), int(in_backlog.sum())
    n_in = int(n_in_network)
    sec = max(acc.seconds, 1)
    out = {
        "n_scheduled_total": int(n_scheduled_total),
        "n_generated": int(n),
        "n_completed": n_done,
        "n_in_network": n_in,
        "n_entry_backlog": n_back,
        "n_not_yet_generated": int(n_scheduled_total - n),
        "conservation_ok": bool(n == n_done + n_in + n_back and not (done & in_backlog).any()),
        "att_all": float(tt.mean()) if n else 0.0,
        "att_completed": float(tt[done].mean()) if n_done else float("nan"),
        "delay_completed": float((tt[done] - fft[done]).mean()) if n_done else float("nan"),
        "avg_wait_all": (acc.halt + acc.backlog) / n if n else 0.0,
        "avg_halt_in_network": acc.halt / n if n else 0.0,
        "avg_entry_delay": acc.backlog / n if n else 0.0,
        "mean_halting": acc.halt / sec,
        "mean_backlog": acc.backlog / sec,
        "spillback_frac": acc.spill / (sec * len(acc.cap)),
        "max_occupancy": acc.max_occ,
        "final_movement_queue": int(final_movement_queue),
    }
    return out
