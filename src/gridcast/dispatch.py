"""Battery scheduling and paired, realised-load replay."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from ortools.linear_solver import pywraplp
import pandas as pd

from .data import atomic_file, write_json
from .windows import ET, HORIZON


@dataclass(frozen=True)
class Battery:
    reference_load_kw: float = 1000.0
    capacity_kwh: float = 500.0
    energy_min_kwh: float = 50.0
    energy_max_kwh: float = 450.0
    initial_energy_kwh: float = 250.0
    terminal_energy_kwh: float = 250.0
    power_kw: float = 250.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    on_peak_start_et: int = 16
    on_peak_end_et: int = 21
    on_peak_usd_per_kwh: float = 0.16
    off_peak_usd_per_kwh: float = 0.08
    daily_peak_usd_per_kw: float = 0.50
    throughput_usd_per_kwh: float = 0.01
    solver_time_limit_s: int = 15

    def __post_init__(self):
        if not 0 <= self.energy_min_kwh <= self.initial_energy_kwh <= self.energy_max_kwh <= self.capacity_kwh:
            raise ValueError("Battery energy settings are inconsistent")
        if self.terminal_energy_kwh != self.initial_energy_kwh:
            raise ValueError("Paired daily replay requires the same initial and terminal energy")
        if not 0 < self.charge_efficiency <= 1 or not 0 < self.discharge_efficiency <= 1:
            raise ValueError("Charge and discharge efficiencies must be in (0, 1]")
        if self.power_kw <= 0 or self.reference_load_kw <= 0 or self.solver_time_limit_s <= 0:
            raise ValueError("Reference load, power limit and solver time must be positive")
        if not 0 <= self.on_peak_start_et < self.on_peak_end_et <= 24:
            raise ValueError("Peak hours must be an ordered interval within a local day")
        if not 0 < self.off_peak_usd_per_kwh <= self.on_peak_usd_per_kwh:
            raise ValueError("Energy tariffs must be positive and off-peak no greater than on-peak")
        if min(self.daily_peak_usd_per_kw, self.throughput_usd_per_kwh) < 0:
            raise ValueError("Peak and throughput rates must be nonnegative")


@dataclass(frozen=True)
class Plan:
    charge: np.ndarray
    discharge: np.ndarray
    energy: np.ndarray


def _check_day(load, price):
    if (np.shape(load) != (HORIZON,) or np.shape(price) != (HORIZON,)
            or not np.isfinite(load).all() or not np.isfinite(price).all()
            or np.any(np.asarray(load) < 0) or np.any(np.asarray(price) <= 0)):
        raise ValueError("Supply 24 nonnegative load values and 24 positive tariff values")


def prices(target_utc, battery):
    local = (pd.DatetimeIndex(target_utc) - pd.Timedelta(hours=1)).tz_convert(ET)
    peak = (local.hour >= battery.on_peak_start_et) & (local.hour < battery.on_peak_end_et)
    return np.where(peak, battery.on_peak_usd_per_kwh, battery.off_peak_usd_per_kwh)


def _plan(charge, discharge, settings):
    delta = charge * settings.charge_efficiency - discharge / settings.discharge_efficiency
    return Plan(charge, discharge, settings.initial_energy_kwh + np.r_[0.0, np.cumsum(delta)])


def fixed_rule(price, settings):
    charge, discharge = np.zeros(HORIZON), np.zeros(HORIZON)
    cheap = np.flatnonzero(price == settings.off_peak_usd_per_kwh)
    expensive = np.flatnonzero(price > settings.off_peak_usd_per_kwh)
    if len(cheap) and len(expensive):
        expensive = expensive[expensive > cheap[0]]
        if len(expensive):
            cheap = cheap[cheap < expensive[0]]
            energy = min(settings.energy_max_kwh - settings.initial_energy_kwh,
                         len(cheap) * settings.power_kw * settings.charge_efficiency,
                         len(expensive) * settings.power_kw / settings.discharge_efficiency)
            for delivered, hours, output in (
                (energy / settings.charge_efficiency, cheap, charge),
                (energy * settings.discharge_efficiency, expensive, discharge),
            ):
                output[hours] = np.clip(delivered - settings.power_kw * np.arange(len(hours)),
                                        0, settings.power_kw)
    return _plan(charge, discharge, settings)


def solve_plan(load, price, settings):
    _check_day(load, price)
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("The OR-Tools SCIP backend is unavailable")
    solver.SetNumThreads(1)
    solver.SetTimeLimit(int(1000 * settings.solver_time_limit_s))
    infinity = solver.infinity()
    charge = [solver.NumVar(0, settings.power_kw, f"charge_{h}") for h in range(HORIZON)]
    discharge = [solver.NumVar(0, settings.power_kw, f"discharge_{h}") for h in range(HORIZON)]
    energy = [solver.NumVar(settings.energy_min_kwh, settings.energy_max_kwh, f"energy_{h}")
              for h in range(HORIZON + 1)]
    imports = [solver.NumVar(0, infinity, f"import_{h}") for h in range(HORIZON)]
    peak = solver.NumVar(0, infinity, "peak_kw")
    solver.Add(energy[0] == settings.initial_energy_kwh)
    solver.Add(energy[-1] == settings.terminal_energy_kwh)
    for h in range(HORIZON):
        charging = solver.BoolVar(f"charging_{h}")
        solver.Add(charge[h] <= settings.power_kw * charging)
        solver.Add(discharge[h] <= settings.power_kw * (1 - charging))
        solver.Add(energy[h + 1] == energy[h] + settings.charge_efficiency * charge[h]
                   - discharge[h] / settings.discharge_efficiency)
        solver.Add(imports[h] >= float(load[h]) + charge[h] - discharge[h])
        solver.Add(peak >= imports[h])
    solver.Minimize(
        sum(float(price[h]) * imports[h] + settings.throughput_usd_per_kwh * (charge[h] + discharge[h])
            for h in range(HORIZON)) + settings.daily_peak_usd_per_kw * peak
    )
    status = solver.Solve()
    if status != pywraplp.Solver.OPTIMAL:
        raise RuntimeError(f"SCIP did not certify an optimum (status {status})")
    return Plan(*[np.array([variable.solution_value() for variable in values])
                  for values in (charge, discharge, energy)])


def validate_plan(plan, settings):
    if (plan.charge.shape != (HORIZON,) or plan.discharge.shape != (HORIZON,)
            or plan.energy.shape != (HORIZON + 1,)):
        raise ValueError("The battery plan must have 24 intervals")
    charge, discharge, energy = plan.charge, plan.discharge, plan.energy
    tolerance = 1e-5
    checks = (
        np.min(charge) >= -tolerance, np.min(discharge) >= -tolerance,
        np.max(charge) <= settings.power_kw + tolerance, np.max(discharge) <= settings.power_kw + tolerance,
        np.minimum(charge, discharge).max() <= tolerance, np.min(energy) >= settings.energy_min_kwh - tolerance,
        np.max(energy) <= settings.energy_max_kwh + tolerance,
        abs(energy[0] - settings.initial_energy_kwh) <= tolerance,
        abs(energy[-1] - settings.terminal_energy_kwh) <= tolerance,
        np.allclose(energy, _plan(charge, discharge, settings).energy, rtol=0, atol=tolerance),
    )
    if not all(checks):
        raise ValueError("The schedule violates a battery constraint")


def replay_plan(actual, price, plan, settings):
    _check_day(actual, price)
    validate_plan(plan, settings)
    imports = np.maximum(0, actual + plan.charge - plan.discharge)
    energy = float(np.dot(price, imports))
    peak = float(np.max(imports))
    peak_fee = peak * settings.daily_peak_usd_per_kw
    throughput = float(np.sum(plan.charge + plan.discharge))
    wear = throughput * settings.throughput_usd_per_kwh
    return {
        "import_kwh": float(imports.sum()), "peak_grid_kw": peak,
        "throughput_kwh": throughput, "equivalent_cycles": throughput / (2 * settings.capacity_kwh),
        "energy_usd": energy, "peak_usd": peak_fee, "wear_usd": wear, "total_usd": energy + peak_fee + wear,
    }


STRATEGIES = ("no_storage", "tou_rule", "seasonal_optimizer", "forecast_optimizer", "perfect_foresight")


def _replay_day(origin, day, battery, conversion, seasonal):
    rate = prices(day["target_utc"], battery)
    actual = day["actual_mw"].to_numpy() * conversion
    none = np.zeros(HORIZON)
    plans = {
        "no_storage": _plan(none, none, battery),
        "tou_rule": fixed_rule(rate, battery),
        "seasonal_optimizer": solve_plan(day[seasonal].to_numpy() * conversion, rate, battery),
        "forecast_optimizer": solve_plan(day["point_mw"].to_numpy() * conversion, rate, battery),
        "perfect_foresight": solve_plan(actual, rate, battery),
    }
    summary, timeline = [], []
    for strategy, plan in plans.items():
        costs = replay_plan(actual, rate, plan, battery)
        summary.append({"origin_utc": origin, "strategy": strategy, **costs})
        timeline.append(pd.DataFrame({
            "origin_utc": origin, "target_utc": day["target_utc"].to_numpy(),
            "strategy": strategy, "load_kw": actual, "charge_kw": plan.charge, "discharge_kw": plan.discharge,
            "grid_import_kw": np.maximum(0, actual + plan.charge - plan.discharge),
            "energy_kwh": plan.energy[1:], "soc_pct": 100 * plan.energy[1:] / battery.capacity_kwh,
            "price_usd_per_kwh": rate,
        }))
    oracle = summary[-1]["total_usd"]
    if any(row["total_usd"] < oracle - 1e-5 for row in summary):
        raise RuntimeError("A replayed strategy outperformed the certified perfect-foresight bound")
    return summary, timeline


def run_dispatch(run, workers=4):
    run = Path(run)
    manifest = json.loads((run / "frozen.json").read_text())
    battery = Battery(**manifest["battery"])
    seasonal = manifest["seasonal_model"]
    conversion = battery.reference_load_kw / manifest["load_reference_mw"]
    frame = pd.read_parquet(run / "forecasts.parquet").sort_values(["origin_utc", "target_utc"])
    summaries, timelines, failures = [], [], []
    days = list(frame.groupby("origin_utc"))

    def replay(item):
        origin, rows = item
        try:
            return _replay_day(origin, rows, battery, conversion, seasonal), None
        except (RuntimeError, ValueError) as error:
            return None, {"origin_utc": origin.isoformat(), "reason": str(error)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, (outcome, failure) in enumerate(pool.map(replay, days), 1):
            if failure:
                failures.append(failure)
            else:
                summary, timeline = outcome
                summaries.extend(summary)
                timelines.extend(timeline)
            if count % 60 == 0 or count == len(days):
                print(f"  dispatch replay {count}/{len(days)} days", flush=True)
    if not summaries:
        raise RuntimeError(f"No feasible paired replay days. First failure: {failures[:1]}")
    daily = pd.DataFrame(summaries)
    total = daily.groupby("strategy")["total_usd"].sum()
    summary = {
        "run_id": manifest["run_id"], "scenario": "Illustrative tariff and battery, public PJM load shape",
        "paired_days": len(days) - len(failures), "excluded_days": failures, "battery": manifest["battery"],
        "strategies": [
            {"strategy": name, "total_usd": float(total[name]),
             "energy_usd": float(group["energy_usd"].sum()), "peak_usd": float(group["peak_usd"].sum()),
             "wear_usd": float(group["wear_usd"].sum()),
             "mean_daily_peak_kw": float(group["peak_grid_kw"].mean()),
             "equivalent_cycles": float(group["equivalent_cycles"].sum()),
             "saving_vs_no_storage_pct": float(100 * (total["no_storage"] - total[name]) / total["no_storage"])}
            for name in STRATEGIES for group in [daily[daily["strategy"] == name]]
        ],
        "forecast_vs_seasonal_pct": float(100 * (total["seasonal_optimizer"] - total["forecast_optimizer"])
                                         / total["seasonal_optimizer"]),
        "forecast_regret_usd": float(total["forecast_optimizer"] - total["perfect_foresight"]),
    }
    for name, table in (("dispatch_daily", daily), ("dispatch_hourly", pd.concat(timelines, ignore_index=True))):
        with atomic_file(run / f"{name}.parquet") as temp:
            table.to_parquet(temp, index=False)
    write_json(run / "dispatch_metrics.json", summary)
    print(f"Completed {summary['paired_days']} paired replay days", flush=True)
    return summary
