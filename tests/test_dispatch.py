import numpy as np
import pytest


def test_peak_charge_changes_optimal_dispatch_with_same_energy_tariff():
    from gridcast.dispatch import Battery, replay_plan, solve_plan

    settings = Battery()
    price = np.full(24, 0.08)
    observed = np.full(24, 800.0)
    observed[17] = 1200
    schedule = solve_plan(observed, price, settings)
    outcome = replay_plan(observed, price, schedule, settings)
    assert outcome["peak_grid_kw"] < 1100
    assert schedule.energy[0] == pytest.approx(250)
    assert schedule.energy[-1] == pytest.approx(250)
    assert np.minimum(schedule.charge, schedule.discharge).max() < 1e-6


def test_positive_grid_energy_cost_schedule_is_independent_of_load_without_peak_fee():
    from gridcast.dispatch import Battery, replay_plan, solve_plan

    settings = Battery(daily_peak_usd_per_kw=0)
    price = np.full(24, 0.08)
    price[17:21] = 0.16
    observed = np.linspace(750, 1200, 24)
    wrong_forecast = np.linspace(1250, 700, 24)
    first = replay_plan(observed, price, solve_plan(observed, price, settings), settings)
    second = replay_plan(observed, price, solve_plan(wrong_forecast, price, settings), settings)
    assert first["total_usd"] == pytest.approx(second["total_usd"], abs=1e-5)


def test_replay_uses_actual_import_and_zero_revenue_for_export():
    from gridcast.dispatch import Battery, Plan, replay_plan

    settings = Battery()
    charge, discharge = np.zeros(24), np.zeros(24)
    charge[0] = 100
    discharge[2] = 95 * 0.95
    energy = np.full(25, 250.0)
    energy[1:3] = 345.0
    observed = np.full(24, 60.0)
    costs = replay_plan(observed, np.full(24, 0.10), Plan(charge, discharge, energy), settings)
    assert costs["peak_grid_kw"] == pytest.approx(160)
    assert costs["energy_usd"] == pytest.approx(148)
    assert costs["import_kwh"] == pytest.approx(1480)
