import numpy as np
import pytest

from dcflex.controllers import CONTROLLERS, Obs, Scen, solve_lp
from dcflex.sim import dispatch, metrics, simulate
from dcflex.verify import _mbb_index
from dcflex.world import (END, HORIZON, K, LEVELS, N_GPU, P_CAP, PRE, SCENARIOS, START, forecast_errors,
                          make_world, marginal_kw, overhead, stack, throughput)


@pytest.fixture(scope="module")
def world():
    return make_world(SCENARIOS["base"], 3)


def test_world_is_reproducible_and_scenarios_share_draws(world):
    again = make_world(SCENARIOS["base"], 3)
    np.testing.assert_array_equal(world.carbon, again.carbon)
    np.testing.assert_array_equal(world.work, again.work)
    coal = make_world(SCENARIOS["coal"], 3)
    np.testing.assert_array_equal(world.residual, coal.residual)      # same weather and grid demand
    tight = make_world(SCENARIOS["tight"], 3)
    np.testing.assert_array_equal(world.work, tight.work)
    assert (tight.dl - tight.rel <= world.dl - world.rel).all()


def test_merit_order_is_monotone_in_price():
    r = np.linspace(-0.1, 1.3, 400)
    for grid in ("gas", "coal"):
        price, carbon = stack(r, grid)
        assert np.all(np.diff(price) >= -1e-9)
        assert carbon.min() >= 0 and carbon.max() <= 1.0
    p, c = stack(np.array([-0.05]), "gas")
    assert p[0] == 0 and c[0] < 0.01                                   # curtailed renewables


def test_overhead_falls_with_free_cooling():
    o = overhead(np.array([0.0, 10.0, 20.0, 30.0, 40.0]))
    assert np.all(np.diff(o) > 0)
    assert 0.08 < o[0] < 0.12 and o[-1] < 0.4


def test_forecast_error_sd_grows_with_lead():
    e = forecast_errors(np.random.default_rng(1), 4000, 48, 0.1, 10.0)
    sd = e.std(axis=0)
    expected = 0.1 * (1 - np.exp(-np.arange(1, 49) / 10.0))
    np.testing.assert_allclose(sd, expected, rtol=0.12)
    # forecasts of the same hour converge: the error at lead l+1 from t is the error at lead l from t+1
    # plus one more independent revision, so the two are positively correlated
    assert np.corrcoef(e[:-1, 10], e[1:, 9])[0, 1] > 0.8


def test_power_caps_save_energy_per_unit_of_work():
    per_work = marginal_kw() / throughput(0.45)
    assert np.all(np.diff(per_work) > 0)               # lower caps: less energy per unit of work
    assert LEVELS[-1] == 1.0 and throughput(0.45)[-1] == 1.0


def test_dispatch_respects_parallelism_availability_and_deadlines():
    rem = np.array([100.0, 40.0, 5.0, 300.0])
    dl = np.array([2.0, 50.0, 30.0, 400.0])
    par = np.array([64.0, 16.0, 8.0, 32.0])
    t = 0
    n = np.array([0.0, 10.0, 0.0, 0.0])                # the plan asks for very little
    g, lev = dispatch(n, rem, dl, par, t, free=200.0, alpha=0.45)
    assert g[0] == pytest.approx(64.0) and lev[0] == K - 1   # guard: job 0 must run at full power now
    assert np.all(g <= par + 1e-9) and g.sum() <= 200.0 + 1e-9
    assert np.all(g * throughput(0.45)[lev] <= rem + 1e-9)
    g2, _ = dispatch(np.array([0.0, 0.0, 0.0, 1000.0]), rem, dl, par, t, free=50.0, alpha=0.45)
    assert g2.sum() == pytest.approx(50.0)


def test_lp_meets_deadlines_and_prefers_cheap_hours():
    H = HORIZON
    cost = np.full(H, 100.0)
    cost[5] = 10.0                                      # one cheap hour
    sc = Scen(cost, np.full(H, 0.2), np.full(H, 300.0), np.array([64.0]), np.array([10.0]), np.array([64.0]),
              np.array([0.0]))
    n = solve_lp([sc], N_GPU, P_CAP, 0.45)
    assert n is not None and n.sum() == pytest.approx(0.0, abs=1e-6)   # waits for the cheap hour
    sc.dlo[:] = 1.0                                     # due within the hour: must run now, at full power
    n = solve_lp([sc], N_GPU, P_CAP, 0.45)
    assert (n * throughput(0.45)).sum() >= 64.0 - 1e-6


def test_controllers_return_valid_plans(world):
    t = START + 5
    rem = world.work[:6].copy()
    dl = (t + np.array([3, 10, 30, 60, 90, 120])).astype(float)
    par = world.par[:6].copy()
    obs = Obs(t, world, 1.0, rem, dl, par, None)
    for name, plan in CONTROLLERS.items():
        n = plan(obs)
        assert n.shape == (K,) and np.all(n >= -1e-9), name
        assert n.sum() <= N_GPU + 1e-6, name


def test_simulation_accounting(world):
    run = simulate(world, "cap")
    m = metrics(run, world.scen.alpha)
    sl = run.window()
    assert run.hours[0] == PRE and run.hours[-1] == END - 1
    assert m["pue"] > 1.05 and m["pue"] < 1.4
    np.testing.assert_allclose(run.carbon[sl], run.energy[sl] * world.carbon[START:END])
    assert run.energy[sl].max() <= P_CAP + 1e-6
    assert m["capped_share"] > 0.9
    assert (run.controller[: START - PRE] == "asap").all() and (run.controller[START - PRE:] == "cap").all()


def test_pod_split_partitions_jobs(world):
    mask = np.random.default_rng(0).random(world.rel.size) < 0.5
    ra = simulate(world, "asap", share=0.5, mask=mask)
    rb = simulate(world, "asap", share=0.5, mask=~mask)
    assert not set(ra.job_id) & set(rb.job_id)
    full = simulate(world, "asap")
    assert set(ra.job_id) | set(rb.job_id) == set(full.job_id)


def test_moving_block_bootstrap_indices():
    idx = _mbb_index(np.random.default_rng(0), 14, 3, 50)
    assert idx.shape == (50, 14) and idx.min() >= 0 and idx.max() < 14
    # consecutive days within a block
    assert np.all(idx[:, 1] - idx[:, 0] == 1)
