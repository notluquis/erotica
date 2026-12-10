"""`_sample` flags a chain that did not move and an R-hat above 1.01, and never fails the fit for it.

The case (hub ``agent-findings/a7-gaiaunlimited-forward-model-2026-11-25.md`` §10.3): the corrected
``king_unbinned`` fit of seed 3 of the A7 synthetic control (``S̄_new`` of M11 injected, fit seed 558,
4 chains, nutpie) left chain 0 at step size 1.9e-209, frozen at ``R_c = 2.6749'`` while the other three
chains gave 2.6348, 2.6353 and 2.6394 with steps 0.45-0.48; R-hat(R_c) = 1.525. The mode search
passed with one mode, because the chain sat inside it, and nothing in the package warned.

Oracles, independent of the code under test:

* the fixture replays those per-chain numbers through the **real** ``_sample`` (``pm`` is an argument,
  so a stub ``pm.sample`` returns the fixture) -- the always-on reproduction;
* each condition is asserted alone, with fixtures where only that one can fire, so a mutation that
  drops one branch turns its test red even though in the real case both fire together;
* the live reproduction of the frozen chain itself is the ``slow`` test at the end, with the seed-3
  radii and the ``S̄(r)`` nodes vendored under ``tests/data/`` (``a7_syn_seed3_m11_radii.ecsv``,
  ``a7_m11_sbar_new_observed.ecsv``). It passed on 2026-11-26 in 949 s (nutpie 0.16.11) with the .npz copy, and in 345 s from these ECSV files.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

az = pytest.importorskip("arviz")
pm = pytest.importorskip("pymc")

from erotica.analysis.inference import (  # noqa: E402
    RHAT_CEILING,
    STEP_SIZE_FLOOR,
    ChainHealthWarning,
    SamplingConfig,
    _sample,
    chain_health,
    chain_health_summary,
)

DATA = Path(__file__).parent / "data"

# Per-chain numbers of the frozen fit, from the hub cell `post/syn3/observed/tune1000`.
FROZEN_RC = 2.6749
HEALTHY_RC = (2.6348, 2.6353, 2.6394)
FROZEN_STEP = 1.9e-209
HEALTHY_STEP = (0.45, 0.47, 0.48)
RC_SD = 0.12  # posterior sd of R_c for M11-like N (the naive M11 fit gives 0.1207')


def _idata(rc, steps):
    """InferenceData with `R_c` draws ``rc`` (chain, draw) and a constant step per chain."""
    rc = np.asarray(rc, dtype=float)
    step = np.repeat(np.asarray(steps, dtype=float)[:, None], rc.shape[1], axis=1)
    return az.from_dict({"posterior": {"R_c": rc}, "sample_stats": {"step_size": step}})


def _frozen_replay(draws=1500, seed=0):
    rng = np.random.default_rng(seed)
    rc = np.vstack([np.full(draws, FROZEN_RC)] + [rng.normal(m, RC_SD, draws) for m in HEALTHY_RC])
    return _idata(rc, (FROZEN_STEP, *HEALTHY_STEP))


class _StubPm:
    """Just enough of ``pymc`` for `_sample`: ``pm.sample`` returns a prepared trace."""

    def __init__(self, trace):
        self._trace = trace

    def sample(self, **kwargs):
        return self._trace


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _replay_through_sample(trace):
    cfg = SamplingConfig(draws=1, tune=1, chains=4, random_seed=558, mode_search=None)
    return _sample(_StubPm(trace), _Ctx(), cfg)


def test_the_frozen_a7_chain_replayed_through_sample_warns_and_is_recorded():
    with pytest.warns(ChainHealthWarning, match=r"chain\(s\) 0 \(step 1\.9e-209\)") as rec:
        trace = _replay_through_sample(_frozen_replay())
    msg = str(rec[0].message)
    assert "R-hat" in msg and "R_c" in msg
    rep = chain_health_summary(trace)
    assert rep["ok"] is False
    assert rep["stuck_chains"] == [0]
    assert rep["step_size_per_chain"][0] == pytest.approx(FROZEN_STEP)
    assert rep["rhat_var"] == "R_c" and rep["rhat_max"] > 1.2  # 1.525 in the real fit
    assert rep["error"] is None
    assert trace.posterior["R_c"].size == 4 * 1500  # the fit is kept, not blocked


def test_stuck_chain_alone_fires_without_any_rhat_signal():
    # Chain 0 has a collapsed step but its draws are iid from the same posterior: R-hat ~ 1.
    rng = np.random.default_rng(1)
    rc = rng.normal(2.64, RC_SD, (4, 1500))
    rep = chain_health(_idata(rc, (FROZEN_STEP, *HEALTHY_STEP)))
    assert rep["rhat_max"] <= RHAT_CEILING
    assert rep["stuck_chains"] == [0] and rep["ok"] is False


def test_rhat_alone_fires_without_any_stuck_chain():
    # Healthy steps everywhere, chain 0 shifted by 2 sd: only R-hat can see it.
    rng = np.random.default_rng(2)
    rc = rng.normal(2.64, RC_SD, (4, 1500))
    rc[0] += 2 * RC_SD
    rep = chain_health(_idata(rc, (0.46, *HEALTHY_STEP)))
    assert rep["stuck_chains"] == []
    assert rep["rhat_max"] > RHAT_CEILING and rep["rhat_var"] == "R_c" and rep["ok"] is False


def test_an_infinite_rhat_fails_instead_of_being_skipped(monkeypatch):
    # PR #89 review (Codex): chains fixed at different values give R-hat = +inf in some arviz versions
    # (arviz_stats 2026-10 returns a large finite value instead). +inf must fail the check, not drop out.
    import arviz as az
    import xarray as xr

    rng = np.random.default_rng(4)
    trace = _idata(rng.normal(2.64, RC_SD, (4, 1500)), (0.46, *HEALTHY_STEP))
    monkeypatch.setattr(az, "rhat", lambda posterior: xr.Dataset({"R_c": ((), np.inf)}))
    rep = chain_health(trace)
    assert rep["rhat_max"] == np.inf and rep["rhat_var"] == "R_c" and rep["ok"] is False


def test_a_healthy_fit_passes_silently():
    rng = np.random.default_rng(3)
    trace = _idata(rng.normal(2.64, RC_SD, (4, 1500)), (0.46, *HEALTHY_STEP))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ChainHealthWarning)
        out = _replay_through_sample(trace)
    rep = chain_health_summary(out)
    assert rep["ok"] is True and rep["stuck_chains"] == [] and rep["rhat_max"] <= RHAT_CEILING


def test_the_floor_sits_between_the_collapse_and_any_healthy_step():
    assert FROZEN_STEP < STEP_SIZE_FLOOR < min(HEALTHY_STEP) * 1e-6


def test_one_chain_and_missing_step_are_notes_not_errors():
    rng = np.random.default_rng(4)
    one = az.from_dict({"posterior": {"R_c": rng.normal(2.64, RC_SD, (1, 500))},
                        "sample_stats": {"step_size": np.full((1, 500), 0.4)}})
    rep = chain_health(one)
    assert rep["rhat_max"] is None and any("2 chains" in n for n in rep["notes"])
    assert rep["ok"] is True  # the step check still ran and passed
    nostep = az.from_dict({"posterior": {"R_c": rng.normal(2.64, RC_SD, (4, 500))}})
    rep = chain_health(nostep)
    assert rep["step_size_per_chain"] is None and any("step_size" in n for n in rep["notes"])
    assert rep["ok"] is True


def test_a_fit_never_fails_because_the_health_check_does(monkeypatch):
    import erotica.analysis.inference as inf

    def boom(trace, **k):
        raise RuntimeError("diagnostic exploded")

    monkeypatch.setattr(inf, "chain_health", boom)
    trace = _replay_through_sample(_frozen_replay(draws=200))
    rep = chain_health_summary(trace)
    assert rep["ok"] is None and "diagnostic exploded" in rep["error"]


def test_real_sample_and_king_unbinned_carry_the_report():
    """The wiring, not the diagnostic: the replay tests above cover the verdicts without sampling, and
    only a real ``_sample`` and a real ``king_unbinned`` show that the report reaches ``trace.attrs`` and
    the results dict. Kept out of ``slow`` on purpose, like ``test_default_pymc_sampler_path_runs``: the
    fast sweep is where a wiring break must show. Draws are the minimum that still gives two chains."""
    from erotica.analysis.structure import king_unbinned

    with pm.Model() as m:
        pm.Normal("x", 0, 1)
    cfg = SamplingConfig(draws=100, tune=100, chains=2, random_seed=3, progressbar=False, mode_search=None)
    rep = chain_health_summary(_sample(pm, m, cfg))
    assert rep is not None and rep["n_chains"] == 2 and len(rep["step_size_per_chain"]) == 2
    assert rep["error"] is None and rep["stuck_chains"] == []
    r = np.sqrt(np.random.default_rng(5).uniform(0, 1, 150)) * 20
    res = king_unbinned(r, field_radius=20.0, return_trace=False,
                        sampling=SamplingConfig(draws=100, tune=100, chains=2, random_seed=3,
                                                progressbar=False, mode_search=None))
    assert res["chain_health"]["n_chains"] == 2 and "king_trace" not in res
    json.dumps(res["chain_health"])  # serialisable, as stored


@pytest.mark.slow
def test_live_seed3_a7_fit_freezes_a_chain_and_is_flagged():
    """The real frozen chain: seed-3 radii of the A7 control, ``S̄_new`` of M11, fit seed 558.

    Settings are the A7's (1000 tune, 4 chains, nutpie) with 100 draws instead of 1500: measured on
    2026-11-26 (nutpie 0.16.11), 100 draws give the same frozen chain (chain 0 at step 1.92e-209,
    R_c 2.6749', R-hat 1.54) in ~15 min, against 19-28 min with 1500. With tune=150 the same seed leaves
    chain 0 moving at step 0.45, so the tuning length matters; where the collapse happens is not measured.
    A seed-specific nutpie freeze is not portable across versions or platforms: on the Linux CI runner
    (PR #89, 2026-12-10) the same seed left no chain stuck. So the test skips, saying so, when the freeze
    does not reproduce; that means the freeze is gone on this machine, not that the guard broke, and the
    always-on replay above is the guard's test. When it does reproduce, the guard must flag it.
    """
    from astropy.table import Table

    from erotica.analysis.structure import king_unbinned

    radii = Table.read(DATA / "a7_syn_seed3_m11_radii.ecsv")
    sbar = Table.read(DATA / "a7_m11_sbar_new_observed.ecsv")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ChainHealthWarning)
        res = king_unbinned(np.asarray(radii["radius_arcmin"]), field_radius=float(radii.meta["field_radius_arcmin"]),
                            completeness=np.asarray(sbar["sbar"]),
                            return_trace=False,
                            sampling=SamplingConfig(draws=100, tune=1000, chains=4, random_seed=558,
                                                    progressbar=False, nuts_sampler="nutpie"))
    rep = res["chain_health"]
    if not rep["stuck_chains"]:
        pytest.skip(f"the seed-558 freeze does not reproduce here (steps {rep['step_size_per_chain']}); "
                    "the replay tests cover the guard")
    assert rep["ok"] is False and rep["rhat_max"] > RHAT_CEILING
    assert any(issubclass(w.category, ChainHealthWarning) for w in caught)
