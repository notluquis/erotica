"""Bayesian inference helpers with lazy optional dependencies."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy import units as u

from .._membership import select_by_probability
from .kinematics import projected_velocity_values, radial_velocity_values
from .units import quantity_values

#: The NUTS engine used when the caller does not choose one. Explicit, so that a missing nutpie fails
#: loudly: ``pm.sample(nuts_sampler=None)`` would fall back to ``"pymc"`` in silence.
DEFAULT_NUTS_SAMPLER = "nutpie"
#: nutpie's default backend is numba, which measured as slow as PyTensor's C backend here
#: (722 vs 787 ms per gradient in one run, JAX 250 ms under the same load); so JAX is asked for.
NUTPIE_COMPILE_KWARGS = {"mode": "JAX", "gradient_backend": "jax"}


def warn_if_pymc_engine(nuts_sampler: str | None) -> None:
    """Asking for PyMC's own NUTS is allowed, and warns."""
    if nuts_sampler == "pymc":
        warnings.warn(
            "nuts_sampler='pymc' is PyMC's own NUTS: ~3x slower per gradient than nutpie/JAX on the "
            "isochrone fit (787 vs 250 ms, one loaded run), with the same trees. The default is 'nutpie'.",
            UserWarning,
            stacklevel=3,
        )


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling knobs shared by PyMC models.

    ``nuts_sampler`` is ``"nutpie"`` by default, compiled with the JAX backend
    (:data:`NUTPIE_COMPILE_KWARGS`): PyMC's own NUTS is never the default. ``"pymc"`` still works
    and emits a warning. Measured on the NGC 6383 isochrone fit (hub finding
    ``agent-findings/nuts-performance-2026-10-19.md``): in one run on a loaded machine a gradient
    took 787 ms through PyTensor's C backend, 722 ms through numba and 250 ms through JAX; the
    trees are the same size (mean 16.9 leapfrog steps per draw), so the backend is the factor.
    """

    draws: int = 2_000
    tune: int = 1_000
    target_accept: float = 0.9
    chains: int | None = None
    random_seed: int | None = None
    nuts_sampler: str = DEFAULT_NUTS_SAMPLER
    progressbar: bool = False
    extra_kwargs: dict[str, Any] = field(default_factory=dict)
    #: Mode search after sampling (hub ``methodology.md`` §A.1.8): a :class:`ModeSearchConfig`, or ``None``
    #: to turn it off.  **On by default**: R-hat and ESS cannot see a mode no chain visited.  It never
    #: blocks: a FAIL warns and stays in the result (``metadata["mode_search"]`` / ``results["mode_search"]``
    #: / ``trace.attrs["mode_search"]``); a search that itself errors is recorded as ``ok=None`` + ``error``.
    mode_search: Any = field(default_factory=lambda: _default_mode_search())


@dataclass(frozen=True)
class ParallaxPriors:
    """Scale-free priors for the cluster parallax model.

    Every value is a **fixed constant, independent of the data being fit**. The
    default path in :func:`fit_parallax_model` previously centred a
    ``Uniform(0.5x, 1.5x)`` on ``nanmean(parallax)`` *of the data*, and put a
    ``HalfNormal(sigma=nanstd(parallax))`` on the spread -- the data used twice.
    WHERE THE NUMBERS COME FROM
    ---------------------------
    Set from **Hunt & Reffert (2024)**, `2024A&A...686A..42H`, 5647 open clusters — an external
    catalogue, never the cluster being fitted. Regenerate with ``tools/validation/fetch_hr24.py``.
    Percentiles across that census:

    ========================  =========  =========  =========  =========
    quantity                       0.5%        16%     median      99.5%
    ========================  =========  =========  =========  =========
    parallax (mas)                0.087      0.235      0.406      3.564
    distance (kpc)                0.278      1.094      2.259      8.084
    ``pmRA`` (mas/yr)           -11.617     -4.796     -1.794      4.956
    ``pmDE`` (mas/yr)           -10.602     -3.778     -1.265      7.024
    radial velocity (km/s)      -94.559    -29.142      0.000    126.823
    ``pmRA`` dispersion           0.036      0.067      0.097      0.696
    parallax dispersion           0.009      0.023      0.037      0.136
    ========================  =========  =========  =========  =========

    ``mu_upper = 10`` mas covers the census with room to spare — the richest cluster parallax is
    21.2 mas but the 99.5th percentile is 3.6, and a cluster nearer than 100 pc is not what this
    pipeline is for. ``sigma_scale = 0.05`` mas sits between the census median cluster parallax
    dispersion (0.037) and its 84th percentile (0.056), so it is weakly informative about a real
    internal spread rather than about measurement error.

    .. important::
       ``zero_point_scale = 0.0103`` mas is **not** a free choice: it is the systematic floor on the
       Gaia parallax zero point measured by **Maíz Apellániz, Pantaleoni González & Barbá (2021,
       A&A 649, A13,** ``2021A&A...649A..13M``**)**, 10.3 µas. Attributing it to Vasiliev &
       Baumgardt is a mis-citation this project made once and corrected.


    Attributes
    ----------
    mu_lower, mu_upper : float
        Support for the mean cluster parallax, in mas. The default ``(0, 10)``
        spans every Galactic open cluster: 10 mas is 100 pc, closer than any
        known OC, and 0 is the distant limit. Wide enough to be uninformative,
        bounded enough to keep the sampler on the physical branch.
    sigma_scale : float
        Half-normal scale for the **intrinsic** parallax spread of the cluster,
        in mas. 0.05 mas at 1 kpc is a depth of ~50 pc, comfortably larger than
        any bound cluster, and the half-normal tail permits more.
    """

    mu_lower: float = 0.0
    mu_upper: float = 10.0
    sigma_scale: float = 0.05
    #: Prior width (mas) on the **residual** Gaia parallax zero-point, shared by all
    #: members. 0.0103 mas is the systematic floor of Maiz Apellaniz, Pantaleoni
    #: Gonzalez & Barba (2021, A&A 649, A13, `2021A&A...649A..13M`), whose abstract
    #: states: "The angular covariance at zero separation is estimated to be
    #: 106 microarcsec^2, yielding a minimum (systematic) uncertainty for EDR3
    #: parallaxes of 10.3 microarcsec for individual stars or compact stellar
    #: clusters." (An earlier version of this comment credited Vasiliev &
    #: Baumgardt 2021 for that number; that was wrong.) Riess et al. measure a residual
    #: zp = -3 +/- 4 uas in open clusters. Lindegren et al. (2021,
    #: `2021A&A...649A...4L`) say of their own correction that it is "not perfect"
    #: and its use is "at the researcher's discretion" -- so treating the corrected
    #: parallax as exact is not supported by the correction's own source.
    zero_point_scale: float = 0.0103


@dataclass(frozen=True)
class DistancePriors:
    """Scale-free priors for the hierarchical distance model. Fixed constants.
    WHERE THE NUMBERS COME FROM
    ---------------------------
    Set from **Hunt & Reffert (2024)**, `2024A&A...686A..42H`, 5647 open clusters — an external
    catalogue, never the cluster being fitted. Regenerate with ``tools/validation/fetch_hr24.py``.
    Percentiles across that census:

    ========================  =========  =========  =========  =========
    quantity                       0.5%        16%     median      99.5%
    ========================  =========  =========  =========  =========
    parallax (mas)                0.087      0.235      0.406      3.564
    distance (kpc)                0.278      1.094      2.259      8.084
    ``pmRA`` (mas/yr)           -11.617     -4.796     -1.794      4.956
    ``pmDE`` (mas/yr)           -10.602     -3.778     -1.265      7.024
    radial velocity (km/s)      -94.559    -29.142      0.000    126.823
    ``pmRA`` dispersion           0.036      0.067      0.097      0.696
    parallax dispersion           0.009      0.023      0.037      0.136
    ========================  =========  =========  =========  =========

    ``mu_lower = 0.05`` kpc and ``mu_upper = 20`` kpc bracket a census that runs 0.28 to 12.9 kpc,
    with the 99.5th percentile at 8.1. The bounds are deliberately loose: they exist to keep the
    sampler in a physical region, not to express belief.

    .. warning::
       These are **uniform** bounds, so unlike the half-Cauchy scales elsewhere in the package they
       do not degrade gracefully if wrong. A cluster genuinely beyond 20 kpc would be silently pushed
       to the boundary rather than pulling the posterior. Check the posterior is not against a bound
       before quoting a distance.


    Attributes
    ----------
    mu_lower, mu_upper : float
        Support (kpc) for the mean cluster distance. ``(0.05, 20)`` spans every
        Galactic open cluster with room to spare.
    sigma_scale : float
        Half-normal scale (kpc) for the cluster's **intrinsic** line-of-sight
        depth. 0.05 kpc is 50 pc, larger than any bound cluster; the tail allows more.
    """

    mu_lower: float = 0.05
    mu_upper: float = 20.0
    sigma_scale: float = 0.05


@dataclass(frozen=True)
class VelocityPriors:
    """Scale-free priors for the velocity model. Fixed constants.
    WHERE THE NUMBERS COME FROM
    ---------------------------
    Set from **Hunt & Reffert (2024)**, `2024A&A...686A..42H`, 5647 open clusters — an external
    catalogue, never the cluster being fitted. Regenerate with ``tools/validation/fetch_hr24.py``.
    Percentiles across that census:

    ========================  =========  =========  =========  =========
    quantity                       0.5%        16%     median      99.5%
    ========================  =========  =========  =========  =========
    parallax (mas)                0.087      0.235      0.406      3.564
    distance (kpc)                0.278      1.094      2.259      8.084
    ``pmRA`` (mas/yr)           -11.617     -4.796     -1.794      4.956
    ``pmDE`` (mas/yr)           -10.602     -3.778     -1.265      7.024
    radial velocity (km/s)      -94.559    -29.142      0.000    126.823
    ``pmRA`` dispersion           0.036      0.067      0.097      0.696
    parallax dispersion           0.009      0.023      0.037      0.136
    ========================  =========  =========  =========  =========

    ``mu_scale = 50`` km/s is a half-Cauchy scale against a census whose radial velocities run from
    −94.6 to +126.8 km/s at the 0.5/99.5 percentiles; a half-Cauchy at 50 puts its 95th percentile
    at 635 km/s, so the tail comfortably admits the 664 km/s extreme without the bulk of the prior
    sitting out there.

    ``sigma_scale = 2.0`` km/s is the internal velocity dispersion scale. **This one is not derived
    from the census**: the catalogue's ``s_RV`` column has a median of 9.6 km/s, but that is
    dominated by measurement scatter in samples with few RV members, not by the true dispersion of a
    bound open cluster, which is of order 1 km/s. The value encodes that physical expectation, and
    is flagged rather than dressed up as a measurement.


    Attributes
    ----------
    mu_scale : float
        Standard deviation (km/s) of the zero-centred Normal prior on the mean
        projected velocity.
    sigma_scale : float
        Half-normal scale (km/s) for the cluster's **internal** velocity
        dispersion. Open clusters sit near 0.3-1 km/s; the previous
        ``Uniform(0, 40)`` was about **80x too wide**, which in the low-dispersion
        regime leaves the posterior prior-dominated rather than data-dominated.
        A half-normal at 2 km/s is weakly informative and still admits an
        unusually hot cluster through its tail.
    """

    mu_scale: float = 50.0
    sigma_scale: float = 2.0


@dataclass(frozen=True)
class ProperMotionPriors:
    """Scale-free priors for the 2D proper-motion model. Fixed constants.

    The previous defaults centred ``mu_RA``/``mu_Dec`` on ``nanmedian`` of the
    data and scaled every width by ``nanstd`` of the data -- the data used twice.
    WHERE THE NUMBERS COME FROM
    ---------------------------
    Set from **Hunt & Reffert (2024)**, `2024A&A...686A..42H`, 5647 open clusters — an external
    catalogue, never the cluster being fitted. Regenerate with ``tools/validation/fetch_hr24.py``.
    Percentiles across that census:

    ========================  =========  =========  =========  =========
    quantity                       0.5%        16%     median      99.5%
    ========================  =========  =========  =========  =========
    parallax (mas)                0.087      0.235      0.406      3.564
    distance (kpc)                0.278      1.094      2.259      8.084
    ``pmRA`` (mas/yr)           -11.617     -4.796     -1.794      4.956
    ``pmDE`` (mas/yr)           -10.602     -3.778     -1.265      7.024
    radial velocity (km/s)      -94.559    -29.142      0.000    126.823
    ``pmRA`` dispersion           0.036      0.067      0.097      0.696
    parallax dispersion           0.009      0.023      0.037      0.136
    ========================  =========  =========  =========  =========

    ``mu_scale = 20`` mas/yr as a half-Cauchy scale covers a census whose proper motions run to about
    ±11 mas/yr at the 0.5/99.5 percentiles in both axes, with a maximum of 104. ``sigma_scale = 1.0``
    mas/yr is again generous against the census median dispersion of 0.097 mas/yr and its 99.5th
    percentile of 0.70 — deliberately, since a dispersion prior that is too tight is the failure that
    matters here, biasing every cluster toward being colder than it is.


    Attributes
    ----------
    mu_scale : float
        Standard deviation (mas/yr) of the zero-centred Normal prior on the mean
        cluster proper motion. 20 mas/yr comfortably covers Galactic open
        clusters, which rarely exceed a few mas/yr beyond the local standard.
    sigma_scale : float
        Half-normal scale (mas/yr) for the cluster's **intrinsic** velocity
        dispersion. 1 mas/yr at 1 kpc is ~4.7 km/s, well above any bound open
        cluster, and the tail permits more.
    """

    mu_scale: float = 20.0
    sigma_scale: float = 1.0


@dataclass(frozen=True)
class DistanceFitResult:
    mu_r_mean: float
    std_r_mean: float
    mu_r_std: float
    std_r_std: float
    #: Moda de la predictiva de la poblacion, **analitica**. Es la cifra que un paper cita como
    #: "the mode sampled distance", y hasta 2026-08-26 **este paquete no la devolvia**: habia que
    #: recalcularla fuera, y la unica moda que el paquete tenia era una por KDE dentro de un
    #: diagnostico de comparacion. Medido: esa KDE se aleja de la analitica 0.0152 / 0.0049 /
    #: 0.0045 kpc con 8k / 100k / 2M extracciones -- o sea **20 a 70x** la diferencia entre los dos
    #: priores que el manuscrito discute. El ultimo digito impreso lo decidia el estimador.
    #: Para la Gamma: k = (mu/sigma)^2, theta = sigma^2/mu, moda = (k-1) * theta.
    #: Para la Normal marginalizada la moda ES mu, y ahi el campo vale `mu_r_mean`.
    mode_r: float = float("nan")
    trace: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParallaxFitResult:
    mu_parallax_mean: float
    sigma_parallax_mean: float
    mu_parallax_std: float
    sigma_parallax_std: float
    #: La distancia que implica `mu_parallax`, y **su incertidumbre correcta**: d = 1/varpi,
    #: sigma_d = sigma_varpi / varpi^2. El paquete calculaba `sigma_parallax` y el cero nuisance y
    #: no reportaba ninguna de las dos en kpc, asi que quien quisiera la cifra la derivaba fuera --
    #: y el camino ingenuo (el error estandar de la media) se queda **2.7x corto**.
    #:
    #: Medido sobre el ajuste publicado de NGC 6383, 130 fuentes:
    #: parte estadistica 0.00406 mas -> 0.00497 kpc; suelo del cero residual 0.0103 mas
    #: (Maiz Apellaniz+2021) -> 0.01259 kpc; total 0.01107 mas -> **0.01354 kpc**, que reproduce
    #: por via analitica el 0.01372 que el muestreo devuelve. **El suelo del cero es el 86.5% de
    #: la varianza de la media**, y `zero_point=False` lo deja fuera entero.
    distance_mean: float = float("nan")
    distance_std: float = float("nan")
    trace: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProperMotionFitResult:
    results: dict[str, float]
    trace: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VelocityFitResult:
    mu_v_mean: float
    std_v_mean: float
    mu_v_std: float
    std_v_std: float
    trace: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _default_mode_search():
    from .modesearch import ModeSearchConfig

    return ModeSearchConfig()


def mode_search_summary(trace) -> dict | None:
    """The mode-search report that :func:`_sample` attached to ``trace`` (``None`` if it was off)."""
    import json

    raw = getattr(trace, "attrs", {}).get("mode_search") if trace is not None else None
    return None if raw is None else json.loads(raw)


#: A chain whose post-warmup step size falls below this has stopped moving. The case that set it
#: (hub ``agent-findings/a7-gaiaunlimited-forward-model-2026-11-25.md`` §10.3): nutpie left chain 0
#: of a 4-chain King fit at step 1.9e-209 while the other three adapted to 0.45-0.48, so the
#: chain sat at one point for all its draws. The floor is ~8 orders of magnitude below any healthy
#: step seen in this package and far above that collapse, so the exact value is not load-bearing.
STEP_SIZE_FLOOR = 1e-10
#: The rank-normalised split R-hat ceiling of Vehtari et al. (2021, Bayesian Analysis 16, 667;
#: 2021BayAn..16..667V), the threshold the hub's ``methodology.md`` PART A asks a fit to report.
RHAT_CEILING = 1.01


class ChainHealthWarning(UserWarning):
    """A fit has a chain that did not move (step size ~ 0) or R-hat above :data:`RHAT_CEILING`."""


def chain_health(trace, *, step_floor: float = STEP_SIZE_FLOOR, rhat_ceiling: float = RHAT_CEILING) -> dict:
    """Per-chain step size and the worst R-hat of a finished fit, with a verdict.

    Two conditions, read separately because they fail separately:

    * **stuck chains** -- a chain whose median post-warmup ``step_size`` is below ``step_floor``
      (or not finite). The mode search cannot see this: the chain sits *inside* the only mode.
    * **R-hat** -- the largest rank-normalised split R-hat (``arviz.rhat``) over every posterior
      variable, and the variable it belongs to. ``None`` with one chain, where it is not defined.

    ``ok`` is ``False`` if either condition fires, ``True`` if both were evaluated and neither fires,
    and ``None`` if neither could be evaluated. Missing pieces are recorded in ``notes``, never
    raised. The case that motivated it is in :data:`STEP_SIZE_FLOOR`.
    """
    report: dict[str, Any] = {
        "ok": None,
        "n_chains": None,
        "step_size_per_chain": None,
        "stuck_chains": [],
        "rhat_max": None,
        "rhat_var": None,
        "step_floor": float(step_floor),
        "rhat_ceiling": float(rhat_ceiling),
        "notes": [],
        "error": None,
    }
    posterior = trace.posterior
    n_chains = int(posterior.sizes.get("chain", 0))
    report["n_chains"] = n_chains

    stats = getattr(trace, "sample_stats", None)
    step_ok = None
    if stats is not None and "step_size" in stats:
        step = np.asarray(stats["step_size"].values, dtype=float).reshape(n_chains, -1)
        per_chain = np.median(step, axis=1)
        report["step_size_per_chain"] = [float(s) for s in per_chain]
        stuck = [int(c) for c, s in enumerate(per_chain) if not np.isfinite(s) or s < step_floor]
        report["stuck_chains"] = stuck
        step_ok = not stuck
    else:
        report["notes"].append("no step_size in sample_stats: the stuck-chain check was not run")

    rhat_ok = None
    if n_chains >= 2:
        import arviz as az

        rhat = az.rhat(posterior)
        worst_val, worst_var = -np.inf, None
        for name in rhat.data_vars:
            vals = np.asarray(rhat[name].values, dtype=float)
            # +inf (zero within-chain variance, chains at different values) is the worst case, not an
            # undefined one: keep it. Only NaN (no variance anywhere) is skipped as undefined.
            if vals.size and (np.isfinite(vals) | np.isposinf(vals)).any():
                v = float(np.nanmax(vals))
                if v > worst_val:
                    worst_val, worst_var = v, str(name)
        if worst_var is not None:
            report["rhat_max"], report["rhat_var"] = worst_val, worst_var
            rhat_ok = worst_val <= rhat_ceiling
        else:
            report["notes"].append("R-hat not finite for any variable")
    else:
        report["notes"].append(f"R-hat needs >= 2 chains, the fit has {n_chains}")

    verdicts = [v for v in (step_ok, rhat_ok) if v is not None]
    report["ok"] = None if not verdicts else all(verdicts)
    return report


def attach_chain_health(trace, *, stacklevel: int = 4) -> dict:
    """Run :func:`chain_health` on a finished fit, store it in ``trace.attrs["chain_health"]``, warn on a fail.

    Like the mode search it never fails the fit: a fail warns with :class:`ChainHealthWarning` and the
    report stays on the trace; a check that itself errors is recorded as ``ok=None`` + ``error``.
    """
    import json

    try:
        rep = chain_health(trace)
    except Exception as exc:  # a diagnostic must never be the reason a fit is lost
        rep = {"ok": None, "error": f"{type(exc).__name__}: {exc}"}
    trace.attrs["chain_health"] = json.dumps(rep, default=float)
    if rep.get("ok") is False:
        parts = []
        if rep.get("stuck_chains"):
            steps = rep["step_size_per_chain"]
            parts.append(
                "chain(s) " + ", ".join(f"{c} (step {steps[c]:.3g})" for c in rep["stuck_chains"])
                + f" have step size below {rep['step_floor']:g}: they did not move"
            )
        if rep.get("rhat_max") is not None and rep["rhat_max"] > rep["rhat_ceiling"]:
            parts.append(f"max R-hat {rep['rhat_max']:.4f} on {rep['rhat_var']} > {rep['rhat_ceiling']:g}")
        warnings.warn(
            "chain health check failed (the fit is kept; read the medians with care): " + "; ".join(parts),
            ChainHealthWarning,
            stacklevel=stacklevel,
        )
    return rep


def chain_health_summary(trace) -> dict | None:
    """The chain-health report that :func:`_sample` attached to ``trace`` (``None`` if absent)."""
    import json

    raw = getattr(trace, "attrs", {}).get("chain_health") if trace is not None else None
    return None if raw is None else json.loads(raw)


def _require_pymc():
    try:
        import pymc as pm
    except ImportError as exc:
        raise ImportError(
            "PyMC is required for erotica.analysis.inference. Install the 'bayes' extra."
        ) from exc
    return pm


def resolve_random_seed(random_seed: int | None) -> int:
    """The seed a fit will use: the caller's, or one drawn from entropy when it passed ``None``.

    Drawn here rather than left to PyMC so that it can be written into the result: a fit with no
    recorded seed cannot be regenerated (hub audit ``ngc6383-erotica-reproducibility-audit-2026-10-21.md``
    row 17).
    """
    from .modesearch import fresh_seed

    return fresh_seed() if random_seed is None else int(random_seed)


def fit_provenance(
    *,
    random_seed: int,
    nuts_sampler: str,
    mode_search_seed: int | None = None,
    **extra: Any,
) -> dict:
    """The small reproducibility record a fit stores in ``trace.attrs["erotica_provenance"]``.

    :func:`~erotica.analysis.provenance.build_metadata` (erotica version, git commit + dirty flag of the
    imported tree, Python, platform, versions of nutpie / pymc / pytensor / jax / numpyro ...) plus the
    seeds and the engine.  ``extra`` carries what the fitting path knows (extinction law, start point).
    It does **not** promise identical draws on another machine: see the determinism note in
    ``docs/design-notes/decisions.md`` (2026-10-21).
    """
    from .provenance import build_metadata

    return build_metadata(
        seeds={"random_seed": int(random_seed), "mode_search": mode_search_seed},
        nuts_sampler=nuts_sampler,
        nuts_backend=dict(NUTPIE_COMPILE_KWARGS) if nuts_sampler == "nutpie" else None,
        **extra,
    )


def attach_fit_provenance(trace, record: dict) -> None:
    """Store ``record`` as a JSON string (``to_netcdf`` rejects nested dicts in ``attrs``)."""
    import json

    trace.attrs["erotica_provenance"] = json.dumps(record, default=str)


def fit_provenance_summary(trace) -> dict | None:
    """The record :func:`attach_fit_provenance` stored, or ``None``."""
    import json

    raw = getattr(trace, "attrs", {}).get("erotica_provenance") if trace is not None else None
    return None if raw is None else json.loads(raw)


def _mode_search_with_seed(config, random_seed: int):
    """``config`` with its seed resolved: an explicit seed is kept; ``None`` derives from ``random_seed``."""
    from .modesearch import derive_seed

    if config is None or getattr(config, "seed", None) is not None:
        return config
    return config.with_seed(derive_seed(random_seed, "mode_search"))


def _sample(pm, model, config: SamplingConfig):
    warn_if_pymc_engine(config.nuts_sampler)
    random_seed = resolve_random_seed(config.random_seed)
    mode_search = _mode_search_with_seed(config.mode_search, random_seed)
    kwargs = dict(
        draws=config.draws,
        tune=config.tune,
        target_accept=config.target_accept,
        progressbar=config.progressbar,
        random_seed=random_seed,
        nuts_sampler=config.nuts_sampler,
    )
    if config.nuts_sampler == "nutpie":
        kwargs["compile_kwargs"] = dict(NUTPIE_COMPILE_KWARGS)
    kwargs.update(config.extra_kwargs)
    if config.chains is not None:
        kwargs["chains"] = config.chains
    with model:
        trace = pm.sample(**kwargs)
    attach_fit_provenance(
        trace,
        fit_provenance(
            random_seed=random_seed,
            nuts_sampler=config.nuts_sampler,
            mode_search_seed=None if mode_search is None else mode_search.seed,
        ),
    )
    attach_chain_health(trace)
    if mode_search is not None:
        attach_mode_search(model, trace, mode_search)
    return trace


def attach_mode_search(model, trace, config, *, caveat: str = "", stacklevel: int = 4) -> dict:
    """Run the mode search on a finished fit, store it in ``trace.attrs["mode_search"]``, warn on FAIL.

    A FAIL (or a search that errors) only warns: the fit is kept. ``caveat`` is appended to the warning
    so a fitting path can say what was measured about the verdict on its kind of posterior.
    """
    import json

    from .modesearch import search_pymc

    rep = search_pymc(model, trace, config)
    trace.attrs["mode_search"] = json.dumps(rep, default=float)
    if rep["ok"] is False or rep["error"]:
        extra = f"\n{caveat}" if caveat else ""
        warnings.warn(f"mode search did not pass (the fit is kept): {rep['text']}{extra}", UserWarning, stacklevel=stacklevel)
    return rep


def _moda_predictiva(mu: np.ndarray, sigma: np.ndarray, *, gamma: bool) -> float:
    """Moda de la predictiva de la poblacion, en forma cerrada.

    Analitica y no por KDE **a proposito**: el modo por KDE depende de cuantas extracciones se le
    den —medido, 0.0152 / 0.0049 / 0.0045 kpc de deriva con 8k / 100k / 2M— y eso es 20 a 70 veces
    mas que los efectos que este modulo mide sobre la misma cifra. Un estimador con mas ruido que
    la senal decide el ultimo digito impreso.

    La rama sin errores ajusta una `Gamma(mu, sigma)`, cuya moda es `(k-1) * theta` con
    `k = (mu/sigma)^2` y `theta = sigma^2/mu`; se toma la mediana sobre las extracciones. La rama
    error-aware ajusta una Normal marginalizada, y ahi la moda ES `mu`.
    """
    if not gamma:
        return float(np.mean(mu))
    k = (mu / sigma) ** 2
    return float(np.median((k - 1.0) * (sigma**2 / mu)))


def distance_model(
    data,
    *,
    distance_column: str = "r_med_geo",
    parallax_column: str = "parallax",
    distance_lo_column: str | None = None,
    distance_hi_column: str | None = None,
    prior_type: str = "uniform",
    priors: DistancePriors | None = None,
    return_trace: bool = False,
    sampling: SamplingConfig | None = None,
) -> DistanceFitResult:
    r"""Fit the hierarchical cluster-distance model.

    Parameters
    ----------
    distance_lo_column, distance_hi_column : str, optional
        Bailer-Jones lower and upper bounds (e.g. ``r_lo_geo`` / ``r_hi_geo``,
        the 16th and 84th percentiles). **Strongly recommended.** When given, each
        star's catalogue distance is treated as a *measurement* of a latent true
        distance rather than as exact:

        .. math::

            r^{\mathrm{true}}_i &\sim \mathcal{N}(\mu_r,\ \sigma_r) \\
            r^{\mathrm{obs}}_i  &\sim \mathcal{N}(r^{\mathrm{true}}_i,\ \sigma_i)
            \quad\Longrightarrow\quad
            r^{\mathrm{obs}}_i \sim \mathcal{N}\!\left(\mu_r,\ \sqrt{\sigma_r^2 + \sigma_i^2}\right)

        with :math:`\sigma_i = (r_{\mathrm{hi}} - r_{\mathrm{lo}})/2`. The latent
        true distances are **marginalised in closed form**, not sampled: the
        right-hand identity is exact for a normal population, so the fit carries
        two parameters rather than two plus one per star. Sampling them was a
        centred hierarchy and produced Neal's funnel whenever the cluster depth
        fell below the catalogue errors -- which is the regime of interest.
        See ``docs/design-notes/decisions.md`` for the measurement.

        This is the **only** branch that uses a normal population. With no errors
        the observations keep the ``Gamma`` likelihood; ``metadata["population"]``
        records which of the two was fitted. Without errors ``std_r`` absorbs the
        Bailer-Jones uncertainties as if they were cluster depth, and those are
        large: a 10% distance error at 1 kpc is 100 pc, several times any real
        cluster.
    priors : DistancePriors, optional
        Scale-free priors. Fixed constants, **not** functions of `data`.

    Notes
    -----
    Before 2026-07-27 the prior was ``Uniform(0.5x, 1.5x)`` centred on
    ``nanmean([nanmean(1/parallax), nanmean(distances)])`` **of the data being
    fit**, with ``HalfNormal(sigma=nanstd(distances))`` on the spread -- the data
    used twice, twice over. `parallax_column` is retained for API compatibility
    and is no longer read.
    """
    # Validation runs BEFORE _require_pymc(): a malformed table is malformed whether
    # or not the optional 'bayes' extra is installed, and raising ImportError there
    # hides the real defect (and made eight input-validation tests unrunnable in CI).
    sampling = sampling or SamplingConfig()
    priors = priors or DistancePriors()
    distances = np.asarray(quantity_values(data[distance_column], u.kpc), dtype=float)

    errors = None
    if (distance_lo_column is None) != (distance_hi_column is None):
        raise ValueError("Give both distance_lo_column and distance_hi_column, or neither.")
    if distance_lo_column is not None:
        lo = np.asarray(quantity_values(data[distance_lo_column], u.kpc), dtype=float)
        hi = np.asarray(quantity_values(data[distance_hi_column], u.kpc), dtype=float)
        if lo.shape != distances.shape or hi.shape != distances.shape:
            raise ValueError("Distance bounds must match the distances in length.")
        if np.any(hi <= lo):
            raise ValueError("distance_hi_column must exceed distance_lo_column for every star.")
        errors = (hi - lo) / 2.0
        if not np.all(np.isfinite(errors)) or np.any(errors <= 0):
            raise ValueError("Derived per-star distance errors must be finite and positive.")
    if prior_type not in {"uniform", "normal"}:
        raise ValueError("prior_type must be 'uniform' or 'normal'.")

    if errors is None:
        # J.0 #5, retirada 2026-08-26. NO se borra: el `1.11 +- 0.06 kpc` de P01 salio de esta rama
        # y tiene que seguir reproducible, igual que `RDP_bayesian` para los radios.
        warnings.warn(
            "distance_model sin `distance_lo_column`/`distance_hi_column` ajusta una Gamma a los "
            "estimadores PUNTUALES de Bailer-Jones, que son cuantiles de una posterior: "
            "doble-cuenta su prior galactico Y descarta las incertidumbres por estrella. Medido "
            "sobre el ajuste publicado de NGC 6383: el 77.5% de la varianza que devuelve como "
            "`std_r` es error de catalogo, no profundidad del cumulo, y `nanstd(r_med_geo)` "
            "reproduce ese `std_r` -- o sea la rama devuelve la dispersion muestral del catalogo. "
            "Pasa `distance_lo_column`/`distance_hi_column` para la rama marginalizada, o mejor "
            "`fit_parallax_model(..., parallax_error_column=..., zero_point=True)`, que trabaja en "
            "espacio de paralaje y no toca el prior de Bailer-Jones. Esta ruta se conserva solo "
            "para reproducir resultados publicados antes de 2026-08-26.",
            UserWarning,
            stacklevel=2,
        )

    pm = _require_pymc()
    with pm.Model() as model:
        if prior_type == "uniform":
            mu_r = pm.Uniform("mu_r", lower=priors.mu_lower, upper=priors.mu_upper)
        elif prior_type == "normal":
            mid = 0.5 * (priors.mu_lower + priors.mu_upper)
            mu_r = pm.TruncatedNormal(
                "mu_r", lower=priors.mu_lower, upper=priors.mu_upper, mu=mid, sigma=1
            )
        std_r = pm.HalfNormal("std_r", sigma=priors.sigma_scale)
        if errors is None:
            pm.Gamma("r", mu=mu_r, sigma=std_r, observed=distances)
        else:
            # Los latentes por estrella, integrados exactamente en vez de muestreados.
            #
            # Esto era `r_true ~ Gamma(mu_r, std_r)` con `r ~ Normal(r_true, errors)`, una
            # parametrizacion CENTRADA con un latente por estrella. Cuando `std_r` es mucho menor
            # que los errores de catalogo —que es el caso de interes: la profundidad intrinseca es
            # justo lo que los errores tapan— cada latente queda debilmente informado por su propia
            # observacion en relacion a la escala del grupo, y al tender `std_r` a cero todos
            # colapsan sobre `mu_r`. Es el embudo de Neal, y hacia que el parametro que a este
            # modelo le importa no muestreara.
            #
            # Medido 2026-08-24 sobre el test, 200 estrellas con error mediano 5,2x la profundidad
            # inyectada: `mu_r` convergia (R-hat 1,005) y `std_r` NO (R-hat 1,377, ESS 5; con otra
            # semilla R-hat 1,817 y 344 divergencias). Subir `target_accept` a 0,95 y 0,99 no
            # cambiaba nada.
            #
            # Con poblacion normal el latente se integra en forma cerrada y sin aproximar:
            # si r_true ~ N(mu, s) y r | r_true ~ N(r_true, e), entonces r ~ N(mu, sqrt(s^2 + e^2)).
            # Desaparecen los N parametros y con ellos el embudo. Medido igual: R-hat <= 1,009,
            # ESS 849-992 con 2000 extracciones, cero divergencias en tres semillas, `std_r` estable
            # en 0,024 contra 0,0185-0,0262 antes, y mas rapido pese a mas extracciones.
            #
            # El cambio de familia se acota a esta rama y no es cosmetico: la rama sin errores
            # conserva la Gamma sobre las observaciones. Aqui la Normal es lo que hace exacta la
            # marginalizacion, y con mu/sigma del orden de 50 las dos son indistinguibles en la
            # region que importa. Que la poblacion sea normal se declara en `metadata`.
            pm.Normal("r", mu=mu_r, sigma=pm.math.sqrt(std_r**2 + errors**2), observed=distances)
    trace = _sample(pm, model, sampling)
    return DistanceFitResult(
        mu_r_mean=float(trace.posterior["mu_r"].mean()),
        std_r_mean=float(trace.posterior["std_r"].mean()),
        mu_r_std=float(trace.posterior["mu_r"].std()),
        std_r_std=float(trace.posterior["std_r"].std()),
        mode_r=_moda_predictiva(
            np.asarray(trace.posterior["mu_r"].values).ravel(),
            np.asarray(trace.posterior["std_r"].values).ravel(),
            gamma=errors is None,
        ),
        trace=trace if return_trace else None,
        metadata={
            "backend": sampling.nuts_sampler,
            "variables": ["mu_r", "std_r"],
            "error_aware": errors is not None,
            # La familia de la poblacion no es la misma en las dos ramas y quien lea
            # el resultado tiene derecho a saber cual se uso: Gamma sobre las
            # observaciones cuando no hay errores, Normal marginalizada cuando los hay.
            "population": "gamma" if errors is None else "normal-marginalised",
            "prior": "scale-free",
            "mode_search": mode_search_summary(trace),
            "chain_health": chain_health_summary(trace),
        },
    )


def fit_parallax_model(
    data,
    *,
    parallax_column: str = "parallax",
    parallax_error_column: str | None = None,
    prior_distance=None,
    prior_type: str = "uniform",
    priors: ParallaxPriors | None = None,
    zero_point: bool = False,
    return_trace: bool = False,
    sampling: SamplingConfig | None = None,
) -> ParallaxFitResult:
    r"""Fit a Gaussian cluster parallax model.

    Parameters
    ----------
    parallax_error_column : str, optional
        Column holding the per-star parallax uncertainty (mas). **Strongly
        recommended.** When given, the likelihood becomes

        .. math:: \varpi_i \sim \mathcal{N}\!\left(\mu_\varpi,\;
                  \sqrt{\sigma_{\mathrm{int}}^2 + \sigma_{\varpi,i}^2}\right)

        so ``sigma_parallax`` is the cluster's **intrinsic** parallax spread.
        Without it, every star is treated as measured exactly and
        ``sigma_parallax`` absorbs the measurement scatter as well, which for a
        Gaia sample is usually the larger of the two -- the cluster then appears
        deeper than it is. The distinction matters because the intrinsic spread,
        not the observed one, is what a physical depth or a virial estimate wants.
    prior_distance : Quantity or float, optional
        An independent distance estimate to centre the prior on. Supplying one is
        the *informative* path and is not data-dependent, since it comes from
        outside this sample.
    priors : ParallaxPriors, optional
        Scale-free priors used when `prior_distance` is not supplied. Defaults are
        fixed constants; they are **not** derived from `data`.
    zero_point : bool, default False
        Add a **residual parallax zero-point** as a nuisance parameter shared by
        all members, with width `priors.zero_point_scale`. Gaia's published
        zero-point correction is, in its authors' words, "not perfect", and its
        residual is spatially correlated on the scale of a cluster -- so every
        member carries essentially the *same* leftover offset, which no amount of
        averaging removes.

        The offset is exactly degenerate with ``mu_parallax`` for a single
        cluster, and that is deliberate: the degeneracy widens the reported
        uncertainty on the mean parallax by the systematic floor in quadrature
        rather than leaving it out. **Enable it for any published mean parallax.**

        .. important::
           **This is an uncertainty-widening device, not a bias correction, and
           it must not be redesigned into one.** Cruz Reyes & Anderson (2023,
           A&A 672, A85, `2023A&A...672A..85C`) determine open-cluster parallaxes
           to ~7 uas from non-variable members and report that over
           ``12.5 < G < 17`` mag -- the range that holds most of a Gaia cluster
           member list -- the Lindegren et al. (2021) corrections "are accurate
           and require no further offset corrections". So the expected residual
           offset is consistent with zero and the prior is correctly centred
           there; what is *not* zero is its **uncertainty**, and a zero-centred
           Normal of width `zero_point_scale` is exactly the device that carries
           that uncertainty into ``mu_parallax``. Giving the nuisance a non-zero
           mean, or fitting it against a second cluster, would turn a widening
           into a correction the cited measurement does not support.

    Notes
    -----
    Before 2026-07-27 the default path built ``Uniform(0.5x, 1.5x)`` around
    ``nanmean(parallax)`` of the sample and a ``HalfNormal(sigma=nanstd(parallax))``
    on the spread -- both functions of the data being fit. That is the data used
    twice; see the decision log.
    """
    # Validation before _require_pymc() -- see the note in :func:`distance_model`.
    sampling = sampling or SamplingConfig()
    priors = priors or ParallaxPriors()
    parallax_values = quantity_values(data[parallax_column], u.mas)

    errors = None
    if parallax_error_column is not None:
        errors = np.asarray(quantity_values(data[parallax_error_column], u.mas), dtype=float)
        if errors.shape != np.shape(parallax_values):
            raise ValueError("parallax_error_column must have the same length as the parallaxes.")
        if not np.all(np.isfinite(errors)) or np.any(errors <= 0):
            raise ValueError("Per-star parallax errors must all be finite and positive.")

    if prior_distance is not None:
        prior_parallax = (
            prior_distance.to(u.mas, equivalencies=u.parallax()).value
            if hasattr(prior_distance, "to")
            else 1 / float(prior_distance)
        )
        lower, upper = 0.5 * prior_parallax, 1.5 * prior_parallax
    else:
        prior_parallax = 0.5 * (priors.mu_lower + priors.mu_upper)
        lower, upper = priors.mu_lower, priors.mu_upper
    if prior_type not in {"uniform", "normal"}:
        raise ValueError("prior_type must be 'uniform' or 'normal'.")

    pm = _require_pymc()
    with pm.Model() as model:
        if prior_type == "uniform":
            mu_parallax = pm.Uniform("mu_parallax", lower=lower, upper=upper)
        else:
            mu_parallax = pm.TruncatedNormal(
                "mu_parallax", lower=lower, upper=upper, sigma=1, mu=prior_parallax
            )
        sigma_parallax = pm.HalfNormal("sigma_parallax", sigma=priors.sigma_scale)
        total = (
            sigma_parallax
            if errors is None
            else pm.math.sqrt(sigma_parallax**2 + errors**2)  # intrinsic (+) measurement
        )
        if zero_point:
            # One nuisance offset shared by every member. It is exactly degenerate
            # with mu_parallax for a single cluster -- that is the point: the
            # degeneracy is what propagates the correlated systematic into the
            # reported uncertainty instead of hiding it.
            zp = pm.Normal("zero_point", mu=0.0, sigma=priors.zero_point_scale)
            centre = mu_parallax + zp
        else:
            centre = mu_parallax
        pm.Normal("observed_parallax", mu=centre, sigma=total, observed=parallax_values)
    trace = _sample(pm, model, sampling)
    return ParallaxFitResult(
        mu_parallax_mean=float(trace.posterior["mu_parallax"].mean()),
        sigma_parallax_mean=float(trace.posterior["sigma_parallax"].mean()),
        mu_parallax_std=float(trace.posterior["mu_parallax"].std()),
        sigma_parallax_std=float(trace.posterior["sigma_parallax"].std()),
        distance_mean=float(np.mean(1.0 / np.asarray(trace.posterior["mu_parallax"].values))),
        distance_std=float(np.std(1.0 / np.asarray(trace.posterior["mu_parallax"].values))),
        trace=trace if return_trace else None,
        metadata={
            "backend": sampling.nuts_sampler,
            "variables": ["mu_parallax", "sigma_parallax"],
            "error_aware": errors is not None,
            "zero_point_nuisance": bool(zero_point),
            "prior": "informative" if prior_distance is not None else "scale-free",
            "mode_search": mode_search_summary(trace),
            "chain_health": chain_health_summary(trace),
        },
    )


def _disc_nodes(radius: float, n_r: int = 24, n_phi: int = 48):
    """Quadrature nodes (dx, dy) and weights over a disc of ``radius`` (polar: Gauss-Legendre in r,
    uniform in phi). The weights include the Jacobian ``r`` and sum to ``pi * radius**2``."""
    x, w = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * radius * (x + 1.0)
    wr = 0.5 * radius * w * r
    phi = 2.0 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    dx = (r[:, None] * np.cos(phi)[None, :]).ravel()
    dy = (r[:, None] * np.sin(phi)[None, :]).ravel()
    weights = (wr[:, None] * np.full(n_phi, 2.0 * np.pi / n_phi)[None, :]).ravel()
    return dx, dy, weights


def _disc_log_mass(pt, mu_x, mu_y, cov_xx, cov_xy, cov_yy, center, radius, *, n_r=24, n_phi=48):
    """``log P(|X - center| < radius)`` for ``X ~ N((mu_x, mu_y), cov)``, one value per row of
    ``cov_*`` (``pt`` is ``pytensor.tensor``). It is the per-star normalisation of the truncated
    proper-motion density (R30-07): the membership selection accepted a star only if its *observed*
    PM fell inside the disc, so its density is ``N(x_i; mu, S_i) / mass_i`` with
    ``S_i = Sigma_int + C_i``, and ``mass_i`` depends on the parameters through ``Sigma_int``."""
    dx, dy, weights = _disc_nodes(radius, n_r, n_phi)
    px = center[0] + dx[None, :]
    py = center[1] + dy[None, :]
    a, b, d = cov_xx[:, None], cov_xy[:, None], cov_yy[:, None]
    det = a * d - b * b
    ex, ey = px - mu_x, py - mu_y
    quad = (d * ex * ex - 2.0 * b * ex * ey + a * ey * ey) / det
    density = pt.exp(-0.5 * quad) / (2.0 * np.pi * pt.sqrt(det))
    mass = pt.sum(density * weights[None, :], axis=1)
    return pt.log(mass)


def proper_motion_2d_gaussian(
    pm_ra,
    pm_dec,
    *,
    pm_ra_error=None,
    pm_dec_error=None,
    pm_ra_dec_corr=None,
    selection_radius=None,
    selection_center=None,
    priors: ProperMotionPriors | None = None,
    return_trace: bool = False,
    sampling: SamplingConfig | None = None,
) -> ProperMotionFitResult:
    r"""Fit a correlated 2D Gaussian proper-motion model.

    Parameters
    ----------
    pm_ra_error, pm_dec_error : array-like, optional
        Per-star proper-motion uncertainties (mas/yr). **Strongly recommended.**
        When given, each star gets its own total covariance

        .. math:: \Sigma_i = \Sigma_{\mathrm{int}} + C_i

        so ``sigma_RA``/``sigma_Dec`` measure the cluster's **intrinsic**
        velocity dispersion rather than the dispersion plus Gaia's measurement
        scatter. For an open cluster the measurement term usually dominates, so
        without this the fitted dispersion is mostly an error bar, and any
        virial mass or crossing time derived from it is inflated.
    pm_ra_dec_corr : array-like, optional
        Per-star ``pmra_pmdec_corr`` from Gaia. Ignoring it treats an error
        ellipse as if it were axis-aligned; Gaia's proper-motion correlations
        are routinely |rho| > 0.3.
    selection_radius : float, optional
        Radius (mas/yr) of a **hard disc in proper-motion space** that the membership selection
        applied to the observed PM (R30-07, §A.1.4). The sample was chosen on the very variable
        being fitted, so a plain Gaussian fit is attenuated: the fitted dispersion comes out
        0.99 / 0.94 / 0.90 / 0.83 / 0.69 of the truth for a true 0.05 / 0.10 / 0.123 / 0.15 / 0.20
        mas/yr with a 0.35 mas/yr disc (``agent-findings/review-inference-dynamics-2026-10-05.md``,
        section 5). With a radius, each star's density is divided by the probability that a star
        with this covariance falls inside the disc, so the likelihood is the truncated one.
        ``None`` (default) keeps the untruncated likelihood. **A real selection is not a hard
        disc**; a wrong radius over- or under-corrects. Use it as a bracket, not as a truth.
        Every star must lie inside the disc (``ValueError`` otherwise): the smallest admissible
        radius is the largest ``|PM - centre|`` of the sample, which is also the strongest
        correction.
    selection_center : (float, float), optional
        Centre of that disc (mas/yr). Default: the ``nanmedian`` of the data -- a stand-in for the
        centre the membership algorithm used; pass the real one when known.

    Notes
    -----
    Before 2026-07-27 the priors were centred on ``nanmedian`` of the data with
    widths from ``nanstd`` of the data, and the per-star covariance was ignored
    entirely even though :mod:`erotica.core._error_aware` already builds it.
    """
    # Validation before _require_pymc() -- see the note in :func:`distance_model`.
    sampling = sampling or SamplingConfig()
    priors = priors or ProperMotionPriors()
    pm_ra_values = np.asarray(quantity_values(pm_ra, u.mas / u.yr), dtype=float)
    pm_dec_values = np.asarray(quantity_values(pm_dec, u.mas / u.yr), dtype=float)
    observed = np.stack([pm_ra_values, pm_dec_values], axis=1)

    per_star = None
    if (pm_ra_error is None) != (pm_dec_error is None):
        raise ValueError("Give both pm_ra_error and pm_dec_error, or neither.")
    if pm_ra_error is not None:
        e_ra = np.asarray(quantity_values(pm_ra_error, u.mas / u.yr), dtype=float)
        e_dec = np.asarray(quantity_values(pm_dec_error, u.mas / u.yr), dtype=float)
        if e_ra.shape != pm_ra_values.shape or e_dec.shape != pm_dec_values.shape:
            raise ValueError("Proper-motion errors must match the proper motions in length.")
        if not (np.all(np.isfinite(e_ra)) and np.all(np.isfinite(e_dec))):
            raise ValueError("Per-star proper-motion errors must all be finite.")
        if np.any(e_ra <= 0) or np.any(e_dec <= 0):
            raise ValueError("Per-star proper-motion errors must all be positive.")
        rho = (
            np.zeros_like(e_ra)
            if pm_ra_dec_corr is None
            else np.asarray(quantity_values(pm_ra_dec_corr), dtype=float)
        )
        if np.any(np.abs(rho) >= 1.0):
            raise ValueError("pm_ra_dec_corr must lie strictly inside (-1, 1).")
        off = rho * e_ra * e_dec
        per_star = np.empty((e_ra.size, 2, 2), dtype=float)
        per_star[:, 0, 0] = e_ra**2
        per_star[:, 1, 1] = e_dec**2
        per_star[:, 0, 1] = per_star[:, 1, 0] = off

    if selection_radius is not None:
        if not selection_radius > 0:
            raise ValueError("selection_radius must be positive (mas/yr).")
        center = (
            (float(np.nanmedian(pm_ra_values)), float(np.nanmedian(pm_dec_values)))
            if selection_center is None
            else (float(selection_center[0]), float(selection_center[1]))
        )
        outside = int(
            np.sum(
                np.hypot(pm_ra_values - center[0], pm_dec_values - center[1]) >= selection_radius
            )
        )
        if outside:
            raise ValueError(
                f"{outside} of {pm_ra_values.size} stars lie outside the selection disc "
                f"(radius {selection_radius} mas/yr around {center}). A hard-disc selection cannot "
                "have accepted them, so the truncated density is not defined at those points; "
                "the radius must exceed the largest |PM - centre| of the sample."
            )

    pm = _require_pymc()
    with pm.Model() as model:
        mu_ra = pm.Normal("mu_RA", mu=0.0, sigma=priors.mu_scale)
        mu_dec = pm.Normal("mu_Dec", mu=0.0, sigma=priors.mu_scale)
        sigma_ra = pm.HalfNormal("sigma_RA", sigma=priors.sigma_scale)
        sigma_dec = pm.HalfNormal("sigma_Dec", sigma=priors.sigma_scale)
        # corr is sampled as tanh(z) rather than Uniform(-1, 1). At |corr| = 1 the
        # covariance is singular, and a hard uniform boundary lets NUTS propose
        # arbitrarily close to it -- with a per-star covariance added the Cholesky
        # then fails and the worker dies with EOFError. tanh keeps |corr| < 1
        # strictly, is smooth everywhere, and needs no boundary correction.
        corr_z = pm.Normal("corr_z", mu=0.0, sigma=1.0)
        corr = pm.Deterministic("corr", pm.math.tanh(corr_z))
        cov = pm.math.stack(
            [
                [sigma_ra**2, corr * sigma_ra * sigma_dec],
                [corr * sigma_ra * sigma_dec, sigma_dec**2],
            ]
        )
        total = cov if per_star is None else cov + per_star  # broadcasts to (n, 2, 2)
        if selection_radius is None:
            pm.MvNormal("obs", mu=pm.math.stack([mu_ra, mu_dec]), cov=total, observed=observed)
        else:
            import pytensor.tensor as pt

            n_obs = observed.shape[0]
            total_n = pt.broadcast_to(total, (n_obs, 2, 2))
            mu_vec = pm.math.stack([mu_ra, mu_dec])
            logp = pm.logp(pm.MvNormal.dist(mu=mu_vec, cov=total), observed)
            log_mass = _disc_log_mass(
                pt,
                mu_ra,
                mu_dec,
                total_n[:, 0, 0],
                total_n[:, 0, 1],
                total_n[:, 1, 1],
                center,
                float(selection_radius),
            )
            pm.Potential("truncated_obs", pt.sum(logp - log_mass))
    trace = _sample(pm, model, sampling)
    metadata = {
        "backend": sampling.nuts_sampler,
        "error_aware": per_star is not None,
        "correlation_used": pm_ra_dec_corr is not None,
        "selection_radius": None if selection_radius is None else float(selection_radius),
        "prior": "scale-free",
        "mode_search": mode_search_summary(trace),
        "chain_health": chain_health_summary(trace),
    }
    results = {
        "mu_RA_mean": float(trace.posterior["mu_RA"].mean()),
        "mu_Dec_mean": float(trace.posterior["mu_Dec"].mean()),
        "sigma_RA_mean": float(trace.posterior["sigma_RA"].mean()),
        "sigma_Dec_mean": float(trace.posterior["sigma_Dec"].mean()),
        "corr_mean": float(trace.posterior["corr"].mean()),
        "mu_RA_std": float(trace.posterior["mu_RA"].std()),
        "mu_Dec_std": float(trace.posterior["mu_Dec"].std()),
        "sigma_RA_std": float(trace.posterior["sigma_RA"].std()),
        "sigma_Dec_std": float(trace.posterior["sigma_Dec"].std()),
        "corr_std": float(trace.posterior["corr"].std()),
    }
    return ProperMotionFitResult(
        results=results,
        trace=trace if return_trace else None,
        metadata=metadata | {"variables": list(results)},
    )


# Below this median/std of the amplitudes, a normal fitted to |mu| is visibly biased (R30-02:
# -10.3 % on std_v at 5 against a -3.7 % Gaussian control; -64 % at 2).
_RICE_RATIO_WARN = 5.0


def velocity_model(
    values,
    *,
    distance=None,
    errors=None,
    priors: VelocityPriors | None = None,
    return_trace: bool = False,
    sampling: SamplingConfig | None = None,
    values_are_amplitudes: bool = True,
) -> VelocityFitResult:
    r"""Fit a Gaussian velocity model.

    Parameters
    ----------
    errors : array-like, optional
        Per-star velocity uncertainties (km/s). **Strongly recommended** — without
        them ``std_v`` is the observed scatter, not the cluster's internal
        velocity dispersion, and any virial mass or crossing time built on it is
        inflated.
    priors : VelocityPriors, optional
        Scale-free priors. Fixed constants, **not** functions of `values`.
    values_are_amplitudes : bool, default True
        ``True`` for the projected velocity ``4.74 d |mu|`` this function exists for; ``False``
        for a signed component (radial velocity), which turns off the Rice-regime warning.

    Notes
    -----
    **The projected velocity is an amplitude, not a Gaussian component (R30-02).** ``|mu|`` of a
    2-D Gaussian proper-motion cloud is Rice-distributed. A normal fitted to it is close only while
    the mean amplitude is many component sigmas: in the review's MLE replicas (N = 254, per-star
    errors) the bias of ``std_v`` against the truth was -3.8 % at a ratio of 20 (Gaussian control
    -4.9 %), -10.3 % at 5 (control -3.7 %), -64 % at 2, and ``std_v`` collapsed to 0 at 1. A
    ``RuntimeWarning`` is raised when ``median(values) / std(values) < 5``; there, fit the two
    components with :func:`proper_motion_2d_gaussian` instead. The amplitude also sees only the
    component parallel to the mean motion.

    ``distance`` is treated as **exact**: its relative error passes whole into ``mu_v`` and
    ``std_v`` and is not in their posterior widths (P01: 5.4 %, against 4.4 % statistical on the
    dispersion). Propagate it outside this function.

    Before 2026-07-27 this model had all three defects the other three carried:
    ``mu_v`` was centred on ``nanmean`` of the data, the dispersion prior was
    ``Uniform(0, 40)`` km/s — **roughly 80x too wide for a ~0.5 km/s quantity**,
    so in the low-dispersion regime the posterior was prior-dominated — and the
    per-star velocity uncertainties never entered the likelihood.
    """
    # Validation before _require_pymc() -- see the note in :func:`distance_model`.
    sampling = sampling or SamplingConfig()
    priors = priors or VelocityPriors()
    if hasattr(values, "colnames"):
        if "projected_velocity" not in values.colnames:
            raise ValueError("Table input must contain a 'projected_velocity' column.")
        values = values["projected_velocity"]
    if isinstance(values, u.Quantity) and values.unit.is_equivalent(u.km / u.s):
        # Already a velocity (radial_velocity_model passes km/s): projected_velocity_values
        # would try to read it as mas/yr and raise a UnitConversionError.
        if distance is not None:
            raise ValueError("distance converts a proper motion; these values are already velocities.")
        velocity_values = values.to_value(u.km / u.s)
    else:
        velocity_values, _, _ = projected_velocity_values(values, distance=distance)
    velocity_values = np.asarray(velocity_values, dtype=float)

    per_star = None
    if errors is not None:
        per_star = np.asarray(quantity_values(errors, u.km / u.s), dtype=float)
        if per_star.shape != velocity_values.shape:
            raise ValueError("Velocity errors must match the velocities in length.")
        if not np.all(np.isfinite(per_star)) or np.any(per_star <= 0):
            raise ValueError("Per-star velocity errors must all be finite and positive.")

    if values_are_amplitudes:
        finite = velocity_values[np.isfinite(velocity_values)]
        spread = float(np.std(finite)) if finite.size > 1 else 0.0
        ratio = float(np.median(finite)) / spread if spread > 0 else np.inf
        if ratio < _RICE_RATIO_WARN:
            warnings.warn(
                f"velocity_model: median/std of the amplitudes is {ratio:.2f} < "
                f"{_RICE_RATIO_WARN:g}. |mu| is Rice-distributed, not Gaussian, in this regime: "
                "std_v is biased low and mu_v high (R30-02). Fit the two proper-motion "
                "components with proper_motion_2d_gaussian instead.",
                RuntimeWarning,
                stacklevel=2,
            )

    pm = _require_pymc()
    with pm.Model() as model:
        mu_v = pm.Normal("mu_v", mu=0.0, sigma=priors.mu_scale)
        std_v = pm.HalfNormal("std_v", sigma=priors.sigma_scale)
        total = std_v if per_star is None else pm.math.sqrt(std_v**2 + per_star**2)
        pm.Normal("observed_velocity", mu=mu_v, sigma=total, observed=velocity_values)
    trace = _sample(pm, model, sampling)
    return VelocityFitResult(
        mu_v_mean=float(trace.posterior["mu_v"].mean()),
        std_v_mean=float(trace.posterior["std_v"].mean()),
        mu_v_std=float(trace.posterior["mu_v"].std()),
        std_v_std=float(trace.posterior["std_v"].std()),
        trace=trace if return_trace else None,
        metadata={
            "backend": sampling.nuts_sampler,
            "variables": ["mu_v", "std_v"],
            "error_aware": per_star is not None,
            "prior": "scale-free",
            "mode_search": mode_search_summary(trace),
            "chain_health": chain_health_summary(trace),
            "values_are_amplitudes": values_are_amplitudes,
            "distance_treated_as_exact": distance is not None,
        },
    )


def radial_velocity_model(
    radial_velocity,
    *,
    errors=None,
    return_trace: bool = False,
    sampling: SamplingConfig | None = None,
) -> VelocityFitResult:
    """Fit a Gaussian radial-velocity model.

    ``errors`` (km/s, optional, R30-01) are the per-star RV uncertainties; given, ``std_v`` is the
    **intrinsic** dispersion (see :func:`velocity_model`). Without them it is the observed scatter,
    which is mostly measurement error for Gaia RVs.
    """
    if hasattr(radial_velocity, "colnames"):
        if "radial_velocity" not in radial_velocity.colnames:
            raise ValueError("Table input must contain a 'radial_velocity' column.")
        radial_velocity = radial_velocity["radial_velocity"]
    return velocity_model(
        radial_velocity_values(radial_velocity) * u.km / u.s,
        errors=errors,
        return_trace=return_trace,
        sampling=sampling,
        values_are_amplitudes=False,
    )


def _dataclass_result_to_dict(result) -> dict[str, Any]:
    payload = {
        key: value
        for key, value in result.__dict__.items()
        if key not in {"trace", "metadata"} and value is not None
    }
    if result.trace is not None:
        payload["trace"] = result.trace
    return payload


class ClusterInferenceAnalyzer:
    """Probability-thresholded Bayesian summaries for a cluster source table."""

    def __init__(
        self,
        data,
        *,
        probability_column: str = "probability",
        sampling: SamplingConfig | None = None,
    ) -> None:
        """Bind a source table, its probability column and the sampler settings.

        Parameters
        ----------
        data : QTable
            Cluster source table, held by reference and never copied. Which
            columns are needed is decided per method -- ``parallax``,
            ``parallax_error`` and the Bailer-Jones distance columns
            (``r_med_geo``, ``r_lo_geo``, ``r_hi_geo``) for
            :meth:`distance_and_parallax_by_probability` -- and none is checked
            here.
        probability_column : str, default "probability"
            Membership-probability column used by :meth:`select`. Consulted only
            when a threshold is actually applied; ``None`` bypasses it entirely,
            so a wrong name goes unnoticed until a threshold is passed.
        sampling : SamplingConfig, optional
            Default sampler settings for the fits launched from this object.
            Defaults to a bare ``SamplingConfig()``, whose fields are fixed
            constants and are **not** derived from `data`.

        Notes
        -----
        Threshold arguments on the methods pass through
        :meth:`_normalise_thresholds`, which divides any value **greater than 1
        by 100**. So ``70`` and ``0.7`` mean the same thing, and a threshold
        above 1 cannot be expressed -- which is intended, a membership
        probability above 1 having no meaning.

        Constructing this object runs no sampling and needs no PyMC: the import
        happens inside the fitting functions, so an install without the
        ``bayes`` extra can build the object and fails only on a fit.
        """
        self.data = data
        self.probability_column = probability_column
        self.sampling = sampling or SamplingConfig()

    def select(self, probability_threshold: float | None = None):
        """Return data above an optional probability threshold."""
        return select_by_probability(self.data, self.probability_column, probability_threshold)

    @staticmethod
    def _normalise_thresholds(values) -> np.ndarray:
        thresholds = np.asarray(values, dtype=float)
        return np.where(thresholds > 1, thresholds / 100, thresholds)

    def distance_and_parallax_by_probability(
        self,
        probability_thresholds=(0.5, 0.6, 0.7, 0.8),
        *,
        return_trace: bool = False,
        progressbar: bool | None = None,
        distance_prior=None,
        fractional_parallax_error_max: float | None = None,
        zero_point: bool = True,
        distance_column: str = "r_med_geo",
        distance_lo_column: str | None = "r_lo_geo",
        distance_hi_column: str | None = "r_hi_geo",
        parallax_column: str = "parallax",
        parallax_error_column: str | None = "parallax_error",
    ) -> dict[str, list[Any]]:
        r"""Fit distance and parallax models for each probability threshold.

        Parameters
        ----------
        parallax_error_column : str or None, default ``"parallax_error"``
            Forwarded to :func:`fit_parallax_model`, so each star's
            :math:`\sigma_{\varpi,i}` enters the likelihood as
            :math:`\sqrt{\sigma_{\mathrm{int}}^2 + \sigma_{\varpi,i}^2}` and
            ``sigma_parallax`` measures the cluster's **intrinsic** depth. Pass
            ``None`` to reproduce the pre-2026-08-02 behaviour.
        distance_lo_column, distance_hi_column : str or None
            Defaults ``"r_lo_geo"`` / ``"r_hi_geo"``. Forwarded to
            :func:`distance_model`, which then treats the catalogue distance as a
            measurement of a latent true distance with
            :math:`\sigma_i = (r_{\mathrm{hi}} - r_{\mathrm{lo}})/2` rather than
            as exact. Pass ``None`` for both to reproduce the old behaviour.
        zero_point : bool, default True
            Forwarded to :func:`fit_parallax_model`. Adds the shared residual
            Gaia zero-point nuisance, which widens the reported uncertainty on
            the mean parallax by the systematic floor of Maiz Apellaniz et al.
            (2021) rather than omitting it. See that function for why this is an
            uncertainty-widening device and not a bias correction.
        fractional_parallax_error_max : float or None, default None
            When a float, keep only stars with ``parallax > 0`` **and**
            ``parallax_error / parallax <=`` this value before fitting. The
            default was ``0.1`` until 2026-08-02; it is now ``None``, i.e. **no
            pre-cut at all**.

        Notes
        -----
        **What changed on 2026-08-02, and why.**

        Until then this method read ``parallax_error`` only in order to *discard*
        stars -- ``parallax > 0`` and ``sigma_varpi/varpi <= 0.1`` -- and then
        passed neither the errors, nor the Bailer-Jones bounds, nor ``zero_point``
        on to the models it called. The error-aware branches of
        :func:`fit_parallax_model` and :func:`distance_model` existed and were
        simply never reached from here, so ``sigma_parallax`` and ``std_r``
        reported measurement scatter as though it were cluster depth, and the mean
        parallax was quoted without the Gaia systematic floor.

        The two pre-cuts are removed rather than retained because they are the
        practice Luri et al. (2018, A&A 616, A9, `2018A&A...616A...9L`) argue
        against -- *"negative parallaxes, or parallaxes with relatively large
        uncertainties still contain valuable information"* -- and because
        truncating on :math:`\sigma_\varpi/\varpi` selects preferentially against
        the faint, low-precision end, i.e. it imposes a magnitude-dependent
        selection on the *inference* sample on top of any already imposed on the
        member list. Once the errors are in the likelihood the imprecise stars
        are down-weighted automatically, which is what the cut was crudely
        approximating. Measured on the NGC 6383 member list, the old cut
        discarded **351 of 628** stars at ``p >= 0.6``.

        Both cuts remain reachable through `fractional_parallax_error_max` for
        reproducing older results.
        """
        thresholds = self._normalise_thresholds(probability_thresholds)
        sampling = self.sampling
        if progressbar is not None:
            sampling = SamplingConfig(**{**sampling.__dict__, "progressbar": progressbar})
        results: dict[str, list[Any]] = {
            "mu_r_mean": [],
            "std_r_mean": [],
            "mu_r_std": [],
            "std_r_std": [],
            "mu_parallax_mean": [],
            "sigma_parallax_mean": [],
            "mu_parallax_std": [],
            "sigma_parallax_std": [],
            # Que familia se ajusto en cada umbral. `distance_model` elige entre la Gamma sobre las
            # observaciones y la Normal marginalizada segun le den o no errores por estrella, y era
            # la unica que lo sabia: este metodo copiaba cuatro claves del resultado y descartaba
            # `metadata` entero, asi que el pipeline que produce las cifras del paper no podia decir
            # cual de los dos modelos las produjo.
            "population": [],
        }
        # Fail loudly rather than degrading to the old, uncertainty-free path. A
        # missing error column is a reason to say so, not a reason to quietly fit
        # the model that treats every measurement as exact.
        missing = [
            name
            for name in (parallax_error_column, distance_lo_column, distance_hi_column)
            if name is not None and name not in getattr(self.data, "colnames", [name])
        ]
        if missing:
            raise ValueError(
                f"Missing uncertainty column(s) {missing!r}. These carry the per-star "
                "errors into the likelihood; without them sigma_parallax and std_r "
                "report measurement scatter as cluster depth. Supply the columns, or "
                "pass parallax_error_column=None / distance_lo_column=None, "
                "distance_hi_column=None to opt in to the pre-2026-08-02 behaviour "
                "deliberately."
            )
        if fractional_parallax_error_max is not None and parallax_error_column is None:
            raise ValueError(
                "fractional_parallax_error_max needs parallax_error_column to compute "
                "sigma_varpi/varpi. Name the column, or set the cut to None (the "
                "default) so the errors enter the likelihood instead."
            )
        traces = []
        for threshold in thresholds:
            subset = self.select(float(threshold))
            if fractional_parallax_error_max is None:
                # No pre-cut. The per-star errors go into the likelihood instead,
                # which down-weights the imprecise stars rather than deleting them.
                useful = subset
            else:
                parallax = quantity_values(subset[parallax_column], u.mas)
                parallax_error = quantity_values(subset[parallax_error_column], u.mas)
                # Only positive parallaxes are physical distance estimators. Requiring
                # parallax > 0 (not just abs(error/parallax)) excludes negative parallaxes,
                # which would otherwise pass the ratio cut, and guards against div-by-zero.
                positive_parallax = parallax > 0
                fractional_error = np.divide(
                    parallax_error,
                    parallax,
                    out=np.full_like(parallax, np.inf),
                    where=positive_parallax,
                )
                useful = subset[
                    positive_parallax & (fractional_error <= fractional_parallax_error_max)
                ]
            distance_result = distance_model(
                useful,
                distance_column=distance_column,
                distance_lo_column=distance_lo_column,
                distance_hi_column=distance_hi_column,
                parallax_column=parallax_column,
                return_trace=return_trace,
                sampling=sampling,
            )
            parallax_result = fit_parallax_model(
                useful,
                parallax_column=parallax_column,
                parallax_error_column=parallax_error_column,
                prior_distance=distance_prior,
                zero_point=zero_point,
                return_trace=return_trace,
                sampling=sampling,
            )
            distance_payload = _dataclass_result_to_dict(distance_result)
            parallax_payload = _dataclass_result_to_dict(parallax_result)
            for key in ("mu_r_mean", "std_r_mean", "mu_r_std", "std_r_std"):
                results[key].append(distance_payload[key])
            results["population"].append(distance_result.metadata["population"])
            for key in (
                "mu_parallax_mean",
                "sigma_parallax_mean",
                "mu_parallax_std",
                "sigma_parallax_std",
            ):
                results[key].append(parallax_payload[key])
            if return_trace:
                traces.extend([distance_result.trace, parallax_result.trace])
        if return_trace:
            results["traces"] = traces
        return results

    def _warn_unused_errors(self, table, columns, route):
        """R30-01: the default of the threshold routes ignores per-star errors, so the fitted sigma is
        the OBSERVED dispersion. Say so when the error columns are right there."""
        present = [c for c in columns if c in table.colnames]
        if present:
            warnings.warn(
                f"{route}: the table has {present} but they are not used, so the fitted "
                "dispersion is the observed scatter (measurement error included), not the "
                "intrinsic one. Pass the *_column arguments to deconvolve the errors; the default "
                "stays as published (P01 table: 2.542 +- 0.152 is the observed dispersion).",
                stacklevel=3,
            )

    def proper_motion_by_probability(
        self,
        probability_thresholds=(0.5, 0.6, 0.7, 0.8),
        *,
        pmra_column: str = "pmra",
        pmdec_column: str = "pmdec",
        pmra_error_column: str | None = None,
        pmdec_error_column: str | None = None,
        pmra_pmdec_corr_column: str | None = None,
        selection_radius: float | None = None,
        return_trace: bool = False,
        return_pmdist: bool = False,
        return_pmprob: bool = False,
        progressbar: bool | None = None,
    ):
        """Fit proper-motion Gaussian models for each probability threshold.

        Parameters
        ----------
        pmra_error_column, pmdec_error_column : str, optional
            **Opt in to the per-star error model** (R30-01): the columns holding each star's
            proper-motion uncertainty, forwarded to :func:`proper_motion_2d_gaussian` so
            ``sigma_RA``/``sigma_Dec`` are the intrinsic dispersion. Give both or neither. Without
            them (the default, unchanged so published numbers do not move) ``sigma`` is the
            *observed* dispersion: on the 254 members of P01 0.1536 mas/yr against 0.1232 with
            errors. With the error columns in the table and not passed, a ``UserWarning`` says so.
        pmra_pmdec_corr_column : str, optional
            Column with Gaia's ``pmra_pmdec_corr``; ignored if absent from the call.
        selection_radius : float, optional
            Forwarded to :func:`proper_motion_2d_gaussian` (R30-07): the hard-disc truncation
            of the membership selection. Combine with the error columns: the two corrections move
            ``sigma`` in opposite directions.

        With the error model on, sample with ``SamplingConfig(extra_kwargs={"cores": 1})``: the
        batched covariance kills PyMC's multiprocess workers with ``EOFError`` on some machines.
        """
        if (pmra_error_column is None) != (pmdec_error_column is None):
            raise ValueError("Give both pmra_error_column and pmdec_error_column, or neither.")
        if pmra_error_column is None:
            self._warn_unused_errors(
                self.data, ("pmra_error", "pmdec_error"), "proper_motion_by_probability"
            )
        thresholds = self._normalise_thresholds(probability_thresholds)
        sampling = self.sampling
        if progressbar is not None:
            sampling = SamplingConfig(**{**sampling.__dict__, "progressbar": progressbar})
        stats = []
        distances = []
        pm_probabilities = []
        for threshold in thresholds:
            subset = self.select(float(threshold))
            error_kwargs = {}
            if pmra_error_column is not None:
                error_kwargs = {
                    "pm_ra_error": subset[pmra_error_column],
                    "pm_dec_error": subset[pmdec_error_column],
                    "pm_ra_dec_corr": (
                        None if pmra_pmdec_corr_column is None else subset[pmra_pmdec_corr_column]
                    ),
                }
            if selection_radius is not None:
                error_kwargs["selection_radius"] = selection_radius
            fit = proper_motion_2d_gaussian(
                subset[pmra_column],
                subset[pmdec_column],
                return_trace=return_trace,
                sampling=sampling,
                **error_kwargs,
            )
            row = {"probability": float(threshold), **fit.results}
            if return_trace:
                row["trace"] = fit.trace
            stats.append(row)
            if return_pmdist:
                center_distance = np.sqrt(
                    (subset[pmra_column] - fit.results["mu_RA_mean"] * u.mas / u.yr) ** 2
                    + (subset[pmdec_column] - fit.results["mu_Dec_mean"] * u.mas / u.yr) ** 2
                )
                payload = {"probability": float(threshold), "distancepm": 1 / center_distance}
                distances.append(payload)
                if return_pmprob:
                    pm_probabilities.append((1 / center_distance) * subset[self.probability_column])
        if return_pmdist and return_pmprob:
            return stats, distances, pm_probabilities
        if return_pmdist:
            return stats, distances
        return stats

    def projected_velocity_by_probability(
        self,
        probability_thresholds=(0.5, 0.6, 0.7, 0.8),
        *,
        distance=None,
        errors_column: str | None = None,
        return_trace: bool = False,
        progressbar: bool | None = None,
    ):
        """Fit projected-velocity models for each probability threshold.

        ``errors_column`` (R30-01, opt-in) names the per-star velocity-uncertainty column (km/s)
        forwarded to :func:`velocity_model`; without it ``std_v`` is the observed scatter.
        """
        thresholds = self._normalise_thresholds(probability_thresholds)
        sampling = self.sampling
        if progressbar is not None:
            sampling = SamplingConfig(**{**sampling.__dict__, "progressbar": progressbar})
        rows = []
        for threshold in thresholds:
            subset = self.select(float(threshold))
            result = velocity_model(
                subset,
                distance=distance,
                errors=None if errors_column is None else subset[errors_column],
                return_trace=return_trace,
                sampling=sampling,
            )
            rows.append(
                {
                    "probability": float(threshold),
                    "model_results": _dataclass_result_to_dict(result),
                }
            )
        return rows

    def radial_velocity_by_probability(
        self,
        probability_thresholds=(0.5, 0.6, 0.7, 0.8),
        *,
        errors_column: str | None = None,
        return_trace: bool = False,
        progressbar: bool | None = None,
    ):
        """Fit radial-velocity models for each probability threshold.

        ``errors_column`` (R30-01, opt-in) names the per-star RV-uncertainty column (km/s); rows
        with a non-finite error are dropped along with those without an RV. Without it ``std_v`` is
        the observed scatter.
        """
        thresholds = self._normalise_thresholds(probability_thresholds)
        sampling = self.sampling
        if progressbar is not None:
            sampling = SamplingConfig(**{**sampling.__dict__, "progressbar": progressbar})
        keep = np.isfinite(quantity_values(self.data["radial_velocity"], u.km / u.s))
        if errors_column is not None:
            keep &= np.isfinite(quantity_values(self.data[errors_column], u.km / u.s))
        finite = self.data[keep]
        analyzer = ClusterInferenceAnalyzer(
            finite,
            probability_column=self.probability_column,
            sampling=sampling,
        )
        rows = []
        for threshold in thresholds:
            subset = analyzer.select(float(threshold))
            result = radial_velocity_model(
                subset,
                errors=None if errors_column is None else subset[errors_column],
                return_trace=return_trace,
                sampling=sampling,
            )
            rows.append(
                {
                    "probability": float(threshold),
                    "model_results": _dataclass_result_to_dict(result),
                    "len_data": len(subset),
                }
            )
        return rows


def FitProperMotion2DGaussian(pm_RA, pm_Dec, return_trace=False, progressbar=False):
    """Legacy-compatible alias for :func:`proper_motion_2d_gaussian`."""
    fit = proper_motion_2d_gaussian(
        pm_RA,
        pm_Dec,
        return_trace=return_trace,
        sampling=SamplingConfig(progressbar=progressbar),
    )
    payload = {"results": fit.results}
    if return_trace:
        payload["trace"] = fit.trace
    return payload


def parallax_determination(
    data, prob_thresholds=(50, 60, 70, 80), return_trace=False, progressbar=False, **kwargs
):
    """Legacy-compatible non-plotting parallax/distance threshold summary."""
    kwargs.pop("savefig", None)
    kwargs.pop("paper_single", None)
    kwargs.pop("parallax_hist", None)
    distance_prior = kwargs.pop("distance_prior", None)
    analyzer = ClusterInferenceAnalyzer(data, sampling=SamplingConfig(progressbar=progressbar))
    return analyzer.distance_and_parallax_by_probability(
        prob_thresholds,
        return_trace=return_trace,
        progressbar=progressbar,
        distance_prior=distance_prior,
        **kwargs,
    )


def pm_determination(data, savefig=None, prob_number=(50, 60, 70, 80), progressbar=False, **kwargs):
    """Legacy-compatible non-plotting proper-motion threshold summary."""
    del savefig
    kwargs.pop("paper_single", None)
    analyzer = ClusterInferenceAnalyzer(data, sampling=SamplingConfig(progressbar=progressbar))
    return analyzer.proper_motion_by_probability(prob_number, progressbar=progressbar, **kwargs)


def velocity_determination(
    data,
    prob_thresholds=(50, 60, 70, 80),
    return_trace=False,
    progressbar=False,
    savefig=None,
    paper_single=False,
    distance=None,
):
    """Legacy-compatible non-plotting projected-velocity threshold summary."""
    del savefig, paper_single
    analyzer = ClusterInferenceAnalyzer(data, sampling=SamplingConfig(progressbar=progressbar))
    return analyzer.projected_velocity_by_probability(
        prob_thresholds,
        distance=distance,
        return_trace=return_trace,
        progressbar=progressbar,
    )


def rv_determination(data, prob_thresholds=(50, 60, 70, 80), return_trace=False, progressbar=False):
    """Legacy-compatible radial-velocity threshold summary."""
    analyzer = ClusterInferenceAnalyzer(data, sampling=SamplingConfig(progressbar=progressbar))
    return analyzer.radial_velocity_by_probability(
        prob_thresholds,
        return_trace=return_trace,
        progressbar=progressbar,
    )


__all__ = [
    "ClusterInferenceAnalyzer",
    "DistanceFitResult",
    "FitProperMotion2DGaussian",
    "ParallaxFitResult",
    "ProperMotionFitResult",
    "SamplingConfig",
    "VelocityFitResult",
    "distance_model",
    "fit_parallax_model",
    "parallax_determination",
    "pm_determination",
    "proper_motion_2d_gaussian",
    "radial_velocity_model",
    "rv_determination",
    "velocity_determination",
    "velocity_model",
]
