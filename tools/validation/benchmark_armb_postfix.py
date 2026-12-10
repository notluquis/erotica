"""Arm B of the three-way benchmark, re-run with today's package, plus ``erotica.membership``.

WHY THIS EXISTS
---------------
The arm-B numbers quoted for P02 (EROTICA 5D Brier 0.245, ECE 0.255, AUC 0.767 against pyUPMASK 0.012 / 0.029 /
0.998) come from ``benchmark_threeway_adaptive.json``, generated 2026-08-03T20:02:42Z, before the issue-#7 selector fix
(14454e5) and before the default ``selection`` moved from ``"max_members"`` to ``"max_persistence"`` (e1e1a4c). This
script re-scores EROTICA on the SAME 48 replicates and pairs it, cell by cell, with the stored per-star ASteCA and
pyUPMASK probabilities. Preregistered in hub ``agent-findings/benchmark-armB-postfix-2026-11-20.md`` (hub be413d28).

Structural prediction (P1): the label selector cannot move Brier/ECE/AUC, because ``data["probability"]`` is written
before the label branch. ``e*_mm_tree`` must equal ``e*_legacy`` star by star. What can move p-tilde is the sweep-step
rule (``e*_default``).

WHAT WOULD FALSIFY THE READING
------------------------------
* Control R: regenerated ``_truth`` / ``n_sources`` / ``adaptive_caps`` differ from the checkpoint -> the replicates
  are not the same and the stored ASteCA/pyUPMASK probabilities cannot be paired.
* Control S: Brier/ECE/AUC recomputed from the stored probabilities do not reproduce the stored records -> the metric
  is not the same.
* P2: ``e*_legacy`` does not reproduce the stored EROTICA p-tilde -> code or environment drift; no arm-B difference can
  be attributed to the selector or to the step rule.

STAGES (each its own environment; see the hub finding, D9)
------
``hdbscan``  (erotica-bench: hdbscan 0.8.44, numpy 2.5.1) regenerates, runs controls R and P2 and the six HDBSCAN arms,
             dumps the replicates to ``.npz`` for the mixture stage.
``mixture``  (needs jax: erotica-2026-10) fits ``MixtureModel`` (astrometry only) on the dumped replicates.
``pathcheck`` (erotica-bench) the direct ``Clustering`` path against ``run_erotica_config`` on every cell.
``score``    pairs everything with the stored ASteCA/pyUPMASK, runs control S, writes the JSON sidecar
             (``benchmark_armb_postfix_summary.json``, committed) and a figure.

REPRODUCE (workdir is scratch; the checkpoint is the hub copy, sha256 below)::

    CK=~/phd/agent-findings/data/armb-postfix/benchmark_threeway_adaptive.cells.2026-08-03.jsonl
    PYTHONPATH=<this worktree> erotica-bench/bin/python benchmark_armb_postfix.py hdbscan --ckpt $CK --workdir W
    PYTHONPATH=<this worktree> erotica-bench/bin/python benchmark_armb_postfix.py pathcheck --workdir W
    PYTHONPATH=<this worktree> erotica-2026-10/bin/python benchmark_armb_postfix.py mixture --workdir W
    PYTHONPATH=<this worktree> erotica-bench/bin/python benchmark_armb_postfix.py score --ckpt $CK --workdir W \
        --figure benchmark_armb_postfix.png

Never call ``benchmark_erotica_vs_asteca.main()`` from here: it truncates ``<out>.cells.jsonl``, the only copy of the
per-star probabilities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CKPT_DEFAULT = HERE / "benchmark_threeway_adaptive.cells.jsonl"
CKPT_SHA256 = "cc6073cc481bb739dc1bf9eccf685b9018a33236a3c51a0312dd9ec9583e70eb"

HDB_ARMS = {
    # name: (base config in EROTICA_CONFIGS, selection kwarg or None for the package default, legacy selector)
    "e3d_legacy": ("erotica_3d", "max_members", True),
    "e3d_mm_tree": ("erotica_3d", "max_members", False),
    "e3d_default": ("erotica_3d", None, False),
    "e5d_legacy": ("erotica_5d", "max_members", True),
    "e5d_mm_tree": ("erotica_5d", "max_members", False),
    "e5d_default": ("erotica_5d", None, False),
}
STORED = ("erotica_3d", "erotica_5d", "asteca_fastmp", "pyupmask")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def load_ckpt(path: Path) -> list[dict]:
    got = _sha256(path)
    if got != CKPT_SHA256:
        raise SystemExit(f"checkpoint sha256 {got} != preregistered {CKPT_SHA256}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cell_key(c: dict) -> str:
    return f"N{c['n_members']}_c{c['contamination']}_D{c['fractal_dimension']}_s{c['seed']}"


# ---------------------------------------------------------------------------------------------------------------
# stage 1: HDBSCAN arms (erotica-bench)
# ---------------------------------------------------------------------------------------------------------------
def _run_arm(real, base_cfg: str, selection: str | None, legacy: bool, mcs_range: range):
    import benchmark_erotica_vs_asteca as B

    from erotica import Clustering

    quantities = B.EROTICA_CONFIGS[base_cfg][0]
    table = B._zscored_columns(real, quantities)
    cols = tuple(f"{q}_z" for q in quantities)
    kw = {} if selection is None else {"selection": selection}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clu = Clustering(table[list(cols)], legacy_cluster_selection=legacy)
        t0 = time.perf_counter()
        clu.search_pseudoprobability(
            columns=cols, min_cluster_size_samples=mcs_range, probability_threshold=0.5, **kw
        )
        secs = time.perf_counter() - t0
    tab = clu.data
    p = np.asarray(tab["probability"], dtype=float)
    mask = np.asarray(tab["cluster"], dtype=int) != -1
    labels = np.asarray(tab["cluster_hdbscan"], dtype=int)
    sel = int((clu.pseudoprobability_selected_ or {}).get("selected_cluster", -1))
    sel_mask = labels == sel if sel != -1 else np.zeros(labels.size, bool)
    info = {
        "selection": selection or "default",
        "legacy": legacy,
        "best_mcs": int(clu.best_params_["min_cluster_size"]),
        "selected_label": sel,
        "selected_n": int(sel_mask.sum()),
        "selected_purity": float(real.truth[sel_mask].mean()) if sel_mask.any() else 0.0,
        "selected_recall": float(real.truth[sel_mask].sum() / max(real.n_members, 1)),
        "mask_n": int(mask.sum()),
        "mask_empty": bool(not mask.any()),
        "mask_purity": float(real.truth[mask].mean()) if mask.any() else float("nan"),
        "seconds": secs,
    }
    return p, mask, info


def stage_hdbscan(args) -> int:
    import benchmark_erotica_vs_asteca as B

    import erotica

    wt = Path(args.erotica_root).resolve()
    if not Path(erotica.__file__).resolve().is_relative_to(wt):
        raise SystemExit(f"erotica imported from {erotica.__file__}, expected under {wt}")
    rows = load_ckpt(Path(args.ckpt))
    out = Path(args.workdir)
    out.mkdir(parents=True, exist_ok=True)
    npz: dict[str, np.ndarray] = {}
    records = []
    t_start = time.perf_counter()
    for i, c in enumerate(rows):
        key = cell_key(c)
        real = B.generate(
            n_members=c["n_members"],
            contamination=c["contamination"],
            fractal_dimension=c["fractal_dimension"],
            seed=c["seed"],
        )
        truth_ok = bool(np.array_equal(real.truth.astype(int), np.asarray(c["_truth"], int)))
        nsrc_ok = int(real.truth.size) == int(c["n_sources"])
        caps = {
            cfg: B.adaptive_mcs_cap(real, B.EROTICA_CONFIGS[cfg][0], lo=c["mcs_range"][0])
            for cfg in ("erotica_3d", "erotica_5d")
        }
        caps_ok = caps == {k: int(v) for k, v in c["adaptive_caps"].items()}
        rec = {
            "key": key,
            "n_members": c["n_members"],
            "contamination": c["contamination"],
            "fractal_dimension": c["fractal_dimension"],
            "seed": c["seed"],
            "n_sources": int(real.truth.size),
            "control_R": {"truth_equal": truth_ok, "n_sources_equal": nsrc_ok, "caps_equal": caps_ok,
                          "caps": caps, "caps_stored": c["adaptive_caps"]},
            "arms": {},
        }
        for k in ("ra", "dec", "pmra", "pmdec", "plx", "e_pmra", "e_pmdec", "e_plx", "gmag"):
            npz[f"{key}|{k}"] = np.asarray(getattr(real, k), float)
        npz[f"{key}|truth"] = real.truth.astype(np.int8)
        for arm, (base, selection, legacy) in HDB_ARMS.items():
            rng = range(c["mcs_range"][0], caps[base] + 1)
            try:
                p, _mask, info = _run_arm(real, base, selection, legacy, rng)
            except Exception as exc:  # scored as all-zero, as the harness does
                p = np.zeros(real.truth.size)
                info = {"error": f"{type(exc).__name__}: {exc}", "mask_empty": True}
            npz[f"{key}|{arm}"] = p
            rec["arms"][arm] = info
        # P2: legacy against the stored EROTICA p-tilde; P1: mm_tree against legacy
        for d in ("3d", "5d"):
            stored = np.asarray(c["_probs"][f"erotica_{d}"], float)
            leg = npz[f"{key}|e{d}_legacy"]
            rec[f"P2_{d}_max_abs_dp"] = float(np.max(np.abs(leg - stored)))
            rec[f"P1_{d}_max_abs_dp"] = float(np.max(np.abs(npz[f"{key}|e{d}_mm_tree"] - leg)))
        records.append(rec)
        print(
            f"[{i + 1}/{len(rows)}] {key} R={truth_ok and nsrc_ok and caps_ok} "
            f"P2(3d,5d)={rec['P2_3d_max_abs_dp']:.1e},{rec['P2_5d_max_abs_dp']:.1e} "
            f"P1={rec['P1_3d_max_abs_dp']:.1e},{rec['P1_5d_max_abs_dp']:.1e} "
            f"t={time.perf_counter() - t_start:.0f}s",
            flush=True,
        )
    # the direct Clustering path must equal the harness path (run_erotica_config) with legacy=False
    c0 = rows[args.path_check_cell]
    real = B.generate(n_members=c0["n_members"], contamination=c0["contamination"],
                      fractal_dimension=c0["fractal_dimension"], seed=c0["seed"])
    harness = {}
    for base in ("erotica_3d", "erotica_5d"):
        cap = B.adaptive_mcs_cap(real, B.EROTICA_CONFIGS[base][0], lo=c0["mcs_range"][0])
        ph, _m, _s, err = B.run_erotica_config(real, base, mcs_range=range(c0["mcs_range"][0], cap + 1))
        mine = npz[f"{cell_key(c0)}|e{base[-2:]}_mm_tree"]
        harness[base] = {"max_abs_dp": float(np.max(np.abs(ph - mine))), "error": err}
    np.savez_compressed(out / "replicates_and_hdbscan.npz", **npz)
    meta = {
        "stage": "hdbscan",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "erotica_file": erotica.__file__,
        "erotica_git_head": _git_head(),
        "python": sys.executable,
        "packages": _versions(("numpy", "scipy", "scikit-learn", "hdbscan", "astropy", "erotica")),
        "ckpt_sha256": CKPT_SHA256,
        "path_check": {"cell": cell_key(c0), **harness},
        "cells": records,
    }
    (out / "hdbscan_stage.json").write_text(json.dumps(meta, indent=1))
    print(f"path check: {harness}")
    return 0


def stage_pathcheck(args) -> int:
    """The direct ``Clustering(...)`` path of the ``*_mm_tree`` arms against the harness path
    (``run_erotica_config``, which builds ``Clustering`` without the legacy keyword), on every cell
    where at least one arm found clusters. Must be 0.0 everywhere."""
    import benchmark_erotica_vs_asteca as B

    work = Path(args.workdir)
    z = np.load(work / "replicates_and_hdbscan.npz")
    d = json.loads((work / "hdbscan_stage.json").read_text())
    res = []
    for c in d["cells"]:
        if "error" in c["arms"]["e5d_mm_tree"] and "error" in c["arms"]["e3d_mm_tree"]:
            continue
        real = B.generate(n_members=c["n_members"], contamination=c["contamination"],
                          fractal_dimension=c["fractal_dimension"], seed=c["seed"])
        for base in ("erotica_3d", "erotica_5d"):
            cap = c["control_R"]["caps"][base]
            ph, _m, _s, err = B.run_erotica_config(real, base, mcs_range=range(10, cap + 1))
            dp = float(np.max(np.abs(ph - z[f"{c['key']}|e{base[-2:]}_mm_tree"])))
            res.append({"key": c["key"], "config": base, "max_abs_dp": dp, "harness_error": err})
    # np.max, not max(): max() drops a NaN unless it comes first (PR #89 review); a NaN must show here.
    out = {"n_comparisons": len(res), "max_abs_dp": float(np.max([r["max_abs_dp"] for r in res])),
           "n_without_error": sum(r["harness_error"] is None for r in res), "rows": res}
    (work / "pathcheck.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})
    return 0


def _versions(names) -> dict:
    from importlib.metadata import version

    out = {}
    for n in names:
        try:
            out[n] = version(n)
        except Exception:
            out[n] = None
    return out


# ---------------------------------------------------------------------------------------------------------------
# stage 2: erotica.membership (needs jax)
# ---------------------------------------------------------------------------------------------------------------
def _box_override(model) -> tuple[np.ndarray, np.ndarray]:
    """D6 of the preregistration: s = max robust PM spread; sigma_c <= s/2 <= field scales. Truth-free."""
    lo, hi = model.default_bounds()
    names = [model.param_names[k] for k in model.free]
    pm = model.data.pm
    c = np.median(pm, 0)
    s = float(np.max(1.4826 * np.median(np.abs(pm - c), 0)))
    lo, hi = lo.copy(), hi.copy()
    hi[names.index("log_sig_c")] = np.log(0.5 * s)
    for nm in ("log_sf_1", "log_sf_2"):
        lo[names.index(nm)] = np.log(0.5 * s)
    return lo, hi


def stage_mixture(args) -> int:
    import erotica
    import erotica.membership as M

    wt = Path(args.erotica_root).resolve()
    if not Path(erotica.__file__).resolve().is_relative_to(wt):
        raise SystemExit(f"erotica imported from {erotica.__file__}, expected under {wt}")
    work = Path(args.workdir)
    z = np.load(work / "replicates_and_hdbscan.npz")
    keys = sorted({k.split("|")[0] for k in z.files}, key=lambda k: list(z.files).index(f"{k}|truth"))
    stage = json.loads((work / "hdbscan_stage.json").read_text())
    seeds = {r["key"]: int(r["seed"]) for r in stage["cells"]}
    out_npz, recs = {}, []
    t_start = time.perf_counter()
    for i, key in enumerate(keys):
        e = z[f"{key}|e_pmra"]
        cov = np.zeros((e.size, 2, 2))
        cov[:, 0, 0] = z[f"{key}|e_pmra"] ** 2
        cov[:, 1, 1] = z[f"{key}|e_pmdec"] ** 2
        data = M.MembershipData(np.c_[z[f"{key}|pmra"], z[f"{key}|pmdec"]], cov, z[f"{key}|plx"], z[f"{key}|e_plx"])
        truth = z[f"{key}|truth"].astype(bool)
        rec = {"key": key}
        for arm in ("memb_default", "memb_box"):
            model = M.MixtureModel(data, selection=None, field=M.GaussianField(), lines=(), n_groups=1)
            bounds = None if arm == "memb_default" else _box_override(model)
            t0 = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = model.fit(seed=seeds[key], bounds=bounds)
                p = np.asarray(model.p, float)
                prm = fit.params()
                info = {
                    "verdict_ok": bool(fit.verdict_ok),
                    "at_bound": list(fit.at_bound),
                    "n_modes": len(fit.modes),
                    "logpost": float(fit.logpost),
                    "params": {k: np.asarray(v, float).tolist() for k, v in prm.items()},
                    "sum_p": float(p.sum()),
                    "n_true": int(truth.sum()),
                }
                if not np.all(np.isfinite(p)):
                    info["nonfinite_p"] = int((~np.isfinite(p)).sum())
                    p = np.nan_to_num(p, nan=0.0)
            except Exception as exc:
                p = np.zeros(truth.size)
                info = {"error": f"{type(exc).__name__}: {exc}"}
            info["seconds"] = time.perf_counter() - t0
            if bounds is not None:
                info["box"] = {"lo": bounds[0].tolist(), "hi": bounds[1].tolist()}
            out_npz[f"{key}|{arm}"] = p
            rec[arm] = info
        recs.append(rec)
        print(
            f"[{i + 1}/{len(keys)}] {key} "
            + " ".join(
                f"{a}: ok={rec[a].get('verdict_ok')} bound={rec[a].get('at_bound')} sum_p={rec[a].get('sum_p', float('nan')):.1f}/{int(truth.sum())}"
                for a in ("memb_default", "memb_box")
            )
            + f" t={time.perf_counter() - t_start:.0f}s",
            flush=True,
        )
    np.savez_compressed(work / "mixture.npz", **out_npz)
    meta = {
        "stage": "mixture",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "erotica_file": erotica.__file__,
        "erotica_git_head": _git_head(),
        "python": sys.executable,
        "packages": _versions(("numpy", "scipy", "jax", "erotica")),
        "cells": recs,
    }
    (work / "mixture_stage.json").write_text(json.dumps(meta, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------------------
# stage 3: score
# ---------------------------------------------------------------------------------------------------------------
def _metrics(p, y):
    from erotica.analysis.external.benchmark import _safe_auc, compute_calibration

    m = compute_calibration(np.asarray(p, float), np.asarray(y, float), n_bins=10)
    return {"brier": m.brier, "ece": m.ece, "auc": _safe_auc(np.asarray(y, int), np.asarray(p, float))}


def _ms(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return (float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan"), int(v.size))


def stage_score(args) -> int:
    rows = load_ckpt(Path(args.ckpt))
    work = Path(args.workdir)
    zh = np.load(work / "replicates_and_hdbscan.npz")
    mix_path = work / "mixture.npz"
    zm = np.load(mix_path) if mix_path.exists() else None
    hstage = json.loads((work / "hdbscan_stage.json").read_text())
    mstage = json.loads((work / "mixture_stage.json").read_text()) if (work / "mixture_stage.json").exists() else None
    hrec = {r["key"]: r for r in hstage["cells"]}

    # control S: stored probabilities -> stored calibration records and the published row
    s_max = {"brier": 0.0, "ece": 0.0}
    per_cell = []
    for c in rows:
        key = cell_key(c)
        y = np.asarray(c["_truth"], int)
        stored_cal = {r["method"]: r for r in c["calibration"]}
        stored_auc = {}
        for a in c["agreement"]:
            if a.get("method_b") == "_truth_positive_control":
                stored_auc[a["method_a"]] = a["auc_a_scores_b"]
            elif a.get("method_a") == "_truth_positive_control":
                stored_auc[a["method_b"]] = a["auc_b_scores_a"]
        cell = {"key": key, "contamination": c["contamination"], "n_members": c["n_members"],
                "control_R": all(hrec[key]["control_R"][k] for k in ("truth_equal", "n_sources_equal", "caps_equal")),
                "metrics": {}, "stored_auc": stored_auc}
        for m in STORED:
            got = _metrics(c["_probs"][m], y)
            for k in ("brier", "ece"):
                s_max[k] = max(s_max[k], abs(got[k] - stored_cal[m][k]))
            cell["metrics"][f"stored:{m}"] = got
        for arm in HDB_ARMS:
            cell["metrics"][arm] = _metrics(zh[f"{key}|{arm}"], y)
        if zm is not None:
            for arm in ("memb_default", "memb_box"):
                cell["metrics"][arm] = _metrics(zm[f"{key}|{arm}"], y)
        per_cell.append(cell)
    # np.max, not max(): a NaN re-scored AUC must propagate, not be dropped (PR #89 review).
    auc_diff = float(np.max([
        abs(cell["metrics"][f"stored:{m}"]["auc"] - cell["stored_auc"][m])
        for cell in per_cell for m in STORED if m in cell["stored_auc"]
        and np.isfinite(cell["stored_auc"][m])
    ]))
    ok = [c for c in per_cell if c["control_R"]]
    methods = list(per_cell[0]["metrics"])
    summary, by_cont, paired = {}, {}, {}
    for m in methods:
        summary[m] = {k: _ms([c["metrics"][m][k] for c in ok]) for k in ("brier", "ece", "auc")}
        by_cont[m] = {
            str(cc): _ms([c["metrics"][m]["ece"] for c in ok if c["contamination"] == cc]) for cc in (0.5, 0.8, 0.95)
        }
        if m != "stored:pyupmask":
            paired[m] = {
                k: _ms([c["metrics"][m][k] - c["metrics"]["stored:pyupmask"][k] for c in ok])
                for k in ("brier", "ece", "auc")
            }
    z_crit = 2.50
    verdict = {}
    for m, d in paired.items():
        ub = {k: d[k][0] + z_crit * d[k][1] for k in ("brier", "ece")}
        lb = {k: d[k][0] - z_crit * d[k][1] for k in ("brier", "ece")}
        if ub["brier"] < 0 and ub["ece"] < 0:
            v = "supera"
        elif lb["brier"] > 0 or lb["ece"] > 0:
            v = "sigue detras"
        else:
            v = "empata"
        verdict[m] = {"verdict": v, "upper": ub, "lower": lb}
    payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preregistration": "hub agent-findings/benchmark-armB-postfix-2026-11-20.md (hub be413d28)",
        "script": "tools/validation/benchmark_armb_postfix.py",
        "erotica_git_head": _git_head(),
        "ckpt_sha256": CKPT_SHA256,
        "control_S": {"max_abs_brier": s_max["brier"], "max_abs_ece": s_max["ece"], "max_abs_auc": auc_diff},
        "control_R_pass": f"{len(ok)}/{len(per_cell)}",
        "z_crit": z_crit,
        "summary_mean_se_n": summary,
        "ece_by_contamination": by_cont,
        "paired_minus_pyupmask": paired,
        "verdict": verdict,
        "hdbscan_stage": {k: v for k, v in hstage.items() if k != "cells"},
        "pathcheck": (lambda p: None if not p.exists() else {k: v for k, v in json.loads(p.read_text()).items()
                                                             if k != "rows"})(work / "pathcheck.json"),
        "mixture_stage": None if mstage is None else {k: v for k, v in mstage.items() if k != "cells"},
        "cells": [
            {**c, "hdbscan": hrec[c["key"]],
             "mixture": None if mstage is None else next(r for r in mstage["cells"] if r["key"] == c["key"])}
            for c in per_cell
        ],
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, default=float))
    print(json.dumps({k: payload[k] for k in ("control_S", "control_R_pass", "verdict")}, indent=1))
    for m in methods:
        s = summary[m]
        print(f"{m:24s} Brier {s['brier'][0]:.3f}±{s['brier'][1]:.3f}  ECE {s['ece'][0]:.3f}±{s['ece'][1]:.3f}  "
              f"AUC {s['auc'][0]:.3f}±{s['auc'][1]:.3f}  | ECE c: "
              + " ".join(f"{by_cont[m][k][0]:.3f}±{by_cont[m][k][1]:.3f}" for k in ("0.5", "0.8", "0.95")))
    if args.figure:
        _figure(summary, by_cont, paired, Path(args.figure))
    return 0


def _figure(summary, by_cont, paired, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["stored:pyupmask", "stored:asteca_fastmp", "stored:erotica_5d", "e5d_legacy", "e5d_mm_tree",
             "e5d_default", "stored:erotica_3d", "e3d_default", "memb_default", "memb_box"]
    order = [m for m in order if m in by_cont]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.arange(3)
    w = 0.8 / len(order)
    for i, m in enumerate(order):
        mu = [by_cont[m][k][0] for k in ("0.5", "0.8", "0.95")]
        se = [by_cont[m][k][1] for k in ("0.5", "0.8", "0.95")]
        axes[0].bar(xs + i * w - 0.4 + w / 2, mu, w, yerr=se, label=m.replace("stored:", "") + (" (Aug)" if m.startswith("stored:") else ""))
    for k, base in zip(xs, (0.5, 0.2, 0.05), strict=True):
        axes[0].hlines(base, k - 0.45, k + 0.45, colors="k", linestyles=":", lw=1)
    axes[0].set_xticks(xs, ["c = 0.50", "c = 0.80", "c = 0.95"])
    axes[0].set_ylabel("ECE (mean ± s.e. over cells)")
    axes[0].set_title("ECE by contamination (dotted: predict-0 baseline)")
    axes[0].legend(fontsize=6.5, ncol=2)
    pm = [m for m in order if m in paired]
    for j, k in enumerate(("brier", "ece")):
        mu = [paired[m][k][0] for m in pm]
        se = [paired[m][k][1] for m in pm]
        axes[1].errorbar(np.arange(len(pm)) + (j - 0.5) * 0.2, mu, yerr=np.multiply(se, 2.5), fmt="o", label=f"Δ{k}")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(np.arange(len(pm)), [m.replace("stored:", "") for m in pm], rotation=45, ha="right", fontsize=7)
    axes[1].set_ylabel("paired Δ vs pyUPMASK (±2.5 s.e.)")
    axes[1].set_title("Paired per-cell difference against pyUPMASK")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("hdbscan", "pathcheck", "mixture", "score"))
    ap.add_argument("--ckpt", default=str(CKPT_DEFAULT))
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--erotica-root", default=str(HERE.parent.parent))
    ap.add_argument("--path-check-cell", type=int, default=20)
    ap.add_argument("--out", default=str(HERE / "benchmark_armb_postfix_summary.json"))
    ap.add_argument("--figure", default=None)
    args = ap.parse_args(argv)
    return {"hdbscan": stage_hdbscan, "pathcheck": stage_pathcheck, "mixture": stage_mixture,
            "score": stage_score}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
