# Decision log — why the code is the way it is

_A running record of **non-obvious choices**: bugs found and how they were fixed, defaults that
encode a scientific judgement, and things deliberately left alone. Written for the person who later
asks "why is this like this?" — including a referee, a co-author, or us in six months._

**Conventions.** Each entry states the **symptom**, the **cause**, the **fix**, the **oracle** the
test checks against, and any **number that moved**. Entries are append-only; if a decision is
reversed, add a new entry rather than editing the old one.

---

## 2026-09-24 (later) — singles deposited with a continuous density along the track

**Symptom.** With the completeness fixed (entry below), the criterion batch started on `d2d20ee`.
Its second fit, a MIST singles synthetic (hub finding §10.12, `A_11`), failed the gate: R-hat
1.026 and ESS_bulk 167 on log t, chains agreeing in mean. 1-D slices of log L at the mode were
smooth in dm, A_V and Z and **rough in log t** (second differences -0.83 to +1.03 at 0.0005 dex
against a median -0.07); `N ln F` was smooth.

**Cause.** Each segment between consecutive EEP points carried its IMF weight **uniformly**, so the
density per unit length along the track stepped at every EEP point. MIST's points are sparse
where the isochrone moves fast: on that fit, 8 stars at G ≈ 16.0 sat on segments 0.12, 0.34-0.42
and 1.5-1.7 mag long with per-length weights 0.054 / 0.039 / 0.029, and those points slide along
the track at ~38 mag/dex in log t. A small change of age swept a boundary across the clump. dm
moves the track rigidly and did not, over the slice, move a boundary across it.

**Control.** Same slice with the density made continuous (numpy prototype, one variable): smooth
in log t, per-star roughness 7.50 → 2.34; what remains is the slope change at the 6.55 age node,
which bilinear interpolation in log t puts there by construction.

**Fix.** `_segments`: point densities `rho_j = (w_{j-1} + w_j) / (l_{j-1} + l_j)`, linear within
each segment, rescaled to the singles' total weight; `_segment_density(first_moment=True)` gives
the extra closed-form term, and `_p_observed(first_moment=True)` the matching completeness term.
The binary sheet is unchanged (already a Gaussian spread along the primary).

**Oracles**, seen red under their mutation: a toy whose EEP points slide along a fixed track at
~32 mag/dex with a sparse band (log L jitter in log t 0.224 with the uniform deposit, 0.034 now,
bound 0.1) -- red with the uniform deposit restored; the completeness first moment against
`scipy.integrate.quad` (1e-7) -- red with `T = P/2`. The Monte Carlo density and detected-fraction
oracles pass with both deposits: they cannot tell them apart, which is why the slide test exists.

**Not changed:** `posterior_cmd` still draws stars uniformly within each segment; it is a plotting
generator, not the likelihood.

---

## 2026-09-24 — isochrone completeness integrated along each segment: the "dm-A_V ridge" was a sawtooth

**Symptom.** The entry below closed with "the dm-A_V ridge mixes at ESS/draw ≈ 0.05" and proposed
sampling in the CMD shifts `(dm + k_G A_V, k_c A_V)`. Measured first, on the toy fixture (500
stars, numpyro 2 x 1000, sampler seed 11): corr(dm, A_V) = **+0.37**, not a ridge; and
`dm + k_G A_V` mixed *worst* of all (ESS/draw 0.042, against 0.066 for dm and 0.050 for A_V). The
reparametrisation would have made it worse. A_V was multimodal, with block means of 50 draws
jumping between 0.70 and 0.78.

**Cause.** The profile of log L in A_V was a sawtooth: period ≈ 0.055, teeth 2-4 log-units, dm
jumping ≈ +0.09 mag at each tooth -- one EEP step of the toy (0.104 mag in G along the main
sequence, against widths of 0.014). With the toy written at 480 EEP points instead of 120 the
profile was smooth, so the teeth were an along-track discretisation artefact. The term:
`_p_observed` evaluated Phi at each segment's **midpoint**, so a segment's whole IMF weight
switched on within ±s of shift as its midpoint crossed the completeness cut -- a step in
`N ln F`, the same for every star, once per EEP step. (The densities were already exact
integrals along the segment; the IMF weights do not depend on the shift.)

**Fix.** `_p_observed(A, B, ...)` is the exact average of Phi over the uniform segment,
`s/(B-A) [psi((G_lim-A)/s) - psi((G_lim-B)/s)]` with `psi(x) = x Phi(x) + phi(x)`. At 120 EEP
points the profile is smooth and its maximum (335.340 at A_V 0.690) matches the 480-point
control (335.355 at 0.695). A second change -- the binary pieces' primary-direction spread in the
cut's variance -- was tried and dropped: no measurable effect on the detected-fraction oracle.

**Oracles** (`tests/test_isochrone.py::TestUnbinnedLikelihood`), each seen red with the midpoint
rule restored: `_p_observed` against `scipy.integrate.quad` (1e-9); the detected fraction against
400 000 closed-form toy stars (midpoint off by 3.2e-3 at dm 10.04, tolerance 1e-3); and the
promise itself -- the per-step change of `N ln F` over dm 10.15-10.40 in 0.002 steps varied
0-0.42 with the midpoint (max/median 11) and is 0.142-0.147 now (bound 1.5).

**Numbers that moved** (toy, 2 x 1000, sampler seeds 11 / 12): ESS/draw on dm 0.066 / 0.076 →
0.29 / 0.23, on A_V 0.050 / 0.030 → 0.26 / 0.25; worst R-hat 1.032 / 1.04 → 1.008 / 1.003. The
midpoint also biased the toy's mode: dm 10.30 / A_V 0.72 → 10.27 / 0.69 (truth 10.25 / 0.70). The
strict xfail on the Vehtari gate is a plain test again, on a 2 x 2000 fixture for margin. C2 on
NGC 6383 re-measured on the new likelihood: ΔlogL = 0.0 under both prior-centre moves.

---

## 2026-09-23 — isochrone likelihood rewritten: unbinned per star over EEP-interpolated isochrones

**Symptom.** The entry below left one defect open: the precomputed-Hess likelihood depended on the
grid's internal reference (a half-bin move changed log L by -10.5 / -10.6 / +4.5 at fixed
parameters on NGC 6383) and injection-recovery failed (injected dm outside the 90 % interval in
16 of 16 synthetic clusters; posteriors at `dm_mu` = 10.30 and at metallicity nodes).

**Cause.** Shifting a precomputed histogram bilinearly is not binning shifted stars, and a mixture
of two node Hess diagrams is broader than either node. The prior centre also reached the
likelihood through two more routes: the Hess window (widened by a reference isochrone at `dm_mu`)
and the error kernel (evaluated at `dm_mu`).

**Choice, and the measurement that made it** (`tools/validation/isochrone_likelihood_d1/`). Two
repairs were on the table: a binned deposit of the shifted, EEP-interpolated isochrone at every
evaluation, or an unbinned per-star likelihood. The binned deposit was measured first, because it
is the smaller change, and it failed:

| binned deposit | dm MLE, singles (truth 10.47), seeds 1-3 |
|---|---|
| with the bin-scale smoothing the old model applied (needed for smooth gradients) | 10.183 / 10.216 / 10.266 -- biased, and σ_dm 0.15-0.34 |
| without it | 10.362 / 10.275 / 10.561 -- unbiased, but the MLE sits 41-134 log-units above the truth: rough |

The smoothing is the bias: the model is blurrier than the stars. The unbinned likelihood recovered
10.468 / 10.473 / 10.476. It is what `erotica/analysis/AGENTS.md` asks of every likelihood here
anyway ("Likelihoods are unbinned point processes").

**Fix.** Each star is evaluated against the isochrone interpolated at fixed EEP between the four
bracketing MIST nodes (in log Z and log t), as the exact integral of its error Gaussian along each
segment between consecutive EEP points, weighted by the Chabrier-2014 IMF; binaries by the Offner
fraction with q marginalised over D&K (exact along q between mass-ratio nodes, spread along the
primary); a completeness term at the faintest member; a uniform field fraction; a free intrinsic
width; and a 0.01 mag floor. Nothing in the likelihood depends on `dm_mu` or `Av_range` now.

**Three defects found while building it, each measured before it was fixed:**

1. *Binary sheet as ridges.* Deposited only at the EEP points along the primary (0.02-0.07 mag
   apart), the pair sheet is a set of ridges that mmag-error stars fall between. On a binary
   synthetic the maximum sat 0.11 mag off in dm, 140 log-units above the truth's mode. Fixed by a
   uniform spread along the primary step (moment-matched), on every 3rd EEP point for cost.
2. *Small-q pairs misplaced.* f(q) ∝ q^-0.5 piles pairs near q = 0; one [0, 0.3] piece spread them
   uniformly. Monte Carlo oracle at 0.01 mag errors: χ²/dof 2.45 → 1.17 with nodes at 0.1 and 0.2.
3. *Cost.* 689 ms per gradient with four exact sub-primaries; 56 ms with the representation above
   (13 ms without binaries).

**Width floor, 0.01 mag.** The forward model's own approximation error
(`isochrone_likelihood_d1/budget.py`): IMF-weighted 68th percentile of the leave-one-node-out
EEP-interpolation residual, 0.016-0.026 mag in age and 0.025-0.032 in Z at twice the native
steps; scaled to native as the square of the step, 0.005 and 0.008. Fixed before any recovery run.

**Multimodality.** Away from the dominant mode the per-star likelihood has local maxima in
(Z, log t): a chain from the prior centre settled 242 log-units below the truth's mode. `fit()`
starts chains from a global search by default (`start="search"`), so **R-hat certifies mixing
within the mode the search found, not the absence of other modes**.

**Oracles** (`tests/test_isochrone.py::TestUnbinnedLikelihood`), each seen red under its mutation:
Monte Carlo of the toy family (400 000 stars drawn in closed form, singles and binaries, three
shifts) -- 1/L dropped, IMF weights without the mass step, completeness sign flipped, q pieces
unnormalised, binaries at q = 1 only; invariance to the prior centre -- error kernel at `dm_mu`,
field box or completeness cut moved with `dm_mu`; the interpolated isochrone at a node is the file;
EEPs a node lacks carry no weight there; continuity across nodes.

**Retired.** `TestHessFrame` (its oracles were for the grid's frame), `_smooth2d` and its tests,
`_H_grid` / `_interp_H` / `_shift_histogram` and their tests. The strict xfail
`test_likelihood_does_not_depend_on_the_internal_reference_frame` moved the grid reference through
`_set_reference_frame`; with no grid it would pass by construction, so it is replaced by the
prior-centre invariance test. The strict xfail `test_nuts_recovers_an_injected_toy_cluster` is a
plain test again, tolerances unchanged. `M_met` / `M_loga` are accepted and ignored. Grid caches
from before are refused on load. `tools/prototypes/emulator/gradient_audit.py` reads an old
`H_grid` npz file directly; it is a prototype record and was left as is.

**Result against the pre-registered criterion (2026-09-24).**

| criterion | status | numbers |
|---|---|---|
| C2 reference invariance, NGC 6383 | **met** | ΔlogL = 0.0 exactly at the three points where the grid gave −10.45 / −10.59 / +4.49 (`isochrone_unbinned/refinv.json`) |
| toy injection-recovery (independent closed-form generator) | **bias met, gate not met** | medians met 0.01251, loga 6.535, dm 10.300, A_V 0.723 vs truth 0.0125, 6.55, 10.25, 0.7 (all inside tolerance); R-hat < 1.01, 0 divergences at 2 × 3000; ESS_bulk dm 335, A_V 304 (< 400); ~115 at 2 × 1000 |
| C1 NGC 6383 certificate, C3 batch A (16), C4 leave-one-node-out (6) | **not measured** | no fit finished: one binary synthetic and the NGC 6383 run each used > 12 CPU-hours without completing on a shared 8-core machine |

**Two more defects found on the way, one in the oracle.** (1) The toy family's metallicity term was a
pure additive shift, which some (dm, A_V) reproduces exactly: log L was 326.100 to the third decimal
along that line for met 0.0105-0.0145, so the toy recovery test could not pass for a correct
likelihood; the term is now mass-dependent. (2) Sampling cost was geometry (warmup from an identity
mass matrix spanning widths of 1e-5 and 1 in unconstrained space): seeding the inverse mass matrix
from the search's local sd cut warmup leapfrog steps 17×. A dense mass matrix did not help the
dm-A_V mixing (R-hat 1.029, ESS 114 at 2 × 1000).

**Open.** The dm-A_V ridge mixes at ESS/draw ≈ 0.05. The obvious next measurement is sampling in the
CMD shifts (dm + k_G A_V, k_c A_V), which the data constrain directly, instead of (dm, A_V). The toy
recovery test is a strict xfail again, with this reason. `IsochroneFitter` stays experimental.

---

## 2026-09-22 — isochrone NUTS: two grid bugs fixed, one likelihood defect left open

**Symptom.** The only 4 x 2000 NUTS run of the isochrone model on NGC 6383 (2026-06-11,
`idata_isochrone_nuts.nc`) gave R-hat 1.87 / 1.465 / 2.18 / 2.207 on loga / met / dm / A_V with
0 divergences. Reproduced with numpyro (blackjax is broken on pymc 6, see `pyproject.toml`), 2
chains: R-hat 1.19 / 1.26 / 2.08 / 1.98, ESS_bulk 2-8, tree depth saturated at 10, step size
1e-4. Starting every chain at the same point still gives R-hat 1.81 on dm, so it is not
multimodality.

**Cause 1 -- the grid's frame (not in the 2026-07-21 diagnosis).** `_hess_for_isochrone` binned
the isochrone in the **absolute** frame (dm = 0, A_V = 0) on the **apparent** observed window
(G 5.1-20.7), and `_shift_histogram` then moved it by the whole `dm + k_G A_V` (about 11.4 mag).
Only stars with G_abs inside the apparent window survived: at (Z 0.015, loga 6.55, dm 10.3,
A_V 1.24) the model had **zero** mass brighter than G = 17.0, where ~~137~~ **129 of the 254** members sit (137 was a mis-sum in the first version of this entry, commit `e79c42f`; the sidecar's `frame` stage gives 129).
Only `bg` and the prior walls could absorb them, which is exactly where the June trace sat: dm
9.54 (wall 9.5), A_V 0.58 (wall 0.5), bg 0.38 per bin against a HalfNormal(0.2) prior.

**Cause 2 -- the staircase (the 2026-07-21 diagnosis, `isochrone_sampler_fix.md`).** Nearest-node
caching left 189/199 identical adjacent met slices and 93/199 loga slices; d loglike / d met was
exactly zero at 283 of 300 random prior points, d / d loga at 133 of 300.

**Cause 3 -- an edge bug.** Histogram ranges are half-open and the upper edges are built from the
faintest and reddest members, so those two stars were dropped: 252 of 254 entered the likelihood.

**Fix.** The grid is binned in the apparent frame of a reference `(dm_mu, mean(Av_range))` on the
observed window padded by enough bins to cover the priors, `_shift_histogram` moves it by the
*offset* from the reference and crops; the faint edge of the window is the faintest observed star,
so the magnitude cut follows the sampled dm. The regular (met, loga) grid is filled by bilinear
interpolation between Hess diagrams at the true isochrone nodes. Upper edges are nudged by 1e-9 of
the range. `load_grid` refuses a cache written before this change (no `frame_ref` key) -- so
`data/40/hgrid_paper254.npz` and the P01 repo's `review_repo/isochrone_nuts_refit.py`, which
loads it, now fail on purpose -- and `build_model` refuses priors wider than the grid's padding.

**Ablation on NGC 6383** (`tools/validation/isochrone_nuts_convergence.py`, stage `ablation`,
sidecar `.json`; numpyro, 2 chains x 2000, seed 42, ESS is bulk; the old-frame variants still drop
the 2 edge stars, so they see 252):

| frame | grid | R-hat worst | ESS worst | divergences | tree depth |
|---|---|---|---|---|---|
| old | nearest node | 1.83 (dm) | 3 | 0 | 10 |
| old | node interpolation | 2.11 (bg) | 3 | 0 | 8.4-10 |
| old, every chain started at one point | nearest node | 1.58 (A_V) | 4 | 0 | 10 |
| **new** | nearest node | 1.019 (A_V) | 120 (met) | 0 | 5.3-7.3 |
| **new** | node interpolation | 1.0018 (loga) | 1159 (A_V) | 0 | 3.7-4.3 |

The frame is what turns a stuck sampler into a mixing one; the node interpolation is what gets it
through the 1.01 / 400 gate. With both, 254 stars and 4 chains: R-hat <= 1.0021, ESS_bulk >= 2523,
0 divergences, E-BFMI 0.77-0.93 -- **at the default grid reference only**: moving the reference
half a bin gives R-hat 1.03 (below), so this pass is not a convergence certificate for the model. (The same configurations run from throw-away scripts gave R-hat
2.08 and 1.0045 for the first and fourth rows: numpyro runs are not bit-reproducible here, the
verdicts are.)

**What is still wrong -- converged is not correct.** Shifting a precomputed histogram bilinearly is
not the histogram of shifted stars, and a mixture of two node Hess diagrams is not the Hess of an
intermediate isochrone. Measured:

- Moving the grid's internal reference by half a bin changes log L at fixed parameters by -10.5,
  -10.6 and +4.5 at three parameter points on NGC 6383 (stage `refinv`), and the 4-chain refit
  loses convergence (R-hat 1.03, ESS 152) and moves loga from 6.29 [6.22, 6.39] to 6.42 [6.12,
  6.51] (90 %).
- Injection-recovery on star-level synthetic clusters from MIST (independent generator; stage
  `recovery`, 16 runs, 2 chains x 1000 draws): the injected dm (10.45 with binaries, 10.47 singles
  only) is outside the 90 % interval in **16 of 16**; in the 14 runs whose dm chains mixed (the other two
  have R-hat 1.52 and 1.83 on dm) the median is 10.297-10.324 -- the reference is 10.30. With A_V injected off the reference (1.10,
  singles) the median is 1.248-1.250 in 5 of 6 -- the reference is 1.25; the sixth has R-hat 1.83.
  Met piles onto the Z nodes: 44.6 % (singles) and 45.7 % (binaries) of pooled samples lie within
  3e-4 of a node, against about 15 % for a flat posterior over the same range. Convergence is not
  robust on synthetic data either: 6 of the 16 runs have some R-hat > 1.01.
- The toy-family recovery test converges (R-hat < 1.01, ESS > 400, 0 divergences) to dm 10.0009,
  A_V 0.6003 and met 0.0151 -- the reference and a node -- against a truth of 10.25, 0.7, 0.0125.

So the NGC 6383 numbers from this model (loga 6.29) are not an age. The remaining fix is a
per-evaluation deposit of the shifted, EEP-interpolated isochrone points (or the unbinned mixture)
already specified in `isochrone_sampler_fix.md`; that is a redesign, not a patch, and is left open.

**Oracle.** A closed-form toy isochrone family (`tests/test_isochrone.py::TestHessFrame`): mass in
the window and its mean magnitude against the isochrone points moved by (dm, A_V) in closed form;
exact linearity of the grid between nodes; non-zero gradient in met and loga. Mutations, each seen
red: absolute frame (window mass 0.17-0.28 against 0.90-1.00), nearest node, no stale-cache guard,
no padding guard. The open defect is pinned by two `xfail(strict=True)` tests -- reference
invariance (13.5 log-units on the toy) and the slow toy recovery -- which turn red when it is fixed.

---

## 2026-09-22 — El paper NGC 6383 (aa52082-24) sale del repo del paquete

**Symptom.** `data/test/NGC6383/comments_paper/` (181 ficheros trackeados) y ocho
`tools/validation/ngc6383_*` vivían dentro de `erotica`, el repo de un paquete Python instalable,
junto al manuscrito A&A ya aceptado y su correspondencia con el referí. Un paquete publicado en
PyPI no necesita cargar el LaTeX ni las cinco rondas de revisión de un paper concreto, y un
manuscrito público no necesita el historial completo de un paquete en desarrollo.

**Cause.** El paper se escribió y revisó dentro del mismo árbol que el paquete porque ahí estaban
los datos y los scripts de análisis; nunca se separó tras la aceptación (`aa52082-24`, 2026-09).

**Fix.** Extraído con historia filtrada (`git filter-repo`, sobre un clon, sin tocar la historia de
`erotica`) al repo público `github.com/notluquis/paper-ngc6383-aa52082-24`, etiquetando el commit de
partida acá como `p01-pre-extraction`. En `erotica`: `git rm -r` de `comments_paper/` (181
ficheros) y de los ocho `tools/validation/ngc6383_*`, y de `.github/workflows/manuscript.yml` (CI
que sólo verificaba ese manuscrito). Se dejó una lápida
(`data/test/NGC6383/comments_paper/README.md`) apuntando al repo nuevo. `tools/manuscript_gate.py`
**no se movió**: el repo nuevo lo vendoriza tal cual, con commit + sha256 declarados en su propio
`tools/VENDORED.toml`, porque un submódulo habría arrastrado ~306 MB de historia sin filtrar.

Lo que quedó en disco sin tocar, por ser ignorado/no trackeado y seguir siendo leído en tiempo de
ejecución por scripts de `erotica` (`tools/validation/*.py`, `tools/probes/*.py`): `_legacy/`,
`radius_robustness/generated/`, `clustering_audit/generated/`, `6383_old_paper/`, los `.zip` de
`submission_package/`, y `review_repo/idata_king_cone70_modpriors.nc` (vía el patrón `*.nc` del
`.gitignore`). Tres lecturas en tiempo de ejecución sí quedaron rotas y no se tocaron, a propósito
(no es la extracción la que debe repararlas): `tools/validation/parallax_clip_selection_function.py`
y `tools/prototypes/rederive_kalari_ctts.py` leían `cds_final/ngc6383_members.ecsv`, que estaba
trackeado y se fue con el resto; `tools/probes/provenance_is_wired.py` recorre
`comments_paper/review_repo/`, que también se fue entero.

**Oracle.** El repo nuevo pasó su propio CI (`Manuscript`) en verde en su primer push. Acá,
`python3 -m pytest tests/ -q` no debe mencionar NGC 6383, `comments_paper` ni `manuscript_gate`
como causa de fallo — medido antes de la extracción: `tests/` tenía cero fixtures bajo
`comments_paper/`, `erotica/` sólo lo citaba en docstrings, y `MANIFEST.in` ya excluía `data/`
del sdist. Registrado internamente en el hub de investigación.

**Número que se movió.** 181 + 8 + 1 = 190 ficheros trackeados salieron de `erotica` en este commit.
El repo nuevo declara `sha256 = 61bed38c1767942b142e6b031039dafad9933559967222919d76fe813c087dbb`
para su copia vendorizada de `tools/manuscript_gate.py`, igual al `shasum -a 256` de la copia que
se queda acá.

---

## 2026-08-26 — La rama Gamma-sobre-`r_med_geo` queda retirada, no borrada

**Symptom.** `distance_model` sin `distance_lo_column`/`distance_hi_column` ajusta una `Gamma` a los
estimadores **puntuales** de Bailer-Jones, que son cuantiles de una posterior. Doble-cuenta su prior
galáctico **y** descarta las incertidumbres por estrella, y no decía nada al hacerlo.

**Cause.** Era la rama por defecto de la firma, y el orquestador la usaba hasta el 2026-08-02.

**Fix.** Un `UserWarning` que nombra **la salida**, no sólo el defecto: pasa las cotas de
Bailer-Jones para la rama marginalizada, o mejor `fit_parallax_model(..., zero_point=True)`, que
trabaja en espacio de paralaje y no toca el prior de Bailer-Jones. **No se borra**: el
`1.11 ± 0.06 kpc` de P01 salió de aquí y tiene que seguir reproducible — mismo trato que
`RDP_bayesian` para los radios.

**Oracle.** `test_distance_model_sin_errores_avisa_de_su_defecto`, mutado en **las dos**
direcciones: quitar el aviso (la rama vuelve a ser silenciosa) y ponerlo también en la rama buena
(falso positivo). Corta `_require_pymc` a propósito, así que es determinista con o sin el extra
`bayes` y no muestrea nada.

**Numbers.** Ninguno se mueve. Los que justifican el aviso están medidos: el **77.5 %** de la
varianza que esa rama devuelve como `std_r` es error de catálogo y no profundidad, y
`nanstd(r_med_geo)` reproduce ese `std_r` — o sea devuelve la dispersión muestral del catálogo.

**What this completes.** La otra mitad de esto —modelar en espacio de paralaje con `sigma_varpi` por
estrella y el cero residual como nuisance— **ya se había enviado el 2026-08-02**: el orquestador pasa
las cotas y `zero_point=True` por defecto desde entonces. Lo que faltaba era retirar la ruta vieja, y
retirarla no es borrarla.


## 2026-08-26 — Las dos cifras que el paquete calculaba y no devolvía

**Symptom.** `DistanceFitResult` no tenía campo de moda y `ParallaxFitResult` no reportaba ninguna
distancia. Las dos cifras que un paper cita —*«the mode sampled distance is 1.11 ± 0.06 kpc»*— se
derivaban **fuera** del paquete, en un análisis que nada del repositorio podía re-correr. La única
moda que el paquete tenía era una por KDE, dentro de `diagnose_distance_comparison`, que es un
diagnóstico de comparación y no la vía de reporte.

**Cause.** Los modelos se escribieron para *ajustar*, y la cifra publicable se sacó a mano una vez.
Nadie volvió a preguntar de dónde salía.

**Fix.** `DistanceFitResult.mode_r` y `ParallaxFitResult.distance_mean` / `.distance_std`.

**Oracle.** Dos tests, mutados los dos. `mode_r` se afirma contra la **forma cerrada**, no contra un
número guardado, y contra la propiedad que el KDE no tiene: no depende del tamaño de la muestra.
`distance_std` se afirma por **relación** —`zero_point=True` ensancha y no mueve el centro, y la
anchura crece en cuadratura con el suelo— porque la relación es lo que el nuisance promete.

**Numbers that moved.** Ninguno: los campos reproducen lo ya publicado. Sobre el ajuste de NGC 6383,
`mode_r` da **1.1133** (el paper imprime 1.11) y la rama error-aware **1.1099** con `std_r` 0.0331.
`distance_mean` da **1.10574 ± 0.01394 kpc**, y el presupuesto analítico previo daba 0.01354.

**Why it matters, and it is not cosmetic.** El modo por KDE se aleja del analítico
**0.0152 / 0.0049 / 0.0045 kpc** con 8k / 100k / 2M extracciones — o sea **20 a 70×** la diferencia
entre los dos priores que la sección de métodos discute. El último dígito impreso lo decidía el
estimador y no el modelo. Y del lado de la incertidumbre: el suelo del cero residual (10.3 µas,
Maíz Apellániz et al. 2021) es el **86.5 %** de la varianza de la media, así que el camino ingenuo
—el error estándar a secas— se queda **2.7× corto**.

⚠ **Lo que esto NO cambia.** Ninguna cifra publicada se mueve, y `distance_std` **no** es la anchura
que el paper imprime como `± 0.06`: ésa es la dispersión de la población, que mide otra cosa y cuya
interpretación está registrada aparte. Retirar el ajuste Gamma-sobre-`r_med_geo` sigue siendo una
decisión abierta.


## 2026-07-27 — `R_0` was inconsistent inside a single chain

**Symptom.** `analysis/dynamics.py` carried **two different values of the solar galactocentric
distance**: `8.125 kpc` in `calculate_galactic_mass`, and `8.3 kpc` in
`calculate_galactocentric_distance` and `calculate_hill_radius`. All three feed the *same*
Hill-radius computation, so a single call mixed two Galactic geometries.

**Cause.** Independently written defaults, never cross-checked; no test compared them.

**Fix.** One module constant, `dynamics.SOLAR_RADIUS` (`erotica/analysis/dynamics.py:25`), used as
the default in all three. The **value was not changed** — 8.125 kpc, the value already in
`calculate_galactic_mass` — so this commit is a pure de-duplication, not a re-calibration.

```{warning}
**The adopted 8.125 kpc does not correspond to any verified published measurement** `[I]`.
Its provenance in this codebase is unknown — it predates the current history and no source is cited.
The best abstract-verified modern value is **R_0 = 8178 ± 13(stat) ± 22(sys) pc**, i.e.
**8.178 kpc**, from GRAVITY Collaboration 2019, *"A geometric distance measurement to the Galactic
center black hole with 0.3% uncertainty"*, A&A 625, L10, `2019A&A...625L..10G`,
doi:10.1051/0004-6361/201935656 `[S — quoted from the abstract]`.

Adopting 8.178 kpc is a **science decision, not a bug fix**: it moves every galactocentric and
Hill-radius number by a further ~0.6%. **Deferred to an explicit call by the author.**

⚠️ Two citations that appear in earlier drafts of this note were wrong and are recorded here so
they are not repeated: `2018A&A...615L..15G` is the *gravitational-redshift* paper (its abstract
reports f = 0.90 ± 0.09, not R_0), and `2021A&A...647A..59G` is *"Improved GRAVITY astrometric
accuracy from modeling optical aberrations"* — **not** an R_0 determination, though it does state it
resolves earlier systematic discrepancies in R_0.
```

**Oracle.** Not a golden number — the law of cosines has closed forms the test checks exactly:
at `l=0, b=0` it collapses to `R_gc = |R_0 − d|`; at `l=180, b=0` to `R_gc = R_0 + d`.
See `tests/test_dynamics.py::test_galactocentric_distance_matches_closed_form_toward_centre`.

**Numbers that moved.** Any quantity computed through the `8.3 kpc` path shifts by the R_0 change
(≈2%): galactocentric distance, and the Hill radius through it. `calculate_galactic_mass` with the
default `legacy_power_law` model does **not** use `solar_radius` at all, so enclosed-mass numbers
are unaffected unless `model='solar_scaled'` was used. **A re-derivation against
`data/test/NGC6383/` is required before these appear in print.**

---

## 2026-07-27 — `solar_radius` was silently dropped on one branch

**Symptom.** `calculate_hill_radius(center=..., solar_radius=X)` ignored `X`. The sibling branch,
`calculate_hill_radius(distance, l, b, solar_radius=X)`, honoured it. Same call, same keyword, two
behaviours depending on which optional argument the caller used.

**Cause.** The `center` branch called `calculate_galactocentric_distance(...)` without forwarding
`solar_radius`, so it silently fell back to the default.

**Fix.** Forward the keyword on both branches.

**Oracle.** `test_solar_radius_override_is_honoured_on_every_path` passes a deliberately extreme
`R_0 = 4 kpc` and asserts the result *changes* on **both** routes. A test that only checked the
result was finite would have passed throughout the bug's lifetime.

---

## 2026-07-27 — the default NUTS backend was broken, and no test could have caught it

**Symptom.** Every Bayesian entry point failed on a real call:

```
TypeError: build_kernel.<locals>.kernel() got an unexpected keyword argument 'progress_bar'
```

`SamplingConfig.nuts_sampler` defaulted to `"blackjax"`, which is incompatible with the installed
blackjax 1.6.2 / pymc 6.1.0. **So `pip install -e ".[bayes]"` produced a package whose every
Bayesian model raised on first use.** Three entry points carried the default: `inference.py:24`,
`_isochrone.py:950`, `analyzer.py:353`.

**Why it went unnoticed — the deeper finding.** *No test in the suite had ever sampled a PyMC model.*
`tests/test_inference.py` monkeypatched the sampler away; `tests/test_structure.py` fed a `_FakeVar`
trace and never called `RDP_bayesian`; and CI installed `.[dev]`, not `[bayes]`. The Bayesian paths
that produce every published number were entirely unexercised. A JOSS reviewer installs and runs.

**Fix.** Default to `"pymc"` — PyMC's built-in NUTS, always present when the extra is installed.
`blackjax` and `numpyro` remain available opt-in for speed. Verified working: recovers
`mu = 0.8948 ± 0.0027` against an injected truth of 0.90.

**Oracle.** Injected truth, not a golden number — synthetic parallaxes drawn from a known
`(mu, sigma)` must be recovered, plus the convergence floor of Vehtari et al.
(2021): **R-hat < 1.01, bulk-ESS > 400, zero divergences**. See
`tests/test_inference.py::test_fit_parallax_model_recovers_injected_truth`.

**Also fixed in the same pass:** CI gained a `test-bayes` job that installs `.[dev,bayes]` and
**asserts the extra actually imported**, so these tests execute rather than silently skipping.
It is a separate job because pymc>=6 requires Python >=3.12 while the matrix still covers 3.11.

```{note}
`arviz >= 1` returns a **display-formatted** summary frame — `r_hat` and `ess_bulk` arrive as
strings, so `summary["r_hat"].max() < 1.01` raises `TypeError: '<' not supported between instances
of 'str' and 'float'`. Coerce with `pd.to_numeric(..., errors="coerce")` first.
```

---

## 2026-07-27 — a mutation audit falsified "every test has an independent oracle"

**39 mutations applied to the shipping source, one at a time; 21 caught, 18 survived. A 46%
survival rate.** The claim made repeatedly in this log — that each new test has an oracle
independent of the code under test and can fail for the reason it was written — **does not hold.**

Three failure modes, and the third is the worst.

**1. Ratio-only oracles leave prefactors free.** Every test of `tidal_radius_prior` checks a *ratio*
(`r_J ∝ M^(1/3)`, or `doubled/base`), so the prefactor cancels. Changing `(M / 2M_G)^(1/3)` to
`(M / 3M_G)^(1/3)` — a **14.5% shift in the Jacobi radius**, the physical boundary the entire `R_t`
argument rests on — passed the suite. The only absolute assertions on it were `isfinite` and `> 0`.

**2. Self-widening tolerances.** `assert abs(estimate - truth) < N * posterior_std` **cannot fail for
the reason it was written**: a mutation that destroys the constraint inflates `posterior_std`, and
with it the tolerance meant to catch the mutation. Measured on the parallax test: the unmutated fit
gave `sigma = 0.00933 ± 0.00510`, so the window was **±0.0204 on a 0.010 quantity** — twice the value
being measured, before any mutation. This pattern was used throughout `test_inference.py` and in
`test_structure.py`.

**3. Tests that reimplement rather than exercise.** `test_priors_do_not_depend_on_the_data` and
`test_prior_predictive_covers_the_plausible_range` rebuilt the prior block **inline with their own
`pm.Model()`** instead of calling `_king_model`. They tested a copy. Putting `sigma=np.std(r)` back
into the shipping model — **the exact "data used twice" defect the P01 referee raised** — left the
suite green.

### What was repaired, each verified by re-applying the mutation

| repair | mutation it now catches |
|---|---|
| prior tests call `_king_model` / the real function | `R_c` prior `sigma=np.std(r)` |
| absolute tolerances replace `< N·std`, plus a bound on the posterior width itself | `sqrt(σ² + e_i)` — the dropped square |
| the parallax fixture's per-star errors scaled down 5× | as above; see the note below |
| `zero_point_scale` asserted as a **literal**, not read from the dataclass the model reads | hardcoding 8 µas in the model |
| absolute Jacobi check against the closed form | prefactor `2 → 3` |
| `posterior_summary` tested on a **lognormal**, not `np.arange` | reporting the mean as the median; swapping `minus`/`plus` |
| `cos(b)` tested at `b = 0, ±15, 45, −30°` | deleting `cos(b)` from all three sites |

```{admonition} The fixture change matters more than the tolerance change
:class: important
Three mutations survived even after the tolerances were made absolute, and measuring why was the
real finding: **the test data sat in a regime where the parameter is not identifiable.** With
per-star errors ≫ the intrinsic spread, `sigma_parallax` is barely constrained (posterior std half
its own value), and dropping the square moved the estimate by *less than a tenth of its uncertainty*
— in fact **toward** the truth. No tolerance can separate that.

Scaling the fixture's errors down 5× so they are comparable to the injected spread changed the
recovered value from `0.00933 ± 0.00510` to `0.00981 ± 0.00084` — a **6× tighter posterior**, 2%
accuracy — and the mutation is now caught. *A recovery test is only a test where the parameter is
recoverable.*
```

```{warning}
**Known gap, deliberately left open.** The off-diagonal of the per-star proper-motion covariance is
**not tested**: the fixture draws `e_ra` and `e_dec` from the same scale, so `ρ·e_ra·e_dec` and
`ρ·e_ra·e_ra` are numerically indistinguishable. Setting `e_dec = 3·e_ra` makes it testable, but in
that regime the fit stops recovering the intrinsic correlation — it returns **+0.37 for an injected
0.0**, with `sigma_Dec` 30% low. Whether that is an identifiability limit or a modelling error is
**unresolved**; a longer investigation timed out.

Shipping a test tuned until it passed in a regime that is not understood would repeat exactly the
failure this audit exposed, so the gap is recorded instead as an open item in the
project's thread queue.
```

**Still outstanding**, listed so they are not mistaken for fixed: `distance_model` still survives
`σ = (hi − lo)` instead of `(hi − lo)/2`; `king_unbinned`/`eff_unbinned` still survive
`nanmedian → nanmean`; `compare_radial_profiles` has **no behavioural coverage under
`-m "not slow"`**, so model selection can invert silently; `photometry.add_photometric_errors` has
none anywhere.

**Suite 390 → 397.** The mutation harness itself was validated with a positive control before use,
and the working tree was verified clean afterwards.

---

## 2026-07-27 — two dispatch bugs in `dynamics.py`, and posteriors now reach it

Found while wiring posterior propagation (plan step 3). Both fail on **scalars** too, so
neither is an array-broadcasting issue — they were simply never called.

**Bug 1 — the keyword Galactic call form raised.** `calculate_galactocentric_distance` supports five
call forms. The guard choosing the equatorial branch fired on `distance is not None` **alone**, so

```python
calculate_galactocentric_distance(distance=d, l=..., b=...)
```

— the Galactic form the docstring advertises — fell into the *equatorial* branch with `ra=None` and
raised inside `SkyCoord`. Only the positional `(distance, l, b)` form ever reached the Galactic
code. The existing test even documented this as intended: *"NB: passing distance=/l=/b= as keywords
routes to the equatorial branch instead"*. **That comment was a bug being recorded as behaviour.**

The fix has to discriminate all five forms, because a naive "equatorial requires ra/dec" guard breaks
`calculate_hill_radius(center=...)`, which passes `(ra, dec)` positionally *with* a keyword
`distance`. Caught by the existing `solar_radius` test — which is exactly what it was written for.

**Bug 2 — `tidal_radius_prior` was broken on its default path.**
`calculate_galactic_mass` returns a bare `Quantity` when no error is supplied and a `(mass, err)`
tuple when one is. `tidal_radius_prior` unpacked two values unconditionally, so with the **default**
`galactocentric_distance_err=None` the call raised `ValueError: too many values to unpack` (arrays)
or `TypeError: 'Quantity' object ... is not iterable` (scalars).

```{note}
**Corrected 2026-07-27 after an audit.** This entry originally said the bug was "in two places",
because `calculate_hill_radius` contains the identical unconditional unpack and both were patched
together. The audit established that **only `tidal_radius_prior`'s was reachable** —
`calculate_hill_radius` always supplies a non-`None` error on the path that reaches it, so its copy
never raised. The fix to both is still correct (the second is defensive), but the claim that two
functions were broken was an overstatement.
```

```{warning}
`tidal_radius_prior` is the function PART J recommends for the King `R_t` prior — the physical
Jacobi-radius prior that the whole `R_t` argument now rests on. It was unusable as documented. The
Jacobi-prior fits reported in `king_model_validity.md` avoided it only because the Hunt & Reffert
value was passed as a literal, and are unaffected.
```

**Oracles.** All five call forms are pinned and the three equatorial spellings must agree exactly;
equatorial and Galactic must agree for the *same* sky position (converted, not a rounded `l`/`b`);
`r_J ∝ M^(1/3)`, so 8× the mass must double the radius, to `rel=1e-6`.

**Posterior propagation (plan step 3).** The dynamics functions turned out to be array-safe already,
so what was missing was a tested path and a way to report the result. `dynamics.posterior_summary`
reduces a sample of a derived quantity to median plus an equal-tailed credible interval, preserving
units, without pretending the distribution is Gaussian. A test pushes 500 posterior draws of mass,
distance, half-mass radius and velocity dispersion through the galactocentric distance, Jacobi
radius, crossing time and relaxation time, and asserts each comes out with the right shape **and a
non-zero spread** — a scalar answer means the uncertainty was silently dropped.

**Photometry coverage.** `photometry.py` produces the cluster mass, the mass sets the Jacobi radius,
and the Jacobi radius is the axis the `R_t` argument turns on — so a wrong mass moves a physical
boundary, not a table entry. New `tests/test_photometry.py` checks the mass–luminosity chain against
closed forms (distance modulus vanishing at 10 pc; a factor 100 in luminosity per 5 mag; the `M^3.5`
inversion), isochrone mass assignment against a synthetic track where stars placed on the track must
get their own mass back, and the mass → Jacobi radius link against the analytic cube-root scaling.

**Coverage:** `dynamics.py` 53% → **68%**, `photometry.py` 41% → **50%**, `units.py` 55% → **81%**;
total 59% → 62%. Suite 363 → **386**.

---

## 2026-07-27 — a residual parallax zero-point, as a nuisance parameter

**Why.** Gaia's published parallax zero-point correction is, in its own authors' words, *"not
perfect"*, and its use is *"at the researcher's discretion"* (Lindegren et al. 2021,
`2021A&A...649A...4L`). The residual is **spatially correlated on the scale of a cluster**, so every
member carries essentially the *same* leftover offset — which no amount of averaging removes.
Maíz Apellániz, Pantaleoni González & Barbá (2021, A&A 649, A13, `2021A&A...649A..13M`) estimate
the angular covariance at zero separation at 106 µas², *"yielding a minimum (systematic) uncertainty
for EDR3 parallaxes of **10.3 µas** for individual stars or compact stellar clusters"* — quoted from
their abstract.

```{warning}
An earlier version of this entry attributed that number to Vasiliev & Baumgardt (2021,
`2021MNRAS.505.5978V`). **That was wrong.** Both bibcodes appear in the same reference list
and the figure was attached to the wrong one, then propagated into a shipped docstring. Caught by
an independent audit, not by review. The lesson is the one already in this log: a number taken from
a summary must be round-tripped to the source abstract before it enters code.
```
Riess et al. measure a residual `zp = −3 ± 4 µas` in open clusters.

**Fix.** `fit_parallax_model(zero_point=True)` adds one nuisance offset shared by every member,
prior width `ParallaxPriors.zero_point_scale = 0.0103 mas`. It is **exactly degenerate with
`mu_parallax`** for a single cluster, and that is the point: the degeneracy propagates the correlated
systematic into the reported uncertainty instead of leaving it out. PART J notes that a full
covariance matrix buys only ~30% over this, which is why one nuisance parameter is the right call.

**Oracle.** Quadrature: enabling it must widen `mu_parallax` to `hypot(sd, floor)`, must not move the
mean, and must leave the intrinsic depth alone. All three are asserted.

**On the 321 published NGC 6383 members:**

| | `mu_parallax` (mas) | distance |
|---|---|---|
| per-star errors only | 0.9025 ± **0.0035** | 1.1080 ± 0.0043 kpc |
| plus ZP nuisance | 0.9023 ± **0.0109** | 1.1083 ± 0.0135 kpc |

`0.0109 = hypot(0.0035, 0.0103)` exactly. **The uncertainty on the mean parallax triples**, and the
mean itself does not move.

```{admonition} The general point, which outlives this cluster
:class: important
With 321 members the **statistical** error on the mean parallax (3.5 µas) is **smaller than Gaia's
correlated systematic floor** (10.3 µas). Past a few hundred stars, adding members no longer buys
precision on a cluster's mean parallax — the systematic has taken over. Any paper quoting a
statistical-only error on a cluster mean parallax is overstating its precision, and the more members
it has, the worse the overstatement.
```

**No correction to P01.** The paper quotes **1.11 ± 0.06 kpc**, which is more conservative than even
the ZP-inflated interval here (±0.014 kpc). Nothing moves.

---

## 2026-07-27 — the fourth model: `velocity_model` had all three defects too

**I said the `inference.py` sweep was complete after parallax, proper motion and distance. It was
not** — `velocity_model` was missed, and it carried the same three defects, one of them flagged
explicitly in the project's methodology audit as a ten-minute fix.

```python
mu_v = pm.Normal("mu_v", mu=float(np.nanmean(velocity_values)), sigma=10)  # data-derived
std_v = pm.Uniform("std_v", lower=0, upper=40)  # ~80x too wide
pm.Normal("observed_velocity", mu=mu_v, sigma=std_v, observed=velocity_values)  # no errors
```

**`Uniform(0, 40)` km/s is roughly 80× too wide** for a quantity that sits near 0.3–1 km/s in open
clusters. In the low-dispersion regime that leaves the posterior prior-dominated rather than
data-dominated — the parameter reports the prior's shape, not the cluster's.

**Fix.** `VelocityPriors` with fixed constants (`HalfNormal(sigma=2)` on the dispersion, zero-centred
`Normal(sigma=50)` on the mean), plus optional per-star velocity errors entering as
`sqrt(sigma_int² + e_i²)` — the same treatment the other three models now get.

**Oracles.** Injected internal dispersion 0.4 km/s against per-star errors of 0.8–3.0 km/s: the
error-aware fit recovers it, the naive one reports at least twice as much. And a prior-predictive
check that fails for the *reason it was written* — the new prior must put **>60% of its mass below
2 km/s** while still reaching 5 km/s in its tail, where `Uniform(0, 40)` put under 10% below 2 km/s.

**Lesson recorded rather than quietly fixed:** "the sweep is complete" was asserted after auditing
three of four models. The count came from the models I had already opened, not from the module. A
sweep is over the module, not over the parts of it already in view.

---

## 2026-07-27 — Bailer-Jones distance uncertainties enter the distance model

**Symptom.** `distance_model` built `prior_mu_r` from `nanmean([nanmean(1/parallax), nanmean(distances)])`
**of the data being fit**, centred a `Uniform(0.5x, 1.5x)` on it, put
`HalfNormal(sigma=nanstd(distances))` on the spread, and then fitted
`Gamma("r", observed=distances)` — treating Bailer-Jones geometric distances as **exact**. The data
used twice, twice over, plus a likelihood that discards the catalogue's own uncertainties.

**Fix.** `DistancePriors` (fixed constants) and, given `r_lo_geo`/`r_hi_geo`, a genuine hierarchy:

$$r^{\mathrm{true}}_i \sim \mathrm{Gamma}(\mu_r, \sigma_r), \qquad
  r^{\mathrm{obs}}_i \sim \mathcal{N}(r^{\mathrm{true}}_i, \sigma_i), \qquad
  \sigma_i = (r_{\mathrm{hi}} - r_{\mathrm{lo}})/2 .$$

> **Superseded 2026-08-24.** This is the hierarchy as it shipped, and it is what produced the
> `std_r = 0.0234 ± 0.0106` in the table below. Sampling those latents was a *centred*
> parameterisation and it funnelled; the population is now `\mathcal{N}` and the latents are
> integrated out in closed form. The old formula is left standing because the entry below it only
> makes sense against it.


**Numbers** (injected depth 20 pc; Bailer-Jones fractional errors 4–14%, median σ = 104 pc):

| | `mu_r` | `std_r` | implied depth | vs truth |
|---|---|---|---|---|
| truth | 1.110 kpc | 0.020 kpc | 20 pc | — |
| naive | 1.1144 ± 0.0077 | 0.1110 ± 0.0054 | 111 pc | **5.6×** |
| error-aware | 1.1156 ± 0.0068 | **0.0234 ± 0.0106** | **23 pc** | 1.2× |

The naive `std_r` is not merely wrong, it is **the median catalogue uncertainty** (111 vs 104 pc):
the parameter named "cluster depth" was reporting Bailer-Jones' error bars almost exactly. The mean
distance is unaffected in both.

`parallax_column` is retained for API compatibility and is no longer read.

**This closes three of the four models** — parallax, proper motion and distance now carry per-star
measurement uncertainty and scale-free priors, having all conflated measurement scatter with
intrinsic cluster spread in the same way. `velocity_model` was missed at the time; see the entry
above.

---

## 2026-07-27 — per-star proper-motion covariance enters the likelihood

**Symptom.** `proper_motion_2d_gaussian` centred `mu_RA`/`mu_Dec` on `nanmedian` **of the data**,
scaled every width by `nanstd` **of the data**, and ignored the per-star proper-motion covariance
entirely — even though `core/_error_aware.py` already builds the full correlated Gaia covariance.
The fitted `sigma_RA`/`sigma_Dec` were therefore the cluster dispersion *plus* Gaia's measurement
scatter, which for an open cluster is usually the larger term. Any virial mass or crossing time
derived from them is inflated.

**Fix.** Each star gets its own total covariance `Σ_i = Σ_int + C_i`, where `C_i` carries
`pmra_error`, `pmdec_error` and `pmra_pmdec_corr`, broadcast to `(n, 2, 2)` inside a single
`MvNormal`. Plus `ProperMotionPriors`, fixed constants.

**Numbers** (injected intrinsic dispersion 0.05 mas/yr; per-star errors drawn from Gaia-like
magnitude quartiles, median 0.12 mas/yr; **injected intrinsic correlation zero**, with 0.4
correlation present only in the measurement errors):

| | `mu_RA` | `sigma_RA` | `sigma_Dec` | `corr` |
|---|---|---|---|---|
| truth | −1.350 | **0.050** | 0.050 | **0.0** |
| naive | −1.360 | 0.2392 | 0.2201 | **+0.374** |
| covariance-aware | −1.348 | **0.0471** | **0.0581** | **−0.012** |

The naive fit inflates the dispersion ~4.8× **and reports the measurement-error correlation of 0.4
as an intrinsic kinematic correlation of the cluster**. That second failure is the more insidious of
the two: a spurious velocity-ellipse orientation is the kind of thing that gets interpreted
physically. The test asserts both.

```{note}
`corr` is sampled as `tanh(z)` with `z ~ Normal(0, 1)`, not `Uniform(-1, 1)`. At `|corr| = 1` the
covariance is singular and a hard uniform boundary lets NUTS propose arbitrarily close to it; with a
per-star covariance added, the Cholesky then fails. `tanh` keeps `|corr| < 1` strictly and is smooth.

Separately, the batched `(n, 2, 2)` covariance kills PyMC's multiprocess workers with `EOFError` on
this machine, so these fits run with `cores=1`. Sequential is ~70× slower per chain here and is the
correct trade.
```

---

## 2026-07-27 — per-star parallax errors now enter the likelihood

**Symptom.** `fit_parallax_model` fitted `Normal(mu, sigma, observed=parallax)` — every star treated
as measured **exactly**. Gaia supplies `e_parallax` per star and it was ignored, so the fitted
`sigma_parallax` absorbed measurement scatter as well as real cluster depth. For a Gaia sample the
measurement term is usually the larger of the two, which means the parameter named "cluster parallax
spread" was mostly reporting the error bars.

The default priors had the same defect as the King fit: `Uniform(0.5x, 1.5x)` centred on
`nanmean(parallax)` **of the data being fit**, and `HalfNormal(sigma=nanstd(parallax))`.

**Fix, one pass** (likelihood and priors together, for the reason given in the King entry):

$$\varpi_i \sim \mathcal{N}\!\left(\mu_\varpi,\ \sqrt{\sigma_{\mathrm{int}}^2 + \sigma_{\varpi,i}^2}\right)$$

via `parallax_error_column=`, plus `ParallaxPriors` holding fixed constants. `prior_distance=`
remains the informative path and is **not** data reuse — it comes from outside the sample.

**Oracle — an injected intrinsic spread deliberately much smaller than the measurement errors**,
which is the regime every Gaia open cluster is in. Per-star errors are drawn from the *real* median
`e_Plx` per `Gmag` quartile of the published member table (0.027, 0.065, 0.123, 0.293 mas), so the
error distribution is the observed one:

| model | `mu_plx` (truth 0.9000) | `sigma_plx` (truth 0.0100) |
|---|---|---|
| naive | 0.9151 ± 0.0072 | 0.1419 ± 0.0050 — **14.2× truth** |
| error-aware | **0.9036 ± 0.0026** | **0.0093 ± 0.0051** — 0.9× truth |

The naive fit misses the mean by 2σ as well; the bias is not confined to the width. The test
asserts both that the error-aware fit recovers truth **and** that the naive one is at least 5×
high — it cannot pass on a stopped clock.

**On the real published members** (N = 321, median `e_Plx` = 0.098 mas):

| model | `mu_plx` | distance | `sigma_plx` | implied depth |
|---|---|---|---|---|
| naive | 0.8986 ± 0.0032 | 1.113 kpc | 0.0568 mas | 70 pc |
| error-aware | 0.9025 ± 0.0034 | **1.108 kpc** | **0.0238 mas** | **29 pc** |

```{note}
**The distance does not move** — 1.108 vs 1.113 kpc, both well inside the published
1.11 ± 0.06 kpc. **No correction to P01 is implied.**

And P01 does not walk into the naive trap: it quotes the parallax dispersion from the subsample with
fractional parallax error below 0.1. That is a legitimate mitigation. It is also **partial and
expensive**: that subsample is **150 of 321 members**, so 53% of the data is discarded, and its
observed sd (0.0466 mas) still contains measurement scatter — roughly twice the 0.0238 mas the
error-aware model attributes to the cluster itself. Modelling the errors reaches the same goal using
**all** the members.

Even 0.0238 mas is a ~29 pc depth against a fitted `R_t` of 17.4 pc, so residual measurement error
plausibly still dominates. This should be read as an upper bound on the depth, not a measurement of
it.
```

**Both siblings are now fixed too** — see the proper-motion and distance entries above.

---

## 2026-07-27 — delta report: unbinned vs the published King numbers

**Measured against `data/test/NGC6383/`** with `tools/validation/king_unbinned_delta.py`
(4 chains, 2000 draws, seed 20260727; every fit R-hat ≤ 1.000, bulk-ESS ≥ 1910, **zero divergences**).

| quantity | published (binned, equal-count) | unbinned, same sample | shift |
|---|---|---|---|
| `R_c` (adopted, 40′ sample) | 1.96 (+0.19 −0.16)′ | **1.530 ± 0.262′** | −21.9%, **1.3σ combined** |
| `R_c` (70′ sample, *not adopted*) | 1.384 ± 0.039′ | 1.324 ± 0.209′ | −4.4%, well inside 1σ |
| `R_t` (adopted, 70′ sample) | 54 (+7 −11)′ | 80.2′, **SD 7113′** | unidentified from above |
| `R_t` (40′ sample) | 40 (+16 −17)′ | 107.5′, **SD 3190′** | unidentified from above |
| `b` (70′) | 0.020 | 0.024 | +20% |

**On `R_t`, this confirms and sharpens what P01 already says — it does not contradict it.** The
manuscript states plainly that "the upper bound 1.5·T_max = 63.7 arcmin **truncates the R_t
posterior of every fit**", that all quoted intervals "remain conditional on this physically motivated
prior", and that under a relaxed bound "the upper tail [is] still limited by the prior support rather
than turned over by the data" (§ structural, and Appendix D). `T_max` is **not** an arbitrary
coefficient: it is the larger of the Hill radius and the gravitational bound radius.

What the unbinned fit adds is the **magnitude**. With a scale-free half-Cauchy in place of the
truncating uniform, the `R_t` posterior SD is ~3200–7100 arcmin. The data do not merely fail to turn
the tail over — they supply **essentially no upper constraint at all**, and the reported `+7/−11`
is a property of the prior support, exactly as the paper says. The paper's own reading of `R_t` as
"a model-dependent scale rather than an independently measured physical boundary" is, if anything,
**understated**.

**On `R_c`, the shift is real but not significant.** 1.53 ± 0.26 against 1.96 (+0.19 −0.16) differs
by 0.43′; with both uncertainties combined that is **1.3σ**. Reported because it is the kind of
thing a referee re-deriving the fit would notice, not because it changes a conclusion.

```{admonition} The limit on all of the above — read before quoting any of it
:class: warning
**The unbinned likelihood is not validly applicable to the samples the paper fitted.** Its
normalisation `Λ = ∫ λ dA` is taken over the selection footprint, and `king_unbinned` assumes that
footprint is the complete disc of radius `field_radius`. The published fits run on
`paperfaithful_reference_p06.ecsv` — **p > 0.6 member lists**, where the footprint is whatever the
membership selection carved out, which is emphatically not a uniform disc.

So the deltas above are **indicative, not authoritative**. They answer "what happens if you apply
the correct likelihood to the sample as fitted", and part of the answer is "the sample is the wrong
shape for it". The paper independently reaches the same conclusion from the other direction: "the
background of this membership-selected sample measures the **residual contamination level of the
selection, not the raw field density**".

Fitting the raw 70′ cone instead (N = 78 477, correct disc footprint) gives `R_c` = 1.047 ± 0.424′,
`R_t` = 4.19 ± 3.19′, `b` = 5.09 stars arcmin⁻², i.e. the unfiltered cone is so field-dominated that
the cluster is a small perturbation — that fit is not comparable either, because the published
analysis applies quality and CMD cuts before clustering.

**The sound application needs a sample that is both cleaned and complete over a known footprint**,
with the selection function folded into `Λ`. `selection.py` already wraps Cantat-Gaudin+2023 and
Hunt+2026 and is not yet wired to the RDP — PART J flags that as an unclaimed novelty (a search for
selection-function-corrected OC radial density profiles returns **zero** papers). That is the real
next step, and it is a paper, not a patch.
```

**Nothing in P01 is falsified by this.** `R_c` moves 1.3σ; `R_t` behaves exactly as the paper
predicts it would under a relaxed prior. **No correction to the manuscript is implied by these
numbers**, and whether to tell a referee anything mid-review is the author's call, not this log's.

---

## 2026-07-27 — the King fit is now unbinned, and why not "Normal → Poisson"

**The plan was wrong, and measuring it said so.** The approved plan called for replacing
`pm.Normal("obs_density", …)` in `analysis/structure.py` with a per-annulus **Poisson likelihood on
counts**, on the stated grounds that "the Gaussian approximation fails in the sparse outer bins that
set `R_t`". Measuring the real profile refuted the premise: the published fit uses
`method="equip"` — **equal-count** annuli — so every bin holds 24–25 stars. There are no sparse
outer bins.

**And the proposed fix would have introduced a new defect.** Under equal-count binning the count per
annulus is fixed by construction; the annulus *area* is what varies between realizations. A Poisson
likelihood asserts `Var(N_i) = E(N_i)`. If the binner already conditioned on `N_i`, that assertion
is false — the same *data used twice* defect as a data-dependent prior, wearing a different hat.

`tools/validation/king_binning_likelihood.py` measures it against an oracle needing no fitting: the
**Poisson dispersion index** `Var(N_i)/E(N_i)`, which is 1 for a Poisson count *by definition*.
400 realizations of a known King point process:

| binning | mean dispersion | min E[N_i] | area CV | verdict |
|---|---|---|---|---|
| equal-count (`method="equip"`, current) | **0.045** | 49.6 | 16.4% | **not Poisson** |
| fixed-width | **1.006** | 24.0 | 0% | Poisson OK |

This is analytic, not merely empirical. With `n ~ Poisson(Λ)` split into `n_bins` equal-count
annuli, `Var(N_i) = Var(n)/n_bins² = Λ/n_bins²` while `E(N_i) = Λ/n_bins`, so the dispersion index
is **`1/n_bins`**. Measured across `n_bins = 10, 25, 50` it tracks that law (ratios 1.18, 1.19,
1.43; the drift at large `n_bins` is integer quantisation of `n/n_bins`, which bites once `E[N_i]`
falls to single digits). At the 25 bins the published fit uses, `1/25 = 0.04` against the 1.0 a
Poisson likelihood asserts: a **~25× mis-specification**.

**Fix: skip binning entirely.** `structure.king_unbinned` models the stars as an inhomogeneous
Poisson point process with intensity `λ(r) = 2πr Σ(r)`:

$$\log L = \sum_i \log \lambda(r_i) - \Lambda, \qquad \Lambda = \int_0^{R_f} 2\pi r\,\Sigma(r)\,dr$$

the continuous form of the Cash (1979) statistic, `1979ApJ...228..939C`, and the "unbinned, per
star" approach PART J identifies as best practice in the OC literature (Olivares et al. 2018,
A&A 612, A70, `2018A&A...612A..70O`). It is also **less** code than either binned option: no binner,
no bin-count choice for a referee to question, and **no `sigma` at all** — a point process has no
nuisance scatter parameter, so `HalfNormal("sigma", sigma=nanstd(density_values))` is deleted rather
than replaced.

`king_expected_count` evaluates `Λ` in closed form, so no quadrature runs inside the PyTensor graph.
Expanding `(u−c)²` gives three elementary integrals; the cluster term truncates at `min(R_t, R_f)`
and the background covers the whole disc.

**This lands three plan steps in one pass, which is why they could not be split.** The likelihood,
the priors and the returned posterior are entangled: change the likelihood and the density-scaled
prior bounds are in the wrong units, so splitting them would mean two re-derivations of `R_c`/`R_t`
and a delta nobody could attribute.

| Defect | Before | After |
|---|---|---|
| Likelihood | `Normal` on binned densities, shared `sigma` | unbinned point process, no `sigma` |
| Priors | all four bounds from `nanstd`/`nanmin`/`nanmax` **of the data being fit** | `KingPriors`, fixed constants |
| `R_t > R_c` | enforced by a data-derived `Uniform` bound | fits the **increment** `R_t − R_c`, true by construction |
| `R_t` ceiling | `Uniform(R_c, 1.5·T_max)` — physically motivated, but **truncating** (see below) | scale-free half-Cauchy, or a physical Jacobi prior via `tidal_prior=` |
| Posterior | discarded unless `return_trace=True` | `return_trace=True` **by default** |

**Oracles** (`tests/test_structure.py`, 17 tests). No golden numbers: every target is analytic or
injected.
* `Λ` → `scipy.integrate.quad` over five parameter sets spanning four decades, `rel=1e-8`,
  **including a field that stops inside `R_t`** so the truncation branch is exercised; plus
  monotonicity in `R_f` and the `k = 0` case where `Λ` must equal `b·πR_f²` exactly.
* the fit → parameters the test injects into a simulated point process, recovered within 3σ
  (measured: `R_c` 0.6%, `R_t` 0.1%), with the PART A convergence floor — **R-hat < 1.01,
  bulk-ESS > 400, zero divergences**. The `pm.math.switch` kink at every star's radius was a
  live concern; it produces **zero** divergences.
* prior independence → prior-predictive draws must be *identical* for two datasets differing by two
  orders of magnitude in size and concentration. If any prior read the data they would differ.

```{warning}
**PyMC 6.1.0 bug found while writing the prior-predictive test.** `pm.HalfCauchy(beta=…)` has the
correct `logp` — scale = `beta`, matching its own docstring — but its **random draws use `1/beta`
as the scale**. Confirmed at `beta = 0.5, 5, 20`, where the sampled IQR is wrong by exactly `1/beta²`;
`pm.Cauchy` is affected identically, `Normal`/`HalfNormal`/`Gamma`/`Exponential`/`Uniform` are not.

NUTS reads `logp`, so **posteriors are unaffected**. `sample_prior_predictive` reads the draws, so
**every prior-predictive check built on `HalfCauchy` is silently wrong** — which is how this was
found: the check failed with 0.7% of `R_t` draws above 30′ where the prior implies ~37%.

The priors are therefore built as `pm.HalfStudentT(nu=1, sigma=…)`, which *is* a half-Cauchy and is
correct in both paths (verified against `scipy.stats.halfcauchy` for density and IQR).
`test_half_cauchy_prior_is_built_without_the_pymc_halfcauchy_bug` pins both the workaround **and the
bug**, so a PyMC upgrade that fixes it makes the test fail and the workaround can be dropped.
```

**`RDP_bayesian` is unchanged and still exported.** It is what the paper's figure scripts call;
breaking it would break reproduction of the published figures. `king_unbinned` is additive.

```{admonition} Unsound regardless of likelihood: the background on a member list
:class: warning
Both published King fits run on `paperfaithful_reference_p06.ecsv` — a **p > 0.6 member list**
(N = 628 within 70′, `probability_hdbscan` ≥ 0.722), not a cone. A free additive background `b` is
defensible only if the fitted sample genuinely contains field stars over the fitted range. On an
already-selected member list `b` has nothing physical to absorb: it soaks up membership leakage and
is degenerate with `k` and `R_t`. This predates the likelihood question and is **not** fixed by
going unbinned.

It also breaks the unbinned normalisation, which assumes the footprint is the full disc: for a
member list the footprint is whatever the membership selection carved out. `king_unbinned` therefore
**refuses** samples with stars beyond `field_radius` rather than fitting them silently, and the
delta report fits the **full 70′ cone** alongside the member list to separate the two effects.
```

---

## 2026-07-27 — the reproducibility record recorded almost nothing, and nothing called it

**Symptom.** `analysis/provenance.py:146` was:

```python
def build_metadata(**kwargs):
    return {"created_at": ..., "erotica_version": ..., **kwargs}
```

A timestamp and a version string. **No git commit, no seed, no dependency versions, no checksum of
the input data.** Two runs of the same version against different catalogues, on different NumPy
releases, from a dirty working tree, produce byte-identical provenance.

**The worse half.** `grep` found **zero callers**. Nothing in the package ever built a metadata
record. Dead provenance code is worse than no provenance code, because the reproducibility claim
gets made anyway and there is a function name to point at.

**Fix.** `build_metadata` now records, and `store_trace_results` now *calls* it — every saved trace
gets a `*_provenance_<index>.json` sidecar next to its NetCDF:

| Field | Why it is there |
|---|---|
| `git.commit`, `git.dirty`, `git.branch` | A commit hash is misleading without `dirty` — the normal state during analysis is uncommitted edits. `None` outside a repo (a PyPI wheel), never an exception. |
| `inputs[].blake2b`, `inputs[].bytes` | Identifies input **content**. A catalogue that is renamed, re-downloaded or re-sorted into another path but is byte-identical is the same input; one flipped byte is not. Streamed, so a multi-GB file costs kilobytes of memory. |
| `seeds` | Kept even when `None` — a run with no fixed seed is *not* reproducible and the record has to say so rather than omit the field. |
| `dependencies` | Read from installed distribution metadata, **not** by importing each package: importing PyMC costs seconds and is a side effect a provenance call has no business causing. An absent optional extra is itself provenance (that run produced no Bayesian numbers). |
| `python`, `platform` | Cheap, and the first thing asked when a number fails to reproduce. |

**The invariant.** A provenance record that raises at write time destroys the result it was meant to
describe. So `build_metadata` calls `json.dumps` on itself before returning — failing loudly at
build time rather than after a six-hour sampling run — and `_jsonable` coerces the values that
arrive naturally from callers and would otherwise raise: NumPy scalars and arrays, `Path`,
dataclasses such as `SamplingConfig`, and sets. An unrecognised object is downgraded to `repr`,
never dropped: losing a field silently is the failure mode, losing its type is not.

**Oracles** (`tests/test_provenance.py`, 28 tests). Each is independent of the code under test:
* git → a `git` subprocess the test runs itself, plus a throwaway repository the test **builds,
  commits, dirties, restores, and dirties again with an untracked file**. A test asserting only that
  the key exists would pass against a hardcoded `False`.
* checksums → the published BLAKE2b-512 vector for the empty string
  (`786a02f7…e9be2ce`), plus digests the test computes with `hashlib` on its own; content-vs-path
  equality; a 40 MB multi-chunk file.
* dependencies → `module.__version__`, which is set independently of distribution metadata.
* `build_metadata` → `json.loads(json.dumps(m)) == m`, fed hostile values on purpose.
* `store_trace_results` → the sidecar exists, names the same `trace_index` as the `.nc` beside it,
  and carries the caller's checksum. This one is a **regression guard against the dead-code state**.
* `posterior_mode` → a lognormal, whose mode `exp(−1) = 0.368`, median `1.0` and mean `1.649` are
  analytically distinct; the estimator lands at 0.375. The easy way to fake a mode estimator is to
  return the mean or the median, and both fail this by a factor of ~3.
* `store → load` → round-trip identity, including the recovered draws, not merely the summary.

```{warning}
**The wiring reaches the legacy notebooks, not the current analysis path.** `store_trace_results` is
called from three committed notebooks under `data/test/NGC6383/`; **no module or script in the
current pipeline calls it**. So published NGC 6383 numbers still have no provenance record attached.
Closing that is a separate step: the call belongs wherever the paper's fits are driven from
(`review_repo/regen_king*.py`, `convergence_audit*.py`, `isochrone_nuts_refit.py`), passing the
input catalogue path and the sampler seed. Recorded rather than quietly left, so the entry above is
not read as "reproducibility: solved".
```

**Numbers that moved.** None — this is new information recorded alongside results, not a change to
any computation. Coverage of `provenance.py` **27% → 95%**; suite **290 → 318**.

Also renamed the leftover `_PUMPS_VERSION` import (from the COSMIC → PUMPS → EROTICA renames).

---

## 2026-07-27 — `RuntimeWarning` was globally ignored, hiding a real bug

**Symptom.** `pytest.ini` carried a blanket `ignore::RuntimeWarning`. In a numerics package that is
the category that says *divide by zero*, *invalid value in sqrt*, *overflow* — i.e. exactly how a
silent `NaN` reaches a published number.

**What the audit found.** Re-running the suite under `-W error::RuntimeWarning` produced only two
failures. One was third-party and harmless: PyTensor's graph rewriter divides by zero while constant-folding
a graph that is then discarded. The other was **ours**.

**The bug.** `analysis/_isochrone.py::_fit_error_model` guarded its constant-error fallback with:

```python
def _fit(mag_ok, e_ok, fallback):
    if mag_ok.sum() < 3:          # intended: "fewer than 3 valid points"
```

`mag_ok` is not a boolean mask — it is `obs_mag[valid_m]`, the **filtered magnitude array**. So
`.sum()` added up magnitudes. Two stars at G = 14 and 15 sum to 29, comfortably ≥ 3, so the fallback
**never fired for any non-empty input**. Two points were fitted with a degree-2 polynomial, the
Vandermonde matrix was rank-deficient, NumPy raised `RankWarning` — a `RuntimeWarning` subclass in
NumPy 2 — and `pytest.ini` swallowed it. The docstring meanwhile asserted the opposite, claiming
`Polynomial.fit` was chosen precisely to avoid `RankWarning`.

The test that covered this line asserted `np.isfinite(f_m(...)[0])`. Garbage from an
under-determined fit is finite, so the test passed for the whole life of the bug. This is the
house rule in the standing section, violated: *a test must be able to fail for the reason it was
written*.

**Fix.** Count **distinct abscissae**, `np.unique(mag_ok).size < 3` — rank deficiency is about
distinct magnitudes, not the point count, so six stars all at G = 15 must also fall back.

**Numbers that moved.** **None.** The old and new guards were compared across
`n = 0, 1, 2, 3, 10, 60, 321` points: they disagree only at `n = 1` and `n = 2`, and agree
everywhere else including the empty case. A real cluster fit never enters that regime, so no
published NGC 6383 quantity changes. The bug was latent, not active — but it was one degenerate
input away from producing a silently arbitrary error model.

**Fix to the filter.** `error::RuntimeWarning`, with three narrow `ignore` lines scoped to
`pytensor.tensor.rewriting.math` by message. Nothing of ours can be hidden again.

**Oracles added** (`tests/test_isochrone.py::TestFitErrorModel`): the fallback must return the
**exact median** (`0.015` for `e_m = [0.01, 0.02]`) and be constant in magnitude; six repeated
magnitudes must also fall back; a quadratic injected in log₁₀ space must be recovered to `rtol=1e-6`;
and zero/NaN/negative errors must be dropped *before* the branch is chosen.

---

## 2026-07-27 — the 2σ parallax clip is a magnitude-dependent selection function

**Status: measured, not yet changed.** The measurement is the deliverable; the fix is a science
decision that changes a published number and is sequenced with the P01 delta report.

**Symptom.** `analysis/_clipping.sigma_clip_parallax` clips on the **raw** parallax column at a
fixed multiple of the *sample* scatter. Gaia's per-star parallax uncertainty is strongly
magnitude-dependent, so a faint star with a large `e_Plx` is scattered further from the cluster
centroid than a bright one **even when both are members**. The cut therefore removes faint stars
preferentially. That makes it a selection function, not only an outlier test.

**The oracle — by construction, no golden numbers.** `tools/validation/parallax_clip_selection_function.py`
builds synthetic clusters in which **every star is a true member**: one common true parallax, no
contamination, no intrinsic depth. Per-star uncertainties are the **real** `e_Plx` values from the
published member table (`data/test/NGC6383/comments_paper/cds_final/ngc6383_members.ecsv`, 321
stars), so the magnitude-dependence of the errors is empirical rather than modelled. Any rejection
is then, unambiguously, a **false** rejection, and the retention rate per `Gmag` quartile *is* the
induced selection function.

**Numbers** (400 realizations, σ = 2, seed 20260727; `tools/validation/parallax_clip_selection_function.json`):

| | overall | Q1 bright | Q2 | Q3 | Q4 faint |
|---|---|---|---|---|---|
| **raw parallax (current behaviour)** | **67.5%** | 99.1% | 85.6% | 59.1% | **26.7%** |
| clip on normalized residual `(plx − centre)/err_i` | **95.7%** | 95.6% | 95.7% | 95.8% | 95.8% |

Median `e_Plx` per quartile: **0.027, 0.065, 0.123, 0.293 mas** — an 11× spread, which is the whole
mechanism. Bright→faint retention gradient: **raw +72.4 pp, normalized −0.2 pp**. The normalized
clip sits at ~95.7% everywhere, which is simply what a 2σ cut *should* retain.

So the current cut discards **about a third of genuine members**, and **roughly three-quarters of
the faintest quartile**.

```{admonition} CORRECTED 2026-07-27 — the attribution was wrong, the number was nearly right
:class: danger
An adversarial audit found the causal attribution above is **wrong**. The +72.4 pp gradient is not
the 2σ clip's. It is the gradient of **the ADQL query window plus the clip**.

The oracle draws synthetic member parallaxes with **no bound**, but the real cone was queried with a
parallax constraint: the raw file `data/70/NGC_6383_70-result.ecsv` spans **0.750–1.100 mas** and all
78 893 raw sources lie inside it. A faint-quartile member (median `e_Plx` = 0.293 mas) at a true
0.90 mas scatters over 0.02–1.78 mas — mostly **outside** that window, so in reality it never enters
the catalogue and the clip never sees it. The simulation charged those losses to the clip.

Re-running with the query window applied first, 300 realizations:

| stage | overall | Q1 | Q2 | Q3 | Q4 | gradient |
|---|---|---|---|---|---|---|
| clip alone, unbounded (the original, wrong, setup) | 67.6% | 99.1% | 85.8% | 59.3% | 26.7% | +72.4 pp |
| **ADQL query window alone** | 80.6% | 99.8% | 97.4% | 82.8% | **43.0%** | **+56.7 pp** |
| query window **then** clip (what actually happened) | 64.6% | 98.6% | 81.8% | 54.4% | 24.1% | +74.5 pp |

```{danger}
**CORRECTED AGAIN, 2026-07-27. The correction above was itself wrong.** It read "the query window
alone accounts for 78% of the effect", and that 78% is **an artefact of evaluation order**, not a
property of the data.

The two cuts are near-redundant — both act through the single channel of `e_Plx` growing with `G` —
so marginal contributions depend entirely on which is applied first:

| decomposition | window | clip |
|---|---|---|
| window first | 56.7 pp (**76%**) | 17.8 pp (24%) |
| clip first | 2.1 pp (3%) | 72.4 pp (**97%**) |
| **Shapley (order-symmetric, the only order-free split)** | **29.4 pp (39%)** | **45.1 pp (61%)** |

Shapley sums to 74.5 pp exactly, and it puts the **σ-clip ahead of the window** — inverting the
claim made in this entry. The ADQL was independently recovered from the ECSV header of the raw file
(`AND gs.parallax BETWEEN 0.75 AND 1.1`), and the +56.7 pp window figure was reproduced analytically
by a Gaussian-CDF calculation agreeing with the Monte Carlo to <0.2 pp — so the *numbers* are right
throughout. Only the ranking was wrong, twice.

**The defensible statement:** *either mechanism alone reproduces most of the joint +74.5 pp gradient;
they are not additive and cannot be rank-ordered by marginal contribution.* Any claim of the form
"X dominates" requires naming the decomposition, and the order-free one favours the clip.

Which means PART J's `[R3]` item 1 — change the clip — addresses at least as much of the problem as
anything else, contrary to what this entry previously concluded.
```

**What survives unchanged:** a strong magnitude-dependent selection is present, the joint gradient is
**+74.5 pp**, and it is larger than previously stated. That sharpens rather than softens the point
for P01's faint quartile.
```

```{admonition} What this experiment does *not* establish
:class: caution
**The 95.7% is close to tautological.** The synthetic draws each star's parallax with the same
per-star `err_i` that the normalized residual then divides by, so `z` is exactly `N(0,1)` by
construction and a 2σ cut retains ~95.4% whatever the magnitude distribution. The flat row is a
consistency check on the arithmetic, **not evidence that the normalized clip is better**.

**The experiment is one-sided: there is no contamination in it.** With every star a true member it
measures the false-*rejection* rate only. The normalized clip is necessarily more permissive, and
permissiveness has a cost this design cannot see: a field star at 0.6 mas from the centroid with a
large `e_Plx` gets `z ≈ 2` and *survives* normalisation, where the raw clip removes it. Retention
and contamination move together, and only one of them was measured.

**What does stand** is the raw clip's **+72.4 pp bright→faint gradient**, which needs no comparison
to interpret: it is a statement about the current cut alone, against an oracle that is true by
construction.

Before the delta report recommends any switch, this needs a contaminated arm — inject field stars
from the real 70′ cone at a distinct parallax and report retention of members **and** contaminants
for both cuts, i.e. an ROC rather than a single operating point.
```

**Why the alternative is *a priori* attractive.** On the normalized residual, a large uncertainty
buys *tolerance* rather than a rejection: the star is an outlier only if it is discrepant relative
to **its own** error. That is the same principle as the error-aware `f_i` in `core/_error_aware.py`.
It is the motivation for testing it, not a result of this test.

```{admonition} Implication for P01 — unproven, not disproven
:class: warning
P01 attributes a faint-quartile luminosity-function / KS signal to **Gaia incompleteness**. Q4 is
exactly the quartile this clip mutilates, so the pipeline supplies a **competing explanation of the
same signal** that the paper does not currently address. That is a referee-grade objection.

**This does not show the P01 result is wrong.** Both effects act in the same direction and can
coexist; nothing here quantifies their relative size on the *real* (contaminated) field. The
discriminating test is a re-run of the faint-quartile LF/KS on a normalized-residual-clipped sample.

```{admonition} RUN 2026-08-02 — the signal survives, and strengthens
:class: important
`tools/validation/faint_quartile_clip_test.py`. The published numbers are reproduced exactly first —
quartile edges 8.80 / 15.44 / 16.99 / 17.93 / 20.66 mag and `D` = 0.156, 0.230, 0.278 with
`p` = 0.418, 0.052, 0.0097 against the paper's 0.16, 0.23, 0.28 and 0.42, 0.052, 0.010 — so any change
is attributable to the change in the clip.

Replacing the raw 2σ parallax clip (retention gradient across magnitude quartiles **0.724**) with a
normalised-residual clip `|ϖ − ϖ₀|/σ_ϖ < 2` (gradient **−0.002**, i.e. magnitude-blind):

| faintest quartile vs | published `D` (`p`) | normalised-clip `D` (`p`) |
|---|---|---|
| brightest | 0.156 (0.418) | **0.230 (0.040)** |
| second | 0.230 (0.052) | **0.284 (0.0050)** |
| third | 0.278 (0.0097) | **0.335 (0.0003)** |
| | N = 254, **1** significant after Holm | N = 295, **3** significant after Holm |

**The raw clip was diluting the signal, not manufacturing it** — the opposite of the objection. And
the *ordering* is preserved: `D` still rises monotonically toward the adjacent quartile and is
weakest against the brightest, which is the pattern P01 uses to argue against dynamical mass
segregation. So the attribution to Gaia incompleteness survives, and so does its supporting argument.

**The objection is answered and the answer is favourable.** It should still be stated in the paper —
a referee who notices the clip's magnitude dependence will ask, and the answer is now measured.
```
```

**Tests.** `tests/test_clipping.py` pins the behaviour with two fast characterisation tests
(`test_raw_clip_rejects_large_error_stars_preferentially`, asserting the ≥15 pp bias exists, and
`test_normalized_residual_clip_is_precision_blind`, asserting the alternative is within 5 pp). They
are characterisation, not aspiration: they make any future change to the clip **visible** rather
than silent. The full measurement stays in `tools/validation/` because it needs the real catalogue
and 400 realizations.

**Not changed yet, deliberately.** Switching the clip changes the published NGC 6383 membership
list. Per the approved plan the sequence is *fix → re-derive → report deltas*, and the delta report
is the artefact the author needs before deciding what, if anything, to tell a referee mid-review.

---

## 2026-07-27 — `sigma_clip_parallax` has flag-dependent return arity

**Status: documented, not changed.**

`sigma_clip_parallax` returns 2, 3, 4 or 5 values depending on `in_place` and `return_mask`. This is
an API wart — a caller cannot unpack the result without knowing both flags.

**Why not fixed now.** It is public API with existing callers, including the paper's figure scripts.
Changing the signature is a breaking change that belongs in a version bump, not in a test pass.

**What was done instead.** `test_return_arity_is_flag_dependent` pins all four shapes, so a refactor
cannot alter them silently, and the wart is recorded here for the next major version.

---

## 2026-08-02 — three defaults that did not use the capability sitting next to them

Three separate defects, one shape: **the correct code already existed and the default path did not
reach it.** Fixed together because they are the same class of defect, measured apart because they
are not the same mechanism. Ladder, reproduction gates and every number below:
`tools/validation/wiring_fix_deltas.py`.

| where | default was | default is | old behaviour reachable via |
|---|---|---|---|
| `ClusterInferenceAnalyzer.distance_and_parallax_by_probability` | `parallax_error` read only to discard stars; errors, `r_lo_geo`/`r_hi_geo` and `zero_point` never forwarded | all three forwarded | `parallax_error_column=None`, `distance_lo_column=None`, `zero_point=False` |
| `ClusterStructureAnalyzer.fit_king_profile` | `RDP_bayesian` (binned Gaussian, data-derived priors) | `king_unbinned` (point process) | `method="binned"` — warns |
| `_clipping.sigma_clip_parallax` | 2σ on the **raw** parallax, `maxiters` implicit | 2σ on `(ϖ−ϖ₀)/√(σ_exc²+σ_ϖ,i²)`, `maxiters=5` explicit | `method="raw"` |

**Reproduction gates, run before anything changed.** Membership counts 701 / 412 / 321 / 254 at 40′;
KS statistics 0.156 / 0.230 / 0.278 against the published 0.16 / 0.23 / 0.28; the old-defaults
parallax fit returns ϖ = 0.9083 ± 0.0040 mas and d = 1.1166 ± 0.0052 kpc against a published
0.908 ± 0.004 and 1.11.

### The clip: the alternative that was planned is worse than what it replaces

The entry of 2026-07-27 above measures a **−0.002** retention gradient for a normalised-residual
clip, against **+0.724** for the raw one, and its own `{caution}` block says the −0.002 is "close to
tautological". That caution was right, and the number does not survive contact with the catalogue.
Measured on the 412 pre-clip members with the package's own estimators:

| clip basis | Q1 bright | Q4 faint | gradient | post-clip N |
|---|---|---|---|---|
| published (histogram mode + std, raw ϖ) | 94.2% | 72.8% | **+0.214** | 321 |
| raw ϖ, package estimators | 96.1% | 81.6% | +0.146 | 369 |
| `z = d/σ_ϖ`, scale re-fitted from the sample | 50.5% | 100.0% | **−0.495** | 327 |
| `z = d/σ_ϖ`, fixed 2σ | 81.6% | 100.0% | −0.184 | 389 |
| **shipped: `z = d/√(σ_exc²+σ_ϖ²)`, fixed 2σ** | **93.2%** | **100.0%** | **−0.068** | **403** |

The naive normalised clip does not remove the magnitude dependence — it **inverts and enlarges** it.
Two mechanisms, neither present in the simulation that produced the −0.002:

1. **It injects no excess scatter**, so `z` is `N(0,1)` by construction. The real sample has a
   maximum-likelihood excess variance of **σ_exc = 0.044 mas**, larger than the 0.030 mas median
   error of the brightest quartile, so dividing by σ_ϖ alone inflates `|z|` for the best-measured
   stars and clips them preferentially.
2. **It has no query window.** The real cone was queried `parallax BETWEEN 0.75 AND 1.1` — about
   1.2 median errors wide for the faintest quartile — which makes a large `|z|` *structurally
   unreachable* there. This is the same ADQL window whose contribution this log has already
   mis-attributed twice; it bites the normalised clip far harder than the raw one.

Three choices in the shipped form, each measured against its alternative and each pinned by a
mutation-verified test:

* **σ_exc is in the denominator**, matching `fit_parallax_model`'s `√(σ_int² + σ_i²)`.
* **The threshold is asserted at 2σ, not re-fitted.** Normalising already fixes the scale of `z` at
  1. The re-fitted scale on this sample is 0.71, i.e. a nominal 2σ cut acting at 1.4σ, 56 extra
  stars discarded.
* **The dispersion is fitted on the whole selection, never on the survivors.** Re-fitting a variance
  inside its own 2σ cut is the classic shrinkage, and here it does not bias the estimate, it
  destroys it: iterating on survivors drives σ_exc **0.0443 → 0.0241 → 0.0000 mas** in three passes
  and the bright-quartile retention 93.2% → 86.4% → 82.5%. Fitted on the full selection it is stable
  and the selection is identical at `maxiters` 1, 2, 5, 20, `None`.

```{important}
**σ_exc is an excess-variance term, not a cluster depth, and must never be reported as one.** At
ϖ₀ = 0.926 mas, 0.044 mas is 4.8% — an implied ~52 pc against this paper's own `R_t` = 17.4 pc and
against `DistancePriors`, which states in its own docstring that 50 pc is "larger than any bound
cluster". It absorbs real depth **plus** underestimated bright-end Gaia uncertainties (the brightest
quartile has observed robust scatter 0.0469 mas against a 0.0295 mas median quoted error, ratio
**1.59**) **plus** residual contamination. Same discipline as `p̃`: label the proxy.
```

```{caution}
**The contaminated ROC this log asked for still does not exist**, and every number above counts
rejections rather than *false* rejections. The clip default was changed anyway, because the raw
clip's magnitude dependence is measured and real — but the defensible statement is *"+0.214 became
−0.068"*, not *"the new clip is better"*. The normalised basis is necessarily more permissive and
nothing here measures what that costs in contamination.
```

**`maxiters` was not free.** astropy's implicit default of 5 was doing real work on the raw basis:
396 / 385 / 377 / 369 / 358 / 358 stars survive at `maxiters` = 1 / 2 / 3 / 5 / 10 / converged —
**38 stars, 9.2%**, between one pass and convergence. Pinned at 5, which is what astropy applied, so
making it explicit moves nothing.

**P01's faint-quartile conclusion was re-derived, not assumed.** The clip changes the member list, so
the KS test that supports the Gaia-incompleteness attribution had to be re-run on the list the
package now produces (`wiring_fix_deltas.py`, Stage A2):

| member list | N | D vs Q1 | D vs Q2 | D vs Q3 | significant after Holm |
|---|---|---|---|---|---|
| paper, Sect. 5 | 254 | 0.160 | 0.230 | 0.280 | 1 |
| published clip, reproduced | 254 | 0.156 | 0.230 | 0.278 | 1 |
| shipped normalised clip | 313 | **0.222** | **0.295** | **0.321** | **3** |

The signal **strengthens** (p = 0.036, 0.0021, 0.0006) and, decisively, the *ordering* is preserved:
`D` still rises toward the adjacent quartile and is weakest against the brightest, which is the
pattern P01 uses to argue against dynamical mass segregation. The raw clip was diluting the signal,
not manufacturing it.

### The pre-cuts

`ϖ > 0` and `σ_ϖ/ϖ ≤ 0.1` are removed from the default path. They discarded **124 of the 254
published members (49%)** — and 351 of 628 on the 70′ list — and they are the practice Luri et al.
(2018, A&A 616, A9, `2018A&A...616A...9L`) argue against: *"negative parallaxes, or parallaxes with
relatively large uncertainties still contain valuable information"*. Truncating on σ_ϖ/ϖ is a second
magnitude-dependent selection, imposed on the inference sample on top of the one in the member list.
With the errors in the likelihood the imprecise stars are down-weighted instead of deleted, which is
what the cut was approximating.

`zero_point=True` by default. Cruz Reyes & Anderson (2023, A&A 672, A85, `2023A&A...672A..85C`)
measure cluster parallaxes to ~7 µas from non-variable members and report that over 12.5 < G < 17
the Lindegren et al. (2021) corrections "are accurate and require no further offset corrections", so
the residual offset is consistent with zero and the prior is correctly centred there. **It widens the
uncertainty; it does not correct a bias**, and giving the nuisance a non-zero mean would turn it into
a correction that measurement does not support.

### A defect the fix exposed: the error-aware distance model does not converge at N > 250

**Status: measured, then fixed on 2026-08-24 by marginalising the latents. Everything below this line is the state *before* that fix and is kept for the record — see **"The latents are integrated out, and the funnel goes with them"** at the end of this file. The prohibition on quoting `mu_r`/`std_r` above ~250 stars was lifted by that fix.**

Turning on the Bailer-Jones bounds gives `distance_model` one latent `r_true` per star, and the
Gamma hierarchy over those latents does not sample adequately once the member list grows. Measured
in `wiring_fix_deltas.py --stage B`, PART A floor (R-hat < 1.01, bulk-ESS > 400, zero divergences):

| rung | N | R-hat | bulk-ESS | divergences | verdict |
|---|---|---|---|---|---|
| B0 old defaults (no latents) | 130 | 1.0004 | 2726 | 0 | pass |
| B1/B2 error-aware | 130 | 1.0009 | 579 | 0 | pass |
| B3, published clip | 254 | 1.0058 | **272** | 0 | **fails ESS** |
| B3, normalised clip | 313 | **1.0409** | **43** | **9** | **fails everything** |

The **parallax** model is clean at every rung (R-hat ≤ 1.0019, ESS 1275–2874, zero divergences),
including with the zero-point nuisance whose exact degeneracy with the mean was the obvious suspect.
So this is specifically the hierarchical distance model, and it is not the zero-point.

**Consequence for the deltas.** The only floor-passing distance comparison in the ladder is
B0 → B1/B2 at N = 130: `sigma_r` 0.0598 → 0.0330 kpc, −45%, against a published 0.06 that B0
reproduces exactly. That is the defensible D1 result on the distance side. **No `mu_r` or `std_r`
from a fit with more than ~250 stars should be quoted** until this is fixed.

**Remedy, deliberately not attempted here.** A non-centred parameterisation of `r_true` (or a higher
`target_accept`, or more draws) is a *modelling* change, not a wiring fix; putting it in the same
diff would make its own delta unattributable — the mistake this whole entry exists to avoid. It
needs its own diff and its own measurement.

### Also fixed, same defect class

Every model in `inference.py` called `_require_pymc()` *before* validating its input, so a malformed
table raised `ImportError` rather than the `ValueError` naming the actual problem. Validation now
runs first — which is what made eight input-validation tests unrunnable in the CI job that installs
`.[dev]` without the `bayes` extra.

`figures.graph_king` is pinned to `king_method="binned"` while the analyzer default moved. It exists
to reproduce published figures; re-plotting them from a different likelihood would move a published
curve without saying so.

### Mutations re-applied

21 of 21 killed. Two survived first and are worth recording, both instances of failure mode 4,
*fixtures in a non-identifiable regime*:

* **Dropping the square from `√(σ_int² + e_i²)`** survived the new wrapper test at n = 200 and
  n = 400. The mutant returns σ_int = 0.0046 against an injected 0.010 — inside a 0.006 band — while
  its posterior width quadruples, 0.0008 → 0.0035. An informativeness gate,
  `sigma_parallax_std < 0.003`, kills it; a mean-only assertion never can.
* **Re-estimating the clip threshold from the sample scale of `z`** survived every synthetic fixture,
  because without a query window `z` really is `N(0,1)` and the two forms coincide — the same blind
  spot that produced the −0.002. Killed by an invariance test: adding a window-truncated
  sub-population whose `|z|` is bounded near zero by the survey query rather than by membership must
  not change the retention of the well-measured stars.

---

## Standing decisions (not tied to one date)

### The pseudo-probability `p̃` is a score, not a probability
`p̃ = probabilities_ × probability_times` (`core/clustering.py`) has no prior, no likelihood and no
normalisation. It is deliberately labelled an *operational ranking statistic* rather than a
posterior — this was a direct referee lesson from P01 —
*label operational proxies as proxies*. `calibration.py` exists to measure, empirically, whether
it behaves like a frequency. **Do not describe `p̃` as a membership probability in any paper.**

### Tests assert on behaviour, not execution
The house style is that a test must be able to **fail for the reason it was written**. Examples
worth copying: the σ-clip monotonicity test (a tighter cut can never keep more sources, and its
selection must be a *subset* of the looser one), and the analytic law-of-cosines oracle above. A
test that only asserts a result is finite is not a test — the `solar_radius` bug survived years of
"it runs" checking.

### `--no-verify` is the standing commit workflow
The `nbstripout` pre-commit hook chokes on the ~3.1 GB committed `data/test/NGC6383/` tree and can
revert unstaged work into a `.cache/pre-commit/` patch. Until the hook is fixed, commits use
`git commit --no-verify`. **Consequence: no hook runs on any commit, including nbstripout itself.**
Recorded so nobody assumes hooks are protecting them.

### Synthetic validation data is fractal, not smooth — and the generator had two bugs worth recording

Validating a radial-profile fit on data drawn from a smooth King or EFF profile begs the question:
it assumes exactly the smoothness the fit assumes. `analysis/synthetic.py` therefore generates
substructure by the Goodwin & Whitworth (2004, `2004A&A...413..929G`) box-fractal construction — the
same algorithm McLuster uses (Küpper et al. 2011, `2011MNRAS.417.2300K`) — so the test data comes
from a citable standard method rather than an ad-hoc sprinkling of Gaussian clumps.

Two defects were found by writing the tests, **after** the generator had already been used to
produce Q values:

1. **It returned a cube, not a sphere.** The construction fills a cube of half-width 0.5, whose
   corner is at 0.87; pruning at radius 1.0 removed nothing. Every radial statistic had a
   corner-shaped outer edge. Fixed by pruning to the inscribed sphere and rescaling.
2. **The prescription's own per-level jitter manufactures a central cusp.** The jitter displaces
   each block *coherently with all its descendants*, and blocks that move inward pile up where they
   meet at the origin. Measured on the `D = 3` case, where the answer must be a uniform ball, the
   innermost shells come out over-dense by 1.35× at `noise = 0.10` and **1.80×** at `0.20`. The
   default is now `noise = 0.0`; the cubic lattice it existed to break is erased exactly, and without
   bias, by spreading each star inside its own final cell.

The oracles are external and parameter-free: `D = 3` must reproduce a uniform ball (checked as
Poisson pulls against the `r³` law, not a flat percentage — the innermost bin holds ~20 stars, where
a 20% tolerance is 0.9σ and would fail on shot noise), and Q must rise monotonically with `D`,
landing at Cartwright & Whitworth's ~0.8 for a uniform sphere. Both bugs are pinned by tests that
were verified to fail when the bug is re-applied.

**The general lesson, which is the same one the fixture-regime episode taught:** the first use of a
new generator produced numbers that were quietly wrong in a way no amount of staring at the output
would reveal. Only an external closed-form oracle caught it.

### Post-Gaia, "the cluster fails criterion X" is usually the wrong sentence

`king_model_validity.md` previously scored NGC 6383 as failing **two of three** Muñoz, Padmanabhan &
Geha (2012) recoverability criteria. That framing imported a pre-Gaia ontology in which a cluster is
a bounded King sphere. The corrected reading is *one fails, one is ill-posed, one passes*:

* `FoV / r_half > 3` is **ill-posed**, not failed. `r_half` here is the half-number radius of the
  *selected sample*, which runs to the edge of the query — so it measures where the footprint
  stopped, not where the cluster stopped, and enlarging the query moves it. For a system with a
  corona (Meingast et al. 2021; Bouma et al. 2021's 500 pc halo around NGC 2516) there is no field of
  view large enough, because there is no outer edge for `r_half` to converge to.
* `N > 1000` and `k/b > 20` are **not independent** on an astrometrically pre-filtered sample.
  Filtering only removes stars, so `N` falls (hurts the first) and `b` falls, so `k/b` rises (helps
  the second). Both directions are monotone and guaranteed. Reporting them as two verdicts
  double-counts one fact.

Only `N = 628 < 1000` survives as a clean failure. It still says the footprint does not contain the
sample — but that is a statement about the *observation*, not a defect of the cluster, and post-Gaia
it is the usual case rather than the exception.

---

## 2026-08-03 — a tensor-product interpolator is exempt from the no-quadrature rule

`erotica/analysis/CLAUDE.md` states the rule that governs every radial profile added to the
point-process machinery:

> the point-process machinery takes any `Σ(r)` that has a **closed-form radial integral** — that
> integral is evaluated at every leapfrog step, so **quadrature inside the PyTensor graph is not
> viable**.

The differentiable stellar-track emulator has no closed-form integral in that sense, and the rule as
written would forbid it. **The exemption is argued here rather than assumed, because building on an
unrecorded exemption is how a rule quietly stops meaning anything.**

**The rule targets *adaptive* work in the graph, and a tensor-product interpolant has none.**
Quadrature is forbidden because its cost and its node placement depend on the parameter values, so
every leapfrog step pays an unpredictable price and the gradient depends on where the quadrature
happened to put its nodes. A tensor-product interpolant is the opposite: evaluation is a **fixed**
number of multiply–adds — **8 taps for trilinear, 32 for the tricubic (4×4×2)** — decided at
grid-build time and **independent of the parameter values**. It is a finite closed-form expression
in the grid values, so it is exactly differentiable, has no training loss, cannot introduce
structure absent from the underlying tracks, and its error is bounded by the stencil.

**What the exemption does not cover.** It licenses *fixed-stencil interpolation only*. Any future
component whose evaluation cost or node placement varies with the sampled parameters falls back
under the prohibition, whatever it is called.

**Measured consequence, which is why this matters.** The incumbent binned-Hess path has **46.7%
exactly-zero gradient** in log age and **95.0%** in metallicity; the emulator has **0.0%** on all
four physical parameters over 2000 prior draws, with 0.0% non-finite. Local minima per dex in log
age fall from **45–55** to **2.5 (C0) / 3.1 (C1)**. The interpolant is also PyTensor-native:
`pt.grad` returns finite nonzero gradients and the model compiles under both
`nuts_sampler="numpyro"` and the default PyTensor NUTS — so the isochrone module does **not** have to
leave PyMC, which was the premise the original design note assumed and the spike refuted.

The derivation, the spike scripts and the timings are held in the project's internal design
record; the conclusion above is what they support.

---

## Known-and-accepted, with the reason

| Thing | Why it is still like that |
|---|---|
| PyMC is an optional extra | Keeps the default install light; **but a default `pip install erotica` therefore produces only frequentist and heuristic numbers.** Anything Bayesian requires `[bayes]`. |
| `data/test/NGC6383/` (~3.1 GB) is committed | It is the paper's reproducibility artefact, tagged `ngc6383-aanda-resubmission`. It is also the reason pre-commit is broken. |
| ~30 files hardcode `/Users/notluquis/erotica/...` | Paper figure-regeneration scripts. They were rewritten during the 2026-07-21 directory move; if the directory moves again they must be rewritten in the same pass. |


## The latents are integrated out, and the funnel goes with them

*2026-08-24. Supersedes "A defect the fix exposed: the error-aware distance model does not converge
at N > 250" and the hierarchy quoted at the top of this file.*

**What was wrong.** `distance_model`'s error-aware branch declared `r_true_i ~ Gamma(mu_r, std_r)`
and `r_i ~ Normal(r_true_i, errors_i)` — one latent per star, sampled. That is a centred hierarchical
parameterisation, and when the group scale falls below the measurement errors each latent is weakly
informed by its own observation relative to `std_r`; as `std_r -> 0` they all collapse onto `mu_r`.
Neal's funnel. It is not an edge case for this model: **the intrinsic depth being smaller than the
catalogue errors is the regime the model exists for.**

**The number that was wrong, and what replaced it.** The entry above prohibited quoting `mu_r` or
`std_r` from a fit with more than ~250 stars, and its table recorded R-hat 1.0409 with bulk-ESS 43
and 9 divergences at N = 313. On the 200-star test fixture (median catalogue error 5.2x the injected
depth) the failure was sharper still:

| parameterisation | `std_r` | R-hat | ESS | divergences |
|---|---|---|---|---|
| centred, latents sampled (old) | 0.0185–0.0262 across seeds | **1.377**, and **1.817** on another seed | **5** | 0, then **344** |
| latents marginalised (new) | 0.0233 | ≤ 1.009 | 849–992 | 0 on three seeds |

`std_r` — the parameter the model is *for* — was not sampling at all, and the test that guarded it
asserted only a divergence count, which is arbitrary on a chain that has not converged.

**The fix, and why it is exact rather than approximate.** For a normal population the latent
integrates in closed form: if `r_true ~ N(mu, s)` and `r | r_true ~ N(r_true, e)`, then
`r ~ N(mu, sqrt(s^2 + e^2))`. No latents, no funnel, N fewer parameters, and no approximation. The
price is the population family: this branch is now `Normal` where it was `Gamma`. The no-errors
branch keeps the `Gamma` likelihood over the observations, and `metadata["population"]` records
which of the two was fitted, per threshold, all the way out to
`ClusterInferenceAnalyzer.distance_and_parallax_by_probability`.

**Validity range, which the old entry did not state.** After marginalising, `std_r` is identified
only as the *excess* of observed variance over the known errors, so the honest question is whether
the reported depth is the data or the `HalfNormal(sigma_scale)` prior. Measured by sweeping
`sigma_scale` 8x, from 0.025 to 0.20:

| `sigma_scale` | prior mean | fitted `std_r` |
|---|---|---|
| 0.025 | 0.0199 | 0.0194 |
| 0.05 (default) | 0.0399 | 0.0233 |
| 0.10 | 0.0798 | 0.0243 |
| 0.20 | 0.1596 | 0.0253 |

`std_r` moves 0.0058 kpc while the prior moves 0.1396 — **4%**. It is not prior-dominated. But
0.0058 kpc is **29% of the injected depth**, so that residual prior sensitivity is the range to
quote alongside any depth, and it is pinned by
`tests/test_inference.py::test_distance_depth_is_identified_by_the_data_not_by_its_prior`.

**What the guard does not cover, measured by mutating it.** Reverting to the centred hierarchy
leaves that test **green**: both parameterisations identify `std_r` equally well, and what the old
one broke was the geometry, not the identification. The R-hat and ESS assertions in
`_assert_no_divergences` are what guard the geometry. The two mutations that do turn the prior test
red are the ones that remove `std_r` from the likelihood.


## 2026-09-24 — F1 closed: the `HalfStudentT(nu=1)` workaround is dropped, pytensor 3.2.4 fixed it

**What changed.** The 2026-07-27 entry above (`## 2026-07-27 — the King fit is now unbinned...`
warning block) recorded that `pm.HalfCauchy`'s numba draws were wrong by `1/beta` in scale and
`loc/beta` in location, and routed around it in `KingPriors`/`EFFPriors`/`CoronaPriors` by building
every half-Cauchy prior as `pm.HalfStudentT(nu=1, sigma=...)` — mathematically identical, but on a
different numba code path. Upstream `pytensor` PR #2309 (fixing issue #2308) released in
`rel-3.2.4` on 2026-08-01. `_king_model`, `_eff_model` and `_king_corona_model` now call
`pm.HalfCauchy` directly.

**Measured, not assumed, before touching the code.** `pm.HalfCauchy(beta=scale)` was drawn
(200,000 draws, seed 0) at every scale erotica's shipped priors actually use, against
`scipy.stats.halfcauchy`, on both the pytensor installed in the `cosmic` conda env and an isolated
scratch venv (`uv venv --python 3.13`, `pytensor==3.2.4`, `pymc==6.3.2`, the first pymc release
whose own pin admits it):

| scale | param | pytensor 3.0.7 (`cosmic`) rel. IQR err | pytensor 3.2.4 (venv) rel. IQR err |
|---|---|---|---|
| 5.0 | `r_c_scale` | 96.00% | 0.08% |
| 10.0 | `corona.k_scale` | 99.00% | 0.08% |
| 20.0 | `r_t_scale` | 99.75% | 0.08% |
| 30.0 | `corona.r_t_scale` | 99.89% | 0.08% |
| 60.0 | `corona.r_2_scale` | 99.97% | 0.08% |
| 0.01 | `corona.delta_scale` | 1,000,651% | 0.08% |

The `delta_scale = 0.01` row is the sharpest: the bug's `1/beta` inversion turns a scale of 0.01
into an effective 100, a four-order-of-magnitude blowup — exactly the "an order-of-magnitude error
in the scale costs little" heavy-tail property of the half-Cauchy working against detection, because
the corrupted draws still *look* like a plausible half-Cauchy, just the wrong one.

**Why `k_scale`/`b_scale` = 1.0 could not be used as the falsifier.** King's and EFF's shipped
defaults are `k_scale = 1.0`, `b_scale = 1.0` — and the bug's inversion is `scale -> 1/scale`, whose
only fixed point is 1. A test built on those two parameters alone would read green on both the
broken and the fixed pytensor. `tests/test_structure.py::test_half_cauchy_priors_draw_correctly_in_the_real_models`
therefore asserts on `R_c`/`dR`/`a` (scale 5, 20, 5) and, for the corona model, `k`/`R_2`/`delta_f`
(scale 10, 60, 0.01) — every non-unit-scale parameter the three real model builders expose.

**Floor, and the edge it does not cover by itself.** `pyproject.toml` `[bayes]` and `[paper]` now
pin `pytensor>=3.2.4` and `pymc>=6.2` (verified against `pypi.org/pypi/pymc/<ver>/json` that 6.0.1
and 6.1.0 pin pytensor below the fix and 6.2.0 is the first to admit 3.2.4); `environment.yml`
gained an explicit `pytensor>=3.2.4` line rather than leaving it transitive through `pymc>=6.2`, per
the existing "what is imported directly is declared directly, not inherited" rule already applied
there to `_isochrone.py`. **A floor in `pyproject.toml` binds `pip install`, not an environment that
already has an old pytensor installed** — `cosmic` (the shared conda env, another session's batch
running in it at the time of this entry) still carries pytensor 3.0.7 and was deliberately **not**
upgraded here. Because the model builders now call `pm.HalfCauchy` directly, running them unupgraded
would silently reproduce the exact bug this entry closes — the pip floor alone is invisible to an
env that never reinstalls. `_assert_pytensor_cauchy_fixed()` (called at the top of all three
builders) turns that into a loud `RuntimeError` naming the bug and the fix, instead of a silently
wrong prior-predictive draw.

**Why not an op-type check.** A guard of the form `isinstance(model["R_c"].owner.op, HalfCauchyRV)`
would pass on the exact broken combination — new code, old pytensor — because it inspects which
distribution was *requested*, not what it *drew*. The regression test instead measures the drawn
IQR against the `scipy.stats.halfcauchy` oracle, the same falsifier used above, so it fails on the
behaviour and not on the diff.

**Mutated.** Running the IQR assertions against raw `pm.HalfCauchy.dist` on `cosmic`'s pytensor
3.0.7 reproduces the red in the table above (`R_c`: measured IQR 0.402 vs. expected 10); that run
*is* the mutation this entry is closing, not a hypothetical one. With the guard disabled by hand
(`_assert_pytensor_cauchy_fixed` body replaced with `pass`) this is what
`test_half_cauchy_priors_draw_correctly_in_the_real_models` itself reports as an `AssertionError` on
`cosmic`. With the guard restored, the same environment instead raises `RuntimeError` before any
draw happens.

**Corrected 2026-09-24, same day as the entry above.** This paragraph originally claimed, without
running it, that "reverting `_king_model` to `pm.HalfStudentT(nu=1, ...)` leaves the new test green
on both pytensor versions". That is wrong on `cosmic`: `_assert_pytensor_cauchy_fixed()` runs
unconditionally, before either distribution is built, so a below-floor pytensor raises
`RuntimeError` regardless of which of the two equivalent distributions the model happens to use —
the mutation was never actually run there. It is true only on the fixed venv (pytensor 3.2.4),
where both forms draw correctly and the guard is a no-op. Caught rereading this entry against what
the commit that introduced it actually ran (§K.1.6f: run the check against the artefact that
describes it, here its own doc entry) — a measured-sounding claim with no run behind it is exactly
the class `methodology.md` PART K polices.

Hub: closes `state/programme.yaml` node F1 and its row in `open-threads.md`. No `state/findings.yaml`
entry cited this workaround (checked; F1's only other mention, at a different YAML line, is about
the roadmap renderer's "puede empezar hoy" list, unrelated).

## 2026-09-25 — P01's membership run depends on two retired defaults; pinned in the recipe, not reverted here

**Symptom.** The P01 recipe (`validation/ngc6383_radius_robustness.py`, now in the paper
repository) no longer reproduced the submitted 40' run with the current package. B8-target-frequency
found it by accident (hub `agent-findings/b8-target-frequency.md`): with `approx_min_span_tree=True`
alone the automatic selector picked `min_cluster_size=51` and 259 members, not 43 and 254.

**Cause, measured on one 290-step sweep per tree setting, all three selection rules applied to
each sweep's step records** (catalogue: the stored 15 276-source `paperfaithful_with_clip_flags.ecsv`,
which a fresh run of the fixed script from the raw cone reproduces column for column):

| tree | `max_members` | `max_persistence` | `max_lambda` |
|---|---|---|---|
| approximate (`True`, pre-2026-08-04 default) | **43** (branch 701) | 51 (branch 497) | 16 |
| exact (`False`, current default) | 273 (branch 602) | 43 (branch 498) | 16 |

Two defaults moved after the submitted run: `selection` `"max_members"` → `"max_persistence"`
(e1e1a4c, 2026-08-03) and `approx_min_span_tree` `True` → `False` (db0fafb, 2026-08-04). The
submitted run is the top-left cell, and the manuscript describes that rule in words (*"the adopted
`min_cluster_size` is the value that maximizes the size of the recovered branch"*). With the
approximate tree, `probability_times` over the whole sweep equals the stored column exactly
(max |Δ| = 0.0), so nothing else on the sweep path moved; the rest of the commits touching
`clustering.py` since the rename cannot matter here. Membership per cell (p ≥ 0.6, published clip
recomputed): **254** (both pins), 259 (tree pin only), 418 (selection pin only).

The bottom-right cell — both current defaults — lands on 43 by coincidence, and returns the same
321 and 254 sets. It is still not the published run: the branch is 498, not the 701 the manuscript
quotes; `probability_times` moves by up to 0.169 over the catalogue (on 3 of the 321 catalogued
stars, by 1/290); and the step was picked by a rule the paper does not describe.

**What was false.** The `approx_min_span_tree` docstring said the switch *"does not move any
published NGC 6383 number"*. That was measured with `match_reference_implementation=True`, which
forces the exact tree, so it could not have come out any other way; P01 passes `False`. Corrected in
place, with the table above.

**Fix: (a), pin in the recipe. Not (b), revert the defaults.** Both changes have their own
measured or principled case (the exact tree: ROC .9043 at every `leaf_size` against .8887–.9043
approximate; `max_persistence`: ranks steps by the quantity it claims to, where `max_members` ranks
by a condensed-tree row count, issue #7), and neither default was changed to serve P01. Reverting
them would buy back a reproduction that two named arguments buy anyway. The paper script now passes
`selection="max_members"`, `approx_min_span_tree=True` and `match_reference_implementation=False` by
name.

**A third defect on the same path.** `pseudoprobability_selected_` read
`match_reference_implementation` from the named parameter, while `hdbscan_kwargs` — spread after it —
is what hdbscan receives. P01 turned the flag off through the kwargs, so its report said `True` with
`effective_min_cluster_size = requested + 1` for a fit that ran unshifted. It now reads the flag from
the kwargs actually passed (hub finding R25-04).

**Oracle and mutations.** `tests/test_p01_reproduction.py` (untracked data, so it skips in CI and
says why): the recipe must select 43 by itself, write `cluster_hdbscan` and `probability` equal to
the stored columns, and return the 254 `source_id` of the reference sample. Dropping the selection
pin gives 51 / 259; dropping the tree pin gives 273 / 418. `TestEffectiveHyperparameters` gained the
kwargs case; restoring the old read of the flag turns it red.

## 2026-09-27 — optuna samplers: TPE stays univariate, measured; the seed and `n_jobs` defaults broke the reproduction they promised

**Symptom.** optuna 5.0 turned on `TPESampler(multivariate=True)` by default; the dependency review
pinned it back to `False` (2026-09-25) to keep trials unchanged. That pin preserved behaviour but
had not asked whether the new default was better. Asking it surfaced three defects in the search
path, none of them optuna's.

**Measurement.** Pre-registered in the hub (`agent-findings/optuna-samplers-2026-09.md` §1–§4,
committed before any run): normalised value regret at budget B against a known optimum; 20 seeds
(GP 10); Holm over all 54 comparisons against univariate TPE. Oracles: four synthetic surfaces with
analytic optima, and exhaustive tables of erotica's own objectives on the 40′ NGC 6383 catalogue
(`tools/validation/optuna_sampler_tables.py`): the P01 sweep argmax (`max_members`; the table
reproduces the published `min_cluster_size=43`, branch 701), the same with `max_persistence`, and
`search()`'s default 1-D `relative_validity` space. Runs and summary:
`tools/validation/optuna_sampler_benchmark.py`, `optuna_sampler_summarise.py`,
`optuna_sampler_benchmark.json`.

**Result.**

| B = 50, median regret | RS | TPE-uni | TPE-multi | GP |
|---|---|---|---|---|
| P01 sweep argmax (1-D) | 0.692 | 0.699 | = uni | 0.692 |
| `max_persistence` argmax (1-D) | 0.092 | **0.011** | = uni | 0.000 |
| `search()` default space (1-D) | 0.020 | **0.000** | = uni | 0.000 |
| synthetic 2-D ridge | 0.166 | 0.397 | 0.401 | 0.400 |

- In 1-D — `search()`'s default space — multivariate TPE is **identical trial by trial** to
  univariate, so the optuna 5.0 default cannot matter there.
- In 2-D no arm beat univariate TPE after Holm (every p_Holm = 1 on both 2-D synthetics).
- `group=True` is identical to `multivariate=True` on any static space, and `_suggest_hyperparameters`
  cannot express a conditional one.
- **Decision: keep `multivariate=False`.** GP stays opt-in (it needs torch). `group=True` and CMA-ES
  are not adopted.

**What the numbers say instead of a sampler change.** On a narrow global peak beside a broad local
maximum every TPE variant settles on the broad one: on the P01 sweep argmax, TPE ends at
`min_cluster_size` 264–273 (a 602-member plateau) in 17 of 20 seeds, while the published 43 is an
isolated spike. And with the default 96-point space, an exhaustive `grid` search costs 96 fits and
is exact, where 50 TPE trials evaluate ~32 distinct points and miss the optimum in 5 of 20 seeds.

**Three defects fixed on the way.**

1. The default seed was applied only when `sampler_kwargs` was **empty**, so
   `{"multivariate": True}` (the `PREPROCESS_PERSISTANCE` notebook) ran unseeded. Now `setdefault`
   whenever the sampler takes a seed; explicit `seed=None` honoured.
2. `search()`'s `n_jobs=-1` default made a seeded study irreproducible: six repeats with
   `n_jobs=2` gave six different trial sets, `n_jobs=1` gave one. Default is now `1`. The notebook
   passes `-1` explicitly and still does not reproduce.
3. `GPSampler` without torch failed after the ten start-up trials (optuna 5.0.0,
   `ModuleNotFoundError` after 10 complete trials), i.e. after ten HDBSCAN fits. Now an `ImportError`
   naming the new `[gp]` extra, before any fit.

**Oracles and mutations.** `tests/test_clustering.py`: the seed survives other kwargs (reference
sampler with the seed spelled out, 25 trials past start-up); `seed=None` honoured; GP without torch
raises (runs in every job via `sys.modules["torch"] = None`); GP past start-up and seeded (runs in
`test-bayes`, which now installs `[gp]`); `search()` with the default `n_jobs` reproduces 14 trials
in 2-D. Each was seen red with its mutation: seed `setdefault` removed; seed overwritten; torch
import removed; GP's independent sampler unseeded; `n_jobs=-1` restored (3 of 3 red).

**Nothing published moves.** Neither P01 nor the JOSS paper calls optuna (`git grep` in both).

### 2026-09-28 — scope note on the entry above

Two things the entry above does not say, and a reader needs both before quoting it.

- **Every real objective measured is 1-D.** The one real 2-D case — the NGC 6383
  `PREPROCESS_PERSISTANCE` space, `min_cluster_size` x `min_samples` on a `step=5` lattice — stopped
  at 1014 of 1521 table points: the machine's load stayed above the benchmark's threshold for over
  two hours. So "no arm beat univariate TPE in 2-D" is a statement about the **synthetic** surfaces
  only, and "multivariate TPE is better for erotica" remains **untested** on real 2-D data. The
  decision does not depend on it (it needed a win on a synthetic 2-D surface too, and the best raw
  p there was 0.11 before any correction), but the falsifier is open. Checkpoint and the commands to
  resume: hub finding `agent-findings/optuna-samplers-2026-09.md` §11.
- **The GP column was measured with `GPSampler(deterministic_objective=True)`**, which the objectives
  justify (HDBSCAN is deterministic). `_build_sampler` does **not** set it, and optuna 5.0's default
  is `False`, so `search(sampler="GPSampler")` builds a GP that was not the one measured. Left as is
  for the author to decide; not measured.

### 2026-09-28 — R4 finished; GP noise model; what `n_jobs=-1` does to the reported optimum

Measured to answer two questions from the author; **no default changed**. Detail and tables: hub
finding `agent-findings/optuna-samplers-2026-09.md` §13–§14.

- **The real 2-D case (R4) is done**: 1521 of 1521 points (`optuna_sampler_tables_R4.json`). Its
  optimum is `(min_cluster_size, min_samples) = (30, 10)`, `relative_validity` 0.1665, and the six
  best points all sit on `min_samples = 10`, **the lower edge** of the notebook's space. At B = 50,
  multivariate TPE hits it in 14 of 20 seeds against 4 of 20 for univariate (median regret 0.000 vs
  0.075; Mann-Whitney raw p = 0.002). **After Holm over the pre-registered family (68 comparisons)
  p = 0.12**, so by the rule written before the run the claim "multivariate is better for erotica"
  is **not established**. At B = 100 the difference is 19/20 vs 15/20 (not significant), and at
  B = 600 both find it in 20/20. Multivariate was worse nowhere. The default stays univariate under
  the pre-registered rule (it also needed a synthetic 2-D win, which it did not get). Whether to
  revisit that rule is the author's call. CMA-ES fails here (median regret 0.988, stuck near
  `min_samples` 185). GP, in both noise settings, stops at the corner (10, 10), the second-best
  point (regret 0.022, 0/10 exact at B = 100).
- **`GPSampler(deterministic_objective=...)`.** `True` fixes the observation variance at 1e-6 (the
  GP interpolates). `False`, optuna's default, fits it by MAP. On R1 the fitted noise takes 27 % of
  the standardized variance, stretches the length scale from 10 to 45 `mcs`, and pulls the posterior
  mean at the published `mcs=43` from 701 to 619: the isolated peak is explained away as noise.
  Paired over S1/R1/R2/R3 at B = 50, `False` is worse in 15 seeds and better in 2 (sign test
  p = 0.002). It ties where the surface is smooth near the optimum. Recommendation: `True` for
  erotica's deterministic objectives. `_build_sampler` still does not set it.
- **`n_jobs=-1` changes the reported optimum, not only the path**, and only when the budget is
  short. Same seed, five threaded repeats: at B = 50 the reported point differs from the serial one
  in 17–42 of 50 repeats (R1–R3, R4). On the full R4 lattice at B = 150 and B = 600, all 50 repeats
  report (30, 10). Mean quality is not worse. `tools/validation/optuna_njobs_effect.py` and `.json`
  (trial cost emulated by a 10–30 ms sleep, so threads interleave with unequal durations).

### 2026-09-29 — Why the NGC 6383 isochrone certificate (C1) never finished, and how it runs now

Three attempts at C1 (4 × 2000 after 2000, numpyro) produced nothing; the last ran 21.4 h with
numpyro's bar at `0/4000`. Measured, not inferred (hub finding
`agent-findings/isochrone-nuts-convergence-2026-09.md` §10.18; numbers in
`tools/validation/isochrone_c1_diag.json`, script `tools/validation/isochrone_c1_chunked.py`):

- **The bar was not frozen.** numpyro refreshes it every `total/20` = 200 iterations; it had moved
  from "Compiling" to "Running" at 2 min 11 s. No chain reached iteration 200.
- **Geometry: what collapsed the step size.** The search's mode has `A_V = 0.5`, on its lower bound, and
  `_seeded_inverse_mass` mapped `A_V`'s local sd through the logit Jacobian at that point:
  entry **1.44e15**. Iterations 1–5 all diverged; dual averaging took the step size to 4e-9–3e-8;
  iterations 11–15 hit tree depth 10 in 16 of 20 chain-iterations at ~110 s per iteration.
  **Fix:** within 3 local sd of a bound the entry is 1 (as for `sigma_int`, `f_bg`). With it, the
  step size is 0.07–0.15 and the mean depth ~6 over the first 25 iterations. Which of the three
  causes here dominated the 21.4 h is a judgement on these numbers, not a pre-registered test: the
  pre-registered depth criteria could be read on 15 of 75 iterations only. Guard:
  `test_seeded_inverse_mass_is_finite_at_a_bound`, seen red (5.6e15) with the guard removed.
- **The machine.** The laptop was on battery: it slept or hibernated **9.9 h of the 21.4 h**
  (`pmset -g log`, two "Low Power Sleep" hibernations), and while awake the run used 2.34 cores
  against other fits.
- **Threads.** With 4 host devices in one process, one JAX process used 6.35 cores and drove the
  load average to 126 on its own. `--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1`
  **does not** cap it (235 threads, slower: 0.178 against 0.136 s per leapfrog step). `NPROC`
  does: one gradient takes 0.133 s on 1.0 core with `NPROC=1`, 0.065 s on 5.2 cores by default.
  C1 now runs as 4 single-chain processes with `NPROC=1` (4.0 cores, 0.21–0.25 s per step each),
  in chunks written to disk and resumable.

Rejected, measured: `chain_method="vectorized"` (no 25-iteration chunk in 1834 s, against 664 s
parallel), float32 (−log L off by up to 2.9e-3 and one gradient component by 4 % at the chain
starts), `taskpolicy -b` (0.33 s per gradient), and the persistent compilation cache as a speed
lever (~1 s per process). The chunked driver matches `numpyro.infer.MCMC` draw for draw (max
difference 0.0, same leapfrog counts, chains 0 and 3); a seed moved by one fails that check.

### 2026-10-04 — Isochrone grids behind one contract, fitted in each grid's own [Fe/H] label

**Decision.** `erotica/analysis/grids/` (MIST v1.2/v2.5, PARSEC v1.2S with pseudo-EEPs, BHAC15,
SPOTS) and `IsochroneFitter(grid=...)`, which samples `feh`, the grid's [Fe/H] label. The legacy
`isochs_path=` path (`met` = linear Z) is untouched and held to the code that ran C1 (`5d8faee`):
node table bit-identical, log L at C1's mode equal to 0.0.

**Why not Z.** Measured on the headers (`tools/validation/isochrone_grids/feh_conventions.json`):
MIST v1.2 labels are `log10(Z/0.0142857)`, MIST v2.5 labels `log(Z/X) − log(Z/X)⊙` with
Z = 0.0163577 at label 0, PARSEC `log(Z/X) − log 0.0207`. MIST II's Table 1 Z_init = 0.0185 is the
calibrated solar model's initial Z (with diffusion), not the grid's label-0 composition (Z/X = 0.0229).

**Numbers that were wrong or would have been.**
- The legacy reader rounds Z to 6 decimals: the −0.50 node 4.51753e-3 → 4.518e-3, nodes below
  [Fe/H] = −3 off by up to 30 %. log L at C1 moves 2.8e-7. Left as is in the legacy path (the
  regression is against it); the grid path keeps header Z.
- pandas' default float parser differs from `float()` in the last ulp: the grid table was not
  bit-identical to the legacy one until `float_precision="round_trip"`.
- ASteCA's PARSEC path averages neighbouring isochrones at the same mass-quantile index
  (`zaWAverage`, read): on PARSEC v1.2S at its default N = 2000 and 2× the 0.01-dex step, 0.018 mag
  orthogonal p68 and 0.0055 dex in inferred age, against 0.0045 / 0.0009 with arc-length pseudo-EEPs
  (0.36 mag on MIST at 0.1 dex and N = 400, a configuration ASteCA does not use): not used.
- MIST v2.5 [Fe/H] = +0.5 has no model below ~0.50 M☉ at log t 6–7: holding out the +0.25 node
  gives 0.55 mag. PARSEC v1.2S labels are non-monotone in mass in 1168 of 1800 isochrones.
- λ Ori (Cao+22), pre-registered in the hub: the CMD (J, J−Ks) fit FAILS the differential test
  (SPOTS 0.34 − 0: +0.053 against +0.211 dex); in Cao's HR space the same likelihood gives +0.210.
  Colour–T_eff relations differ between grids by ~0.1 mag in J−Ks at fixed T_eff.

Hub finding: `agent-findings/isochrone-grids-implementation.md`. Rule for future backends:
`erotica/analysis/grids/AGENTS.md`.

### 2026-10-19 — The K x W isochrone model enters the package as `IsochroneFitterKW`

**Decision.** `erotica/analysis/_isochrone_kw.py`: `IsochroneFitter` with an error scale
`k ~ U(1, 6)` (width² = (k e)² + floor² + σ_int²) and `mag_window`; the mode search and chain starts that
were measured in the research code (`tools/validation/isochrone_modelfix/aniso.py`, branch
`isochrone-model-fix`). The parent got two keyword arguments with default 1.0 (`error_scale` in
`_star_loglike` and `_draw_stars`; the product by 1.0 is exact, the parent's regression tests are
unchanged). Stacked on `pr/grids-2-fitter` (#13) because it needs `grid=` and `mag_window`.

**What was wrong, or would have been.**
- `posterior_cmd` inherited from the parent draws with the catalogue errors unscaled: 2.4 times too sharp
  for this model. Overridden; a closed-form test fails if `k` is dropped.
- The detected fraction F(θ) takes the error at the segment midpoint from the polynomial fitted to the
  catalogue's *unscaled* errors, not from k·e. It is how the research code was measured, so it is kept and
  documented; its effect is not measured. The first version of the equivalence test failed by 0.004 per
  star because of exactly this.
- Cell A's coverage (6/8, 7/8 for log t) is **not** re-run by any test (8 NUTS fits). The statement that
  carries it is the likelihood equivalence to 1e-8 against values computed by the research implementation
  on two data sets. A test that "reproduces the coverage" with committed draws would be a recount.
- The mode search is a faithful copy, including its known failure (replicate A_0: log t 6.191 against a
  truth of 5.966, log L 8 units below the truth's). A search that fixed it silently would change the
  measured procedure; `search_global` of the research code (12 polished points, nuisance parameters at the
  data's mode) is the estimator used for the binary offsets (hub §2.17.1) and is **not** in the package.

**Oracles.** log L on NGC 6383 (201 stars) = -278.58511134967847 and on A_0 at the truth and at the control
mode, from the research implementation (own segment density with a G-colour covariance, own field term);
the parent fed errors pre-multiplied by k; scipy/`pm` checks of the model's slot for k; a stationarity check
of the search; and a slow NUTS test against the committed run (4 x 1000, median 5.965288 ± 0.005).
Mutations that turned the suite red: colour error not scaled, k/f_bg swapped in the compiled function and in
the model, K_RANGE lower bound 0, dm prior dropped from the search objective, START_DLOGA reversed,
posterior_cmd and _draw_stars dropping k, the window's bright edge dropped from F. A first version of the
START_DLOGA test read the constant from the class under test and stayed green under the mutation.

## 2026-10-05 -- R30: arreglos de `dynamics.py`

Sintoma / causa / arreglo / oraculo / numero que se movio, por hallazgo (hub: `state/findings.yaml` R30-*).
La parte de `inference.py` (R30-01, R30-07) va en un PR aparte, apilado sobre este.

- **R30-03.** `calculate_hill_radius` pisaba el `cluster_mass_err` del llamador; ya no.
- **R30-04.** Sin `cluster_mass_err` el error de Hill omite el termino de masa; ahora avisa (no inventa un error).
- **R30-09.** Tests de valor para `grav_bound_radius` y `mass_segregation_timescale`.
- **R30-10.** G M/sigma^2 con nombre propio (`virial_scale_radius`); la rama `dispersion` queda deprecada.
- **R30-11.** `grav_bound_radius(distance_err=)`: P01 +-1.57 -> +-2.79 arcmin.
- **R30-12.** `radius_kind` declarado; King (Abel numerico) r3D/R2D = 1.322 (5), 1.334 (20), 1.337 (27.6); Plummer
  1.30477 (forma cerrada, pasa por la misma deproyeccion). Factor en t_rh: el cociente a la 3/2. El 1.52-1.55 es de
  t_rh, no del radio.

## 2026-10-05 -- R30: arreglos de `inference.py`

- **R30-01.** Las rutas por umbral llamaban a los modelos sin errores por estrella: sigma era la dispersion observada
  (P01: 0.1536 contra 0.1232 con errores). No se cambia el defecto (cambia cifras publicadas): camino opt-in
  `*_column`, aviso si las columnas estan en la tabla. Oraculo: espias de los kwargs y recuperacion con NUTS
  (sigma_int 0.05, error 0.10: defecto >0.09, con errores <0.075).
- **R30-07.** Una muestra elegida en el PM ajustado atenua sigma (0.83 de la verdad a sigma 0.15, disco 0.35).
  `selection_radius` divide cada densidad por la masa del disco bajo N(mu, S_i). Oraculo: masa del disco centrado
  1 - exp(-R^2/2s^2); recuperacion con disco de 0.30. El disco duro es una idealizacion [I].
---

## 2026-10-19 — the NUTS engine is nutpie on JAX; PyMC's own NUTS is never the default

**Symptom.** `test_nuts_on_ngc6383_reproduces_the_committed_log_t` (4 chains x 1000 + 1000) ran past
4 h 16 min on a machine at load 55-225 without finishing; the toy recovery fixture took 3 h 25 min
(documented in the fixture) and 68 min under numpyro.

**Cause (measured, hub finding `agent-findings/nuts-performance-2026-10-19.md`).** Not the geometry
and not the sampler: the trees are the same size under every engine (mean 16.9 leapfrog steps per
draw under PyMC, 15.6 under numpyro, 10.9 under nutpie; depth 3-4). The cost is one gradient: the
(N stars x S segments) density has 629 130 cells (N = 201), and `logp + grad` is 13x the forward pass
in PyTensor (282 ms against 22 ms). Per gradient, in one run on the same loaded machine: PyTensor C
787 ms, numba 722 ms (nutpie's default backend), JAX 250 ms.

**Fix.** `nuts_sampler="nutpie"` is the default of `SamplingConfig`, `IsochroneFitter.fit` (so
`IsochroneFitterKW`) and `ClusterAnalyzer.fit_isochrone`, compiled with the JAX backend
(`NUTPIE_COMPILE_KWARGS`); the default is explicit so that a missing nutpie fails loudly, because
`pm.sample(nuts_sampler=None)` falls back to `"pymc"` in silence. `"pymc"` still works and warns.
`pymc[nutpie]`, `pytensor` and `jax` are core dependencies.

**What it costs.** nutpie takes ONE start, not one per chain, so `fit(start="search")` starts every
chain at the best mode of `find_start` (PyMC jitters it) instead of the four over-dispersed starts,
and the seeded diagonal mass matrix is not used (nutpie adapts it). The mode search is still
`find_start`; no engine does one.

**Oracle.** Posterior of log t on the committed K x W run (median 5.965288, [5.933019, 5.999678]):
nutpie started at the `find_start` mode 5.9677 [5.9320, 6.0021] (R-hat <= 1.0055, ESS 1534, 0 divergences), started from PyMC's initial point 5.9631 [5.9298, 5.9996] (nutpie#350: `init_mean` is not applied to PyMC models), numpyro 5.9642 [5.9290, 5.9997]; all inside the test's tolerances (0.005 / 0.007 / 0.009). Guards:
`test_default_fit_is_nutpie_on_jax_from_one_common_start`, `test_sampling_config_defaults_to_nutpie_and_pymc_warns`,
each seen red under four mutations (default back to `"pymc"`, a per-chain list for nutpie, no
`compile_kwargs`, no warning).

---

## 2026-10-20 — the isochrone fitter reddens with the Gaia EDR3 colour-dependent law, not a constant CCM89 coefficient

**Symptom.** NGC 6383's isochrone fit puts A_V at 0.65, below every independent estimate (UBV of the
OB stars 0.93-1.09; Gaia-era catalogues 1.2-1.3). The per-star log L of hub finding
`agent-findings/ngc6383-av-prior-2026-10-20.md` section 6 showed that the law is part of it: with the
Gaia law in place of the constant coefficients the free fit has a higher log L with the same six
parameters.

**Cause.** `_deposit` shifted G by `kG * Av` and the colour by `(kBP - kRP) * Av` with three numbers
evaluated once from CCM89 at the bands' effective wavelengths (0.844, and E(BP-RP)/A_V = 0.449). A
broad-band extinction coefficient depends on the source's SED and on the extinction itself (Jordi+2010,
Danielski+2018); DPAC publishes the dependence as a polynomial in the intrinsic (BP-RP)_0 and A_0
(Riello+2020, fitted on Kurucz spectra reddened with the Fitzpatrick+2019 curve, Teff 3500-10000 K,
0.01 < A_0 < 20 mag). For a 1 Myr population that spans B stars to M dwarfs, one coefficient is wrong
in a colour-dependent way.

**Fix.** `extinction_law` argument. `"gaia_edr3"` (default for the Gaia EDR3 bands with R_V = 3.1)
applies the main-sequence "BPRP" polynomials of the ESA table to each model point at its own
intrinsic colour (colour clipped to [-0.06, 2.5], A_0 floored at 0.01 inside the coefficient only), for
the single-star track and for every point of the binary sheet. `"ccm89"` keeps the old arithmetic
bit for bit. The 30 coefficients are constants in `_isochrone.py`, pure arithmetic on `xp`, so the
same expression traces in PyTensor and JAX; no dependency was added. **`Av` keeps its name** (posterior
variables, saved fits, `Av_range`) **but under this law it is A_0**; stated in the docstring.
Not adopted: `dustapprox` 0.2.0 (Fouesneau et al.), which ships the very same CSV (diff empty against
the file the finding used) but evaluates it in NumPy/pandas, so it cannot enter a JAX graph, and drags
in snakemake, scikit-learn and pyphot. Not adopted: Zhang & Yuan 2023, valid 4000-10000 K and
E(B-V) 0-0.5 only; the coolest PMS members of NGC 6383 (16th percentile Teff_GSP 3556 K) are outside.

**Default or option.** Default, because it is the official Gaia EDR3 law and the data are Gaia
photometry. P01 and the CCM-era validation runs are reproduced with `extinction_law="ccm89"`.

**Oracle.** The finding's per-point implementation lives outside the package (a subclass reading the
CSV). `test_ngc6383_log_likelihood_reproduces_the_hub_finding` evaluates the package at the finding's
optima, N = 254: Gaia -574.5103364045469, CCM -578.864870861596, both to 1e-6 (agreement in all printed
digits). `test_coefficients_equal_the_official_csv` checks the transcription against a copy of the CSV
read independently; the toy injection (stars reddened by the CSV law, A_0 = 0.8) is recovered by the
Gaia fitter and not by the CCM one (likelihood only, no sampler).

**Number that moved.** Free-fit log L +4.35 (-578.865 to -574.510), free A_V 0.649 to 0.770 (as A_0).
Closes ~20 % of the distance to A_V = 1.24 and ~30 % of the log L gap (15.2 to 10.6). It does not
resolve the tension: the 28 intermediate-mass stars and a single age still decide it (finding section 6).

**Not done / limits.** (1) The binary sheet's sub-primary steps `vq`, `vc` keep their A_0 = 0 values
(a colour-dependent law changes them by dk * A_0 across one EEP step); the oracle includes this
approximation because the finding made it, so it is not validated against an exact treatment.
(2) The colour clip [-0.06, 2.5] is the finding's; the ESA table is defined by Teff, and the colour
bounds were not re-derived. (3) The law is solar metallicity only (Riello+2020). (4) The default prior
U(0, 3) on A_0 is unchanged; no measured reason to move it. (5) `IsochroneFitterKW` lives on `feat/kw-isochrone`, not in dev; it subclasses `IsochroneFitter` and does not override `_deposit` (read on that branch), so it inherits the law when it merges.

---

## 2026-10-21 — same seed, same fit: `find_start` compiles with JAX; seeds and provenance are recorded

**Symptom.** Hub audit `agent-findings/ngc6383-erotica-reproducibility-audit-2026-10-21.md` §2.3: on
origin/dev (`503687e`), `IsochroneFitter.fit` with nutpie and `random_seed=11` gave **3 different draw
hashes in 5 identical processes** (toy fixture, 200 stars, 2 x 300 + 300); log t mean 6.5374 to 6.5457.
`PYTHONHASHSEED` and the thread count changed nothing.

**Where it diverged (measured).** Each stage hashed per process (2 x 200 + 100, warmup saved), on a
pristine origin/dev checkout. "cold" = empty PyTensor `base_compiledir`; "warm" = a compiledir filled
by an earlier run. `jax_compilation_cache_dir` is `None`, so JAX always compiles fresh.

| run | numba log L at a FIXED point | JAX log L at that point | `find_start` mode | warmup iter 0 | draws |
|---|---|---|---|---|---|
| cold (3 processes) and the first run in a new dir | `3c6c14` | `8f8812` | `1c4d80` | `8b05f2` | `0fa982` |
| warm (cache hit) | **`bdb5eb`** | `8f8812` | **`f4cafa`** | `cb6d01` | **`9fab94`** |

The first stage that differs is the **compiled function itself**, before any optimizer or sampler.
`find_start` on the nutpie path compiled its log L with PyTensor's default backend, which in
PyTensor 3.3 is **numba with `fastmath` and `cache` on**. A probe that only evaluates that function at
the toy truth gives `0x1.64aa9ad250cb2p+6` on a fresh compile and `0x1.64aa9ad250ca8p+6` on every
later load of the cache (3 processes). With `numba__fastmath=False`, all 3 give `...ca5p+6`. JAX gives
`...cb7p+6` in all 6. L-BFGS-B carried the last-bit difference to a mode that moved in the 11th
digit (log t 6.529862421733608 vs 6.529862421752953), and NUTS carried that to other draws.
Three hashes in the audit rather than two fit the same mechanism [I, not re-run]. Its run 1 used
`~/.pytensor`, a cache that other models had partly filled, and which callees a run compiles and
which it loads depends on what the cache holds (pymc-devs/pytensor#2457).
**nutpie on JAX is not the source.** From the same start it gave identical warmup, step size, mass
matrix and draws in 4 of 4 processes, cold and warm.

Upstream mechanism, read and not re-derived here: pymc-devs/pytensor#2457 (closed 2026-10-07). numba links a copy
of each callee into a cached caller as a weak symbol, and which copy runs depends on load order. Under
`reassoc`/`contract` the two copies compute different bits. numba declined a change (numba/numba#10899,
closed 2026-10-13: "legal because of the use of `fastmath`", MCJIT-specific, expected to change with
OrcJIT). PyTensor 3.3.4 (#2458) makes `numba__fastmath=False` effective in vectorized loops too.

**Fix.**
1. On the nutpie path, `fit` calls `find_start(..., mode="JAX")`, the same backend as the engine,
   as the numpyro/blackjax path already did. After the fix, 6 processes (3 cold, one of them with `cores=1`; 3 sharing one compiledir, the first of which fills it), with the
   numba fixed-point hash still differing in the two warm cache hits: same mode, same warmup, same draws (`6e70f1`).
   `IsochroneFitterKW` inherits `fit`, and its own `find_start` passes `mode` to its compiled
   objective. On the KW toy (400 stars), a fresh and a cached process give the same JAX mode bit for bit.
   With numba they differ at a relative ~1e-7 in `met`
   (`0x1.d81236b982db3p-7` vs `0x1.d812338428ad5p-7`).
2. `random_seed=None` draws a seed (`inference.resolve_random_seed`), uses it and records it.
3. `ModeSearchConfig(seed=None)` is the new default. The seed is derived from the fit's seed
   (`modesearch.derive_seed`, a `SeedSequence` over the seed and the tag `"mode_search"`). Until now
   it was `seed=0` whatever the fit seed, so every PASS/FAIL came from one set of 16 starts. An
   explicit seed is kept. The seed used is in the report (`"seed"`). Applies to `inference._sample`
   (structure, parallax, distance, velocity paths) and to `IsochroneFitter.fit`.
4. `trace.attrs["erotica_provenance"]` (JSON string; read with `inference.fit_provenance_summary`):
   `build_metadata` (erotica version, git commit + dirty flag of the imported tree, Python, platform,
   tracked dependency versions, now including `nutpie` and `jaxlib`), the fit and mode-search seeds,
   the engine and its backend. For the isochrone fit it also holds the fitter class, the extinction
   law, the start point and its sha256.

**Oracle.** `tests/test_fit_determinism.py::test_same_seed_gives_the_same_draws_from_a_fresh_and_a_cached_compile`
(slow) runs the fit in three subprocesses that share one empty compiledir: fresh, cached, and a
different seed as the negative control. The fresh and cached draws must be equal; the control's must
differ. The fast guard `test_the_nutpie_start_search_is_compiled_with_jax` spies the backend and the
RNG that `find_start` receives. Seeds and provenance: `tests/test_fit_seed_provenance.py`, including a
`to_netcdf` round trip and the draws regenerated from a recorded entropy seed.

**What "same seed" promises now, and what it does not.**
- Same seed, same package versions, same machine: the same isochrone fit with nutpie, whatever the
  state of the PyTensor cache. Measured on this Mac (arm64).
- **Not across machines or versions.** XLA and LLVM may compile the same graph to other instructions,
  so frozen numbers keep tolerances derived from Monte Carlo error. Bit equality is never expected
  across environments.
- **Still exposed to the numba cache:** anything compiled with PyTensor's default backend.
  - `nuts_sampler="pymc"`.
  - The post-fit mode search of `inference._sample`, whose `ModeSearchConfig.backend` default is
    `None`. The isochrone fit passes `"JAX"`.
  - Any user code.
  
  A user who needs that path reproducible across cache states sets `PYTENSOR_FLAGS=numba__fastmath=False`
  (effective in vectorized loops from PyTensor 3.3.4). This is not imposed here, because it changes
  the speed of the user's other models.

## 2026-10-26 — `erotica.viz`: an A&A style and a layout check, and no figure registry

**Symptom.** Every paper figure script carried its own copy of the same rcParams block and the same
column width, and the HD 159176 manuscript figures reproduced their numbers while a legend covered a
data point and a y-axis label was cut in half. `core._style.DEFAULT_RC_PARAMS` is 8×6 in at 12 pt:
right for a notebook, a factor two too large for an A&A column.

**What already exists, so it is not rebuilt here.** Corner plots: `corner` (2.3.0). Traces,
posterior-predictive checks and PIT/ECDF calibration: `arviz-plots` (1.3.2: `plot_trace`,
`plot_ppc_dist`, `plot_ecdf_pit`), already in the `bayes` extra. CMD with isochrones, King profile,
proper-motion plane, cumulative segregation, condensed tree and reliability diagram: already in
`erotica.analysis.figures`, `erotica.core._plots` and `erotica.calibration`. Journal styles:
SciencePlots 2.2.2 ships IEEE and Nature styles and no A&A style (its PyPI description, read 2026-10-26).

**Fix.** `erotica.viz` adds only the shared part: `AANDA_RC` and `aanda_style()` (scoped with
`rc_context`, so `apply_default_style()` for interactive plots is untouched), `figsize()` with the
widths from `aa.cls` (184 mm text, 4 mm column gap → 90 mm column), the four Okabe–Ito colours that
pass a colour-vision-deficiency validator (the full eight fail it: yellow too light, black without
chroma), and `check_layout()`, generalised from the HD 159176 figure guard. Added the same day at the author's request: `save_figure()` writes the PDF and a 300 dpi
`<stem>_preview.png` beside it, because a one-column PDF opens at its true ~9 cm in Preview and is
too small to inspect; the PDF stays the publication artefact. The style is a Python
dict, not a `.mplstyle` file: neither `pyproject.toml` nor `MANIFEST.in` declares package data under
`erotica/` (no setuptools-scm either), so a style file would not reach the wheel.

**Not added: a machine-readable registry of figure types.** It would describe the programme's
papers, not this package's API, and nothing in the package would read it. It lives in the hub
(`state/figure-types.yaml`).

**Oracle.** `tests/test_viz.py`: the widths against `aa.cls` and, independently, against the
`\textwidth=523.5307pt` LaTeX reports; one figure per layout rule built to break it, next to a clean
figure that must pass. Mutations, each seen red and restored: OVERLAP never reported (2 tests fail),
CLIPPED tolerance infinite (1), FONTSIZE disabled (1), dense clouds counted (1), `allow` ignored (1),
preview at 200 dpi (1), preview not written (1).

## 2026-10-27 — Wilson (1975) in `compare_radial_profiles`: own solver, LIMEPY as oracle, and King can imitate it at high W0

**Hilo G7.** `models=("wilson",)` / `WilsonPriors` / `erotica.analysis.wilson`. The Wilson projected profile is the
`g = 2` lowered isothermal model: Poisson solve + Abel projection, **no closed form** (the hub thread said "closed-form integral";
that is false). Tabulated for `W0` in [1, 10] (0.25 steps, interpolated at fixed `R/r_0`; the first attempt interpolated at fixed
`R/r_t` and was 8 % off in the count at W0 = 7.37).

**Why not a LIMEPY dependency.** `astro-limepy` 1.2 (MIT, last release 2023-06) fails on current SciPy: `nsteps=1e6` must be an
`int`, and `dopri5._solout` rejects its callback on SciPy 1.18; it runs after the first patch on SciPy 1.14. (PyPI `limepy` is an
unrelated LimeSurvey client.) It is the external oracle instead: frozen values in `tests/test_wilson.py`, a live cross-check
when installed. Against `scipy.integrate.quad` this code agrees to ~1e-5 where LIMEPY's projection is off by up to 1.3e-3.

**Measured.** r_t/r_0 agrees with LIMEPY to 1e-5 (W0 = 3, 6, 9; g = 1 and 2). Uniform line-of-sight quadrature was 6 % off at
W0 = 9 (r_t/r_0 = 2132), fixed with sinh-spaced nodes. King (g = 1) vs the King 1962 formula: max |dS| 0.0026 at W0 = 7, 0.0176 at
W0 = 3. Model comparison on synthetic data (SMC): Wilson truth at W0 = 3 / 5 beats King by ln B = 24 / 39 (N = 3021 / 5793); at W0 = 8
King *wins* by 0.5: King's free R_t imitates a concentrated Wilson profile. NGC 6383 members (N = 628, ML): see
`tools/validation/wilson_ngc6383_smoke.json`.

**Oracle / mutations seen red.** Uniform nodes (quad test), g = 1 in the table (8 tests), count without 2 pi (9), no truncation
(1 test, added after the first mutation survived), Poisson coefficient 9 -> 8 (5).

## 2026-11-05 — `erotica.membership`: the mixture of the membership rule, and four numbers that were wrong on the way

**Plan:** hub `agent-findings/membership-rule-literature-2026-11-03.md` §6, rule in hub `methodology.md` §A.3 (decision AD-I48).
`erotica.calibration.corp` (CORP, ported from hub `agent-findings/scripts/c5_mixture.py::corp`) and `erotica/membership.py`
(`MixtureModel`, `Truncation`, `TwoLineRule`, `calibrate_by_injection`, `propagate`), structure from `c5_mixture.py::Model`.

**What was wrong first, each measured on the test fixture (details in the docstrings):**
- **P_A as a plain mean of probabilities, clipped at 1e-300.** A component far outside the region got P_A = 0 → log clip →
  +690 nats per star; the first smoke fit parked the cluster outside the circle at log posterior +272 820. Fixed by
  log-sum-exp of `log_sigmoid` (`CircularRegion.logprob`) and a log-space parallax window without cancellation.
- **The field's P_A sampled through its own Gaussian.** A broad, elongated field puts almost no QMC normals inside the
  region; the optimiser found shapes whose P_A was underestimated by ~e^19 per star (log posterior +7 661 against −130 at the
  real mode). The field integral now uses nodes over the region (`region.support`); the cluster keeps the C5 Gaussian QMC.
- **Field scale allowed down to R/2.** One of the 3-start smoke fits landed in the swapped mode (σ_c → 0.002, field shaped
  like the cluster). Field scales now start at R, cluster σ ends at R; the box is a convention (C), documented in `default_bounds`.
- **6 uniform starts missed the global mode in 1 of 4 seeds** (400 stars, 13 parameters). `fit(init=...)` adds the detection
  stage's cluster as one more start; the verdict counts it among the "prior" starts and `MixtureFit.init_start` says so.

**Oracles / mutations seen red.** V1 against an independent truncated MLE (Rice radial integral + `truncnorm`): residual is
QMC error, 3.9e-3 with 4096 normals and 4e-4 with 16384 at an edge of width 0.03. Components integrate to 1.0001 / 0.99997 on the
selected volume. Red: PAV → identity (2 tests), cluster P_A (V1 + recovery + normalisation), field P_A (recovery +
normalisation), cluster W (V1, **only after** moving V1's window to cut the cluster — with ϖ_c centred it survived), field W
(normalisation **only**: recovery stayed green, the field's parallax shape absorbs the factor), veto, Bernoulli-as-cut, generator
ignoring the selection. Weakest guard: `nopa` on the field fails η by 0.066 at the test seed and by 0.053 against 0.05 at seed 2.

## 2026-11-05 — `erotica.membership` validated on the real cone: V2 fails, and what is missing is measured

**Validation:** hub `agent-findings/membership-rule-validation-2026-11-05.md` (preregistered in hub commit 56b6eef before
running). Script and JSON: hub `agent-findings/scripts/membership_rule_package_validation.py` / `.json`. The 300 injection
replicates of the hub's §10 (three empty Gaia DR3 control fields of B12, members from the hub's C0 model), reproduced
bit-for-bit (y, G, r, ℓ_B), so every arm is scored on the same 60 507 star-replicates.

**The numbers:**
- C0 passes: 36.2 field responsibility on NGC 6383's 254 (gate [25; 45]). V0 passes in three empty fields, one at the edge
  (Σp 4.93 against 5).
- **V2 fails.** CORP MCB 0.0145 > 0.01 overall, > 0.02 in four of six subgroups, 0.29 at G >= 18.5. AUC 0.727, against 0.976 for
  the hub's model (A0) and 0.985 for its per-G-fraction variant (A1). η is recovered (0.139 against 0.136), so the defect is
  discrimination, not the fraction.
- Measured on the same arrays: the astrometric line has AUC 0.728 with this Gaussian field, against 0.794 with the hub's
  empirical field conditioned on G (0.747 against 0.881 at G < 16). The photometric line alone is 0.928. Adding it to the logit
  passes the overall gate (MCB 0.0029) and still fails G >= 18.5 (0.082).
- Laplace coverage of the cluster parameters: 0.54-0.56 at 68 %, 0.85-0.90 at 95 %.
- Against the state of the art on 60 of the replicates: P01's p̃ and HDBSCAN `probabilities_` fail the same gate (MCB 0.013 and
  0.012). This module's Brier is better than p̃ in five subgroups (overall −0.0100 [−0.0137; −0.0062]) and worse at
  G >= 18.5 (+0.077). P01's list carries 9.4 % field stars (65 % among the faint ones). The two-line rule at 0.99 stays ≤ 4.1 % in
  every subgroup, with completeness 0.16.

**Defect fixed on the way** (124e30e): `calibrate_by_injection` drew the injected members' errors and G from the field
catalogue. It now takes `member_donors`; the test passes the non-default and was seen red with the parameter ignored.

**What this changes:** the module docstring now says p is not a calibrated membership probability on a real young-cluster cone
until three pieces are in: the CMD axis, the field conditioned on G, and the per-G mixing fraction. Each is to be judged
against these same replicates, V0 and V3.

## 2026-11-05 — the three missing pieces: CMD line in p, empirical field, per-G fraction

**Validation:** hub `agent-findings/membership-cmd-axis-2026-11-05.md` (preregistered in hub commit 8b236c3 before running;
code in 892d721). Script: hub `agent-findings/scripts/membership_cmd_axis.py`. Same 300 replicates, V0 and V3 as the
validation above; seven arms, the full factorial over the three pieces.

**What went in, each off by default:** `MembershipData.lines` + `MixtureModel(lines=...)` (a per-star log-likelihood
ratio multiplies the cluster term; the CMD line is `photometric_llr` from `MemberSequence` + `SidebandTemplate`, the
hub's density-ratio form, not an isochrone); `EmpiricalField` (flat PM over the region, the sideband's p_f(plx | G));
`n_groups` with one prior per group. `calibrate_by_injection` refuses a model whose axes it cannot draw.

**The numbers (MCB overall / at G >= 18.5, AUC):** CMD line alone 0.0023 / 0.079, 0.943; + empirical field 0.0035 /
0.078, 0.964; + per-G fraction 0.0016 / 0.0163, 0.944; all three 0.0010 / 0.0155, 0.978. The last two pass all six
subgroups, V0 and C0, and beat a constant p on the X-ray/YSO line. Without the CMD line no arm passes.

**A diagnosis that corrected the earlier one:** the gap in line A at G < 16 (0.747 against the hub's 0.881) was mostly the
field's PM *shape* (a fitted Gaussian against flat: 0.747 → 0.826), not the parallax conditioned on G (→ 0.870 only on top
of the flat PM). Measured with the Gaussian fits frozen.

**Open:** the comparison with pyUPMASK on these replicates (not run: external code needs the author's approval); the
faint bin's prior on the field count is ~32 % high, so faint mid-range p is under-confident.

## 2026-11-05 — the cone configuration: all three pieces, confirmed on new replicates; and pyUPMASK

**Choosing between the two arms that passed** (CMD line + per-G fraction, and all three pieces) was a post hoc question
after the first 300 replicates: the preregistered rule took the one with fewer pieces, the other had the better Brier in
all six subgroups. Settled by a confirmation preregistered in hub 62ec43c before any fit: 300 new replicates of the same
generator (seeds 4101-4103, fit seeds 1300-1599), V0 on ten acceptances per field, and the decision rule written in
`decide()` of hub `agent-findings/scripts/membership_cmd_axis_confirm.py`. All three pieces pass V2 in all six subgroups
(MCB 0.0012 overall, 0.0174 at G >= 18.5) and V0, and beat the other arm in Brier overall (-0.0047 [-0.0054; -0.0041]),
with no subgroup against. So `cone_mixture()` returns that configuration and `CONE_P_HI = 0.8` is its V4 threshold.

**Its limits:** the new replicates reuse the three field catalogues, the member ridge that colours the injections and the
faint-bin field prior (~32 % high, hub thread B16). The X-ray/YSO line on the real cone does not separate the two arms
(Delta log score -0.42 [-1.98; +1.52]). One line of evidence, not two.

**pyUPMASK on the same 300 replicates** (Pera+2021, commit 509e9090, the bench configuration): MCB 0.252, Brier 0.355,
AUC 0.762, and p ~ 0 beyond 20' (AUC 0.515); p = 1 to every star of the three empty fields (n = 19-33). Both arms beat
it in Brier overall and in all six subgroups. The bench figure (pyUPMASK Brier 0.012 on fractal synthetics) does not
transfer to a cluster that fills the search window.

**Defaults unchanged:** `MixtureModel(lines=())` stays the constructor default, because a p that weights an isochrone fit
must not carry the CMD; the validated configuration is the named preset.

## 2026-11-05 — `lambda_msr`: the "Parker & Goodwin error bar" was the null band; now it is the bar on Λ

**Symptom.** `SegregationResult.lo_1sigma`/`hi_1sigma` were documented as *"Parker & Goodwin (2015) percentile error bars"* but
computed `mean(pool)/q_{5/6}(pool)` and `mean(pool)/q_{1/6}(pool)`. Neither depends on `T_massive`: they are the 1/6 and 5/6
quantiles of Λ **under the null**, a band around ~1. Found in the hub while writing the AD-P66 exploratory table: at 50′ the fields gave [0.81; 1.33] for Λ = 1.45 and
for Λ = 3.48 alike.

**Cause.** The original comment reasoned that "mapped through Λ = mean_ref/T the order inverts", which is true of the **null**
quantiles of Λ (that is how `null_p95` is built) and not of a bar on the measured Λ, whose denominator is the one massive-subset
length. The test asserted the same formula at rtol 1e-12 against a pool recomputed in the test: it re-implemented the code
instead of checking the promise (the "reimplements" cause), so it could only fail on a swap of
`lo` and `hi`.

**Source of the fix.** Parker & Goodwin (2015, MNRAS 449, 3381, `2015MNRAS.449.3381P`, read in arXiv:1503.02692 §2.2, Eq. 2;
the identical text is Eq. 1 of Parker et al. 2011, `2011MNRAS.412.2489P`, arXiv:1011.5503 §3.2):
Λ = ⟨l_average⟩/l_subset with +σ_{5/6}/l_subset and −σ_{1/6}/l_subset, where the lower (upper) uncertainty is *"the MST length
which lies 1/6 (5/6) of the way through an ordered list of all the random lengths (corresponding to a 66 per cent deviation from
the median value, ⟨l_average⟩)"*. With the deviations measured from ⟨l_average⟩ the bounds are exactly `q_{1/6}/T` and
`q_{5/6}/T`. The paper calls ⟨l_average⟩ both "average" and "median"; centring on the pool median instead moves both bounds by
(mean − median)/T, measured on NGC 6383 at N_MST = 10 as +0.005 to +0.052,
against half-widths of 0.3-1.4. The mean is used because it is the same quantity as Λ's numerator.

**Fix.** `lo_1sigma = q_{1/6}(pool)/T_massive`, `hi_1sigma = q_{5/6}(pool)/T_massive`; the null band is kept as
`null_p17`/`null_p83`, built like `null_p95`.

**Oracle.** `test_parker_goodwin_bar_matches_a_hand_computed_three_star_case`: three collinear stars with pair distances
{1, 2, 3} and the two heaviest at distance 1, so Λ = 2 with the bar [1, 3] exactly and the null band [2/3, 2].
`test_parker_goodwin_bar_brackets_a_strongly_segregated_lambda`: Λ > 3 in a Plummer sphere, `lo < Λ < hi`, the relative width
equal to the pool's relative 1/6-5/6 spread, and the null band below the bar. Re-applying the old two lines turns both red
(0.669 against 1; Λ = 10.3 outside the null band [0.73; 1.51], where the corrected bar is [6.82; 14.06]). The old test was replaced, not loosened.

**Number that moved.** NGC 6383, 40′, N_MST = 10: Λ = 2.86, the returned bar went from [0.80; 1.34] to [2.14; 3.59]. No
published number used these fields: P01's Fig. (`mass_segregation_mst.pdf`) plots `σ_norm/l_massive` from its own script, and
the hub's PG15 bars were computed by hand with the corrected formula.

## 2026-11-05 — `"ccm89_o94"`: O'Donnell (1994) in the optical, and the label that said it was already there

**Symptom.** The comment above `_ccm89`, the `IsochroneFitter` docstring and the hub's model catalogue all said
"CCM89 + O'Donnell 94". The optical polynomial in the code was CCM89's (`0.17699 y - 0.50447 y^2 ...`), so
`_ccm89` gave 0.8444 / 1.0724 / 0.6231 at the Gaia G / BP / RP effective wavelengths, equal to `CCM89` of
`dust_extinction` 1.7 and not to its `O94` (0.8362 / 1.0834 / 0.6344). Found by the hub's survey of extinction laws. The label was wrong; the numbers that reached P01 were
CCM89's and are what P01 says it used, numerically.

**Fix.** The author chose to implement O94 rather than only relabel (hub decision AD-I54). `_ccm89(lam, Rv,
optical="ccm89" | "o94")`: with `"o94"`, the 1.1 <= x <= 3.3 um^-1 branch is O'Donnell (1994, ApJ 422, 158,
`1994ApJ...422..158O`) p. 161, coefficients copied from the ADS scan; infrared and ultraviolet stay CCM89, as the paper
prescribes. A new law name, `extinction_law="ccm89_o94"`. **`"ccm89"` keeps its arithmetic bit for bit** (the frozen
oracles, `test_fit_determinism`, the C1 certificate and P01 pin it), and its docstring now says pure CCM89.

**Default.** Unchanged for the Gaia EDR3 bands at R_V = 3.1 (`"gaia_edr3"`). The fallback for any other band or R_V
moves from `"ccm89"` to `"ccm89_o94"`, because that fallback was documented as CCM89 + O'Donnell 94; this is the law the
package said it used. The 2MASS J, H, Ks wavelengths sit at x < 1.1, where the two laws are identical, so only an
optical non-Gaia band or a Gaia fit at R_V != 3.1 can see the change. Open as a question to the author.

**Measured.** At the Gaia wavelengths and R_V = 3.1: k_G -0.97 %, k_BP +1.02 %, k_RP +1.82 %, k_BP - k_RP -0.08 % (O94 relative to CCM89).
With a constant law the likelihood sees only (dm + k_G A_V, k_col A_V), so a CCM optimum maps exactly onto an O94 one:
A_V' = A_V k_col / k_col', dm' = dm + k_G A_V - k_G' A_V'. On the NGC 6383 frame of the hub's metallicity tornado
(stored CCM optimum, A_V 0.7586, dm 10.2125) that map gives A_V 0.7592 and dm 10.2182 with the same log L to the last
printed digit; the dm prior is the only term that breaks the identity. The re-optimised O94 fit is in the hub finding
`extinction-o94-2026-11-05.md`.

**Not adopted.** A dependency on `dust_extinction`: it is the oracle (frozen values in `tests/test_isochrone.py`), not
a runtime need, and its models are NumPy/astropy, not traceable in PyTensor or JAX. Fitzpatrick 1999/2004, Gordon 2023 and
the other curves of the hub's survey: not asked for, and the Gaia EDR3 law already covers the default case.

**Oracle / mutations seen red.** `TestODonnell94`: both branches against `dust_extinction` 1.7 at 21 (R_V, lambda) points
to 1e-12; the coefficient tuples against p. 161; IR/UV identical to CCM89; the published step at x = 1.1 (< 4e-4) and
x = 3.3 (0.009-0.011, the same in `dust_extinction`). Mutations: one coefficient 0.104 -> 0.105 (24 tests red); the
`"ccm89_o94"` law routed to the CCM89 branch (2 red); the fallback back to `"ccm89"` (1 red).

**Correction, same day (2026-11-05), after the entry above was committed.** The entry above, and the docstrings it
describes, kept saying that `"ccm89"` is "what P01 used". That is false. P01's isochrone fit ran ASteCA ("the CCM89
extinction law with the optical coefficients of O'Donnell 1994, as implemented in ASteCA", aa52082-24.tex), and
ASteCA's `ccmo_model` (0.7.0, and the legacy copy under `data/test/NGC6383/ASteCA/packages/synth_clust/extin_coefs.py`)
does use the O94 polynomials. At erotica's Gaia wavelengths it gives 0.8361983917837449 / 1.0833639679451164 /
0.6343873059899496, **bit-identical to `"ccm89_o94"`** (now a test). So P01's text is right, and this fitter's
`"ccm89"` was never P01's law: the 2026-10-20 entry ("P01 and the CCM-era validation runs are reproduced with
`extinction_law="ccm89"`") holds for the validation runs, not for P01. The docstrings and the CHANGELOG now say so.

**Regenerable, 2026-11-11.** The "Measured" paragraph above pointed only at a hub finding for its fit-level numbers
(the Codex review of PR #59). `tools/validation/extinction_o94_ngc6383.py` (sidecar `extinction_o94_ngc6383.json`) now
recomputes them from this repository: the four coefficient shifts (-0.97 / +1.02 / +1.82 / -0.08 %, from the fitter's own
effective wavelengths), and the map of the stored CCM optimum (quoted from the hub's `ngc6383_feh_tornado/ccm_free.json`,
embedded in the script and checked against that file when the hub is present) to A_V 0.7592, dm 10.2182, equal to the
hub's `control_mapped_params` to 0.0. The log L identity is measured on this fitter's single-age `loglike` for the 254
members of the P01 reference sample: |Delta log L| = 0.0 at the mapped point, against 0.250 for O94 at the unmapped point
and 0.045 for the map without rescaling A_V (the two controls). That log L (-582.33) is not the hub frame's (-545.27, two
ages and an empirical field); the identity holds in both because both apply the law only as the constant shifts. Every
figure quoted above reproduced; none changed. The structural claim is also a CI test on synthetic data
(`TestODonnell94::test_constant_laws_are_one_reparametrisation`; seen red with a quadratic A_V term added to the colour
shift).

**Evaluation order, 2026-11-11.** The O94 branch now evaluates its polynomials by Horner from the highest degree, the
order of `np.polyval`, which ASteCA's `ccmo_model` and dust_extinction's `O94` both use. The power sum it replaced was
already bit-identical to ASteCA at the three Gaia wavelengths, but differed from `np.polyval` in the last bits at 20145 of
40002 (x, a|b) evaluations on a 20001-point grid of 1.1 <= x <= 3.3 (up to 5.0e-14). Now 0 of 40002, a test
(`test_evaluation_is_np_polyval_bit_for_bit`, red on the power sum). The `"ccm89"` branch is untouched.

## 2026-11-09 — `erotica.metallicity.pms_bias`: ASPCAP's [Fe/H] deficit in young K stars, with the symptom as regressor

**Symptom.** ASPCAP DR17 returns [Fe/H] too low for young (< 10 Myr) late-G/K stars. In the 104-star calibration sample
(12 clusters), relative to the Pleiades + alpha Per G-dwarf anchor (+0.021), the median deficit is -0.17 dex without
infrared excess (Ks - [4.5] < 0.4, 82 stars) and -0.45 dex with it (22). Using ASPCAP [Fe/H] of a young cluster as its
metallicity, as the HD 159176 / NGC 6383 work needed, inherits that offset. The DR17 calibration applies no correction for it
(hub finding, section 4.2).

**Cause (as far as measured; inferred where marked).** Something in the spectrum that varies star to star lowers ASPCAP's
log g and [Fe/H] together. Measured in the hub's young-K sample: the infrared excess correlates with ASPCAP's log g
(rho = -0.78, N 122) and not with the physical log g from the Gaia luminosity (+0.02); inside a cluster at fixed T_eff,
[Fe/H] follows ASPCAP's log g (+0.26 dex per dex in stars without excess) and not the physical one. Which mechanism
(veiling, spots, Zeeman) is the hub's section 6, not this module's claim.

**Fix.** An empirical model, delta = a + b (log g_ASPCAP - 4) + c (T_eff - 4800)/500 + d max(Ks - [4.5], 0), OLS on the
104 stars, per-star scatter sigma_e = 0.061 and between-cluster tau = 0.028 from the residuals. Prediction error =
parameters (+) tau (+) sigma_ref 0.05 (+) anchor 0.005, without sigma_e. Ported from the hub prototype
`agent-findings/scripts/apogee_pms_bias_correction_2026_11_09.py`; the coefficients are its `.json` at full precision.
Three guards follow from the regressor being the symptom: `logg_source` is required and only `"aspcap_dr17"` /
`"aspcap_dr19"` pass (a log g from isochrones or another pipeline is a different variable); outside T_eff 4000-5500 K,
log g 3.0-4.8 or Ks - [4.5] -0.2 to 2 a `PMSBiasDomainWarning`; and `extrapolated` for a star without excess
(< 0.4, the split of the hub findings of 2026-11-06 and 2026-11-09) at log g < 3.45, because the slope b is learned
mostly from disc stars at low log g. In this sample the lowest-log g star without excess sits at 3.507; the hub's
"two stars below 3.45" refers to the 2026-11-06 sample, not to these 104.

**Not done.** No physical model, and no claim that the terms are mechanisms. 12 clusters, all within 1 kpc and mostly northern.
Not added to `docs/api/index.rst`, which is a curated list with a stated count.

**Oracle.** The prototype's frozen outputs: N 104 in 12 clusters from the 229-row table, LOCO RMS 0.076 per star against
0.137 for a constant (and 0.047 per cluster mean), delta = -0.238 +- 0.060 (4654 K, 3.78, 0.04) and -0.320 +- 0.063
(5024 K, 3.20, 0.09) for the two NGC 6383 members, all reproduced. The embedded coefficients are refitted to 1e-10.
Non-default arguments have exact consequences: `anchor=0` moves only `a`, by 0.021; `sigma_ref` and `anchor_err` add in
quadrature.

**Mutations seen red** (`tests/test_pms_bias.py`): no clip of the excess (2 tests), sign of the log g term (4), `|` for `&`
in the extrapolation flag (2), anchor error dropped from sigma (2). The excess clip does not move the LOCO thresholds
(8 calibration stars have Ks - [4.5] < 0, the most negative -0.06); only the refit and the negative-excess test catch it.

**Number that moved.** None in the package: new module. Source: hub `agent-findings/apogee-pms-bias-deep-2026-11-09.md`
sections 4.3 and 7; author decision D26-52 (2026-11-09).

## 2026-11-10 — the faint-bin field prior: calibrating it on empty fields does not pay (hub thread B16)

**Symptom:** faint (G >= 18.5) mid-range p under-confident; the A1 prior on the faint field count sat ~32 % above the
truth in the confirmation replicates. **Cause, measured:** the flat extrapolation of the PM sideband (0.6-1.5 mas/yr) into
the acceptance is wrong by a G-dependent, field-dependent factor. On eight empty fields of the plane near NGC 6383, ln(T/E1)
has mean +0.29 / -0.01 / -0.06 and field-to-field sd 0.51 / 0.38 / 0.26 (G < 16 / 16-18.5 / >= 18.5): the ~32 % was two of
the three validation fields, and the model term of 0.07 is ~4x too small. **What was added:** `expected_field_count`,
`FieldPriorCalibration` (mean and spread of the log ratio, `leave_out`) and `sideband_field_prior`, whose default is the A1
prior `cone_mixture()` was validated with. **Oracle (preregistered in hub 921e222, the 300 confirmation replicates,
leave-one-field-out):** the calibrated prior improves the faint Brier by -0.0056 [-0.0063; -0.0049] and passes V0, but
worsens r < 20' (+0.0008) and 16-18.5 (+0.0006), so by the preregistered rule it is **not** the default. A prior at the
true per-field count gives -0.027: the margin is per field and does not transfer between fields. With that perfect prior
the faint mid-range bias only drops from +0.148 to +0.108, so most of it is the likelihood: the empirical field is flat in
PM inside the region, the same flatness that fails in the sideband [inferred, not isolated]. **Next:** a non-flat field PM
density for the faint bin, judged against the same oracle.

## 2026-11-10 — the cluster's P_A off the region: Gaussian QMC fabricated a mode; the region nodes alone fail inside

**Symptom (hub C7, `agent-findings/ngc6383-kappa-inmodel-e123-2026-11-09.md` §1.13):** in the hub's κ model of NGC 6383
the member's per-star mean can sit outside the PM acceptance; with P_A drawn from the member's Gaussian (512 QMC normals,
the scheme of this module's cluster branch) one star got log P_A = −31.14 against −8.37 by brute force, a 22.8-nat bonus
(the component is divided by P_A), and the chain stuck in a mode that does not exist. **Measured on this module** against
the radial Rice integral (hub `agent-findings/scripts/erotica_pa_quadrature.py`, `_measured.txt`; R ∈ {0.33, 1.5},
edge 0.02/0.03, s ∈ {0.015, 0.03, 0.1, 0.4}): the Gaussian QMC errs by up to **1.26 nats at 3 s outside, 17.8 at 5 s,
57.5 at 8 s** (underestimates: bonuses). **The obvious fix is wrong too:** integrating the cluster over the field's
region nodes only (1024 nodes) errs by **10.3 nats** at the edge for s = 0.015, because the nodes are coarser than a
bright member's Gaussian. **Fix:** the cluster combines both node sets by multiple importance sampling with the balance
heuristic (Veach & Guibas 1995); `CircularRegion.support_logdensity` gives the density of the region nodes. Worst error:
0.003 nats inside, 0.081 at 3 s, 0.064 at 5 s. Cost: 2.2 → 4.4 ms per gradient on the 400-star fixture.
**Not fixed:** sd ≈ 5 edge widths with the mean ≥ 8 s out still errs by 0.72 nats (the integrand peaks in the logistic
tail beyond R + 12 widths), and log P_A has one 0.02-nat step at 5.2 s out for s = 0.1 (smoother variants — nodes ∝ prob,
a C² taper — traded it for 0.6-0.8 nats of error at 5 s). The default box reaches 0.2 R / s sd out at its corner.
**Oracle:** `test_cluster_pa_*` (mean 3 and 5 s out against Rice, anisotropic 4 sd out against a dense grid, and a
narrow member inside that kills the region-nodes-only variant); red before the fix (+0.68, −9.1 nats; anisotropic
red), red again under each mutation. **Side effect, measured:** the fixture fits (256 normals) move toward the
converged answer: against fits with 16384 normals (the old scheme converges with the mean inside), |Δμ_x| goes from
0.036-0.046 to 0.000-0.034 and |Δσ_c| from 0.015-0.025 to 0.001-0.018 over seeds 0-3. The recovery tolerances hold.

## 2026-11-11 — `pms_bias` predicts from the hierarchical posterior; the OLS with tau by moments stays as the control

**Symptom.** `predict_bias` gave the two NGC 6383 members delta = -0.238 +- 0.060 and -0.320 +- 0.063 (entry of
2026-11-09). That sigma adds the between-cluster scatter tau = 0.028 as if it were known; it is a moment estimate from
12 clusters. With 12 clusters tau is not known, and the uncertainty of a prediction for a new cluster has to carry that.

**Cause.** The hub's hierarchical fit of the same model (finding `agent-findings/pms-bias-hierarchical-2026-11-10.md`,
model M1: random cluster offsets tau z_c, non-centred; per-star error sqrt(fe_h_err^2 + sigma^2); priors a, c ~ N(0, 0.3),
b, d ~ N(0, 0.5), tau, sigma ~ HalfNormal(0.10), each scale argued there from a physical range) gives tau a posterior
median of 0.043, 68 % [0.031; 0.060], P(tau < 0.02) = 0.020. The moment estimate 0.028 sits at the 4th percentile of that
posterior, and it entered the prediction as a point. The members' centres barely move; their sigma was short by 0.013.

**Fix (author decision D26-64, 2026-11-11).** The default of `predict_bias` is the M1 posterior. Its draws (2 nutpie
chains x 4000 after 2000 tuning, seed 11, from the hub run `scripts/pms_bias_hierarchical_2026_11_10.py fit`, draws file
sha256 f290b5a6..., hub commit 0669a745) ship as package data, `erotica/metallicity/data/pms_bias_hierarchical_posterior.npz`
(float32, 340 kB; `[tool.setuptools.package-data]` added so the wheel carries it). Applying the correction therefore needs
no sampler. `predict_bias` takes the predictive moments in closed form from the draws,
sigma = sqrt(Var(x.beta) + E[tau^2] + sigma_ref^2 + anchor_err^2), deterministic, no random numbers; `predictive_draws`
returns the joint predictive for stars of one new cluster (u_new and r shared), which is what averaging members needs:
the mean of the two members is -0.277 +- 0.075, not +- 0.053. `fit_hierarchical_model` refits with PyMC + nutpie (JAX
backend, through `erotica.analysis.inference._sample`, `cores=1`). No optional extra was added: `pymc[nutpie]`, `jax` and
`arviz` are already core dependencies (pyproject, 2026-10-19), so the lazy import only keeps `import erotica.metallicity`
light. The OLS path is unchanged and selectable (`model=CALIBRATED_MODEL`). The vendored calibration table gains
`fe_h_err` (ASPCAP DR17 FE_H_ERR, joined by apogee_id and fe_h as the hub loader does; the 104 selected values equal its
output exactly), which the refit needs.

The **Student-t** likelihood is shipped as a declared arm, not the default (author decision D26-63): `load_posterior("student_t")`.
The normal likelihood does not reproduce the tails of the within-cluster residuals (excess kurtosis 5.35 against
[-0.73; 0.99] in replicas, a statistic chosen after looking), and one disc star of NGC 2264 decides it; with Student-t the
log g slope goes from +0.21 to +0.29 and the low-log g member from -0.323 to -0.376. Two lines, neither decisive, and
the hub asks for a second one (DR19, or no discs below log g 3.5) before the central changes.

**Not done.** The posterior is not refitted at import or install: the shipped draws are the calibration, and a refit with
another seed moves posterior means by <= 0.01 (test). No interaction term (the hub's B-int: +0.018 +- 0.056, moves the
member by 0.005; not adopted by its own rule). Mode search is opt-in in `fit_hierarchical_model`: in the non-centred
space the joint mode sits at tau ~ 0.15 with small z (the funnel), which is not the marginal mode of tau; the hub's
10-start search on M1 found one mode in (a, b, c, d, sigma).

**Oracle.** The hub run, an implementation written separately (its own `build()`, `pm.Potential` likelihood, nutpie's
numba backend): the members' Monte Carlo predictive -0.230 +- 0.073 and -0.323 +- 0.077, the Student-t arm -0.255 +- 0.082
and -0.376 +- 0.086, posterior means and tau quantiles (sec. 2.1). Here: closed-form moments within 0.002; the
closed form against `predictive_draws` within MC error; and a refit with the package's own builder (normal, Student-t,
and tau scale 0.05, a non-default prior the hub ran as B-tau) lands within 0.01 of the shipped posterior means and
0.004 of the hub's tau medians, with R-hat <= 1.01, ESS >= 400 and < 1 % divergences. Validation of the model itself is
the hub's: SBC p >= 0.040 in 7 quantities, leave-one-cluster-out predictive coverage 0.952 at 95 % and 0.750 at 68 % over
104 stars, coverage at fixed truth inside Jeffreys for the predictive in all three tau (one cell of 24, b at 68 % with
tau = 0.08, outside, at the rate the gate itself produces).

**Number that moved.**

| quantity | OLS (2026-11-09, now `model=CALIBRATED_MODEL`) | M1 posterior (default) |
|---|---|---|
| tau | 0.028 (moments, as known) | 0.043 [68 %: 0.031; 0.060] |
| delta, 2M17345303-3233578 (4654 K, log g 3.78, excess 0.04) | -0.238 +- 0.060 | -0.230 +- 0.073 (closed form 0.0725) |
| delta, 2M17344796-3234216 (5024 K, log g 3.20, excess 0.09) | -0.320 +- 0.063 | -0.323 +- 0.077 (closed form 0.0761) |
| mean of the two members | -0.279 +- 0.061 (hub sec. 2.1 table) | -0.277 +- 0.075 (joint draws) |
| (a, b, c, d) | -0.181, +0.183, +0.041, -0.124 | -0.165, +0.208, +0.047, -0.143 |

The closed-form sigma of the second member is 0.0761, the hub's Monte Carlo printed 0.077: the MC error of a standard
deviation from 8000 draws is ~0.0006.

**Mutations seen red** (`tests/test_pms_bias.py`, each confirmed applied before reading): no E[tau^2] in sigma (6 tests);
tau's median squared in place of E[tau^2], i.e. tau as known (5); Student-t as the default (4); independent u_new and r
per star in `predictive_draws` (1, the shared-offset test); no r in `predictive_draws` (2); `tau_scale` ignored in the
refit (1, the HalfNormal(0.01) test; the hub's B-tau 0.05 alone could not see it, its tau median moves 0.002); cluster
term removed from the refit model (1). First, on the code before this change, the members' test was red on sigma:
0.0595 and 0.0634 against 0.073 and 0.077.

## 2026-11-11 — `pms_bias` review of PR #61: shared cluster offsets in the OLS covariance, masks, degenerate samples

**Symptom / cause / fix**, one per review thread, each with a test seen red before the fix and red again under its
mutation:

| thread | symptom | cause | fix | test |
|---|---|---|---|---|
| Codex P2, OLS covariance | the least-squares coefficient errors understate: sd of a 0.0131, of b 0.0284 | `(X^T X)^-1 (sigma_e^2 + tau^2)` treats tau as per-star noise, but the offset is shared by a cluster's stars, so more stars per cluster average it away | cluster-aware sandwich `A^-1 X^T V X A^-1`, `V = sigma_e^2 I + tau^2` on same-cluster pairs; embedded `CALIBRATED_MODEL.cov` regenerated: sd of a 0.0162, b 0.0355, c 0.0146, d 0.0307 | replicating every star 10x keeps > 70 % of the intercept sd (the old form: 32 %); closed form of the sandwich to 1e-10 |
| Codex P2, masks | a masked `ks_minus_45` or `fe_h` with finite data underneath enters the fit and can lift a cluster over the 3-star threshold | `np.asarray` on an astropy `MaskedColumn` returns the values under the mask | `_numeric`: `np.ma.filled(np.ma.asarray(col, float), nan)` for every numeric column, also `fe_h_err` in the hierarchical fit | masking 5 selected rows equals setting them to NaN, in selection and coefficients |
| Gemini, singleton clusters | `select=False` with one star per cluster gives `sigma_e` = NaN and a RuntimeWarning | no within-cluster variance exists | `_check_sample` raises `ValueError` | one star per cluster raises |
| Gemini, < 4 stars | `lstsq` returns a minimum-norm solution, no error | 4 coefficients, design of rank < 4 | `_check_sample` checks the **rank** of the design, which also catches >= 4 stars with an all-zero excess column (d unidentified) | 3 stars raise; all-zero excess raises |
| Gemini, LOCO with < 2 clusters | silent or NaN | each training fit needs >= 2 clusters for tau | `leave_one_cluster_out` needs >= 3 clusters; the same `_check_sample` guards each training fit and `fit_hierarchical_model` | 2 clusters raise |

The default path (hierarchical posterior) already models the shared offset as `u_c` and puts `E[tau^2]` in every
prediction for a new cluster; a test pins that floor. The least-squares path is what the covariance fix changes.

**Number that moved.** `predict_bias(..., model=CALIBRATED_MODEL)` for the NGC 6383 members: sigma 0.060 -> 0.061 and
0.063 -> 0.065 (delta unchanged, -0.238 and -0.320); the hierarchical default is unchanged (0.073, 0.076). The gap
between the two is now 0.012 and 0.011, not 0.013. LOCO is unchanged (it uses coefficients, not their covariance).

## 2026-11-11 — `erotica.multicatalog`: proper motions from two catalogues that are not independent

**Symptom.** Combining VIRAC2 (Smith et al. 2025, `2025MNRAS.536.3707S`) with Gaia DR3 proper motions by an
inverse-variance weighted mean, the published precedent (Peña Ramírez et al. 2022, `2022MNRAS.513.5799P`, Sect. 2.2),
treats the two errors as independent and the catalogues as offset-free.

**Cause.** VIRAC2 calibrates each VISTA chip against Gaia DR3 reference stars (5-parameter, `ruwe < 1.4`) propagated
with Gaia's own proper motion (Smith et al. 2025, Sect. 2.3). A reference star's VIRAC2 track is pulled towards its
Gaia track, Gaia's error included; the size of that pull is not published. And VIRAC2 minus Gaia is not zero on
average, differently for reference and non-reference stars in NGC 6383.

**Fix.** `erotica/multicatalog.py`, written on branch `membership-multicat` (`4a0e8b3`) and moved here unchanged:
the inheritance is a fraction `lam` (`e_V = lam e_G + eta`, cross-covariance `X = lam C_G`, scalar or per star),
the offset is subtracted, and `combine_proper_motions` is the GLS estimate with the joint covariance
`[[C_G, X], [X^T, C_V]]`. It also returns the difference `d = (y_V - offset) - y_G` and its covariance
`C_G + C_V - X - X^T`; `difference_loglike` is its Gaussian log-density. `d` does not depend on the true proper
motion, so it carries no membership information and is where the offset and the error scale are constrained.
`cross=None, offset=None` is the inverse-variance mean.

**Oracles** (`tests/test_multicatalog.py`, 6 tests): the inverse-variance mean for independent diagonal errors;
full inheritance (`lam = 1`) adds nothing; the offset is subtracted; a Monte Carlo of correlated errors with
`lam = 0.5` reproduces `C_hat` (chi2); `difference_loglike` against `scipy.stats.multivariate_normal`; shape errors
raise. Seen red on the branch under three mutations: cross block set to zero, offset not subtracted, sign of `X` in
`C_d`.

**Not decided here:** the value of `lam` and of the offset for NGC 6383, and how the membership mixture uses the
combined proper motion. Those belong to the analysis that calls this module.

## 2026-11-11 — `MultibandIsochroneFitter` enters the package; its extinction law is `ext`, and `extinction_law` must agree

**What enters.** `erotica/analysis/_isochrone_multiband.py` and `tests/test_isochrone_multiband.py`, written on
branch `isochrone-multiband` (`0415260`, tests `7bdcad8`): the unbinned isochrone likelihood in (G, BP-RP, near-infrared
magnitudes), with the segment integral in closed form in n dimensions (Woodbury), missing bands marginalised, an
optional rank-1 differential extinction `sigma_av`, one zero point per near-infrared band for stars brought from
another instrument, and two extinction laws selected by `ext`. Its construction oracle: with no near-infrared band,
`ext="ccm"` and `sigma_av` off, it is the 2D likelihood of `IsochroneFitter` to 1e-10, in NumPy and in the compiled
graph (value and gradient).

**Symptom.** On `dev`, 6 of the 13 non-slow tests of the branch failed: the four parametrisations of
`test_gaia_only_reproduces_the_2d_likelihood`, the compiled value-and-gradient control and the C1 control,
on one C1 point ln L = -595.37 (2D, `"gaia_edr3"`) against -601.21 (multiband).

**Cause.** The branch was written when `IsochroneFitter` reddened with constant CCM89 coefficients. Since the
2026-10-20 entry its default for Gaia bands is `"gaia_edr3"`, which reddens each point at its own colour, while
`ext="ccm"` uses constant coefficients. The two sides of the control were on different laws. Same situation as PR #38
after #37.

**Fix, two parts.**

1. The controls pin `extinction_law="ccm89"` on the 2D side (13/13 pass).
2. A defect the controls could not see: the multiband likelihood reddens with `ext` and never reads
   `extinction_law`, but the parent writes `extinction_law` into the fit provenance. With the defaults a multiband
   fit using constant CCM89 coefficients would have been recorded as `"gaia_edr3"`. `extinction_law` now follows
   `ext`: `"ccm"` takes `"ccm89"` (default) or `"ccm89_o94"`, `"fitz19"` takes `"gaia_edr3"` (default), and any other
   combination raises `ValueError`. The `fitz19` G, BP, RP coefficients equal the parent's `_gaia_edr3_k` to 0.0 on
   a 7 × 4 grid of intrinsic colour and A_0, so `"gaia_edr3"` names that law exactly. With `"ccm89_o94"` the Gaia
   coordinates take O'Donnell's optical polynomials; the near-infrared bands are below O94's range and do not change.
   The module docstring said `"ccm"` was "CCM89 + O'Donnell 94 (the 2D fitter's law)"; after #59 neither half held.

**Oracle.** `test_extinction_law_records_the_law_ext_applies`: the default per `ext` and the three mismatches.
Seen red with the agreement check removed (`'gaia_edr3' == 'ccm89'`).

**Number that moved:** none. The likelihood is unchanged; only what is recorded and what is accepted.

**Out of scope here:** `tools/validation/isochrone_multiband/` (the synthetic test of whether the near infrared
reduces the colour bias, and the mutation driver the test docstrings cite) and `export_multiband`, in a separate PR.

---

## 2026-11-12 — R113-01: the Beta dispersion of the PMS-classifier gate-noise simulations lacked 1/p

**Symptom.** `tools/validation/pms_classifier/exp2_power.py` and `r38_power.py` simulate the noise of the
gate "95 % bootstrap bound of the FPR <= 0.10" in two worlds: binomial per cluster, and beta-binomial with a
between-cluster coefficient of variation of 1. With `cv = 1` declared, the simulated CV of the cluster FPRs
was 3.16 at p = 0.05, 4.08 at p = 0.03 and 1.83 at p = 0.15 (2e6 draws; review thread on PR #67).

**Cause.** The concentration of Beta(p a, (1 - p) a) was written `a = (1 - p(1 + cv^2)) / cv^2`. The Beta's
variance is p(1 - p)/(a + 1), so CV^2 = (1 - p)/(p(a + 1)) and `a = (1 - p(1 + cv^2)) / (p cv^2)`: the 1/p was
missing.

**Fix.** `power_sim.py` (`beta_concentration`, `cluster_fpr`), used by both scripts; the `a <= 0` fallback of
`exp2_power.py` (FPR = p in every cluster) now applies to both. The scripts run on `erotica-2026-10`.

**Oracle** (`tests/test_pms_power_sim.py`): the exact Beta moments give back the requested CV to 1e-12, and
2e6 draws give mean p and CV within 0.02, for p = 0.03, 0.05, 0.15 and cv = 0.5, 1. Red with the old formula
(6 of 7 cases fail).

**Numbers that moved** (`*_r113_measured.txt` next to the old `*_measured.txt`, which stay as the record the
hub finding cited; same seed, S = 300). Confirmatory half B, `disp` columns, per M_G,0 bin: false fail at
FPR 0.03 from 0.193-0.273 to 0.000; at FPR 0.05 from 0.410-0.493 to 0.007-0.140 (0.433 to 0.013 for all bins
together); false pass at FPR 0.15 from 0.003-0.023 to 0.000-0.003. Out-of-sample pool: every `disp` column is
now 0.000 (was 0.003-0.210). The `binom` columns do not depend on the formula; the one that changed (+7..+12,
false fail 0.007 to 0.000, i.e. 2/300 to 0/300) moved because the random stream is shared and the Beta draw
consumes a different number of uniforms: Monte Carlo noise, not an effect.

---

## 2026-11-12 — R113-02: `one_age_vs_two` maximised the summed profile on the nodes only

**Symptom.** In `tools/validation/isochrone_phases/phases.py`, two identical log t profiles (true 2 Delta ln L
= 0) peaked at 6.425 on the 0.05-dex grid gave `two_dlnL` = 12.5 at width 0.01 dex, 0.5 at 0.05 and 0.125 at
0.10; 0.0 with the peak on a node (review thread on PR #70).

**Cause.** Each window's maximum was the vertex of `profile_summary`'s parabola; the maximum of the summed
profile was the best node. The two maxima came from different interpolants.

**Alternative tried and rejected.** Maximising the sum with `profile_summary`'s parabola as well makes the
identical-profile oracle pass, but the sum's parabola and each window's sit on different node triples: on
synth_T1 replicate 0, arm `b`, whose `ms` profile drops 37 units between two nodes, it gave 2 Delta ln L =
-8.82.

**Fix.** The three maxima (each window and the sum) are taken with one interpolant on one grid: a cubic
spline per profile (not-a-knot, exact on a parabola) evaluated on a common 1e-4-dex grid; on the same points
max(l1 + l2) <= max(l1) + max(l2), so 2 Delta ln L >= 0 by construction and identical profiles give exactly 0.
`delta_loga` (the gate's statistic) is still the difference of `profile_summary` vertices and does not change.
`summarize_phases.py` now recomputes the tension from the stored profiles (as it already did the per-window
summaries) and writes `phases_summary_r113.json`; `phases_summary.json` stays as the cited record.

**Oracles** (`tests/test_isochrone_phases.py`): identical profiles give 0 to 1e-9 for peaks on and off nodes
and widths 0.01-0.1 (red with the node-only sum, 6 of 9 cases; this line first said ~~5 of 9~~, a miscount found by rerunning `pytest tests/test_isochrone_phases.py -k identical` from 1785fdb on the pre-fix tree `aa3311f^`: 6 failed, 3 passed); two equal-width Gaussians off the nodes give
the closed form (mu1 - mu2)^2 / (2 s^2) = 4.5; non-negativity across a 37-unit step and on 200 random profiles
(red with the parabola-sum variant).

**Numbers that moved** (`phases_summary.json` -> `phases_summary_r113.json`). Real data, MIST v1.2: arm a
19.55 -> 19.45, b 74.79 -> 73.82, c 5.55 -> 4.36; MIST v2.5: 18.10 -> 17.89, 69.24 -> 69.33, 0.26 -> 0.39;
PARSEC: 27.79 -> 27.45, 28.64 -> 24.25, 25.93 -> 25.74. Null T1 arm a: [1.66, 0.06, 0.76, 0.27, 0.16, 1.33,
4.00, 3.29] -> [0.17, 0.00, 0.88, 0.08, 0.03, 0.11, 4.28, 2.77]. The deltas, z, verdicts, biases and
`method_interpretable` do not change (they come from `loga_hat`).

---

## 2026-11-12 — R113-03: the interval experiment's generator drew singles from the deposit the likelihood dropped

**Symptom.** `tools/validation/isochrone_intervals/iv_common._true_stars`, the generator of the coverage
replicates (and, through `aniso.draw` and `kw_cells.draw_table`, of the K x W cells), took segment k with
probability `w_single[k]` and the position uniform inside it, "the same draw as `_draw_stars`". Since the
2026-09-24 (later) entry the likelihood deposits the singles with a continuous density, point values
`rho_j = (w_{j-1} + w_j) / (l_{j-1} + l_j)`, linear inside each segment. On two equal segments with
`w = [0.9, 0.1]` the likelihood puts [0.7, 0.3] and the generator put [0.9, 0.1] (review thread on PR #69).

**Fix.** `_true_stars` reads the singles' coefficients from `IsochroneFitter._segments` itself
(`_single_segments`): segment k with probability `c0_k + c1_k / 2`, and `t` from the linear density by the
inverse CDF `_linear_t` (exact at `c1 -> 0` and `c0 = 0`). The random stream is the same (one `choice`, one
`uniform` per single), so a replicate with the same seed is the same catalogue with each single moved along its
segment: the re-run is paired with the cited one. Binaries unchanged.

**Oracles.** `tests/test_iv_generator.py`, closed form on the two-segment toy: segment masses 0.7 / 0.3, mean
positions 0.45238 / 0.38889, KS against the CDF `(c0 t + c1 t^2 / 2) / M`. Red with the old draw (0.900 and
mean 0.4996 on 2e5 draws).

**How much it moved the population** (`kw_c3_gencheck_r113.json`, `gencheck_r113.json`, and a scratch
measurement recorded in the hub finding): the total-variation distance between the two singles distributions,
computed in closed form from the segments, is 0.0057 at cell A's truth (X1) and 0.0072 at cell C's; G-bin
fractions agree to 0.1 %. Against the independent generator of `kw_c3.py` (IMF sampled in mass), with 1.7e6
singles in G 14-19 both draws have the same KS distance (G: 0.00300 old, 0.00301 new): what separates the
deposit from the IMF-in-mass population at that n is the linear-in-EEP interpolation the two draws share, not
the within-segment density. `gencheck_r113.json` keeps the verdict of `gencheck.json` (fails on the colour
width, as recorded).

**Re-run, paired by seed** (the runs live outside the repo; the summaries are committed). X1 control
(`search` + Laplace), `coverage_r113.json` against `coverage.json`: cell A log t 1/8 and 2/8 at 68 / 90 %, [Fe/H]
3/8 and 6/8, unchanged; the eight modes move by <= 0.002 dex. Cell C log t 0/8 and 0/8 -> 0/8 and 1/8, [Fe/H]
0/8 -> 1/8: two of eight replicates (C_2, C_5) land on another stretch of the age-[Fe/H] ridge, the bimodality the
hub finding already reports for this cell; the other six move by <= 0.001. K x W control (`kw_coverage_r113_ctrl.json`
against `kw_coverage.json`, R113-03 and R113-04 together): cell A log t 2/8, 4/8 -> 1/8, 4/8 (A_1: 6.350 -> 6.277
along the ridge), cell C 0/8, 0/8 unchanged; 14 of 16 modes move by <= 0.001. NUTS on X1 A_0 (one replicate,
to measure the cost): log t 5-16-50-84-95 % 5.971 / 5.992 / 6.023 / 6.055 / 6.075 -> 5.970 / 5.993 / 6.024 /
6.055 / 6.074, R-hat 1.0009, ESS 1029 / 1245, no divergences, 2029 s for the four chains in parallel. The other
seven X1 replicates and the K x W NUTS cells were not re-run (see the PR).

---

## 2026-11-12 — R113-04: the K x W window's detected fraction did not carry the error scale k

**Symptom.** In the K arm (`tools/validation/isochrone_modelfix/aniso.py`, `WidthFitter.star_loglike10`) and in
the package's `IsochroneFitterKW`, each star's width used `k e_i`, and `_draw_stars` / `aniso.draw` /
`kw_cells.draw_table` added noise with `k e` before applying the window, but the window's normalisation
`F(theta) = _detected_fraction(...)` took the error at each segment midpoint from the catalogue's unscaled
polynomial (`_p_observed`, `s^2 = e(G)^2 + s2`). With k > 1 the likelihood and the synthetic catalogues
disagreed on the probability of entering the window (review thread on PR #71). `IsochroneFitterKW`'s
docstring declared it as an inherited convention with an effect "small [I], not measured".

**Fix.** `error_scale` threaded through `IsochroneFitter._star_loglike -> _detected_fraction -> _p_observed`
(`s_k^2 = (k e(G_k))^2 + s2`; the default 1.0 is exact, so the parent and every other caller are unchanged);
`aniso.star_loglike10` passes `k`. `IsochroneFitterKW.LIKELIHOOD_VERSION` -> `unbinned-eep-kw-v2` (saved fits of v1
are refused, as for any likelihood change).

**Oracles** (`tests/test_isochrone_kw.py`). The second-path test (`k` against the parent fed `k`-scaled errors)
no longer copies the unscaled error polynomial into the parent: the parent fitted on the scaled table has
`log10(k) +` the polynomial, and the two paths agree to 1e-12 with nothing overridden. The frozen research
values (`aniso.compiled8('K')`, an independent segment density and field term) are re-frozen from the fixed
`aniso.py`, which agrees with the package to 2.4e-13. Mutation: `k` dropped from `_p_observed` -> those three
tests red.

**Numbers that moved**, log L of the K x W model, v1 -> v2:

| point | v1 | v2 | change |
|---|---|---|---|
| NGC 6383, 201 stars, K x W mode (k = 2.45) | -278.58511134967847 | -278.5818917215975 | +0.0032 |
| cell A replicate 0, injected truth | -279.4775311978356 | -279.4778102148894 | -0.0003 |
| cell A replicate 0, control's mode (k = 1.86) | -287.5913348243316 | -287.5913392553901 | -4e-6 |

**Re-run of the K x W profile of log t on the data** (hub finding `isochrone-intervals-nuts.md` §2.16, every step:
92 points x 8 starts, continuation sweeps, Laplace, runner-up, summary; `kw_profile_loga_real_0_r113.json`): the
maximum of the profiled log posterior stays at 5.9713 and of log L at 5.94; the §2.16 rule on the posterior gives
M_out -7.900 -> -7.903 at 6.15 (does not fail), on log L -0.438 -> -0.434 at 6.46 (fails, as before); the nine local
maxima outside the window are the same; the approximate marginal is 5.928 / 5.966 / 6.003 (16-50-84 %) to 1e-4.
`TestAgainstTheNutsRun` (the package's NUTS on the data against the committed v1 run) was not re-run: its quantile
tolerances are 0.005-0.009 dex and the profile above does not move at that level.

---

## 2026-11-12 — R113: the 25 cited K x W / X1 NUTS fits re-run with nutpie after R113-03/04

**Why.** R113-03 (generator) and R113-04 (`F(theta)` with `k`) changed the replicates and the K x W likelihood under
every NUTS fit the hub finding cites (X1 cell A, K x W cells A and C, K x W on the data). The controls and one
replicate per model had been re-run (entries above); the author asked for all of them. Pre-registration in the
hub (`r113-nutpie-rerun-prereg-2026-11-12.md`), written before the queue started.

**How.** `tools/validation/isochrone_intervals/nutpie_chain.py`: nutpie with the JAX backend (the package's
`NUTPIE_COMPILE_KWARGS`), one chain per process so that each chain keeps its own over-dispersed start
(`pm.sample` gives nutpie one start per call), `jitter_rvs=set()` (nutpie's default jitters every free variable by
U(-1, 1) in the transformed space; in the pilot it moved A_V from the declared 1.03 to 1.50), `target_accept` 0.9,
500 + 500 per replicate and 1000 + 1000 on the data, seeds `100000 + 10000 m + 1000 cell + 10 rep + chain`. The
summary is `nuts_chain.summarize`, so `cov_summary.py`, `cov_kw.py` and `chain_z.py` read it unchanged.
`r113_compare.py` pairs each fit with its cited one (quantiles with their Monte Carlo error, convergence) and runs
the engine control: A_0 of each model sampled with numpyro and with nutpie on the same re-drawn data.

**Result** (`r113_compare.json`, `coverage_r113_nutpie.json`, `kw_coverage_r113_nutpie.json`).
- Engine control: nutpie against numpyro on the same A_0 data, log t median +0.0008 (X1) and +0.0021 (K x W), within
  3 MCSE (0.006 and 0.005).
- No quantile (5, 50, 95 % of log t and [Fe/H]) of a converged fit moved by more than 3 MCSE; the largest ratio is
  2.50 (X1 A_3, log t 95 %). Convergence verdicts are the same in all 25 fits (X1 A 8/8, K x W A 6/8, K x W C 0/8,
  data yes).
- Coverage, X1 cell A: log t 2/8 and 6/8, [Fe/H] 2/8 and 7/8 at 68 / 90 %, unchanged; the rule still kills NUTS
  in that cell.
- Coverage, K x W cell A: log t 6/8 and 7/8 unchanged (rule passes); [Fe/H] at 90 % 4/8 -> 5/8 (A_1: the 5 %
  quantile moved from -0.3668 to -0.3694 across the truth -0.3685) and k at 90 % 5/8 -> 6/8 (A_7, not converged:
  2.4487 -> 2.4206 across 2.4456). Both are border crossings within the Monte Carlo error.
- K x W cell C, not converged in either run (R-hat of log t 1.76-2.76 -> 1.22-2.82): its coverage, already labelled
  "not a calibration", is log t 6/8, 6/8 -> 4/8, 6/8 and [Fe/H] 6/8, 6/8 -> 2/8, 5/8. The chains of C sit on
  separate plateaus of the age ridge (trace figures), so where they sit changes with the engine and the start.
- K x W on NGC 6383's 201 stars: log t 5.965 (+0.034 / -0.032) -> 5.965 (+0.035 / -0.034); the 16 % quantile moved
  -0.0022, 1.4 times its combined MCSE. `_REF` of `tests/test_isochrone_kw.py` now holds the v2 run.

**Cost measured.** A nutpie chain with JAX uses 1.4-2 cores even with BLAS/OMP threads at 1 (XLA's thread pool; four
`XLA_FLAGS` tried in the pilot did not limit it; numba is single-threaded and 6.5 times slower). Throughput on the
K x W likelihood: 2.0 iterations/s with one process, 3.4 with three, about 6.3 with six. Chains: 874-1340 s (X1 A),
849-1845 s (K x W A), 2115-2215 s (data, 2000 iterations), 1142-4039 s (C), with the machine at load 65-150 from other work.

## 2026-11-20 — `mode_search` FAIL caveat: "not re-measured with nutpie" was false (hub R84-05)

**What was wrong.** The caveat attached to every mode-search FAIL (`_ISOCHRONE_MODE_SEARCH_CAVEAT`, also seen by
`IsochroneFitterKW` fits), the `IsochroneFitter.fit` docstring and the comment above `MIN_POLISHED` said the gate had
not been re-measured with nutpie's common start. It was, in the hub (`compute-queue-2026-11-15.md` §8.4): 16 K x W
synthetic fits, nutpie 4 x (1000 + 1000), common start.

**What was measured.** Power as pre-registered on a 1-D bimodal toy (FAIL 9-10/10 for a missed mode of weight
>= 1 %, PASS 10/10 at 0.3 %, with 2 and 4 chains). On the 16 fits the FAIL count depends on the search seed: 1/16,
3/16 and 2/16 with three seeds on the same draws, above the pre-registered <= 2/16 in one. Every unvisited mode behind
those FAILs sits in the high-age tail of the age--[Fe/H] ridge, inside the draws by a nearest-neighbour criterion
chosen post hoc (one line of evidence, not a decision). The pre-registered rule itself would have failed with
probability 0.32 per seed at a true rate of exactly 1/8, so its failure says little either way.

**What changed.** Text only: the caveat, the docstring and the comment state those numbers; thresholds and the
verdict are unchanged. `test_fit_runs_the_mode_search_by_default_and_none_turns_it_off` requires the figures and the
absence of the stale sentence; it fails on the previous `_isochrone.py`.

## 2026-11-26 — `_sample` flags a chain that did not move, and R-hat above 1.01 (hub A7, D4)

**What was wrong.** No fitting path in the package read R-hat or the step size. `grep -rn` of `rhat`/`r_hat`/`step_size`
over `erotica/` at `2e86481` found only Wilson's `rhat_t` and code in `pms_bias`, and `_sample` read neither. The A7
control fit of synthetic seed 3 (`S̄_new` of M11 injected, fit seed 558, 4 chains, nutpie 0.16.11) left chain 0 at step
size 1.9e-209, frozen at `R_c = 2.6749'` while the other three chains gave 2.6348-2.6394 with steps 0.45-0.48. R-hat(R_c)
was 1.525. The mode search passed with one mode, because the chain sat inside it. `king_unbinned` returned a median
from the pooled draws and gave no warning (hub `agent-findings/a7-gaiaunlimited-forward-model-2026-11-25.md` §10.3).

**What was measured.** Re-run on 2026-11-26 with 100 draws instead of 1500, the freeze is the same: chain 0 at step
1.92e-209 and `R_c` 2.6749, with R-hat 1.54. With `tune=3000` it stops at the same point. With `tune=150` the same seed
leaves chain 0 moving at step 0.45. That only shows the freeze is not inevitable for this seed; a different `tune` changes
the whole adaptation schedule, so it does not locate the collapse inside the `tune=1000` run, and the mechanism is not
known. A second freeze turned up in the hub re-run of the A7's August cells with nutpie (`inj/sup/eps0.005/s1/naive`,
fit seed 556): chain 0 at step 3.8e-209, every draw divergent with one leapfrog step, the fit done in 18-33 s, and the
mode search PASS. Seed 3 had no divergences and took 19-28 min. A wall-clock or divergence threshold would miss one of
the two; the per-chain step catches both.

**What changed.** `_sample` runs `chain_health` after every fit and stores it in `trace.attrs["chain_health"]`. It also
goes into each results dict or metadata that carries `mode_search`, including `king_unbinned(..., return_trace=False)`,
and into the `pms_bias` diagnostics. The record holds the median post-warmup step per chain, the chains below
`STEP_SIZE_FLOOR = 1e-10`, and the largest rank-normalised R-hat over every posterior variable with its variable. On
a fail it warns with `ChainHealthWarning`, a `UserWarning` subclass, so the pytest config ignores it unless a test asks
for it. Like the mode search, it never fails or blocks a fit: a check that errors is recorded as `ok=None` + `error`.

**Not covered.** The isochrone fitters sample outside `_sample` and do not get the check. A caller that keeps only
medians (the A7 script's `fit()`) or silences warnings (its `main()` does) still does not see it. The guard makes the
information available; it does not make a script read it.

**Oracle.** `tests/test_chain_health.py` replays the per-chain numbers of the frozen fit through the real `_sample`.
`pm` is an argument, so a stub returns the trace. Each condition is asserted alone, with a fixture where only that one
can fire. Mutations, each seen red: drop the stuck-chain branch (2 tests fail), drop the R-hat branch (1), unwire the
call from `_sample` (4). The live seed-3 reproduction is the `slow` test, with radii and `S̄(r)` nodes in
`tests/data/a7_syn_seed3_m11_radii.ecsv` and `tests/data/a7_m11_sbar_new_observed.ecsv`; it passed on
2026-11-26 in 949 s (from an .npz copy of the same arrays) and in 345 s from the ECSV files.
