# Changelog

## Note on history before this file

Everything up to and including **2026.09.17-b14** predates version control.
The project was developed and shipped as dated zip archives, so there are no
commits for that work — the first commit in this repository is the b14 tree
as a single snapshot.

The b-series entries below are reconstructed from `BUILD.txt` and the fixes
they record. They are a record of *what changed*, not a substitute for the
diffs, which no longer exist. From b14 onwards, use `git log`.

---

## Unreleased

### Corrected results: EMP amplitude, spectral peak and reference mass

These change reported numbers. Do not mix EMP results from v1.0.0 with
later ones.

- **Mass label.** The reference case has always been `mass=1e-12` kg, which is
  1 ng. It was labelled 1 pg in the docs, examples and figures. No result changes.
- **ξ = 30 calibration withdrawn.** It was fitted at 1 ng to the Close et al.
  (2013) amplitude, which was measured at 1–100 fg. `closure="calibrated"` still
  runs as a fixed ξ = 30 and now warns.
- **No 100 K temperature floor.** `IonisationTable.temperature` continues below
  the table as a neutral monatomic gas, and the 1T energy equation has its own
  absolute tolerance. The 1T plume now cools adiabatically, to below 1 K at the
  916 MHz epoch, so 1T resonant fields fall sharply. Use `expansion_model="2T"`
  for EMP amplitudes. Frozen charge is unchanged.
- **Peak field, energy and coupled voltage no longer depend on `f_max` or
  `n_freq`.** They are computed for a declared receiver `bandwidth` (new argument
  of `simulate_emp` and `run_scenario`, `--bandwidth`, default 1 GHz) with the
  resonance integrated in closed form. They do depend on that bandwidth.
- **65 MHz and 3.7 GHz spectral peaks withdrawn.** Both were set by the grid.
  `EMPResult.spectral_peak`, and `spectral_peak_Hz` in `--json`, are null when
  the maximum is at a grid edge.
- **`validate` is 33/36 with 3 open items** (was 34/36 with 2). The measured
  1.9 mV/m no longer lies inside the default 1T closure range at 100 fg. It does
  with 2T.
- `paper/make_figures.py`: `closure_bracket` now shows 1–100 fg Fe on W.

### CUDA SPH, Thin-Plate / Whipple Perforation, Half-Space MHD & Campaign Automation

- **CUDA SPH Stage 1 (`sph` branch — `miluphcuda`):** Added
  `hvi_emp/solvers/miluphcuda_stage1.py`, `scripts/install_miluphcuda.sh`,
  `scripts/run_miluphcuda_fletcher.py`, and `tests/test_miluphcuda.py` (6/6
  passing). Verified end-to-end on an NVIDIA RTX 5090 (`sm_120`) for 2D oblique
  30° Al → Al @ 30 km/s impacts with verified Tillotson EOS, von Mises
  plasticity, true zero-density vacuum free boundary, per-particle non-ideal
  Saha `.vtp`/`.pvd` export, Fletcher Fig. 6 3-panel `.mp4` rendering, and
  `idefix_handoff.json`.
- **Macroscopic SPH Thin-Plate & Whipple-Shield Perforation:** Added
  `hvi_emp/solvers/openradioss_plate.py` (`OpenRadiossPlateConfig`, Johnson–Cook
  `/MAT/LAW4`, Mie–Grüneisen `/EOS/GRUNEISEN`, tensile spall cutoff in
  `kg, mm, ms` units) and unified `scripts/run_plate_perforation.py --mode sph`
  with Fraunhofer side-on ParaView rendering (`SPHELEM_Plastic_Strain`,
  `SPHELEM_Specific_Energy`).
- **Atomistic Thin-Plate / Whipple MD & Upgraded PML (`lammps_stage1.py`):**
  Added `plate_perforation_config` (`scripts/run_plate_perforation.py --mode md
  [--whipple]`, clamped lateral perimeter + free rear face + tumbling spall
  cloud + `camera="fraunhofer"`), oblique impacts (`angle_deg` in `[0, 80)°`
  with uprange aiming and downrange vacuum padding), graded 3-shell Langevin
  PML (`damp = 0.30 → 0.08 → 0.02 ps`) + fixed outer cradle, `standoff_radii=2.5`,
  `early_frames=12`, and Kokkos VRAM tuning knobs (`neighbor_skin`,
  `include_coord`, `sort_dump`).
- **2D Half-Space Oblique Idefix MHD (`fig6_halfspace`) & Blackwell Kokkos 4.7:**
  Added `geometry="halfspace"` (conducting wall at $y=0$, horizontal $\mathbf{B}_0$,
  30° tilted plume) and `scripts/render_idefix_fig6.py` (solid white exact
  $\Psi$ magnetic field-line contours, masked ambient floor, Stage-2 Saha $n_e$).
  Defaulted high-contrast cavities to TVD `Linear` + `hll` and documented/automated
  the Kokkos `4.7.04` bump required on Blackwell `sm_120` GPUs.
- **WarpX 25.03 RZ Implicit Handoff (`warpx_handoff.py`, `warpx_from_handoff.py`):**
  Fixed AMReX `blocking_factor=8` grid divisibility, switched RZ FDTD boundaries
  from PML to `absorbing_silver_mueller` + `pec`, migrated particle injection to
  `ParticleContainerWrapper.add_particles`, switched implicit solve from Picard
  to `NewtonNonlinearSolver` + `GMRESLinearSolver` (unconditionally convergent
  for $\omega_{pe}\Delta t > 1$), and added `--t-max-transits`.
- **PIConGPU 0.9+ & Unattended Campaign Scheduler:** Added `FieldTmpSolvers`
  emission, `probes_only=True` mode (eliminating 80+ GB 3D `.bp` dumps),
  fixed `compare_with_reduced_emp`, and added `scripts/campaign_queue.py`
  (lock-safe resource-aware GPU/CPU DAG scheduler with `--gpu-exclusive`,
  `--max-cpus`, `--min-free-gb`, `--allow-failed-dep`, and `--keep-alive`),
  plus `scripts/render_overlap_composite.py`.

### Publication readiness

- `CITATION.cff` (validated against the CFF 1.2.0 schema) and real author
  metadata in `pyproject.toml`. ORCIDs and the Zenodo DOI are placeholders
  until the first tagged release.
- `hvi_emp/references.py`: a bibliographic registry. Every literature value
  in `validation.py` now names its sources (`Check.refs`) and resolves to a
  DOI where one exists; all 12 DOIs were checked against Crossref.
  `tests/test_references.py` fails on an unreferenced literature check.
- `python -m hvi_emp validate` now exits 0 when the only failures are
  documented known-open items, so it can gate CI; `--strict` keeps the old
  behaviour, `--csv` writes the table with DOIs.
- `paper/make_figures.py`: one command regenerates every reduced-chain paper
  figure, its CSV data, and a manifest of commit, versions and checksums.
- CI: `lint` job (ruff, narrow baseline) and `validation` job (physics audit,
  published-data validation, figure regeneration uploaded as an artifact).

### Fixed

- `scripts/run_full_chain.py`: the hydro stage's job line put
  `${M2C_HOME:?...}` inside an f-string with single braces, so Python tried to
  evaluate `M2C_HOME` and the stage raised `NameError` whenever M2C was found
  and `--submit` was given. Found by ruff (F821); regression test added.
- Unused imports and dead locals removed (no behaviour change).

### Composite render: black frames

Reported from a real `pvbatch` run — text overlays drew, geometry did not.
Two independent causes, found in that order:

- **The `.pvd` index was missing.** 111 frames on disk, no collection. The
  composite reads `.pvd`, so every chapter was skipped before the camera
  mattered. `scripts/repair_pvd.py` rebuilds the index from frames already
  present; times are recomputed through the writer's own call and verified
  bit-exact against an original. The frames are never rewritten.
- **The scene itself.** `ResetCamera()` now runs before any camera move, so
  a stale clipping range cannot cut a chapter away across nine decades of
  scale; representation is chosen from `GetDataClassName()` rather than
  forcing `Volume` on `.vtp` point data; the handover card no longer sits on
  the banner.

Caught while building the repair, and worth recording: the first version
ignored the impact scene's `t_end` clamp and produced 1e-5 s where the
writer used 9.22e-9 s. Frames would have rendered with a silently wrong
time axis — the exact failure the tool exists to prevent.

### Tooling

- `scripts/pipeline.sh` — run and render end to end, from Hasan's workflow
  script. `--render-only` reuses solver data (verified: no stage re-runs,
  zero `.vti` rewritten). Offers the `.pvd` repair automatically rather than
  telling you to re-run a solver.
- `scripts/check_render_data.py` — distinguishes "the scene is wrong" from
  "the data is empty" in under a second, without ParaView.
- `scripts/test_m2c.py` — staged M2C verification.
- `.github/workflows/tests.yml` — CI on 3.10 and 3.12, no optional solvers.

### Fixed

- `requirements.txt` omitted PyYAML, needed at import time.
- Six tests failed rather than skipped without LAMMPS.


## 2026.09.17-b14 — first commit

Snapshot of the tree as shipped in `hvi_emp_2026-09-17_b14.zip`
(sha256 `66e563b0c5f4a145c84b2d83ee9f87d139f8af51b8e7bee7b1733e125899caa2`).

### Environment and installation

- Package manager detection prefers micromamba → mamba → conda, with
  **conda solver bands**: ≥ 23.10 already defaults to libmamba and needs
  nothing; 22.11–23.9 can opt in; below 22.11 the `solver` config key does
  not exist and the advice everyone repeats fails outright.
- `--bootstrap-mamba` fetches a standalone micromamba for machines with no
  usable conda.
- Shipped scripts carry the execute bit. Builds b4 and earlier did not, so
  the documented invocation gave "Permission denied".
- `doctor` no longer suggests `spack` on machines without it.
- `--submit` warns up front when there is no `sbatch`, instead of reporting
  four stages as "blocked" for a reason buried in per-stage text.

### MPI

- `_preload_mpi` reads the required soname from the installed LAMMPS rather
  than assuming MPICH's `libmpi.so.12`, and **refuses to pre-load when a
  different MPI family is already mapped**. Forcing MPICH symbols into a
  process holding Open MPI communicators produced
  `Invalid communicator` — which reads as a LAMMPS fault and is not one.
- LAMMPS is probed in a subprocess, so an `MPI_Abort` cannot terminate
  `doctor` and cost the whole report.
- `mpi_conflict()` names the mismatched families and the fix.

### LAMMPS

- Work around an upstream crash: `lammps/__init__.py` parses its own
  packaging metadata as a date (`strptime(v, "%Y.%m.%d")`), but ships a
  four-component version, so `import lammps` raises `ValueError` on
  conda-forge builds. The PyPI wheel hardcodes `__version__` and is immune.

### M2C

- **`AtomicData` is generated** next to `input.st`. M2C ships none, so decks
  referencing it aborted at startup. Files are numeric-only on purpose:
  M2C's reader breaks only on EOF, so a `#` sets failbit and it appends
  **1000 zeros** instead of erroring.
- `PartitionFunctionEvaluation = OnTheFly`. `CubicSplineInterpolation`
  asserts (`expmin<expmax`) on ground-state-only data, where the partition
  function is constant in temperature and there is nothing to interpolate.
  This is a workaround for impoverished level data, not a preference — the
  paper's intended fast path is tabulation plus cubic B-spline.
- `results/` is created with the deck; M2C does not mkdir it.
- `check_grammar` scans all `.h`/`.cpp` (the ionisation assigner is not in
  `IoData.cpp`) and verifies enum **values**, not just keys. It previously
  reported "133 of 133 keywords found" for a deck that then aborted.
- `find_m2c` prefers a built tree over a source-only one, and explains
  `M2C_HOME` pointed at the binary rather than reporting "not found".
- Generated commands use `${M2C_HOME:?...}`, so an unset variable aborts
  with a readable message instead of launching the literal `/m2c`.
- **Cost model corrected against a real run.** It had been wrong in both
  directions, and the errors partly cancelled:
  `cell_count` assumed a uniform fine mesh (16× high: 5.76M vs 354k cells)
  while the rate assumed 2 µs/cell-step (593× low). 3-D at 2-D resolution
  is ~461M cells / 86 GB, not 13.8 billion / 2.6 TB.
  Cost is dominated by the non-ideal Saha solver, not the hydro.
- `scripts/test_m2c.py`: staged verification — grammar, standalone Saha
  solver, M2C's own shipped test, smoke, physics vs the reduced chain.

### Known open items

- Cost model still needs a third correction: the measured rate was taken
  from the startup transient, and the CFL estimate is ~19× optimistic.
- Ionisation ladder truncates at 3 stages; a real run reported the Ebeling
  depression exceeding the ionisation energy (pressure ionisation).
- EOS validity ceiling above 20 km/s (mitigated by Tillotson/tabular EOS and
  `miluphcuda` CUDA SPH on the `sph` branch).
- GPU/CUDA execution verified on RTX 5090 (`sm_120`) across LAMMPS Kokkos,
  Idefix Kokkos 4.7, PIConGPU 0.9, and `miluphcuda` CUDA SPH.
