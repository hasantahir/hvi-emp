# API Reference

All public symbols are re-exported from `hvi_emp` or its stage submodules. Every quantity uses **SI units** except where explicitly suffixed (`_eV`, `_deg`, `_dB`).

---

## 1. High-Level Driver: `run_scenario`

```python
from hvi_emp import run_scenario
```

```python
run_scenario(
    projectile_material: str | Material,
    target_material: str | Material,
    mass: float,
    velocity: float,
    angle_deg: float = 0.0,
    *,
    # Stage 1 — Impact & EOS
    n_decay: float = 2.0,
    core_scale: float = 1.0,
    plume_expansion_factor: float = 3.0,
    eos_model: str = "linear",                # "linear" | "tillotson" | "tabular" | "auto"
    # Stage 2 — Plume Expansion & Magnetic Cavity
    t_end: float | None = None,               # auto-scaled (capped at MAX_AUTO_T_END = 1e-3 s)
    expansion_model: str = "1T",              # "1T" | "2T"
    aspect0: float = 0.5,                     # initial R_z / R_r aspect ratio
    include_neutral_collisions: bool = False,
    B0: float = 0.0,                          # ambient magnetic field [T] (e.g. 30e-6 LEO)
    # Stage 3 — EMP Radiation
    r_sensor: float = 0.30,                   # sensor distance [m]
    theta_deg: float = 90.0,                  # angle from plume axis [deg]
    f_max: float = 5.0e9,                     # upper frequency grid [Hz]
    separation_factor: float = 1.0,           # multiplier xi on delta = xi * lambda_D
    closure: str = "debye",                   # "debye" | "calibrated" | "fletcher"
    ground_plane: bool = False,               # 2x conducting target image dipole
    apply_plasma_cutoff: bool = False,        # WKB plasma evanescence attenuation
    bands: tuple = (315e6, 916e6),            # narrowband resonant-shell frequencies [Hz]
    # Stage 4 — Spacecraft Charging & Coupling
    standoff: float = 0.10,                   # dielectric surface standoff [m]
    initial_potential: float = 0.0,           # pre-impact dielectric voltage [V]
    loop_area: float = 1.0e-2,                # victim circuit loop area [m^2]
    wire_length: float = 0.10,                # harness monopole length [m]
    shielding_dB: float = 40.0,               # nominal enclosure shielding [dB]
    aperture_length: float = 0.0,             # longest seam/slot [m] (0.0 = flat shielding)
    verbose: bool = False,
) -> Scenario
```

### `Scenario` Result Object

| Attribute | Type | Contents |
| :--- | :--- | :--- |
| `impact` | `ImpactResult` | Stage-1 shock, phase partition, and formation plasma state |
| `expansion` | `ExpansionResult \| None` | Stage-2 time series, freeze-out, and collisionless transition (`None` if no superheated plasma) |
| `cavity` | `DiamagneticCavityResult \| None` | Geomagnetic cavity dynamics and low-frequency dipole pulse (`None` when `B0 == 0`) |
| `emp` | `EMPResult \| None` | Stage-3 broadband time/frequency electric and magnetic fields |
| `bands` | `dict[float, dict]` | Resonant-shell narrowband responses keyed by frequency [Hz] |
| `charging` | `ChargingResult \| None` | Stage-4 implicit surface potential, differential voltage, and ESD risk |
| `coupling` | `CouplingResult \| None` | Stage-4 loop/monopole voltages, shielding, Poynting flux, and received power |
| `anomaly` | `dict` | Qualitative spacecraft anomaly verdict (`"verdict"`, `"pathways"`) |
| `warnings` | `list[str]` | Active physics-extrapolation and validity notices |
| `.summary()` | `str` | Human-readable formatted report of all blocks |

---

## 2. Stage-Level Functions & Result Fields

### Stage 1: `hvi_emp.impact`, `hvi_emp.eos`, `hvi_emp.ionization`

- `Projectile(material, mass, velocity, angle_deg=0.0)` — exposes `.radius`, `.kinetic_energy`, `.v_normal`.
- `simulate_impact(projectile, target, *, n_decay=2.0, core_scale=1.0, plume_expansion_factor=3.0, eos_model="linear", warn=True) -> ImpactResult`
  - Key `ImpactResult` fields: `P_ic`, `m_vapour`, `m_plasma`, `m_melt_target`, `material_mix`, `plasma` (`IonisationState`: `T_eV`, `Zbar`, `n_e`, `n_heavy`, `u_atom`, `Gamma`), `Q_free`, `r_plume0`, `v_expansion`.
- `get_material(name)` / `list_materials()` — load validated materials from `hvi_emp/data/materials/`.
- `TabularEOS.from_npz(path)` / `register_tabular_eos(name, table)` — attach external SESAME/ANEOS tables.
- `phase_thresholds(mat)`, `cohesive_energy_vinet(mat)`, `compression_limit_velocity(mat)` — EOS sanity diagnostics.

### Stage 2: `hvi_emp.expansion`, `hvi_emp.expansion_2t`, `hvi_emp.magnetic`

- `simulate_expansion(impact, *, t_end=None, aspect0=0.5, include_neutral_collisions=False) -> ExpansionResult` (1T model)
- `simulate_expansion_2t(impact, *, t_end=None, aspect0=0.5, include_neutral_collisions=False) -> ExpansionResult` (2T non-equilibrium model)
  - Key `ExpansionResult` fields: arrays `t`, `R_r`, `R_z`, `v_r`, `v_z`, `n_e`, `T_eV`, `Zbar`, `nu_ei`, `Gamma_coupling`; scalars/dicts `Q_final`, `freeze`, `transition`, `material`.
- `simulate_diamagnetic_cavity(expansion, *, B0, ground_plane=False, r_sensor=0.30) -> DiamagneticCavityResult`
  - Key fields: `B0`, `R_stop`, `R_max`, `tau_B`, `f_characteristic`, `Re_m_peak`, `m_peak`, `B_peak`, `E_peak`, `energy_radiated`, `ode_energy_drift`.

### Stage 3: `hvi_emp.emp`

- `simulate_emp(expansion, *, r_sensor=0.30, theta_deg=90.0, f_max=5.0e9, separation_factor=1.0, closure="debye", ground_plane=False, apply_plasma_cutoff=False) -> EMPResult`
  - Key `EMPResult` fields: `t`, `E_t`, `B_t`, `f`, `E_spec`, `B_spec`, `psd`, `peak_field`, `energy_radiated`, `r_sensor`, `theta_deg`, and method `.band_field(f_lo, f_hi)`.
- `emission_at_frequency(expansion, freq_Hz, *, r_sensor=0.30, theta_deg=90.0, separation_factor=1.0, closure="debye", ground_plane=False) -> dict`
  - Returns `{"reached": bool, "E_peak": float, "n_e": float, "t": float, "kr": float, ...}`.

### Stage 4: `hvi_emp.coupling`

- `simulate_charging(expansion, *, standoff=0.10, initial_potential=0.0, include_ram_current=True, standoff_angle_deg=0.0) -> ChargingResult`
  - Key fields: `t`, `phi_float`, `V_dielectric`, `Q_surface`, `peak_differential_V`, `esd_risk`, `I_discharge_peak`, `E_esd`.
- `couple_to_structure(emp, *, cavity=None, loop_area=1e-2, wire_length=0.10, shielding_dB=40.0, aperture_length=0.0, wall_thickness=2e-3) -> CouplingResult`
  - Key fields: `V_loop_peak`, `V_monopole_peak`, `shielded_V`, `S_peak`, `fluence`, `P_received_dBm`, `wall_shielding_dB`.
- `anomaly_assessment(charging, coupling) -> dict` — evaluates ESD and CMOS-upset thresholds and returns `{"verdict": str, "pathways": list[str]}`.

### Sweeps & Parallel Helpers: `hvi_emp.pipeline`, `hvi_emp.parallel`

- `velocity_sweep(projectile_material, target_material, mass, velocities, **scenario_kwargs) -> dict` — parallel velocity sweep returning arrays keyed by diagnostic name (`velocity`, `Q_frozen`, `E_peak`, `T_eV`, etc.).
- `parallel_map(fn, items)` — respects `HVI_EMP_WORKERS` environment variable.

---

## 3. Production Solver Bridges (`hvi_emp.solvers`)

| Module | Key Entrypoints |
| :--- | :--- |
| `hvi_emp.solvers` | `import_lammps()`, `lammps_diagnostics()`, `mpi_conflict()`, `find_m2c()` |
| `hvi_emp.solvers.lammps_stage1` | `LammpsImpactConfig`, `config_for_scale(name)`, `plate_perforation_config(...)`, `generate_input_deck(cfg)`, `run_impact(cfg)`, `compare_with_reduced_model(res)` |
| `hvi_emp.solvers.lammps_postprocess` | `convert_dump(dump_path, out_dir, ...)`, `analyse_frame(...)` |
| `hvi_emp.solvers.fragments` | `find_fragments(...)`, `size_distribution(...)`, `cutoff_sensitivity(...)` |
| `hvi_emp.solvers.m2c_stage1` | `M2CConfig`, `write_problem_directory(cfg, out_dir, cores=...)`, `read_ionization_probes(path)`, `to_plume_state(probes, mat)` |
| `hvi_emp.solvers.miluphcuda_stage1` *(branch `sph`)* | `MiluphCUDAConfig`, `write_material_cfg(cfg)`, `generate_initial_particles(cfg)`, `write_problem_directory(cfg, out_dir)`, `load_miluphcuda_ascii(path, dim=2)`, `postprocess_sph_frame(...)` |
| `hvi_emp.solvers.openradioss_plate` | `PlateMaterialJC`, `JC_MATERIALS`, `OpenRadiossPlateConfig`, `write_plate_deck(cfg, out_dir)`, `run_opencourant_plate(out_dir, ...)`, `write_opencourant_scene_script(...)` |
| `hvi_emp.solvers.idefix_stage2` | `IdefixConfig.from_expansion(exp, ...)`, `fletcher_idefix_config("fig6_parallel" \| "fig6_halfspace" \| "fig7_perpendicular")`, `write_problem_directory(cfg, out_dir, ...)`, `read_idefix_vtk(path)`, `cavity_radius(...)` |
| `hvi_emp.solvers.openmhd_stage2` | `OpenMHDConfig.from_expansion(exp, ...)`, `cavity_estimates(cfg)`, `write_model_f90(cfg, path)`, `write_run_notes(cfg, path)` |
| `hvi_emp.solvers.picongpu_stage3` | `PIConGPUConfig.from_expansion(exp, ..., probes_only=True)`, `write_input_set(cfg, out_dir, ...)`, `load_probe_timeseries(dir)`, `compare_with_reduced_emp(ts, emp)` |
| `hvi_emp.solvers.warpx_stage3` | `WarpXEMPConfig.from_expansion(exp, at_frequency=...)`, `write_picmi_script(cfg, path)`, `write_warpx_inputs(cfg, path)`, `load_warpx_probe(dir, x, z)`, `compare_with_reduced_model(probe, emp)` |
| `hvi_emp.solvers.warpx_handoff` | `WarpXHandoffConfig`, `write_warpx_from_handoff(handoff, out_dir, cfg)` (2D-RZ Theta-Implicit Newton–GMRES + Silver–Mueller BCs) |
| `hvi_emp.solvers.warpx_scaling` | `ScalingCase`, `run_set(letter)`, `case_from_expansion(name, exp, target_field)`, `write_case(case, out_dir)`, `load_run(dir)`, `analyse(run)` (kinetic $\xi$ and electron cooling) |

### Operational CLI Scripts (`scripts/`)

| Script | Purpose |
| :--- | :--- |
| `scripts/run_plate_perforation.py` | End-to-end thin-plate & Whipple-shield perforation (`--mode md` Kokkos LAMMPS or `--mode sph` OpenCourant SPH) + Fraunhofer ParaView movies |
| `scripts/run_miluphcuda_fletcher.py` *(branch `sph`)* | End-to-end CUDA SPH (`miluphcuda`) + per-frame non-ideal Saha `.vtp`/`.pvd` + Fletcher Fig. 6 3-panel `.png`/`.mp4` + `idefix_handoff.json` |
| `scripts/render_idefix_fig6.py` | 3-panel Fletcher Fig. 6 renderer (density, Saha $\log_{10} n_e$ + exact $\Psi$ magnetic field lines, masked plume $T$) + `--movie` for `fig6_halfspace` |
| `scripts/m2c_handoff.py` & `scripts/warpx_from_handoff.py` | Collisional → collisionless hydrocode-to-PIC handoff audit (`.npz`/`.json`) and coupled WarpX 2D-RZ deck generation |
| `scripts/campaign_queue.py` | Lock-safe, resource-aware GPU/CPU DAG scheduler (`init`, `add`, `status`, `run`, `retry`, `cancel`) for unattended multi-day campaigns |
| `scripts/render_overlap_composite.py` | Overlapping multi-scale ParaView composite movie across Stage 1–3 chapters |

---

## 4. Visualization API (`hvi_emp.viz`)

- `write_impact_series(scenario, directory, *, n_frames=60, shape=(128, 128, 128), domain_mode="window", time_mode="linear", compress=True)`
- `ImpactVolume(scenario, shape=...)` and `write_vti(path, fields, spacing, origin)`
- `write_scene_script(...)`, `write_particle_scene_script(...)` (`hvi_emp.viz.paraview_scene`)
- `wavefront_series(scenario, out_dir, ...)` and `pulse_figure(scenario, out_path)` (`hvi_emp.viz.emp_field`)
- `write_composite_script(...)` (`hvi_emp.viz.composite`)
