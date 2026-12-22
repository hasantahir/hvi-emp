# Visualization & ParaView Pipeline

`hvi-emp` writes standard VTK XML time series (`.vti` structured volumes, `.vtp` atomistic point clouds, and `.pvd` collection indices) with zero VTK/ParaView runtime dependency during generation. ParaView (or headless `pvbatch`) is needed only to render images and movies.

---

## 1. Quick Visualization Workflow

### Single-Command Composite Pipeline (`scripts/pipeline.sh`)

`scripts/pipeline.sh` runs solver post-processing, validates that `.pvd`/`.vti`/`.vtp` datasets contain non-empty data, generates `composite.py`, renders all frames via headless `pvbatch`, and encodes `composite.mp4` using an isolated `ffmpeg-env`:

```bash
# Run reduced + MD post-processing, render frames, and assemble MP4
scripts/pipeline.sh --only reduced,md --md-scale paper --md-stride 1 \
  --render-env ablation --ffmpeg-env ffmpeg-env

# Re-render after editing scenes (skips all solvers; touches zero solver data)
scripts/pipeline.sh --render-only --render-env ablation --ffmpeg-env ffmpeg-env
```

Before invoking `pvbatch`, `pipeline.sh` runs `scripts/check_render_data.py` (and `scripts/repair_pvd.py` if frames exist without a `.pvd` index) and clears stale `composite.*.png` frames so old renders never bleed into a new movie.

### Standalone Reduced-Model Scenes

```bash
python examples/14_impact_scenes.py --quality high --renderer gpu --movie
pvbatch --force-offscreen-rendering scenes/plume/scene_plume.py
```

For fast ParaView-free inspection of any dataset (verifying field ranges and structure directly from disk):

```bash
python scripts/quicklook.py --run-dir full_chain
```

---

## 2. Two Scales: Impact Scene vs Plume Scene

An expanding hypervelocity plume does not sit stationary above its crater. On the reference 50 km/s Fe → Al case:

| Quantity | Speed |
| :--- | :--- |
| Impact speed | 50.0 km/s |
| Plume centre-of-mass drift downrange | 25.0 km/s |
| Plume self-similar radial expansion | 3.1 km/s |

By $10\;\mu\text{s}$ the plume has travelled 0.25 m downrange—eight of its own radii away from the 74 µm crater. Because the impact-site domain and late-plume domain differ by a factor of ~1600:

- **`scene="impact"`** ends at `plume_departure_time()` (9.2 ns on the reference case) so the crater and early dome remain framed instead of rendering an empty box.
- **`scene="plume"`** tracks the expanding plasma cloud out to microseconds using `domain_mode="window"` (a fixed spatial box over a linear time sub-window so growth on screen is physically real rather than an adaptive zoom-out).

Open `impact.pvd` and `plume.pvd` in separate ParaView views; loading both in one viewport reduces the impact box to a sub-pixel dot.

---

## 3. Field Provenance (What Is Solved vs Drawn)

Every `.pvd` file embeds a provenance header distinguishing solved physics from parametric or illustrative context fields. Always check provenance before presenting an image:

| Field | Provenance | Meaning |
| :--- | :--- | :--- |
| `plasma_density`, `log10_plasma_density` | **Solved** | Stage-2 self-similar Gaussian plume density |
| `electron_density`, `log10_electron_density` | **Solved** | Stage-2 $n_e$ with shell-resolved freeze-out |
| `temperature_eV`, `ionisation`, `velocity` | **Solved** | Stage-2 plume temperature, $\bar{Z}$, and velocity field |
| `projectile_fraction` | **Solved (UNIFORM)** | Stage-1 mixed vapour mass fraction (spatially uniform in reduced model) |
| `smoke_density` | **Parametric** | Unsuperheated two-phase vapour expanding at `smoke_velocity_fraction` (default 0.35× plume speed) |
| `shock_pressure` | **Parametric** | Analytic $P_{\rm ic}(r/r_{\rm ic})^{-n}$ hemispherical shock front |
| `material`, `projectile` | **Illustrative** | Geometric Cour-Palais spherical-cap crater and pre-impact rigid sphere |

> **Need genuine crater morphology and spatial mixing?** Run **M2C** and pass `source="m2c"` to `write_scene_script` to render level-set `MaterialID`, real shock waves, and true projectile–target mixing.

---

## 4. Atomistic MD Scenes (LAMMPS `.vtp` & `.vti`)

`hvi_emp.solvers.lammps_postprocess` produces both per-atom `.vtp` point clouds (`md_atoms.pvd`) and continuum-binned `.vti` grids (`md_grid.pvd`):

```python
from hvi_emp.viz.paraview_scene import write_particle_scene_script

for script, field in [
    ("full_chain/md/scene_thermal.py", "T_eV"),
    ("full_chain/md/scene_fragments.py", "fragment_id"),
]:
    write_particle_scene_script(
        "full_chain/md/md_atoms.pvd",
        script,
        grid_pvd=None,
        colour_by=field,
        preset="paper",
        point_size=2.0,
        movie_path=script.replace(".py", ".png"),
    )
```

Render and assemble:

```bash
pvbatch --force-offscreen-rendering full_chain/md/scene_thermal.py
env -u LD_LIBRARY_PATH ~/.conda/envs/ffmpeg-env/bin/ffmpeg -y -framerate 8 \
  -i full_chain/md/scene_thermal.%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 \
  full_chain/md/md_thermal.mp4
```

Key styling defaults built into `paraview_scene.py` and `composite.py`:

- **Thermal palette (`T_eV`):** `Black-Body Radiation` with metallic silver-grey `BelowRangeColor` so cold target lattice atoms remain crisp while heated ejecta glow orange–yellow–white.
- **Fragment palette (`fragment_id`):** `Turbo` categorical contrast across discrete ejecta clusters.
- **Oblique 3D framing:** Cameras frame the final-timestep bounding box from an oblique elevation with `Point Gaussian` sphere shaders and shaded lighting so 3D crater relief and ejecta arcs are visible.
- **Honest ionisation annotation:** Every MD `.pvd` and scene banner states that atom positions and thermal temperature are simulated while $\bar{Z}$ / $n_e$ are inferred via LTE Saha.

---

## 5. Volume Quality Presets & Memory Limits

Host RAM during `.vti` generation—not GPU VRAM—sets the practical grid resolution (~175 bytes/cell peak resident float64 intermediates):

| Preset | Grid | Cells | Peak Host RAM | Single Array in GPU VRAM |
| :--- | :---: | :---: | :---: | :---: |
| `draft` | 96³ | 0.9 M | 0.2 GB | 4 MB |
| `talk` | 256³ | 16.8 M | 2.9 GB | 67 MB |
| `high` | 384³ | 56.6 M | 9.9 GB | 226 MB |
| `workstation` | 512³ | 134.2 M | 23.5 GB | 537 MB |
| `extreme` | 768³ | 453.0 M | 79.3 GB | 1.8 GB |

`write_scene` checks available RAM before allocating and refuses grids that would trigger an OOM kill. Pass `--minimal-fields` at `workstation`/`extreme` resolution to write only the rendered arrays.

---

## 6. ParaView Rendering Rules (Avoiding Flat Blobs)

All generated scene scripts apply three essential settings automatically (and save a native `.pvsm` state file on exit):

1. **Colour by `log10_plasma_density`** (floored at $10^{-12}\;\text{kg/m}^3$) rather than raw linear `plasma_density`, which spans ~36 decades inside a single Gaussian frame.
2. **Fix the colour range across the entire time series** rather than rescaling per frame, so plume decay remains visible.
3. **Ramp opacity from zero** in the outer halo so the dense core is not obscured by outer-tail fog, and pin `disp.VolumeRenderingMode = "GPU Based"` (or `renderer="index"` when NVIDIA IndeX is available) for interactive GPU ray casting.

For programmatic `.vti` export of custom arrays, use `hvi_emp.viz.write_impact_series`, `ImpactVolume`, or the standalone `write_vti(path, fields_dict, spacing, origin)` helper.
