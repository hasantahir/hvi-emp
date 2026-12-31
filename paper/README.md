# Paper figures and data

```bash
pip install -e ".[plots]"
python paper/make_figures.py            # ~20 s on a laptop, no external solvers
```

This writes `paper/output/`:

| path | contents |
|---|---|
| `data/*.csv` | the numbers behind every figure, so a value can be checked without running anything |
| `figures/*.{svg,pdf,eps,png}` | IEEE Author Center & TikZ/PGFPlots-grade figures in vector SVG, PDF, EPS (opaque RGB tinting for zero PostScript transparency artifacts) and 600-DPI line-art PNG (`--no-plots` skips them; `--formats` selects a subset) |
| `manifest.json` | git commit and dirty flag, Python and package versions, parameters, runtime, and the SHA-256 of every file |

`python paper/make_figures.py --list` shows what it makes; `--only NAME ...`
picks a subset. Journal styling (IEEE Transactions exact `3.5 in` single-column
and `7.16 in` double-column widths, STIX serif typography `>= 7.5 pt`, stroke
weights `>= 0.5 pt`, no redundant embedded titles, grayscale-safe redundant line
styles and markers) is set in `STYLE` and `PAL` at the top of the script.

| name | what it shows |
|---|---|
| `validation` | every comparison against published data, model/reference ratio and tolerance bands, with DOIs in the CSV (`hvi_emp/references.py`) |
| `charge_yield_vs_velocity` | Q at formation and after freeze-out (with shaded recombination loss and vaporization-regime shading), plume state, 916 MHz field, 10–72 km/s |
| `closure_bracket` | 315 / 916 MHz peak field lollipop bracket for `debye`, `calibrated`, and `fletcher` closures, overlaid with the 3D3V PIConGPU resolved band and Close et al. (2013) |
| `pulse_spectrum` | reference-case `E(t)` with spy zoom inset on the peak transient, plus energy spectral density with 315/916 MHz bands and shaded >200 MHz grid-limited zone |
| `sensitivity` | ranked tornado chart of decades of Q and E(916 MHz) spanned by each semi-free parameter |
| `multiscale_architecture` | log-space vs. log-time multiphysics waterfall diagram across all 7 solvers (`LAMMPS`, `miluphcuda`, `M2C`, `hvi_emp`, `Idefix`, `PIConGPU`, `WarpX`) with light-cone and handoff arrows |
| `picongpu_scaling` | archived 3D3V PIConGPU velocity scaling (including 28 km/s Tillotson threshold and 320³ VV&UQ), material sweep (`Al→Al`, `Fe→Al`, `Fe→W`), and oblique incidence |
| `warpx_vvuq` | archived coupled `M2C → WarpX 25.03` radial falloff/impedance, 916 MHz `dx`/`ppc` convergence, and 300 kHz 29× Debye-reduced check |
| `mhd_sph_multiphysics` | archived Stage 2 `Idefix` MHD cavity vs. Raizer limit & resistive refilling, plus Stage 1 `miluphcuda` CUDA SPH oblique (+55%) and velocity scaling |

## For a submission

1. Commit everything, then tag the release (`git tag v1.x.y`). The script warns
   when the tree is dirty, because the manifest would then name code that does
   not exist in the history.
2. Run `make_figures.py` from the tagged commit.
3. Archive `paper/output/` with the Zenodo record for that tag, and cite the
   DOI in the paper. CI also uploads the same directory as a build artifact on
   every push.
