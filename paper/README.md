# Paper figures and data

```bash
pip install -e ".[plots]"
python paper/make_figures.py            # ~25 s on a laptop, no external solvers
```

This writes `paper/output/`:

| path | contents |
|---|---|
| `data/*.csv` | the numbers behind every figure, so a value can be checked without running anything |
| `figures/*.pdf`, `*.png` | the figures (needs matplotlib; `--no-plots` skips them) |
| `manifest.json` | git commit and dirty flag, Python and package versions, parameters, runtime, and the SHA-256 of every file |

`python paper/make_figures.py --list` shows what it makes; `--only NAME ...`
picks a subset. Journal styling (column widths, font sizes) is in `STYLE` at the
top of the script.

| name | what it shows |
|---|---|
| `validation` | every comparison against published data, model/reference ratio and tolerance, with DOIs in the CSV (`hvi_emp/references.py`) |
| `charge_yield_vs_velocity` | Q at formation and after freeze-out, plume state, 916 MHz field, 10-72 km/s |
| `closure_bracket` | 916 MHz field range between the `debye` and `fletcher` closures, 1T and 2T, for Fe on W at 1, 10 and 100 fg, against Close et al. (2013) |
| `pulse_spectrum` | reference-case E(t) and spectrum, measured bands marked, the region above the receiver bandwidth shaded |
| `sensitivity` | decades of Q and E(916 MHz) spanned by each semi-free parameter |

## For a submission

1. Commit everything, then tag the release (`git tag v1.x.y`). The script warns
   when the tree is dirty, because the manifest would then name code that does
   not exist in the history.
2. Run `make_figures.py` from the tagged commit.
3. Archive `paper/output/` with the Zenodo record for that tag, and cite the
   DOI in the paper. CI also uploads the same directory as a build artifact on
   every push.

## Not here yet

Figures from M2C, PIConGPU/WarpX, OpenMHD and LAMMPS need solver output that
cannot be regenerated on a laptop. They belong in a second stage that reads
reduced, checksummed solver data (probe time series, cavity radius, plume
profiles) archived alongside the input decks and solver versions.
