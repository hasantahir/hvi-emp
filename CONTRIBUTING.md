# Contributing to HVI-EMP

Contributions that improve physical fidelity, add validated materials or solver bridges, or expand benchmark coverage are welcome. Every change must preserve conservation laws and published benchmark integrity.

---

## 1. Development Setup

```bash
git clone https://github.com/hasantahir/hvi-emp.git
cd hvi-emp
conda create -n hvi-dev -c conda-forge python=3.11 numpy scipy pyyaml matplotlib pytest -y
conda activate hvi-dev
pip install -e . --no-deps
```

---

## 2. Mandatory Verification Gates

Before opening a pull request, all three verification gates must pass cleanly:

```bash
# 1. Unit, integration, packaging, and solver-bridge tests
python -m pytest tests/ -q

# 2. Internal physics & conservation-law audit (575 invariants, 0 warnings, 0 failures)
python scripts/physics_audit.py

# 3. Published experimental & hydrocode benchmark suite (33/36 pass, 3 tracked open items)
python -m hvi_emp validate
```

### What the Gates Protect

- **`pytest tests/`** verifies exact identities (Rankine–Hugoniot conservation, $P_c = -dE_c/dV$, Saha charge neutrality, ODE energy conservation, far-field $B = E/c$, solver unit conversions, `.vti`/`.pvd` byte-for-byte round-trips, and script execute bits). A failure here indicates a bug, not a modelling trade-off.
- **`scripts/physics_audit.py`** checks 575 end-to-end physical invariants across all four stages, EOS continuity, radiation scaling, Stage-4 coupling/ESD, diamagnetic cavity conservation, and PIC/MHD bridge normalisations.
- **`python -m hvi_emp validate`** compares model predictions against published laboratory and hydrocode references. Never weaken a tolerance or tune a free parameter to force a pass—document physical gaps explicitly instead.

---

## 3. Coding & Physics Conventions

- **Pure-Python core:** `hvi_emp` must remain importable and runnable with only `numpy`, `scipy`, and `pyyaml`. Keep `matplotlib`, `pydantic`, `hydra-core`, `openpmd-api`, `lammps`, and `cupy` strictly optional with graceful fallbacks.
- **SI units everywhere inside `hvi_emp`:** Convert to solver-native units (`mm-g-s-K-A` for M2C, Alfvén units for OpenMHD, metal units for LAMMPS) strictly inside the corresponding `hvi_emp/solvers/` bridge and pin every conversion factor in `tests/`.
- **Zero silent failure modes:** Every new YAML parameter must be validated in `hvi_emp/schema.py` (shared between the Pydantic and fallback paths). Every generated `.pvd` / visualization dataset must carry explicit field provenance.
- **Executable scripts:** Any file under `scripts/` starting with `#!/usr/bin/env` must have `chmod +x` set (enforced by `tests/test_packaging.py`).
- **Adding a validation case:** Append a `Check(name, model, reference, unit, tolerance, source, note)` in `hvi_emp/validation.py` with a complete peer-reviewed citation in `source`.

---

## 4. Documentation Standards

Documentation follows a four-part structure under `docs/`:

- `docs/getting-started/` — installation and first run
- `docs/guides/` — task-oriented workflows (reduced model, multiphysics waterfall, visualization, troubleshooting)
- `docs/physics/` — theory, validation/uncertainty, and materials/EOS
- `docs/reference/` — API signatures and performance scaling

Keep each topic in a single canonical location and cross-link rather than duplicating instructions. When modifying public APIs, CLI flags, or solver bridges, update the corresponding guide and `docs/reference/api.md` in the same pull request.
