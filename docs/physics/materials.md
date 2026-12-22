# Materials & Equations of State

All material properties live in validated YAML files under `hvi_emp/data/materials/`. Every material definition is checked for physical self-consistency at load time and shared across the reduced chain, the Tillotson/tabular EOS modules, and all production solver bridges (LAMMPS, M2C, Idefix, OpenMHD, PIConGPU, WarpX).

---

## 1. Built-In Material Library

Inspect the full library with computed phase thresholds at any time:

```bash
python -m hvi_emp materials
```

| Name | Material | $\rho_0$ [kg/m³] | $c_0$ [m/s] | $s$ | $\gamma_0$ | $A$ [amu] | Tillotson EOS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Al` | Aluminium | 2700 | 5328 | 1.338 | 2.00 | 26.98 | Yes |
| `Fe` | Iron | 7850 | 3574 | 1.920 | 1.69 | 55.85 | Yes |
| `Cu` | Copper | 8930 | 3940 | 1.489 | 1.99 | 63.55 | Yes |
| `W` | Tungsten | 19250 | 4029 | 1.237 | 1.54 | 183.84 | Linear / Tabular |
| `SiO2` | Fused Silica | 2200 | 3680 | 1.480 | 0.90 | 20.03 | Linear / Tabular |
| `Kapton` | Polyimide | 1420 | 2400 | 1.600 | 0.70 | 10.62 | Linear / Tabular |
| `Olivine` | Silicate (Mg,Fe)$_2$SiO$_4$ | 3320 | 6300 | 1.200 | 1.25 | 21.00 | Linear / Tabular |
| `Dolomite` | Carbonate CaMg(CO$_3$)$_2$ | 2840 | 4950 | 1.380 | 1.10 | 18.44 | Linear / Tabular |

Lookups via `get_material(name)` are case-insensitive (`"al"`, `"Al"`, `"aluminium"`, `"aluminum"` all resolve cleanly).

---

## 2. Equations of State (`eos_model`)

Stage 1 supports four values of `eos_model` (in `run_scenario`, `simulate_impact`, CLI `--eos-model`, and Hydra configs):

| `eos_model` | Formulation | Recommended Use |
| :--- | :--- | :--- |
| `"linear"` (default) | Linear $U_s = c_0 + s u_p$ Hugoniot + Mie–Grüneisen + Vinet cold curve | Baseline comparisons up to ~25–30 km/s; warns when extrapolated |
| `"tillotson"` | Exact quadratic Tillotson Rankine–Hugoniot + isentropic release ODE (`Al`, `Fe`, `Cu`) | High-velocity impacts (> 30 km/s); removes linear $U_s$–$u_p$ over-compression |
| `"tabular"` | Interpolated external Hugoniot / release table (`TabularEOS`, e.g., SESAME/ANEOS) | Quantitative work for any material with a registered table |
| `"auto"` | Uses `TabularEOS` if registered, else `TillotsonEOS` if available, else `"linear"` | Best general-purpose setting when sweeping mixed material pairs |

### Effect on Aluminium Shock Thresholds

Switching from `"linear"` to `"tillotson"` removes linear over-compression at multi-Mbar shock states, moving aluminium's release thresholds to match SESAME closely:

| EOS | Incipient Melt | Incipient Vaporisation | Complete Vaporisation |
| :--- | :---: | :---: | :---: |
| Linear $U_s$–$u_p$ + Vinet | 94 GPa | 374 GPa | 1504 GPa |
| **Tillotson** | **84 GPa** | **161 GPa** | **587 GPa** |
| SESAME reference | ~80 GPa | ~165 GPa | ~500 GPa |

### Registering External SESAME / ANEOS Tables (`TabularEOS`)

`TabularEOS` supports full Hugoniot inversion (`particle_velocity_from_pressure`, exact bisected `max_up`/`max_pressure` ceiling) and `.npz` persistence (`to_npz` / `from_npz`):

```python
from hvi_emp import run_scenario
from hvi_emp.eos import TabularEOS, register_tabular_eos

table = TabularEOS.from_npz("sesame_al_3720.npz")
register_tabular_eos("Al", table)

sc = run_scenario("Al", "Al", mass=1e-12, velocity=50e3, eos_model="tabular")
```

---

## 3. Schema Validation & Physics Bounds

When loading materials from YAML (`hvi_emp.schema`), every parameter is checked against physical bounds and cross-field invariants (using Pydantic when installed or an identical dataclass fallback otherwise):

- **Unit-mistake traps:** $\rho_0 \in [100, 3\times 10^4]\;\text{kg/m}^3$ catches unconverted $\text{g/cm}^3$ values; $c_0 \in [100, 2\times 10^4]\;\text{m/s}$; $s \in [0.5, 3.0]$.
- **Ionisation ladder integrity:** `len(g_ion) == len(E_ion) + 1` (neutral ground state plus every ion stage), and `E_ion` strictly increasing.
- **Thermodynamic ordering:** `T_melt < T_vap`, and `E_cohesive` consistent within an order of magnitude of `L_vap * m_atom`.
- **YAML 1.1 float rule:** Write scientific numbers with a decimal point and signed exponent (`5.0e+06`), not `5e6`. `require_number` rejects string-parsed numbers across both validation backends so Pydantic and non-Pydantic environments behave identically.

---

## 4. Adding & Sanity-Checking Custom Materials

Custom materials can be defined as YAML files or directly in Python using Hugoniot data from *LASL Shock Hugoniot Data* (Marsh 1980), thermophysics from the CRC Handbook, and ionisation ladders from the NIST Atomic Spectra Database:

```python
from hvi_emp import ALUMINIUM, Material, Projectile, simulate_impact
from hvi_emp.constants import EV

NICKEL = Material(
    name="Ni",
    rho0=8874.0,          # kg/m^3
    c0=4602.0,            # m/s
    s=1.437,
    gamma0=1.93,
    cv_solid=444.0,       # J/(kg K)
    T_melt=1728.0, T_vap=3186.0,
    L_fusion=2.91e5, L_vap=6.31e6,
    E_cohesive=4.44 * EV,
    A=58.693, Z=28,
    E_ion=(7.6398 * EV, 18.1688 * EV, 35.19 * EV),
    g_ion=(9.0, 6.0, 9.0, 10.0),
    work_function=5.15 * EV,
    us_up_valid_to=1.5e4,
)

res = simulate_impact(Projectile(NICKEL, 1e-12, 50e3), ALUMINIUM, warn=False)
```

### Mandatory Pre-Use Diagnostics

Before trusting a new linear-$U_s$–$u_p$ material, run three built-in consistency checks:

```python
from hvi_emp.eos import cohesive_energy_vinet, compression_limit_velocity, phase_thresholds

ratio = cohesive_energy_vinet(NICKEL) / NICKEL.E_sublimation
v_lim = compression_limit_velocity(NICKEL)
th    = phase_thresholds(NICKEL)
```

1. **Vinet binding-energy ratio (`0.5 < ratio < 2.0`):** Values far from unity signal a polymorphic phase transition folded into the linear Hugoniot fit. For example, iron ($\alpha \to \varepsilon$ transition) has ratio 0.45 and carries wider vaporisation uncertainty; titanium ($s = 0.767$) gives ratio 9.77 and must not be used with linear $U_s$–$u_p$.
2. **Compression limit (`compression_limit_velocity`):** Materials with $s < 1$ hit an unphysical infinite-density pole at finite particle velocity (e.g., 22.4 km/s for titanium), where `hugoniot_state` raises a `ValueError`.
3. **Finite phase thresholds (`P_melt`, `P_vap`):** Verify that melt and vaporisation thresholds are finite and consistent with published shock-release data. For materials that fail these checks, supply a `TabularEOS`.

> **Caching note:** `phase_thresholds`, `spinodal_volume`, and Saha ionisation tables are cached by material `name`. Use a unique `name` (or restart the interpreter) when modifying a material interactively.
