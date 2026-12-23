# Validation, Verification & Uncertainty

`hvi-emp` separates **verification** (does the code obey exact mathematical and physical conservation laws?) from **validation** (how closely do predictions match laboratory and hydrocode measurements?) and **uncertainty quantification** (what is the spread from unclosed parameters?).

Run both automated gates at any time:

```bash
python scripts/physics_audit.py     # 575 internal physics & conservation invariants
python -m hvi_emp validate          # 36 published experimental & hydrocode benchmarks
```

---

## 1. Verification: Internal Physics Audit (575 / 575 Passing)

`scripts/physics_audit.py` enforces **575 invariants** across 18 sections with **0 warnings and 0 failures**:

| Audit Domain | Key Invariants Verified |
| :--- | :--- |
| **Stage 1 EOS & Impact** | Exact Rankine–Hugoniot mass/momentum/energy jumps; $P_c = -dE_c/dV$ on Vinet cold curve; smooth target pressure profile without core kink; Tillotson quadratic Hugoniot & isentropic release ODE; `TabularEOS` monotonicity & inversion; Kapton/$\text{SiO}_2$ superheat floor ($E \ge \max(E_{\rm vap}, E_{\rm subl})$) |
| **Ionisation & Collisions** | Multi-species Saha charge neutrality and energy conservation; Ebeling–Padé IPD global monotonicity ($\partial(\Delta\chi/k_B T_e)/\partial\ln n_e \le 1/2 < 1$, worst-case whole-grid table error 0.043); smooth positive GMS Coulomb log at $\Gamma \gg 1$ |
| **Stage 2 Expansion & Radiation** | Mass and energy conservation across the Stage 1 → Stage 2 handoff (`m_plasma`); 24-shell Gaussian Jacobian weights; $Z_{\rm eff} = \max(\bar{Z}, 1)$ and $n_i = n_e / \max(\bar{Z}, 1)$ in bremsstrahlung and recombination; 1T and 2T ODE energy drift |
| **Geomagnetic Cavity** | Raizer ODE energy drift $< 10^{-6}$; exact turnaround at $R_B$; bounded interior exclusion $|\Delta B| \le B_0$; exact $1/r^3$ quasi-static magnetic-dipole fall-off outside $R_c$ |
| **Stage 3 EMP** | Convergence with `n_epochs` and `n_freq`; exact Parseval energy factor; exact near/far $B(\omega)$ consistency ($B = E/c$ in far field); $2\times$ ground-plane image factor; WKB plasma cutoff transmission bounds |
| **Stage 4 Coupling & Charging** | Continuous limit as `aperture_length` $\to 0^+$; exact spectral $i\omega B(\omega)$ Faraday induction; instantaneous Poynting flux $S_{\rm peak} = \max(|E B|/\mu_0)$; metallic wall skin-depth shielding; implicit charging agreement with `floating_potential()`; post-breakdown $Q = CV$ consistency; sheath-contact threshold ($n_{\rm surf} \ge 10^{10}\;\text{m}^{-3}$) for impact-triggered ESD |
| **Production Solver Bridges** | Machine-precision agreement between Idefix and OpenMHD normalisations; exact $\lambda_D$ agreement between PIConGPU, WarpX, and `debye_length`; M2C `mm-g-s-K-A` unit conversion table against upstream M2C reference deck |

---

## 2. Validation Against Published Benchmarks (33 / 36 Passing)

`python -m hvi_emp validate` tests 36 quantitative comparisons against peer-reviewed shock, ionisation, charge-yield, and EMP data (Ahrens & O'Keefe 1972; Marsh 1980; Dietzel et al. 1973; McBride & McDonnell 1999; Close et al. 2010, 2013; Fletcher et al. 2015; Fletcher & Close 2017; Fletcher 2021). **33 checks pass** and **3 remain explicitly tracked as `OPEN`** (the charge-yield exponent, and two on the 916 MHz amplitude) because they reflect genuine physical limitations of the default linear+1T reduced model rather than coding bugs:

### 2.1 Velocity Exponent $\beta$ of Charge Yield ($Q \propto m^\alpha v^\beta$)

Experimental light-gas-gun and Van de Graaff measurements find $Q \propto v^{\beta}$ with $\beta = 3.48 \pm 0.4$ (Close et al. 2013; Dietzel et al. 1973). On Fe → Al over 40–72 km/s, upgrading from the default linear+1T closure to nonlinear Tillotson EOS + two-temperature non-equilibrium expansion closes most of the gap. The values use the default shock-decay exponent `n_decay = 2`; over its physical range 1.5–3 the Tillotson + 2T result spans 4.6 to 3.2, so agreement to better than that range is not significant:

| Stage-1 EOS + Stage-2 Model | $\beta$ (40–72 km/s) | $Q_{\rm frozen}$ (50 km/s, 1 ng) | Ratio to Close (2013) $\beta = 3.48$ |
| :--- | :---: | :---: | :---: |
| Linear + 1T (default baseline) | 6.74 | $6.76\times 10^{-9}\;\text{C}$ | 1.94× (`OPEN` in baseline validate) |
| Linear + 2T | 5.14 | $4.53\times 10^{-8}\;\text{C}$ | 1.48× |
| Tillotson + 1T | 5.00 | $8.93\times 10^{-8}\;\text{C}$ | 1.44× |
| **Tillotson + 2T (recommended)** | **4.12** | **$2.91\times 10^{-7}\;\text{C}$** | **1.19×** |

Two physical effects drive this improvement: (1) Tillotson removes linear $U_s$–$u_p$ over-compression at high speeds, flattening the shock-energy curve; (2) 2T recombination heating slows electron cooling in the expanding shells, preventing steep low-velocity freeze-out collapse.

### 2.2 Selected Passing Benchmarks

- **Aluminium shock release thresholds:** Linear+Vinet reproduces Ahrens & O'Keefe (1972) incipient/complete vaporisation (374 vs 380 GPa; 1504 vs 1500 GPa) to within 2% with zero free parameters; Tillotson reproduces SESAME thresholds (84 / 161 / 587 GPa vs ~80 / 165 / 500 GPa).
- **W → Al 40 km/s plasma temperature:** Multi-species Saha gives $T_e = 0.94\;\text{eV}$ vs Fletcher (2021) ~1.0 eV.

### 2.3 Open Items: 916 MHz Amplitude

Close et al. (2013) measured 1.9 mV/m at 916 MHz and 0.30 m from 1–100 fg projectiles. Predicted range (`debye` to `fletcher`) for Fe → W at 50 km/s and 100 fg, the most favourable mass:

| Expansion | `debye` [V/m] | `fletcher` [V/m] | Contains 1.9 mV/m |
| :--- | :---: | :---: | :---: |
| 1T (default, used by `validate`) | $2.3\times10^{-8}$ | $1.6\times10^{-4}$ | no |
| 2T | $9.7\times10^{-6}$ | $3.9\times10^{-3}$ | yes (not at 1 or 10 fg) |

The one-temperature closure cools electrons with the heavy particles, to below 1 K by the 916 MHz epoch. That is not credible for electrons, so **use `expansion_model="2T"` for any EMP amplitude**. Releases up to v1.0.0 passed the 1T check only because the temperature stopped falling at 100 K, the edge of the ionisation table.

### 2.4 RF Frequency Peak

At the collisionless transition epoch, $f_{pe} \sim 10^{14}\;\text{Hz}$, orders of magnitude above the 315 MHz / 916 MHz laboratory bands. Narrowband resonant-shell outputs (`emission_at_frequency`) address tuned antenna measurements, while the broadband spectral peak remains an open physics problem shared with published PIC studies (Fletcher & Close 2017).

The source spectrum rises monotonically through the radio band, so no peak frequency below $f_{pe}$ is a model result. Peak fields earlier quoted at 65 MHz or 3.7 GHz were set by the frequency grid and are withdrawn. `EMPResult.spectral_peak` is `None` when the maximum lies at the edge of the grid.

### 2.5 Peak Fields Need a Receiver Bandwidth

Because the spectrum rises with frequency, peak field, radiated energy and induced voltage grow with the bandwidth of the receiver. `simulate_emp(..., bandwidth=1e9)` declares it (flat to 1 GHz, cosine roll-off to 1.25 GHz). Results do not depend on `f_max` or `n_freq`, which only set the plotted spectrum. For the 1 ng Fe → Al reference case (linear + 1T, `debye`) peak $|E|$ is $5.8\times10^{-6}$, $4.7\times10^{-5}$ and $3.8\times10^{-4}$ V/m for 0.5, 1 and 2 GHz. Always quote the bandwidth with these numbers.

---

## 3. Stage-3 EMP Closure Uncertainty

In reduced Stage 3, the electric field scales linearly with the unclosed charge separation $\delta = \xi \lambda_D$, and the plume density cancels from the dipole moment:

$$p = Q\,\delta = \varepsilon_0 A\,\xi\,\frac{k_B T_e}{e}$$

An amplitude therefore constrains only the product $\xi T_e$. Both the charge separation and the electron cooling must be known to predict a field.

| Closure (`closure=`) | $\delta$ | Physical interpretation |
| :--- | :--- | :--- |
| `"debye"` | $\lambda_D$ | Conservative single-Debye-length sheath |
| `"fletcher"` | $\sqrt{m_i/m_e}\,v_{\rm bulk}/\omega_{pe}$ | Aggressive electron drift; larger than `debye` by $v_{\rm bulk}/c_s$ |
| `"calibrated"` | $30\,\lambda_D$ | **Withdrawn as a calibration.** Fitted at 1 ng to shots of 1–100 fg; kept for old scripts, and warns |

The `fletcher`/`debye` ratio is not a constant, because $c_s$ depends on $T_e$. At 916 MHz and 50 km/s it is ~170 (1 ng Fe → Al, Tillotson + 2T), ~400 (100 fg Fe → W, linear + 2T) and several thousand with 1T.

**Reporting rule:** Never report a single reduced-model EMP amplitude without its closure range, expansion model and bandwidth. `hvi_emp.viz.emp_field` writes an amplitude notice into every `.pvd` header and colours by `E_normalised` by default.

### Closing the Uncertainty with PIC

To replace this range with a first-principles amplitude for a specific impact scenario, run the **PIConGPU** or **WarpX** Stage-3 bridge initialised from the exact same `ExpansionResult` (see [Multiphysics Waterfall](../guides/multiphysics-waterfall.md#6-stage-3-electromagnetic-pic-picongpu-and-warpx)) and compare the simulated probe trace against `sc.emp` via `compare_with_reduced_model(probe, sc.emp)`.
