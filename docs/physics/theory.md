# Physical Model & Theory

This document states the governing equations, thermodynamic closures, physical assumptions, and known limitations of the four-stage `hvi-emp` reduced chain (`hvi_emp/eos.py`, `impact.py`, `jetting.py`, `ionization.py`, `expansion.py`, `expansion_2t.py`, `radiation.py`, `magnetic.py`, `emp.py`, `propagation.py`, `coupling.py`). All internal equations are in SI units; temperatures are reported in eV ($1\;\text{eV} = 11\,604.5\;\text{K}$) where conventional in plasma physics.

---

## 1. Scope & Physical Regime

| Parameter | Validated Range | Dominant Degradation Outside Range |
| :--- | :--- | :--- |
| Impact velocity $v_0$ | 5–72 km/s | Linear $U_s$–$u_p$ over-compresses above ~30 km/s; use `eos_model="tillotson"` or `TabularEOS` |
| Projectile mass $m_p$ | $10^{-17}\text{–}10^{-6}\;\text{kg}$ | Optically thick radiative transport enters for mm-scale impactors |
| Incidence angle $\theta$ | $0^\circ\text{–}45^\circ$ (degrades $> 60^\circ$) | Normal-component projection omits downrange asymmetry and ricochet; use 3D M2C |
| Ambient medium | Vacuum or LEO/GEO magnetised plasma | Shock-compressed chamber gases ionise independently (Islam et al. 2023); use M2C with `ambient` |

---

## 2. Stage 1: Hypervelocity Shock, Release & Initial Plasma

### 2.1 Planar Impedance Matching & Rankine–Hugoniot Jump Conditions

At normal incidence ($v_n = v_0 \cos\theta$), continuity of normal pressure $P$ and particle velocity $u_p$ across the projectile–target interface gives:

$$P_p(v_n - u_p) = P_t(u_p)$$

For each body, conservation of mass, momentum, and energy across a steady shock propagating into unperturbed solid ($\rho_0, P_0 \approx 0, E_0 = 0$) at speed $U_s$ yields:

$$\rho_H = \rho_0 \frac{U_s}{U_s - u_p}, \qquad P_H = \rho_0 U_s u_p, \qquad E_H = \frac{1}{2} P_H (V_0 - V_H) = \frac{1}{2} u_p^2$$

where $V = 1/\rho$. Three EOS options evaluate $(P_H, V_H, E_H)$ and isentropic release:

1. **Linear $U_s$–$u_p$ + Mie–Grüneisen + Vinet cold curve (`eos_model="linear"`):**
   $$U_s = c_0 + s u_p, \qquad \gamma(V) = \gamma_0 \frac{V}{V_0}$$
   The 0 K Vinet isotherm (Vinet et al. 1989) with $K_0 = \rho_0 c_0^2$ and $K_0' = 4s - 1$ satisfies exact thermodynamic consistency $P_c(V) = -dE_c/dV$.
2. **Nonlinear Tillotson EOS (`eos_model="tillotson"`):** Exact quadratic Rankine–Hugoniot inversion and ODE integration of the release isentrope for compressed and expanded states (`Al`, `Fe`, `Cu`), eliminating linear over-compression above ~30 km/s.
3. **Tabular EOS (`eos_model="tabular"` / `"auto"`):** Monotone interpolation of external Hugoniot and release tables (`TabularEOS`, e.g. SESAME/ANEOS) with exact bisected ceilings `max_up` and `max_pressure`.

### 2.2 Isentropic Release & Ahrens–O'Keefe Phase Partition

Shocked material decompresses approximately isentropically from $(V_H, P_H, E_H)$ back to ambient pressure $P = 0$. The release isentrope satisfies:

$$\frac{dE_s}{dV} = -P_s(V), \qquad P_s(V) - P_c(V) = \frac{\gamma(V)}{V}\bigl[E_s(V) - E_c(V)\bigr]$$

With $\gamma/V = \gamma_0/V_0 = \text{const}$, this integrates analytically (or via ODE for Tillotson) to the **residual waste heat** $E_r = E_s(V_0)$ retained after decompression work is returned. Typically only ~10–15% of $E_H$ survives decompression as thermal energy.

Comparing $E_r$ against the enthalpy thresholds for incipient melt ($E_{\rm im}$), complete melt ($E_{\rm cm}$), incipient vaporisation ($E_{\rm iv}$), and complete vaporisation ($E_{\rm cv} = \max(E_{\rm vap}, E_{\rm subl})$) partitions material into solid, liquid, two-phase boiling vapour, and **superheated vapour** ($E_r > E_{\rm cv}$).

**Critical physical distinction:** Two-phase vapour arrives at the boiling point with zero superheat and recondenses into dust/droplets (`m_vapour - m_plasma`). Only the superheated subset (`m_plasma`) retains specific internal energy $u = E_r - E_{\rm cv} > 0$ available for thermal ionisation and expansion. Mixing unsuperheated two-phase vapour into the plasma inventory artificially lowers $T_e$ by up to an order of magnitude.

### 2.3 Target Decay Geometry & Jetting

Inside the target, the shocked volume consists of a smooth isobaric core of radius $r_{\rm ic} = \text{core\_scale} \cdot r_p$ transitioning smoothly to a power-law radial decay $P(r) \propto (r/r_{\rm ic})^{-n}$ (`n_decay`, default 2.0; Melosh 1989). Shell integrals integrate smoothly out to the exact plasma-threshold radius $r_{\rm pl}$ where $E_r(r_{\rm pl}) = E_{\rm cv}$, avoiding slope kinks at $r_{\rm ic}$.

At oblique/curved projectile–target contact prior to full engulfment, `hvi_emp.jetting` models hydrodynamic jetting (Birkhoff–Walsh–Johnson theory): a small mass fraction ($\sim 1\text{–}5\%$) is ejected at several times $v_0$, producing local trace ionisation below the bulk complete-vaporisation threshold (consistent with Jean & Rollins 1970 and atomistic MD observations).

### 2.4 Multi-Species Saha Ionisation, Ebeling–Padé IPD & Collisions

Projectile and target superheated vapours are combined by mass fraction into a mixed plasma at initial expanded radius $R_0 = f_{\rm exp} r_p$ (`plume_expansion_factor`, default 3.0) and initial heavy-particle density $n_h$.

For a multi-element mixture, `saha_solve_mixture` solves each element $k$'s ionisation ladder simultaneously against the shared free-electron density $n_e = \sum_k n_k \sum_j j f_{k,j}$:

$$\frac{f_{k,j+1}}{f_{k,j}} n_e = \frac{2 g_{k,j+1}}{g_{k,j}} \left(\frac{2\pi m_e k_B T_e}{h^2}\right)^{3/2} \exp\!\left(-\frac{\chi_{k,j} - \Delta\chi_j}{k_B T_e}\right)$$

coupled to energy conservation:

$$u_{\rm atom} = \frac{3}{2}(1 + \bar{Z}) k_B T_e + \sum_k w_k \sum_{j \ge 1} f_{k,j} \sum_{m=0}^{j-1} (\chi_{k,m} - \Delta\chi_m)$$

**Thermodynamically stable continuum lowering (Ebeling–Padé IPD):**

$$\Delta\chi_j = \frac{(j+1) e^2}{4\pi\varepsilon_0 (\lambda_D + R_{\rm ws} + 0.25\,b_{\rm cl})}$$

where $\lambda_D = \sqrt{\varepsilon_0 k_B T_e / (n_e e^2)}$ is the electron Debye length, $R_{\rm ws} = (3/(4\pi n_h))^{1/3}$ is the Wigner–Seitz radius, and $b_{\rm cl} = e^2/(4\pi\varepsilon_0 k_B T_e)$ is the classical Landau length. Because $\partial(\Delta\chi/k_B T_e)/\partial\ln n_e \le 1/2 < 1$ globally, this form eliminates unphysical pressure-ionisation discontinuities and guarantees a unique $C^\infty$ Saha root across the entire $(n_h, T_e)$ plane.

**Coulomb logarithm & collision frequencies:** Strong-coupling Coulomb scattering uses the Gericke–Murillo–Schlanges (GMS) regularised logarithm (`coulomb_log(..., model="gms")`), which remains smooth and positive for $\Gamma = e^2/(4\pi\varepsilon_0 a_i k_B T_e) \gg 1$. Optional electron–neutral collisions (`include_neutral_collisions=True`) add $\nu_{en}$ alongside $\nu_{ei}$ when locating the collisional → collisionless transition.

---

## 3. Stage 2: Self-Similar Expansion, Freeze-Out & Geomagnetic Cavity

### 3.1 Anisimov Self-Similar Gaussian Plume (1T & 2T)

Expanding into vacuum, the plume follows the self-similar triaxial/axisymmetric Gaussian gas-dynamics equations of Anisimov, Bäuerle & Luk'yanchuk (*Phys. Rev. B* **48**, 12076, 1993) with radial and axial semi-axes $(R_r(t), R_z(t))$ and initial aspect ratio `aspect0 = R_z0 / R_r0` (default 0.5, calibrated against observed cosine ejecta angular distributions):

$$\ddot{R}_i = \frac{(5\gamma_{\rm ad} - 3) E_{\rm th}}{M R_i} \qquad (i \in \{r, z\})$$

with heavy-particle density profile $n_h(\mathbf{r}, t) = n_0(t)\exp\!\bigl[-r^2/R_r^2 - z^2/R_z^2\bigr]$ and centre-of-mass drift $v_{\rm cm} \approx v_n / 2$.

Two thermodynamic closures are available:

- **1T model (`expansion_model="1T"`):** Enforces $T_e = T_i$, integrates the adiabatic + recombination heat balance, and applies shell-resolved recombination freeze-out as a post-process across 24 concentric Gaussian mass shells.
- **2T model (`expansion_model="2T"`, recommended with Tillotson EOS):** Evolves $T_e$ and $T_i$ separately across 24 properly weighted Gaussian mass shells with Spitzer electron–ion energy exchange, non-equilibrium three-body (Hinnov–Hirschberg) and radiative recombination (using $Z_{\rm eff} = \max(\bar{Z}, 1)$ and $n_i = n_e / \max(\bar{Z}, 1)$), and optically thin bremsstrahlung/recombination cooling (`radiation.py`). Recombination heating slows electron cooling, raising frozen charge yields and improving the velocity exponent $\beta$ from 6.74 (linear+1T) to **4.12** (Tillotson+2T).

### 3.2 Recombination Freeze-Out & Collisionless Transition

As density falls ($\propto R^{-3}$), the three-body recombination rate ($\propto n_e^2 T_e^{-9/2}$) drops below the hydrodynamic expansion rate $\tau_{\rm exp}^{-1} \sim \dot{R}/R$. Each Gaussian mass shell freezes at a distinct epoch; integrating over all shells yields the asymptotic **frozen charge** $Q_{\rm frozen}$ (`expansion.Q_final`), which is the quantity measured by Retarding Potential Analysers (RPAs).

The **collisional → collisionless transition** is recorded when the electron–ion collision mean free path equals the plume scale (equivalently $\nu_{ei}\tau_{\rm exp} = 1$).

### 3.3 Geomagnetic Diamagnetic Cavity (`magnetic.py`)

When an ambient magnetic field $B_0 > 0$ is present (e.g., $30\;\mu\text{T}$ in LEO), the expanding conducting plume excludes magnetic flux and decelerates against magnetic pressure $B_0^2/(2\mu_0)$. `simulate_diamagnetic_cavity` integrates the energy-conserving Raizer (1963) spherical cavity equation:

$$M_{\rm eff} R \ddot{R} + \frac{3}{2} M_{\rm eff} \dot{R}^2 = 4\pi R^2 \left(P_{\rm pl} - \frac{B_0^2}{2\mu_0}\right)$$

which halts at the magnetic stopping radius $R_B = \bigl(3 \mu_0 E_{\rm kin} / (2\pi B_0^2)\bigr)^{1/3}$ on the Alfvén/turnaround timescale $\tau_B \sim R_B / v_{\rm exp}$. Computing Spitzer conductivity $\sigma$ and magnetic Reynolds number $\mathrm{Re}_m = \mu_0 \sigma R v$ bounds interior flux exclusion to $|\Delta B| \le B_0$ and evaluates exact Jackson §9.3 magnetic-dipole near, induction, and radiation fields ($\propto 1/r^3, 1/r^2, 1/r$) at the sensor.

---

## 4. Stage 3: Electromagnetic Pulse Radiation

### 4.1 Charge-Separation Dipole & Closures

Because electrons outrun heavier ions during collisionless expansion, a transient axial charge separation $\delta(t)$ develops across the plume, producing an electric dipole moment $p(t) = Q_{\rm eff}(t)\,\delta(t)$. In the reduced model, the kinetic charge-separation length cannot be derived without PIC and is parameterised as:

$$\delta = \xi \lambda_D$$

The closures (`emp.py`):

| Closure | Effective $\xi$ | Physical Basis |
| :--- | :---: | :--- |
| `"debye"` | $\xi = 1$ (default) | Conservative lower bound: single-Debye-length ambipolar sheath |
| `"calibrated"` | $\xi = 30$ | Fixed value; its calibration is withdrawn because it was fitted at the wrong projectile mass |
| `"fletcher"` | $\xi \sim \sqrt{m_i/m_e}$ (capped at plume scale) | Aggressive upper bound: Fletcher & Close (2017) thermal-drift scaling |

The two bounds differ by $v_{\rm bulk}/c_s$, typically two to three decades. This and the late electron temperature are the dominant uncertainties in the reduced chain (see [Validation & Uncertainty](validation.md#3-stage-3-emp-closure-uncertainty)).

### 4.2 Exact Near/Induction/Far-Field Dipole Spectrum

For each radiating shell/epoch, the exact frequency-domain electric and magnetic dipole fields at distance $r$ and polar angle $\theta$ (Jackson §9.2) retain all $1/r^3$, $1/r^2$, and $1/r$ terms:

$$\mathbf{E}(\omega) = \frac{1}{4\pi\varepsilon_0} e^{ikr}\left[\frac{k^2}{r}(\hat{\mathbf{r}}\times\mathbf{p})\times\hat{\mathbf{r}} + \left(\frac{1}{r^3} - \frac{ik}{r^2}\right)\bigl(3\hat{\mathbf{r}}(\hat{\mathbf{r}}\cdot\mathbf{p}) - \mathbf{p}\bigr)\right]$$

$$\mathbf{B}(\omega) = \frac{\mu_0}{4\pi} e^{ikr}\left(\frac{k^2}{r} + \frac{ik}{r^2}\right)(\hat{\mathbf{r}}\times\mathbf{p})$$

Optional physical refinements:
- **`ground_plane=True`:** Applies the exact $2\times$ conducting target-panel image dipole enhancement.
- **`apply_plasma_cutoff=True`:** Applies WKB transmission attenuation (`propagation.py`) where $\omega < \omega_{pe}(r)$.

Narrowband antenna responses (`emission_at_frequency`) evaluate emission at the resonant epoch where the local shell plasma frequency matches the receiver band ($\omega_{pe} = 2\pi f$) and radiation can escape without evanescent cutoff.

### 4.3 The Open Frequency Discrepancy

At the collisional → collisionless transition, peak density $n_e \sim 10^{25}\text{–}10^{26}\;\text{m}^{-3}$ corresponds to $f_{pe} \sim 10^{14}\;\text{Hz}$, whereas ground tests and spacecraft detect RF bursts in the MHz–GHz band (Close et al. 2013; Fletcher & Close 2017). The resonant-shell model maps late-time dilute shells ($n_e \sim 10^{15}\text{–}10^{16}\;\text{m}^{-3}$) onto MHz–GHz receivers, but predicting the absolute broadband spectral peak from first principles remains an open problem shared with full PIC simulations.

---

## 5. Stage 4: Spacecraft Charging, Shielding & Circuit Coupling

### 5.1 Implicit Surface Charging & Breakdown / ESD Risk (`coupling.py`)

A dielectric or isolated spacecraft surface at standoff distance $d$ collects electron and ion thermal plus ram currents from the passing plume, including exact $(\bar{Z}, v_{\rm ram})$ current balance and positive-potential ion retardation:

$$C_A \frac{d\phi}{dt} = J_i(\phi; \bar{Z}, v_{\rm ram}) - J_e(\phi)$$

`simulate_charging` integrates this stiff ODE with an unconditionally stable implicit backward-Euler solver matching `floating_potential()` ($J_{\rm net}(\phi_f) = 0$) identically. An optional `initial_potential` models pre-charged spacecraft dielectrics (e.g., eclipse charging in GEO).

Impact-triggered ESD risk is flagged only when the plume actually bridges the dielectric standoff at sheath-conducting density ($n_{\rm surf} \ge 10^{10}\;\text{m}^{-3}$) and drives a positive breakdown overvoltage ($\Delta V > 0$), after which $Q_{\rm surface} = C_A V_{\rm dielectric}$ is updated consistently and peak discharge current and released capacitive energy are reported.

### 5.2 Electromagnetic Shielding & Induced Circuit Voltages

`couple_to_structure` computes coupled voltages from both the Stage-3 RF EMP and (when `B0 > 0`) the low-frequency geomagnetic diamagnetic cavity:

- **Exact spectral Faraday induction:** $V_{\rm loop}(\omega) = -i\omega A_{\rm loop} B(\omega)$ using the exact complex `B_spec` (eliminating finite-difference attenuation and near-field $B = E/c$ errors).
- **Monopole harness pickup:** Spectral `monopole_effective_height` unified smoothly across $L_{\rm ap} \to 0^+$.
- **Enclosure shielding:** Combines frequency-dependent Bethe slot-aperture leakage (`aperture_length`) with metallic wall skin-depth attenuation ($20\log_{10}\cosh(d/\delta)$) for low-frequency cavity fields.
- **Instantaneous Poynting flux & broadband power:** $S_{\rm peak} = \max(|E B|/\mu_0)$, integrated pulse fluence, and broadband $A_{\rm eff}(f)$ spectral received power.

---

## 6. Known Physics Gaps

The following nine limitations are deliberately documented rather than hidden behind fitted fudge factors:

1. **High-velocity EOS extrapolation (linear mode):** Linear $U_s$–$u_p$ over-compresses above ~30 km/s; mitigated by `eos_model="tillotson"` or `TabularEOS`.
2. **Pressure ionisation during compression:** Release-state Saha omits dense-state LMD pressure ionisation during compression (causes the W → Al threshold offset vs ALEGRA; testable via M2C).
3. **No self-consistent kinetic charge separation in Stage 3:** Reduced Stage 3 parameterises $\delta = \xi\lambda_D$ (two to three decades between closures); to be resolved by PIConGPU / WarpX.
4. **Uncoupled MHD and cratering:** Reduced Stage 2 decouples the Raizer cavity from crater formation (and Idefix/OpenMHD initialise post-crater plumes); valid while crater $\beta \gg 1$.
5. **Axisymmetric oblique approximation:** Reduced Stage 1 projects $v_n = v_0\cos\theta$, omitting downrange ejecta asymmetry; resolved by 3D M2C.
6. **Optically thin radiation:** Valid for $\mu\text{m}$ micrometeoroids; fails for mm-scale impactors where radiative transfer traps photons.
7. **Unresolved broadband RF frequency peak:** Shared with published PIC models (§4.3).
8. **Single-component uniform mixing in reduced Stage 1:** Projectile and target vapours are uniformly mixed; spatial segregation requires M2C.
9. **No ambient chamber-gas ionisation in reduced Stage 1:** Omitted by design for orbital vacuum; testable in M2C with `ambient="ar"`.

---

## References

- Ahrens, T. J. & O'Keefe, J. D. (1972). *The Moon* **4**, 214–249.
- Anisimov, S. I., Bäuerle, D. & Luk'yanchuk, B. S. (1993). *Phys. Rev. B* **48**, 12076.
- Close, S., Colestock, P., Cox, L., Kelley, M. & Lee, N. (2010). *J. Geophys. Res.* **115**, A12328.
- Close, S., Mann, I., Loveland, R., et al. (2013). *Phys. Plasmas* **20**, 092102.
- Ebeling, W., Kraeft, W. D. & Kremp, D. (1976). *Theory of Bound States and Ionization Equilibrium in Plasmas and Solids*.
- Fletcher, A. C., Close, S. & Mathias, D. (2015). *Phys. Plasmas* **22**, 093504.
- Fletcher, A. C. & Close, S. (2017). *Phys. Plasmas* **24**, 053102.
- Fletcher, A. C. (2021). *Characterizing Electromagnetic Pulses from Hypervelocity Impact Plasmas*, NRL/MR/6757-20-10,138.
- Fraile, A., Dwivedi, S., Bonny, G. & Polcar, T. (2022). *Nucl. Fusion* **62**, 026034.
- Gericke, D. O., Murillo, M. S. & Schlanges, M. (2002). *Phys. Rev. E* **65**, 036418.
- Islam, M. R., Zhao, X., Wang, K., et al. (2023). Plasma formation in ambient fluid from hypervelocity impacts.
- Jackson, J. D. (1999). *Classical Electrodynamics*, 3rd ed., §§9.2–9.3.
- Jean, B. & Rollins, T. L. (1970). *AIAA J.* **8**, 1742–1748.
- Marsh, S. P. (1980). *LASL Shock Hugoniot Data*, Univ. of California Press.
- Melosh, H. J. (1989). *Impact Cratering: A Geologic Process*, Oxford Univ. Press.
- Pierazzo, E., et al. (2008). *Meteorit. Planet. Sci.* **43**, 1917–1938.
- Raizer, Yu. P. (1963). *Zh. Prikl. Mekh. Tekh. Fiz.* **6**, 19.
- Vinet, P., Rose, J. H., Ferrante, J. & Smith, J. R. (1989). *J. Phys.: Condens. Matter* **1**, 1941.
- Zel'dovich, Ya. B. & Raizer, Yu. P. (2002). *Physics of Shock Waves and High-Temperature Hydrodynamic Phenomena*.
- Zhao, X., Ma, W., Islam, M. R., Narkhede, S. & Wang, K. (2026). *Comput. Phys. Commun.* (M2C).
