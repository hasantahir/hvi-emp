"""Ionisation: multi-stage Saha equilibrium, energy partition, freeze-out.

Physics
-------
1.  **Saha ladder.**  For successive charge states j -> j+1 with ionisation
    potential chi_j and ground-state degeneracies g_j,

        n_{j+1} n_e / n_j = 2 (g_{j+1}/g_j) (2 pi m_e k T / h^2)^{3/2}
                            exp(-(chi_j - dchi_j)/kT)

    Charge conservation n_e = n_h * sum_j j f_j closes the system; it is
    solved by a bracketed root-find on n_e.

2.  **Continuum lowering.**  At the near-solid densities reached immediately
    behind the shock the isolated-atom potentials are strongly depressed.  We
    use the Debye-Hueckel form with an ion-sphere floor (Stewart-Pyatt-like
    interpolation),

        dchi_j = (j+1) e^2 / (4 pi eps0 * max(lambda_D, R_ion))

    This is the mechanism Fletcher (2021) calls "pressure ionisation" and is
    what pushes the plasma to full ionisation above ~15-20 km/s.

3.  **Energy partition.**  Given the residual (post-release) specific internal
    energy E_res, temperature follows from

        E_res * m_atom = E_cohesive + sum_j f_j sum_{k<j} chi_k
                         + (3/2) k T (1 + Zbar)

    i.e. sublimation + ionisation + translational energy of heavies and
    electrons.  Solved by brentq on T.

4.  **Freeze-out.**  As the plume expands, three-body recombination
    (alpha3 ~ 8.75e-39 Te[eV]^-4.5 m^6/s) and radiative recombination
    (alpha_rr ~ 2.7e-19 Z^2 Te[eV]^-0.75 m^3/s) compete with the expansion
    time.  When tau_rec > tau_exp the charge state freezes, which is why
    impact plasmas retain a high ionisation fraction far from the crater.

References
----------
Zel'dovich & Raizer (2002), Ch. III.
NRL Plasma Formulary (2019), pp. 54-55 (rate coefficients).
Stewart & Pyatt, ApJ 144, 1203 (1966) (continuum lowering).
Crawford, Procedia Eng. 103, 89 (2015) (Saha in a shock-physics code).
Fletcher, Close & Mathias, Phys. Plasmas 22, 093504 (2015) (ionisation
threshold 15-20 km/s).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .constants import (E_CHARGE, EPS_0, EV, HBAR, K_B, M_ELECTRON,
                        SAHA_PREFACTOR)
from .materials import Material
from .parallel import parallel_map


# ---------------------------------------------------------------------------
# Continuum lowering
# ---------------------------------------------------------------------------

def continuum_lowering(n_e: float, n_h: float, T: float, j: int,
                       model: str = "ebeling_pade") -> float:
    """Depression of the (j -> j+1) ionisation potential [J].

    Parameters
    ----------
    n_e, n_h : float
        Free-electron and heavy-particle number densities [m^-3].
    T : float
        Temperature [K].
    j : int
        Lower charge-state index (0 for neutral -> 1+, 1 for 1+ -> 2+, ...).
    model : {"ebeling_pade", "stewart_pyatt", "debye_floor"}
        * ``"ebeling_pade"`` (default): thermodynamically stable Pade
          interpolation between the exact Debye-Hueckel limit (dilute,
          Gamma << 1), the Ion-Sphere limit (dense warm plasma, R_ws), and
          a classical Landau-length cutoff ``0.25 * b_cl`` preventing
          unphysical low-T classical collapse:

              dchi_j = (j+1) e^2 / (4 pi eps0 (lambda_D + R_ws + 0.25 b_cl))

          By AM-GM, ``d(dchi/kT)/d(ln n_e) <= 1/2 < 1`` everywhere in (n, T),
          which guarantees a unique, C-infinity-smooth Saha root and removes
          the artificial cold-dense pressure-ionisation jump.
        * ``"stewart_pyatt"``: Stewart & Pyatt (1966) smooth Debye/ion-sphere
          interpolation.
        * ``"debye_floor"``: legacy ``max(lambda_D, R_ws)`` form (retains the
          cold-dense discontinuity; kept for A/B comparison).
    """
    if n_e <= 0.0 or T <= 0.0:
        return 0.0
    kT = K_B * T
    Z_c = j + 1.0
    lam_D = np.sqrt(EPS_0 * kT / (n_e * E_CHARGE**2))
    R_ws = (3.0 / (4.0 * np.pi * max(n_h, 1.0))) ** (1.0 / 3.0)

    if model == "ebeling_pade":
        b_cl = Z_c * E_CHARGE**2 / (4.0 * np.pi * EPS_0 * kT)
        return float(Z_c * E_CHARGE**2
                     / (4.0 * np.pi * EPS_0 * (lam_D + R_ws + 0.25 * b_cl)))
    if model == "stewart_pyatt":
        z_star = max(n_e / max(n_h, 1.0), 1.0)
        lam_tot = lam_D / np.sqrt(z_star + 1.0)
        a_j = (3.0 * Z_c / (4.0 * np.pi * n_e)) ** (1.0 / 3.0)
        x = a_j / lam_tot
        if x > 1e4:
            dchi_kT = (x * x) / (2.0 * (z_star + 1.0))
        else:
            dchi_kT = ((x**3 + 1.0) ** (2.0 / 3.0) - 1.0) / (2.0 * (z_star + 1.0))
        return float(dchi_kT * kT)
    if model == "debye_floor":
        R = max(lam_D, R_ws)
        return float(Z_c * E_CHARGE**2 / (4.0 * np.pi * EPS_0 * R))
    raise ValueError(
        f"unknown continuum-lowering model {model!r}; expected "
        "'ebeling_pade', 'stewart_pyatt', or 'debye_floor'")


# ---------------------------------------------------------------------------
# Saha ladder
# ---------------------------------------------------------------------------

@dataclass
class IonisationState:
    """Equilibrium composition of a single- or multi-species plasma."""
    T: float                 # K
    n_h: float               # m^-3, heavy particles (atoms + ions)
    n_e: float               # m^-3, free electrons
    Zbar: float              # mean charge
    fractions: np.ndarray    # f_0 ... f_Jmax, sum = 1
    E_ionisation: float      # J per heavy particle stored in ionisation

    @property
    def T_eV(self) -> float:
        return self.T * K_B / EV

    @property
    def alpha(self) -> float:
        """Ionisation fraction 1 - f_0 (fraction of heavies that are ions)."""
        return float(1.0 - self.fractions[0])


_E2_4PI_EPS0 = E_CHARGE**2 / (4.0 * np.pi * EPS_0)


def _dchi_vec(n_e: float, n_h: float, T: float, n_stage: int,
              cl_model: str, R_ws: float, kT: float) -> list[float]:
    """Continuum lowering [J] for j = 0 .. n_stage-1 at given n_e."""
    if n_e <= 0.0 or T <= 0.0:
        return [0.0] * n_stage
    lam_D = (EPS_0 * kT / (n_e * E_CHARGE**2)) ** 0.5
    if cl_model == "ebeling_pade":
        b_cl1 = _E2_4PI_EPS0 / kT
        base = lam_D + R_ws
        return [((j + 1.0) * _E2_4PI_EPS0) / (base + 0.25 * (j + 1.0) * b_cl1)
                for j in range(n_stage)]
    if cl_model == "stewart_pyatt":
        z_star = max(n_e / max(n_h, 1.0), 1.0)
        lam_tot = lam_D / (z_star + 1.0) ** 0.5
        a0 = (3.0 / (4.0 * np.pi * n_e)) ** (1.0 / 3.0)
        denom = 2.0 * (z_star + 1.0)
        out = []
        for j in range(n_stage):
            x = a0 * ((j + 1.0) ** (1.0 / 3.0)) / lam_tot
            if x > 1e4:
                dchi_kT = (x * x) / denom
            else:
                dchi_kT = ((x**3 + 1.0) ** (2.0 / 3.0) - 1.0) / denom
            out.append(dchi_kT * kT)
        return out
    if cl_model == "debye_floor":
        R = lam_D if lam_D > R_ws else R_ws
        c = _E2_4PI_EPS0 / R
        return [(j + 1.0) * c for j in range(n_stage)]
    raise ValueError(
        f"unknown continuum-lowering model {cl_model!r}; expected "
        "'ebeling_pade', 'stewart_pyatt', or 'debye_floor'")


def _prep_species(mat: Material, T: float):
    """Precompute T-only constants for one species' Saha ladder."""
    import math
    n_stage = len(mat.E_ion)
    E_ion = tuple(float(x) for x in mat.E_ion)
    log_lam3 = math.log(2.0 * SAHA_PREFACTOR * (T ** 1.5))
    log_pref = tuple(log_lam3 + math.log(float(mat.g_ion[j + 1]) / float(mat.g_ion[j]))
                     for j in range(n_stage))
    return n_stage, E_ion, log_pref


def _species_comp_fast(n_stage: int, E_ion: tuple[float, ...],
                       log_pref: tuple[float, ...],
                       inv_kT: float, log_ne: float,
                       dchi: list[float]) -> tuple[list[float], float]:
    """Fast scalar Saha ladder evaluation matching `_composition` to ~1e-15."""
    import math
    # Build log_f[0..n_stage] relative to log_f[0] = 0
    log_f = [0.0] * (n_stage + 1)
    acc = 0.0
    max_lf = 0.0
    for j in range(n_stage):
        chi = E_ion[j] - dchi[j]
        if chi < 0.0:
            chi = 0.0
        expo = -chi * inv_kT
        if expo < -700.0:
            expo = -700.0
        elif expo > 700.0:
            expo = 700.0
        # match np.log(np.maximum(S, 1e-300)) - np.log(ne_safe)
        log_S = log_pref[j] + expo
        if log_S < -690.7755278982137:      # ln(1e-300)
            log_S = -690.7755278982137
        acc += log_S - log_ne
        log_f[j + 1] = acc
        if acc > max_lf:
            max_lf = acc
    f = [0.0] * (n_stage + 1)
    s = 0.0
    for j in range(n_stage + 1):
        v = log_f[j] - max_lf
        fv = 0.0 if v < -700.0 else math.exp(v)
        f[j] = fv
        s += fv
    inv_s = 1.0 / s
    zb = 0.0
    for j in range(n_stage + 1):
        fj = f[j] * inv_s
        f[j] = fj
        zb += j * fj
    return f, zb


def _saha_factors(mat: Material, T: float, n_e: float, n_h: float,
                  cl_model: str = "ebeling_pade") -> np.ndarray:
    """S_j(T) = 2 (g_{j+1}/g_j) (2 pi m_e k T/h^2)^{3/2} exp(-chi_eff/kT)."""
    kT = K_B * T
    lam3 = SAHA_PREFACTOR * T**1.5          # (2 pi m_e k T / h^2)^{3/2}
    n_stage = len(mat.E_ion)
    R_ws = (3.0 / (4.0 * np.pi * max(n_h, 1.0))) ** (1.0 / 3.0)
    dchi = _dchi_vec(n_e, n_h, T, n_stage, cl_model, R_ws, kT)
    S = np.zeros(n_stage)
    for j in range(n_stage):
        chi = mat.E_ion[j] - dchi[j]
        chi = max(chi, 0.0)                  # fully pressure-ionised
        g_ratio = mat.g_ion[j + 1] / mat.g_ion[j]
        expo = -chi / kT
        # guard against overflow; exp(700) is the double limit
        S[j] = 2.0 * g_ratio * lam3 * np.exp(np.clip(expo, -700.0, 700.0))
    return S


def _composition(mat: Material, T: float, n_e: float, n_h: float,
                 cl_model: str = "ebeling_pade") -> tuple[np.ndarray, float]:
    """Charge-state fractions and Zbar for a *trial* n_e."""
    import math
    kT = K_B * T
    R_ws = (3.0 / (4.0 * np.pi * max(n_h, 1.0))) ** (1.0 / 3.0)
    n_stage, E_ion, log_pref = _prep_species(mat, T)
    ne_safe = max(n_e, 1e-30)
    dchi = _dchi_vec(n_e, n_h, T, n_stage, cl_model, R_ws, kT)
    f_list, Zbar = _species_comp_fast(
        n_stage, E_ion, log_pref, 1.0 / kT, math.log(ne_safe), dchi)
    return np.asarray(f_list, dtype=float), Zbar


def saha_solve_mixture(species: list[tuple[Material, float]],
                       T: float, n_h: float,
                       cl_model: str = "ebeling_pade") -> IonisationState:
    """True multi-species Saha equilibrium sharing one electron reservoir.

    Each species ``(mat_s, x_s)`` (number fraction ``x_s``, normalised to sum
    to 1) evaluates its own ionisation ladder ``E_ion, g_ion`` against the
    common free-electron density ``n_e``, closing charge neutrality via

        n_e = n_h * sum_s x_s * Zbar_s(n_e, T).

    Unlike averaging ionisation potentials into a single synthetic ladder,
    this preserves low-IP species (e.g. Al at 5.99 eV in a W+Al plume)
    ionising preferentially before high-IP species (W at 7.86 eV).
    """
    import math
    if not species:
        raise ValueError("species must be non-empty")
    xs = [max(float(x), 0.0) for _, x in species]
    tot_x = sum(xs)
    if tot_x <= 0.0:
        raise ValueError("species number fractions must sum to a positive value")
    active = [(m, x / tot_x) for (m, _), x in zip(species, xs) if x > 0.0]
    max_stage = max(len(m.E_ion) for m, _ in active)

    if T <= 0 or n_h <= 0:
        z = np.zeros(max_stage + 1)
        z[0] = 1.0
        return IonisationState(T, n_h, 0.0, 0.0, z, 0.0)

    kT = K_B * T
    inv_kT = 1.0 / kT
    R_ws = (3.0 / (4.0 * math.pi * max(n_h, 1.0))) ** (1.0 / 3.0)
    prepped = [(_prep_species(m, T), x, m) for m, x in active]
    Zmax = sum(x * p[0] for p, x, _ in prepped)
    log_ne_min = math.log(1e-30)

    def mix_zbar(log_ne):
        ne = math.exp(log_ne)
        dchi = _dchi_vec(ne, n_h, T, max_stage, cl_model, R_ws, kT)
        lne = log_ne if log_ne > log_ne_min else log_ne_min
        zb_tot = 0.0
        for (ns, eion, lpref), x, _ in prepped:
            _, zb = _species_comp_fast(ns, eion, lpref, inv_kT, lne, dchi)
            zb_tot += x * zb
        return zb_tot

    def residual(log_ne):
        zb = mix_zbar(log_ne)
        return log_ne - math.log(max(zb * n_h, 1e-30))

    lo, hi = math.log(1e-12 * n_h), math.log(max(Zmax, 1.0) * n_h)
    try:
        f_lo, f_hi = residual(lo), residual(hi)
        if f_lo * f_hi > 0:
            log_ne = lo if abs(f_lo) < abs(f_hi) else hi
        else:
            log_ne = brentq(residual, lo, hi, xtol=1e-10, rtol=1e-12,
                            maxiter=300)
    except (ValueError, FloatingPointError):
        log_ne = lo

    n_e = math.exp(log_ne)
    dchi = _dchi_vec(n_e, n_h, T, max_stage, cl_model, R_ws, kT)
    lne = log_ne if log_ne > log_ne_min else log_ne_min
    f_tot = np.zeros(max_stage + 1)
    Zbar_tot = 0.0
    E_ion_tot = 0.0
    for (ns, eion, lpref), x, m in prepped:
        fs, zs = _species_comp_fast(ns, eion, lpref, inv_kT, lne, dchi)
        for j in range(ns + 1):
            f_tot[j] += x * fs[j]
        Zbar_tot += x * zs
        cum = 0.0
        e_s = 0.0
        for j in range(ns):
            cum += eion[j]
            e_s += fs[j + 1] * cum
        E_ion_tot += x * e_s

    n_e = Zbar_tot * n_h
    return IonisationState(T, n_h, n_e, Zbar_tot, f_tot, E_ion_tot)


def saha_solve(mat: Material, T: float, n_h: float,
               cl_model: str = "ebeling_pade") -> IonisationState:
    """Solve the coupled Saha + charge-neutrality system.

    When ``mat`` was constructed by ``materials.mix_materials`` (i.e.
    ``mat.mix_of`` is set), automatically dispatches to true two-species
    Saha equilibrium (``saha_solve_mixture``) so each element uses its own
    ionisation ladder sharing one electron reservoir.

    Parameters
    ----------
    mat : Material
    T : float
        Temperature [K].
    n_h : float
        Heavy-particle number density [m^-3].
    cl_model : str
        Continuum-lowering model passed to `continuum_lowering`.
    """
    import math
    if getattr(mat, "mix_of", None) is not None:
        from .materials import get_material
        name_a, name_b, w_a = mat.mix_of
        w_a = float(np.clip(w_a, 0.0, 1.0))
        w_b = 1.0 - w_a
        try:
            mat_a, mat_b = get_material(name_a), get_material(name_b)
            na = w_a / mat_a.m_atom
            nb = w_b / mat_b.m_atom
            if na + nb > 0.0:
                return saha_solve_mixture(
                    [(mat_a, na / (na + nb)), (mat_b, nb / (na + nb))],
                    T, n_h, cl_model=cl_model)
        except KeyError:
            pass

    if T <= 0 or n_h <= 0:
        z = np.zeros(len(mat.E_ion) + 1)
        z[0] = 1.0
        return IonisationState(T, n_h, 0.0, 0.0, z, 0.0)

    kT = K_B * T
    inv_kT = 1.0 / kT
    R_ws = (3.0 / (4.0 * math.pi * max(n_h, 1.0))) ** (1.0 / 3.0)
    n_stage, E_ion, log_pref = _prep_species(mat, T)
    log_ne_min = math.log(1e-30)

    def residual(log_ne):
        ne = math.exp(log_ne)
        dchi = _dchi_vec(ne, n_h, T, n_stage, cl_model, R_ws, kT)
        lne = log_ne if log_ne > log_ne_min else log_ne_min
        _, Zbar = _species_comp_fast(n_stage, E_ion, log_pref, inv_kT, lne, dchi)
        return log_ne - math.log(max(Zbar * n_h, 1e-30))

    lo, hi = math.log(1e-12 * n_h), math.log(n_stage * n_h)
    try:
        f_lo, f_hi = residual(lo), residual(hi)
        if f_lo * f_hi > 0:
            log_ne = lo if abs(f_lo) < abs(f_hi) else hi
        else:
            log_ne = brentq(residual, lo, hi, xtol=1e-10, rtol=1e-12,
                            maxiter=300)
    except (ValueError, FloatingPointError):
        log_ne = lo

    n_e = math.exp(log_ne)
    dchi = _dchi_vec(n_e, n_h, T, n_stage, cl_model, R_ws, kT)
    lne = log_ne if log_ne > log_ne_min else log_ne_min
    f_list, Zbar = _species_comp_fast(n_stage, E_ion, log_pref, inv_kT, lne, dchi)
    n_e = Zbar * n_h

    cum = 0.0
    E_ion_stored = 0.0
    for j in range(n_stage):
        cum += E_ion[j]
        E_ion_stored += f_list[j + 1] * cum
    return IonisationState(T, n_h, n_e, Zbar, np.asarray(f_list, dtype=float),
                           E_ion_stored)


# ---------------------------------------------------------------------------
# Energy partition: E_residual -> (T, Zbar)
# ---------------------------------------------------------------------------

def partition_energy(mat: Material, E_specific: float, rho: float,
                     T_lo: float = 300.0, T_hi: float = 5.0e6
                     ) -> IonisationState:
    """Find the equilibrium (T, Zbar) consistent with a given specific energy.

    Parameters
    ----------
    mat : Material
    E_specific : float
        Residual specific internal energy after release [J/kg].
    rho : float
        Mass density of the expanding vapour/plasma [kg/m^3].  Sets n_h.

    Notes
    -----
    Energy sinks, per heavy particle:
      * cohesive energy (solid -> free neutral atoms),
      * ionisation energy of the equilibrium composition,
      * translational energy 3/2 kT of heavies *and* electrons.
    Radiative losses and electronic excitation are neglected; both are small
    for the ~microsecond, optically-thin conditions of interest but see
    docs/physics/theory.md Sec. 2.4 for the validity bound.
    """
    n_h = rho / mat.m_atom
    E_per_atom = E_specific * mat.m_atom

    def f(T):
        st = saha_solve(mat, T, n_h)
        used = (mat.E_cohesive + st.E_ionisation
                + 1.5 * K_B * T * (1.0 + st.Zbar))
        return used - E_per_atom

    if f(T_lo) > 0:
        # Not even enough energy to sublimate: no plasma.
        z = np.zeros(len(mat.E_ion) + 1)
        z[0] = 1.0
        return IonisationState(T_lo, n_h, 0.0, 0.0, z, 0.0)
    if f(T_hi) < 0:
        T_hi *= 20.0
        if f(T_hi) < 0:
            return saha_solve(mat, T_hi, n_h)

    T = float(brentq(f, T_lo, T_hi, xtol=1e-3, rtol=1e-10, maxiter=300))
    return saha_solve(mat, T, n_h)


# ---------------------------------------------------------------------------
# Recombination and freeze-out
# ---------------------------------------------------------------------------

def alpha_three_body(T_eV: float) -> float:
    """Three-body recombination rate coefficient [m^6/s].

    NRL Plasma Formulary: 8.75e-27 * Te[eV]^-4.5 cm^6/s.
    """
    return 8.75e-39 * max(T_eV, 1e-3) ** -4.5


def alpha_radiative(T_eV: float, Z: float = 1.0) -> float:
    """Radiative recombination rate coefficient [m^3/s].

    NRL Plasma Formulary: 2.7e-13 * Z^2 * Te[eV]^-0.75 cm^3/s.
    """
    return 2.7e-19 * Z**2 * max(T_eV, 1e-3) ** -0.75


def recombination_time(n_e: float, T_eV: float, Z: float = 1.0) -> float:
    """Combined recombination time [s]: (alpha3 n_e^2 + alpha_rr n_e)^-1."""
    if n_e <= 0:
        return np.inf
    rate = alpha_three_body(T_eV) * n_e**2 + alpha_radiative(T_eV, Z) * n_e
    return 1.0 / rate if rate > 0 else np.inf


def coulomb_log(n_e: float, T_eV: float, Z: float = 1.0,
                model: str = "gms") -> float:
    """Electron-ion Coulomb logarithm.

    Parameters
    ----------
    model : {"gms", "nrl"}
        * ``"gms"`` (default): Gericke-Murillo-Schlanges (Phys. Rev. E 65,
          036418, 2002) smooth effective Coulomb logarithm

              ln Lambda = 0.5 * ln(1 + b_max^2 / b_min^2),
              b_max = sqrt(lambda_D^2 + a_i^2),
              b_min = sqrt(b_cl^2 + lambda_dB^2),

          which agrees with the NRL formulary in the weakly-coupled limit
          (Gamma << 1) and stays smooth and strictly positive in the
          strongly-coupled early plume (Gamma >= 1) without an ad-hoc floor.
        * ``"nrl"``: NRL Plasma Formulary (2019) branches floored at 2.0.
    """
    if n_e <= 0 or T_eV <= 0:
        return 2.0
    Z_eff = max(float(Z), 1.0)
    if model == "gms":
        kT = T_eV * EV
        n_i = n_e / Z_eff
        lam_D = np.sqrt(EPS_0 * kT / (n_e * E_CHARGE**2))
        a_i = (3.0 / (4.0 * np.pi * n_i)) ** (1.0 / 3.0)
        b_max2 = lam_D**2 + a_i**2
        b_cl = Z_eff * E_CHARGE**2 / (4.0 * np.pi * EPS_0 * 3.0 * kT)
        lam_db = HBAR / np.sqrt(2.0 * M_ELECTRON * kT)
        b_min2 = b_cl**2 + lam_db**2
        return float(0.5 * np.log(1.0 + b_max2 / max(b_min2, 1e-60)))
    if model == "nrl":
        ne_cgs = n_e * 1e-6
        if T_eV < 10.0 * Z_eff**2:
            ll = 23.0 - np.log(np.sqrt(ne_cgs) * Z_eff * T_eV**-1.5)
        else:
            ll = 24.0 - np.log(np.sqrt(ne_cgs) / T_eV)
        return float(max(ll, 2.0))
    raise ValueError(f"unknown coulomb_log model {model!r}; expected 'gms' or 'nrl'")


def collision_frequency_ei(n_e: float, T_eV: float, Z: float = 1.0,
                           cl_model: str = "gms") -> float:
    """Electron-ion Coulomb collision frequency [1/s].

    NRL: nu_ei = 2.91e-6 n_e[cm^-3] Z_eff lnLambda Te[eV]^-3/2  s^-1.
    At fixed T_e it falls as n_e, faster than the plasma frequency
    (~ n_e^1/2), so an expanding plasma whose electrons stay warm becomes
    collisionless -- the trigger for the Close et al. EMP mechanism. If they
    cool adiabatically (T_e ~ n^2/3) nu_ei stays constant instead.
    """
    if n_e <= 0 or T_eV <= 0:
        return 0.0
    Z_eff = max(float(Z), 1.0)
    return (2.91e-12 * n_e * Z_eff * coulomb_log(n_e, T_eV, Z_eff, model=cl_model)
            * max(T_eV, 1e-3) ** -1.5)


def collision_frequency_en(n_h: float, Zbar: float, T_eV: float,
                           sigma_en: float = 1.0e-19) -> float:
    """Electron-neutral momentum-transfer collision frequency [1/s].

    ``nu_en = n_n * sigma_en * v_th,e`` with neutral density
    ``n_n = n_h * clip(1 - Zbar, 0, 1)`` and thermal electron speed
    ``v_th,e = sqrt(8 k T_e / (pi m_e))``. In weakly ionised plumes
    (Zbar << 1) neutrals outnumber ions and ``nu_en`` can exceed ``nu_ei``.
    """
    if n_h <= 0.0 or T_eV <= 0.0 or sigma_en <= 0.0:
        return 0.0
    n_n = n_h * float(np.clip(1.0 - Zbar, 0.0, 1.0))
    if n_n <= 0.0:
        return 0.0
    v_th = np.sqrt(8.0 * T_eV * EV / (np.pi * M_ELECTRON))
    return float(n_n * sigma_en * v_th)


def plasma_frequency(n_e: float) -> float:
    """Electron plasma (angular) frequency [rad/s]."""
    return np.sqrt(max(n_e, 0.0) * E_CHARGE**2 / (EPS_0 * M_ELECTRON))


def debye_length(n_e: float, T_eV: float) -> float:
    """Electron Debye length [m]."""
    if n_e <= 0:
        return np.inf
    return np.sqrt(EPS_0 * T_eV * EV / (n_e * E_CHARGE**2))


def coupling_parameter(n_e: float, T_eV: float) -> float:
    """Plasma coupling parameter Gamma = E_Coulomb / E_thermal.

    Gamma >> 1 is a strongly coupled plasma where the ideal Saha treatment and
    the Coulomb-collision formulary both break down (see docs/physics/theory.md Sec. 2.4).
    """
    if n_e <= 0 or T_eV <= 0:
        return np.inf
    a_ws = (3.0 / (4.0 * np.pi * n_e)) ** (1.0 / 3.0)
    return E_CHARGE**2 / (4.0 * np.pi * EPS_0 * a_ws * T_eV * EV)


__all__ = [
    "IonisationState", "continuum_lowering", "saha_solve",
    "saha_solve_mixture", "partition_energy",
    "alpha_three_body", "alpha_radiative", "recombination_time",
    "coulomb_log", "collision_frequency_ei", "collision_frequency_en",
    "plasma_frequency", "debye_length", "coupling_parameter",
]


# ---------------------------------------------------------------------------
# Tabulated Saha solver (fast inner loop for the expansion ODE)
# ---------------------------------------------------------------------------

def _build_row(arg):
    """One density row of an ionisation table: Zbar and u at every T.

    Module-level and taking a single tuple because `ProcessPoolExecutor`
    dispatches by pickling the callable and its argument -- a closure over
    `self` would fail to pickle, and a method would drag the half-built
    table into the child.
    """
    mat, logn, logT = arg
    n = 10.0 ** logn
    nz = np.empty(len(logT))
    eu = np.empty(len(logT))
    for j, lt in enumerate(logT):
        T = 10.0 ** lt
        st = saha_solve(mat, T, n)
        nz[j] = st.Zbar
        eu[j] = 1.5 * K_B * T * (1.0 + st.Zbar) + st.E_ionisation
    return nz, eu


class IonisationTable:
    """Pre-tabulated Saha solution on a (log n_h, log T) grid.

    Solving the Saha ladder inside an ODE right-hand side costs a nested
    root-find per evaluation and dominates the runtime.  This class tabulates
    ``Zbar(n, T)`` and the internal energy per heavy particle

        u(n, T) = 3/2 k T (1 + Zbar) + E_ion(n, T)

    once, then serves bilinear interpolants.  ``u`` is monotone in T at fixed
    n, so the inverse ``T(n, u)`` is obtained by a bracketed search on the
    tabulated column -- roughly 3 orders of magnitude faster than the direct
    solve, at ~0.5% accuracy on the default grid.
    """

    def __init__(self, mat: Material, n_min: float = 1e14, n_max: float = 1e31,
                 T_min: float = 100.0, T_max: float = 5.0e6,
                 n_pts: int = 64, T_pts: int = 160,
                 workers: int | None = None):
        self.mat = mat
        self.logn = np.log10(np.geomspace(n_min, n_max, n_pts))
        self.logT = np.log10(np.geomspace(T_min, T_max, T_pts))

        # n_pts x T_pts fully independent nonlinear solves -- the framework's
        # dominant one-off cost, and embarrassingly parallel. Rows are the
        # unit of work: one row is ~160 solves, enough to amortise the cost
        # of shipping it to a worker, and there are enough rows to keep a
        # many-core machine busy. Serial below the threshold, because forking
        # a pool costs more than a small table.
        rows = [(mat, ln, self.logT) for ln in self.logn]
        if workers is None:
            workers = 1 if n_pts * T_pts < 4000 else None
        res = parallel_map(_build_row, rows, workers=workers, min_items=8)
        nz = np.array([r[0] for r in res])
        eu = np.array([r[1] for r in res])

        self.Zbar_grid = nz
        self.u_grid = eu
        self.log_u_grid = np.log(np.maximum(eu, 1e-300))
        # Precomputed bracket constants. Both axes are geometric in the
        # physical variable, hence uniform in log10, so locating a cell is
        # (x - x0) / dx rather than a binary search.
        self._n_floor = 10.0 ** self.logn[0]
        self._n_span = 1.0 / (self.logn[1] - self.logn[0])
        self._T_span = 1.0 / (self.logT[1] - self.logT[0])
        self._n_cell = n_pts - 2
        self._T_cell = T_pts - 2

    # -- interpolation helpers -------------------------------------------
    def _weights(self, logn: float):
        i = np.clip(np.searchsorted(self.logn, logn) - 1, 0,
                    len(self.logn) - 2)
        w = (logn - self.logn[i]) / (self.logn[i + 1] - self.logn[i])
        return i, float(np.clip(w, 0.0, 1.0))

    @staticmethod
    def _clamp(x, lo, hi):
        """`np.clip` without the overhead.

        `np.clip` goes through `fromnumeric._wrapfunc` and constructs a
        `numpy.finfo` on every call. At 445k calls per expansion that showed
        up as ~1.3 s of pure dispatch on arrays of 24 elements. Composing
        two ufuncs does the same arithmetic with none of the machinery.
        """
        return np.minimum(np.maximum(x, lo), hi)

    def _bracket(self, axis: np.ndarray, x, span: float, n_cell: int):
        """Index of the lower gridpoint and the fractional weight above it.

        Shape-preserving: `x` may be a scalar or any array. Values outside
        the grid clamp to the edge cell with weight 0 or 1 -- nearest-edge
        extrapolation, matching the `np.interp` behaviour this replaced.

        Both grids are geometric in the underlying variable, so they are
        *uniform* in the log coordinate. That makes the bracket index a
        division rather than a binary search, which removes the
        `searchsorted` call as well.
        """
        f = (x - axis[0]) * span                   # span = 1/spacing
        i = self._clamp(f.astype(np.intp) if np.ndim(f) else int(f),
                        0, n_cell)
        return i, self._clamp(f - i, 0.0, 1.0)

    def Zbar(self, n_h, T):
        """Interpolated mean charge state. Bilinear in (log n, log T).

        Accepts any broadcastable combination of scalars and arrays for
        ``n_h`` and ``T``, and returns a scalar only if both inputs are
        scalars.

        Performance
        -----------
        This is the hot path of the whole framework: profiling a single
        two-temperature expansion showed **89% of the runtime inside this
        method**, in a Python loop issuing 5.68 million scalar `np.interp`
        calls. Two things were wrong with it.

        First, it interpolated **every** density row of the grid (64 of
        them) when only the two rows bracketing the requested density are
        ever used -- 32x more work than needed, all of it discarded.

        Second, it did that with a list comprehension, so it paid NumPy's
        per-call dispatch overhead (~1.3 us) 64 times per invocation to do
        an amount of arithmetic that takes nanoseconds.

        The replacement gathers the four bracketing grid corners by fancy
        indexing and blends them. There is no Python-level loop and no
        `np.interp` call, so the cost is a handful of vector operations
        regardless of how many points are requested.

        Correctness note
        ----------------
        The previous vectorised branch collapsed the temperature to
        ``np.min(T)`` and applied that single value to every element. With
        the scalar ``T_e`` the 2T solver passes, that happened to be
        correct; with an array ``T`` it silently evaluated the entire
        result at the coldest temperature present. Temperature is now
        interpolated per element like density.
        """
        scalar = np.ndim(n_h) == 0 and np.ndim(T) == 0
        ln = np.log10(np.maximum(n_h, self._n_floor))
        lt = np.log10(np.maximum(T, 1.0))

        i, wn = self._bracket(self.logn, ln, self._n_span, self._n_cell)
        j, wt = self._bracket(self.logT, lt, self._T_span, self._T_cell)

        # Gathering the four corners broadcasts i against j automatically,
        # so no explicit broadcast of the inputs is needed.
        g = self.Zbar_grid
        z = ((1.0 - wn) * ((1.0 - wt) * g[i, j] + wt * g[i, j + 1])
             + wn * ((1.0 - wt) * g[i + 1, j] + wt * g[i + 1, j + 1]))
        return float(z) if scalar else z

    def u(self, n_h: float, T: float) -> float:
        """Interpolated internal energy per heavy particle [J]."""
        ln = np.log10(max(n_h, 10.0**self.logn[0]))
        T_lo = 10.0**self.logT[0]
        lt = np.clip(np.log10(max(T, T_lo)), self.logT[0], self.logT[-1])
        i, w = self._weights(ln)
        u0 = np.interp(lt, self.logT, self.log_u_grid[i])
        u1 = np.interp(lt, self.logT, self.log_u_grid[i + 1])
        # Neutral monatomic limit below the grid; inverse of `temperature`.
        cold = min(max(T, 0.0) / T_lo, 1.0)
        return float(np.exp((1 - w) * u0 + w * u1) * cold)

    def temperature(self, n_h: float, u_atom: float) -> float:
        """Invert u -> T at fixed density [K].

        Below the coldest tabulated temperature the gas is neutral and
        monatomic, so u = 3/2 k T and T is proportional to u. That limit is
        used directly. Returning the grid edge instead (100 K, the behaviour
        up to v1.0.0) put a floor under the late plume: its pressure stopped
        falling, and the resonant-shell field at 315-916 MHz, which is
        proportional to T_e, was set by the grid rather than by the physics.
        """
        if u_atom <= 0:
            return 0.0
        ln = np.log10(max(n_h, 10.0**self.logn[0]))
        i, w = self._weights(ln)
        col = (1 - w) * self.log_u_grid[i] + w * self.log_u_grid[i + 1]
        lu = np.log(u_atom)
        if lu <= col[0]:
            return float(10.0**self.logT[0] * np.exp(lu - col[0]))
        if lu >= col[-1]:
            return 10.0**self.logT[-1]
        return float(10.0 ** np.interp(lu, col, self.logT))

    def state(self, n_h: float, u_atom: float) -> tuple[float, float]:
        """(T [K], Zbar) from density and internal energy per heavy particle."""
        T = self.temperature(n_h, u_atom)
        return T, self.Zbar(n_h, T)


_TABLE_CACHE: dict[str, "IonisationTable"] = {}

#: Composition spacing of the cached mixture tables. Tables are built lazily,
#: so a single scenario pays for the two that bracket its composition, and a
#: velocity sweep pays for at most 1/COMPOSITION_STEP + 1 of them.
COMPOSITION_STEP = 0.1


class MixtureTable:
    """Ionisation table for a two-component plume, continuous in composition.

    Building one `IonisationTable` costs ~1.5 s, so keying the cache on an
    exact composition would make a velocity sweep unusable -- every speed
    gives a slightly different projectile/target ratio and therefore a fresh
    table.

    The previous answer was to quantise the composition to 10% before building
    the mixture. That was wrong in a way that mattered: it put steps into the
    mean atomic mass, and through it into plume temperature and charge state,
    producing a **non-monotonic T_e as a function of impact speed** -- the
    plume got *colder* as the impact got faster, four times over Fletcher's
    velocity range. Physics should not be quantised to make a cache cheap.

    So: the mixture material is exact, and the *table* is interpolated. Tables
    live on a coarse composition grid and are built on demand; Zbar and the
    energy inversion are smooth in composition, so linear interpolation
    between neighbours 10% apart is accurate to well under a percent while the
    composition enters continuously.
    """

    def __init__(self, mat: Material, step: float = COMPOSITION_STEP, **kw):
        from .materials import get_material, mix_materials

        if mat.mix_of is None:
            raise ValueError("MixtureTable needs a material built by "
                             "mix_materials (mix_of is None)")
        name_a, name_b, w = mat.mix_of
        mat_a, mat_b = get_material(name_a), get_material(name_b)
        w = float(np.clip(w, 0.0, 1.0))

        lo = np.floor(w / step) * step
        hi = min(lo + step, 1.0)
        lo = min(lo, 1.0)
        self.w, self.w_lo, self.w_hi = w, lo, hi
        self.f = 0.0 if hi <= lo else (w - lo) / (hi - lo)

        def grid(wg):
            key = f"__mix__{name_a}|{name_b}|{wg:.6f}"
            if key not in _TABLE_CACHE:
                m = mix_materials(mat_a, wg, mat_b, 1.0 - wg)
                _TABLE_CACHE[key] = IonisationTable(m, **kw)
            return _TABLE_CACHE[key]

        self.lo_table = grid(lo)
        self.hi_table = grid(hi) if hi > lo else self.lo_table

    def _blend(self, a, b):
        return (1.0 - self.f) * a + self.f * b

    def Zbar(self, n_h, T):
        return self._blend(self.lo_table.Zbar(n_h, T),
                           self.hi_table.Zbar(n_h, T))

    def u(self, n_h: float, T: float) -> float:
        return self._blend(self.lo_table.u(n_h, T), self.hi_table.u(n_h, T))

    def temperature(self, n_h: float, u_atom: float) -> float:
        return self._blend(self.lo_table.temperature(n_h, u_atom),
                           self.hi_table.temperature(n_h, u_atom))

    def state(self, n_h: float, u_atom: float) -> tuple:
        T = self.temperature(n_h, u_atom)
        return T, self.Zbar(n_h, T)


def get_table(mat: Material, **kw):
    """Cached ionisation table for a material.

    Returns a `MixtureTable` for two-component plumes so that composition
    enters continuously, and a plain `IonisationTable` for pure materials.
    """
    if getattr(mat, "mix_of", None) is not None:
        return MixtureTable(mat, **kw)
    key = mat.name
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = IonisationTable(mat, **kw)
    return _TABLE_CACHE[key]


__all__ += ["IonisationTable", "MixtureTable", "get_table",
            "COMPOSITION_STEP"]
