"""Shock equation of state: Hugoniot, impedance matching, release, waste heat.

Physics
-------
**Jump conditions.**  Across a steady shock into material at rest (up0 = 0,
P0 ~ 0):

    rho0 Us = rho (Us - up)                (mass)
    P       = rho0 Us up                   (momentum)
    E - E0  = 1/2 P (V0 - V) = 1/2 up^2    (energy)

closed by the empirical linear relation Us = c0 + s up.

**Off-Hugoniot states.**  Mie-Grueneisen referenced to the *cold (0 K) curve*:

    P(V, E) = P_c(V) + (Gamma(V)/V) (E - E_c(V)),    Gamma(V) rho = Gamma0 rho0

The cold curve is the Vinet ("universal binding energy") form calibrated
directly from the shock parameters,

    K0 = rho0 c0^2,     K0' = 4 s - 1,

which has the crucial property that it is valid in *expansion* as well as
compression and saturates at a finite cohesive energy
E_c(inf) = 4 K0 V0 / (K0' - 1)^2.  For aluminium this predicts 1.03e7 J/kg
against a measured sublimation energy of 1.21e7 J/kg -- a 15% check on the
whole construction with no free parameters.  A Hugoniot-referenced
Mie-Grueneisen (the more common textbook choice) is *unusable* here: it puts
P_c = 0 for V > V0 and therefore predicts unbounded adiabatic cooling.

**Waste heat.**  Because Gamma/V = Gamma0/V0 is constant for the assumed
Gamma rho = const scaling, the thermal energy DE = E - E_c obeys, along an
isentrope,

    d(DE)/dV = -P + P_c = -(Gamma0/V0) DE      =>
    DE(V) = DE(V_H) exp[-Gamma0 (V - V_H)/V0]

an exact closed form.  The release is terminated at

    V_end = min(V_zero_pressure, V_spinodal)

where V_spinodal = argmin P_c(V).  Physically: if the release adiabat can
reach P = 0 while still on the condensed branch, it does so and the leftover
DE is the classical waste heat; if the thermal pressure is too large to be
cancelled anywhere on the condensed branch, the material passes the
mechanical stability limit, fragments into vapour, and the remaining thermal
energy is handed to the plume-expansion stage rather than being converted to
further PdV work inside the target.

Validation of the resulting thresholds against Ahrens & O'Keefe is in
`validation.py`; agreement is within ~35-50% on shock pressure, which is the
honest accuracy of a linear-Us-Up + Vinet + constant-Gamma-rho model.

References
----------
Zel'dovich & Raizer, *Physics of Shock Waves...*, Dover (2002), Chs. I, XI.
Melosh, *Impact Cratering: A Geologic Process*, OUP (1989), Chs. 4-5.
Vinet, Ferrante, Rose & Smith, J. Geophys. Res. 92, 9319 (1987).
Ahrens & O'Keefe, The Moon 4, 214 (1972).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .materials import Material


# ---------------------------------------------------------------------------
# Vinet cold curve
# ---------------------------------------------------------------------------

def vinet_params(mat: Material) -> tuple[float, float, float]:
    """(K0 [Pa], K0' [-], eta = 1.5 (K0'-1)) from the linear Us-Up fit."""
    K0 = mat.rho0 * mat.c0**2
    K0p = 4.0 * mat.s - 1.0
    return K0, K0p, 1.5 * (K0p - 1.0)


def cold_pressure(mat: Material, V: float) -> float:
    """Vinet cold-curve pressure [Pa] at specific volume V [m^3/kg]."""
    if V <= 0.0:
        raise ValueError(
            f"{mat.name}: cold curve evaluated at non-positive specific "
            f"volume V = {V:.3e}. This means the Hugoniot has been pushed "
            "past its compression limit -- see "
            "`eos.compression_limit_velocity`.")
    K0, K0p, eta = vinet_params(mat)
    x = (V / mat.V0) ** (1.0 / 3.0)
    return 3.0 * K0 * x**-2 * (1.0 - x) * np.exp(eta * (1.0 - x))


def cold_energy(mat: Material, V: float) -> float:
    """Vinet cold-curve specific internal energy [J/kg], E_c(V0) = 0."""
    if V <= 0.0:
        raise ValueError(
            f"{mat.name}: cold curve evaluated at non-positive specific "
            f"volume V = {V:.3e}. See `eos.compression_limit_velocity`.")
    K0, K0p, eta = vinet_params(mat)
    x = (V / mat.V0) ** (1.0 / 3.0)
    pref = 4.0 * K0 * mat.V0 / (K0p - 1.0) ** 2
    return pref * (1.0 - (1.0 - eta * (1.0 - x)) * np.exp(eta * (1.0 - x)))


def cohesive_energy_vinet(mat: Material) -> float:
    """Asymptotic Vinet binding energy [J/kg] -- a no-free-parameter check
    against the tabulated sublimation energy."""
    K0, K0p, _ = vinet_params(mat)
    return 4.0 * K0 * mat.V0 / (K0p - 1.0) ** 2


@lru_cache(maxsize=64)
def spinodal_volume(mat: Material) -> float:
    """Specific volume [m^3/kg] at the cold-curve tensile minimum.

    Beyond this the condensed phase is mechanically unstable: the material
    cannot support further isentropic expansion as a single condensed phase.
    """
    res = minimize_scalar(lambda V: cold_pressure(mat, V),
                          bounds=(mat.V0 * 1.001, mat.V0 * 6.0),
                          method="bounded",
                          options={"xatol": mat.V0 * 1e-6})
    return float(res.x)


# ---------------------------------------------------------------------------
# Hugoniot
# ---------------------------------------------------------------------------

def compression_limit_velocity(mat: Material) -> float:
    """Particle velocity [m/s] at which the linear Us-Up fit becomes unphysical.

    The compression ratio implied by the jump conditions is
    ``V/V0 = 1 - up/Us`` with ``Us = c0 + s up``.  When ``up = Us`` this gives
    V = 0 -- infinite density -- which happens at

        up_limit = c0 / (1 - s)      for s < 1

    and never for ``s >= 1``.  Most metals have s ~ 1.2-1.6 and are safe, but a
    few (titanium, s = 0.767; beryllium; some alloys) have s < 1 and their
    linear fits break down at accessible impact speeds.  Titanium reaches the
    limit at 22.4 km/s particle velocity, i.e. around 45 km/s impact speed onto
    a light target.

    This is a failure of the *linear fit*, not of the physics: real Hugoniots
    curve and never reach infinite compression.  Above this velocity a tabular
    EOS (SESAME/ANEOS) is mandatory, not merely advisable.

    Returns
    -------
    float
        The limiting particle velocity, or ``inf`` if ``s >= 1``.
    """
    if mat.s >= 1.0:
        return np.inf
    return mat.c0 / (1.0 - mat.s)


def hugoniot_state(mat: Material, up: float, warn: bool = True,
                   eos_model: str = "linear") -> dict:
    """Full shocked state for particle velocity `up` [m/s].

    Parameters
    ----------
    eos_model : {"linear", "tillotson", "auto"}
        * ``"linear"`` (default): empirical linear ``Us = c0 + s * up``.
        * ``"tillotson"``: exact Rankine-Hugoniot on the Tillotson (1962) EOS;
          raises ``KeyError`` if ``mat`` has no registered Tillotson constants.
        * ``"auto"``: use Tillotson when verified constants exist for ``mat``,
          otherwise fall back to ``"linear"``.

    Returns dict with ``up, Us, P, rho, V, E`` in SI (E = specific internal
    energy jump = up^2/2).
    """
    teos = _resolve_tillotson(mat, eos_model)
    if teos is not None:
        return teos.hugoniot_state(up)

    if up <= 0:
        return {"up": 0.0, "Us": mat.c0, "P": 0.0, "rho": mat.rho0,
                "V": mat.V0, "E": 0.0}
    Us = mat.hugoniot_Us(up, warn=warn)
    if Us <= up * (1.0 + 1e-9):
        lim = compression_limit_velocity(mat)
        raise ValueError(
            f"{mat.name}: particle velocity {up/1e3:.2f} km/s reaches or "
            f"exceeds the compression limit of the linear Us-Up fit "
            f"({lim/1e3:.2f} km/s, since s = {mat.s:.3f} < 1). The fit implies "
            "infinite density, which is unphysical. Use a tabular EOS "
            "(SESAME/ANEOS) for this material at this speed.")
    P = mat.rho0 * Us * up
    rho = mat.rho0 * Us / (Us - up)
    return {"up": up, "Us": Us, "P": P, "rho": rho, "V": 1.0 / rho,
            "E": 0.5 * up * up}


def particle_velocity_from_pressure(mat: Material, P: float,
                                    eos_model: str = "linear") -> float:
    """Invert Hugoniot P(up) = P for up [m/s]."""
    teos = _resolve_tillotson(mat, eos_model)
    if teos is not None:
        return teos.particle_velocity_from_pressure(P)
    if P <= 0:
        return 0.0
    a, b = mat.rho0 * mat.s, mat.rho0 * mat.c0
    return float((-b + np.sqrt(b * b + 4.0 * a * P)) / (2.0 * a))


def hugoniot_P_of_V(mat: Material, V: float) -> float:
    """Hugoniot pressure [Pa] at specific volume V (0 in expansion)."""
    eta = 1.0 - V / mat.V0
    if eta <= 0.0:
        return 0.0
    denom = 1.0 - mat.s * eta
    if denom <= 0.0:
        return np.inf
    up = mat.c0 * eta / denom
    return mat.rho0 * (mat.c0 + mat.s * up) * up


# ---------------------------------------------------------------------------
# Impedance matching (planar impact approximation)
# ---------------------------------------------------------------------------

@dataclass
class ImpactState:
    """Result of impedance matching a projectile onto a target."""
    v_impact: float
    up_target: float
    up_projectile: float
    P: float
    target: dict
    projectile: dict

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"ImpactState(v={self.v_impact/1e3:.2f} km/s, "
                f"P={self.P/1e9:.1f} GPa, up_t={self.up_target/1e3:.2f} km/s)")


def impedance_match(projectile: Material, target: Material,
                    v_impact: float, warn: bool = True,
                    eos_model: str = "linear") -> ImpactState:
    """Planar impact approximation for a normal impact.

    For ``eos_model="linear"``, solves the analytic quadratic in target
    particle velocity ``u``:

        (rho0t st - rho0p sp) u^2
        + (rho0t c0t + 2 rho0p sp v + rho0p c0p) u
        - (rho0p sp v^2 + rho0p c0p v) = 0

    For nonlinear EOS models (``"tillotson"`` or ``"auto"`` when either
    material uses Tillotson), solves ``P_target(u) = P_projectile(v - u)``
    directly via bracketed root finding on ``(0, v)``.
    """
    if v_impact <= 0:
        raise ValueError("v_impact must be positive")
    t_proj = _resolve_tillotson(projectile, eos_model)
    t_tgt = _resolve_tillotson(target, eos_model)
    if t_proj is not None or t_tgt is not None:
        def _dp(u_try):
            pt = hugoniot_state(target, u_try, warn=False,
                                eos_model=eos_model)["P"]
            pp = hugoniot_state(projectile, v_impact - u_try, warn=False,
                                eos_model=eos_model)["P"]
            return pt - pp

        u_lo = 1e-12 * v_impact
        u_hi = (1.0 - 1e-12) * v_impact
        if isinstance(t_proj, TabularEOS):
            u_lo = max(u_lo, v_impact - 0.999 * t_proj.max_up)
        if isinstance(t_tgt, TabularEOS):
            u_hi = min(u_hi, 0.999 * t_tgt.max_up)
        u = float(brentq(_dp, u_lo, u_hi, rtol=1e-11, maxiter=200))
        tgt = hugoniot_state(target, u, warn=warn, eos_model=eos_model)
        prj = hugoniot_state(projectile, v_impact - u, warn=warn,
                             eos_model=eos_model)
        P = 0.5 * (tgt["P"] + prj["P"])
        return ImpactState(v_impact, u, v_impact - u, P, tgt, prj)

    rp, rt = projectile.rho0, target.rho0
    cp, ct = projectile.c0, target.c0
    sp, st = projectile.s, target.s
    v = v_impact

    a = rt * st - rp * sp
    b = rt * ct + 2.0 * rp * sp * v + rp * cp
    c = -(rp * sp * v * v + rp * cp * v)

    if abs(a) < 1e-12 * max(abs(b), 1.0):
        u = -c / b
    else:
        disc = b * b - 4.0 * a * c
        if disc < 0:
            raise RuntimeError("Impedance match has no real solution.")
        roots = [(-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a)]
        phys = [r for r in roots if 0.0 < r < v]
        if not phys:
            raise RuntimeError(f"No physical root in (0, v); got {roots}.")
        u = min(phys)

    tgt = hugoniot_state(target, u, warn=warn)
    prj = hugoniot_state(projectile, v - u, warn=warn)
    P = 0.5 * (tgt["P"] + prj["P"])
    return ImpactState(v, u, v - u, P, tgt, prj)


# ---------------------------------------------------------------------------
# Release and waste heat
# ---------------------------------------------------------------------------

def release_state(mat: Material, up: float, warn: bool = True,
                  eos_model: str = "linear") -> dict:
    """Isentropic release from the Hugoniot state at `up`.

    Returns
    -------
    dict with
        ``E_thermal_shock`` : DE at the shocked volume [J/kg]
        ``E_residual``      : DE at the release endpoint [J/kg] (waste heat)
        ``V_end``           : release endpoint specific volume [m^3/kg]
        ``vaporised``       : True if the adiabat passed the spinodal
        ``P_shock``, ``V_shock``, ``E_shock``
    """
    teos = _resolve_tillotson(mat, eos_model)
    if teos is not None:
        return teos.release_state(up)

    st = hugoniot_state(mat, up, warn=warn)
    V_H, E_H = st["V"], st["E"]
    dE_H = E_H - cold_energy(mat, V_H)
    g0V0 = mat.gamma0 / mat.V0

    def dE(V):
        return dE_H * np.exp(-g0V0 * (V - V_H))

    def P_of_V(V):
        return cold_pressure(mat, V) + g0V0 * dE(V)

    V_sp = spinodal_volume(mat)

    # Does the adiabat cross P = 0 while still on the condensed branch?
    V_end, vaporised = V_sp, True
    if V_H < mat.V0:
        try:
            if P_of_V(mat.V0) <= 0.0:
                V_end = brentq(P_of_V, V_H, mat.V0, xtol=mat.V0 * 1e-9)
                vaporised = False
            elif P_of_V(V_sp) <= 0.0:
                V_end = brentq(P_of_V, mat.V0, V_sp, xtol=mat.V0 * 1e-9)
                vaporised = False
        except ValueError:
            pass

    return {
        "E_thermal_shock": dE_H,
        "E_residual": max(dE(V_end), 0.0),
        "V_end": V_end,
        "V_spinodal": V_sp,
        "vaporised": vaporised,
        "P_shock": st["P"],
        "V_shock": V_H,
        "E_shock": E_H,
        "up": up,
    }


def residual_energy(mat: Material, up: float, warn: bool = True,
                    eos_model: str = "linear") -> float:
    """Waste heat [J/kg] left in the material after shock and release."""
    return release_state(mat, up, warn=warn, eos_model=eos_model)["E_residual"]


def residual_energy_from_pressure(mat: Material, P: float,
                                  eos_model: str = "linear") -> float:
    """Waste heat [J/kg] for a given peak shock pressure [Pa]."""
    return residual_energy(
        mat, particle_velocity_from_pressure(mat, P, eos_model=eos_model),
        warn=False, eos_model=eos_model)


def max_admissible_pressure(mat: Material, eos_model: str = "linear") -> float:
    """Highest shock pressure [Pa] the EOS can represent.

    Finite only for ``s < 1`` materials under the linear Us-Up fit, where the
    fit reaches infinite compression at ``up = c0/(1-s)``. Tillotson has a
    finite compression ratio at arbitrarily high pressure.
    """
    teos = _resolve_tillotson(mat, eos_model)
    if teos is not None:
        if isinstance(teos, TabularEOS):
            return 0.999 * teos.max_pressure
        return np.inf
    lim = compression_limit_velocity(mat)
    if not np.isfinite(lim):
        return np.inf
    up = 0.999 * lim
    return mat.rho0 * (mat.c0 + mat.s * up) * up


def pressure_for_residual_energy(mat: Material, E_target: float,
                                 P_lo: float = 1e6, P_hi: float = 5e13,
                                 eos_model: str = "linear") -> float:
    """Shock pressure [Pa] whose release leaves waste heat `E_target`.

    Returns ``inf`` if the target energy is not reachable within the validity
    of the EOS.
    """
    if E_target <= 0:
        return 0.0

    P_hi = min(P_hi, max_admissible_pressure(mat, eos_model=eos_model))
    if P_hi <= P_lo:
        return np.inf

    def f(P):
        return residual_energy_from_pressure(
            mat, P, eos_model=eos_model) - E_target

    if f(P_lo) > 0:
        return P_lo
    if f(P_hi) < 0:
        return np.inf
    return float(brentq(f, P_lo, P_hi, rtol=1e-8, maxiter=300))


# ---------------------------------------------------------------------------
# Phase-change energy budget
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def phase_thresholds(mat: Material, eos_model: str = "linear") -> dict:
    """Specific-energy thresholds [J/kg] and the shock pressures reaching them.

    ``E_melt``  : cold solid -> fully molten at Tm
    ``E_boil``  : -> liquid at Tv (incipient vaporisation on release)
    ``E_vap``   : -> fully vaporised (complete vaporisation)
    ``E_subl``  : cohesive energy per unit mass (free-atom reference)
    plus the corresponding ``P_*`` shock pressures.
    """
    E_melt = mat.cv_solid * (mat.T_melt - 298.0) + mat.L_fusion
    E_boil = E_melt + mat.cv_solid * (mat.T_vap - mat.T_melt)
    E_vap = E_boil + mat.L_vap
    return {
        "E_melt": E_melt,
        "E_boil": E_boil,
        "E_vap": E_vap,
        "E_subl": mat.E_sublimation,
        "P_melt": pressure_for_residual_energy(mat, E_melt, eos_model=eos_model),
        "P_boil": pressure_for_residual_energy(mat, E_boil, eos_model=eos_model),
        "P_vap": pressure_for_residual_energy(mat, E_vap, eos_model=eos_model),
        "P_subl": pressure_for_residual_energy(mat, mat.E_sublimation,
                                               eos_model=eos_model),
    }


def vapour_fraction(mat: Material, E_residual: float,
                    eos_model: str = "linear") -> float:
    """Mass fraction vaporised on release, from the waste heat [0, 1].

    Lever rule in the two-phase region: below E_boil nothing vaporises, above
    E_vap everything does, and in between the vapour fraction is the excess
    energy divided by the latent heat.
    """
    th = phase_thresholds(mat, eos_model=eos_model)
    if E_residual <= th["E_boil"]:
        return 0.0
    if E_residual >= th["E_vap"]:
        return 1.0
    return float((E_residual - th["E_boil"]) / mat.L_vap)


def melt_fraction(mat: Material, E_residual: float,
                  eos_model: str = "linear") -> float:
    """Mass fraction melted on release [0, 1] (0 below solidus)."""
    th = phase_thresholds(mat, eos_model=eos_model)
    E_solidus = mat.cv_solid * (mat.T_melt - 298.0)
    if E_residual <= E_solidus:
        return 0.0
    if E_residual >= th["E_melt"]:
        return 1.0
    return float((E_residual - E_solidus) / mat.L_fusion)


# ---------------------------------------------------------------------------
# Tillotson EOS (1962) & Tabular EOS (ANEOS/SESAME-compatible interface)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TillotsonParams:
    """Verified Tillotson (1962) equation-of-state parameters (SI).

    Covers four thermodynamic regimes: compressed solid (rho >= rho0),
    expanded cold condensed (rho < rho0, E <= E_iv), expanded hot vapour
    (rho < rho0, E >= E_cv), and the two-phase transition blend
    (E_iv < E < E_cv). Unlike the linear Us-Up fit, the Tillotson Hugoniot
    naturally curves at high velocity and approaches a finite strong-shock
    compression limit eta_max = 1 + 2/a.
    """
    rho0: float       # kg/m^3
    a: float          # -, high-energy Gruneisen asymptote
    b: float          # -, low-energy Gruneisen increment (Gamma0 = a + b)
    A: float          # Pa, bulk modulus rho0 * c0^2
    B: float          # Pa, quadratic compression modulus
    E0: float         # J/kg, energy scale
    alpha: float      # -, expanded vapour Gaussian decay
    beta: float       # -, expanded vapour exponential decay
    E_iv: float       # J/kg, incipient vaporisation energy
    E_cv: float       # J/kg, complete vaporisation energy
    source: str = ""

    @property
    def V0(self) -> float:
        return 1.0 / self.rho0


#: Verified Tillotson parameter sets from Tillotson (1962) GA-3216 /
#: Melosh (1989) Impact Cratering Table AII.3. Tungsten is deliberately
#: omitted until a primary-source set is supplied via `register_tillotson`.
TILLOTSON_LIBRARY: dict[str, TillotsonParams] = {
    "al": TillotsonParams(
        rho0=2700.0, a=0.5, b=1.63, A=75.2e9, B=65.0e9, E0=5.0e6,
        alpha=5.0, beta=5.0, E_iv=3.0e6, E_cv=13.9e6,
        source="Tillotson (1962) GA-3216; Melosh (1989) Table AII.3",
    ),
    "fe": TillotsonParams(
        rho0=7860.0, a=0.5, b=1.5, A=128.0e9, B=105.0e9, E0=9.5e6,
        alpha=5.0, beta=5.0, E_iv=2.4e6, E_cv=8.67e6,
        source="Tillotson (1962) GA-3216; Melosh (1989) Table AII.3",
    ),
    "cu": TillotsonParams(
        rho0=8930.0, a=0.5, b=1.5, A=139.0e9, B=110.0e9, E0=32.5e6,
        alpha=5.0, beta=5.0, E_iv=2.0e6, E_cv=7.0e6,
        source="Tillotson (1962) GA-3216; Melosh (1989) Table AII.3",
    ),
}


def register_tillotson(name: str, params: TillotsonParams) -> None:
    """Register a verified Tillotson parameter set for material `name`."""
    TILLOTSON_LIBRARY[name.lower()] = params
    phase_thresholds.cache_clear()


def get_tillotson(mat_or_name: Material | str) -> TillotsonParams | None:
    """Look up verified Tillotson parameters, or None if unavailable."""
    key = (mat_or_name.name if isinstance(mat_or_name, Material)
           else str(mat_or_name)).lower()
    return TILLOTSON_LIBRARY.get(key)


class TillotsonEOS:
    """Exact Hugoniot and isentropic-release solver for the Tillotson EOS."""

    def __init__(self, params: TillotsonParams):
        self.p = params

    def _p_condensed(self, rho: float, E: float) -> float:
        p = self.p
        eta = rho / p.rho0
        mu = eta - 1.0
        denom = max(E / max(p.E0 * eta * eta, 1e-30) + 1.0, 1e-30)
        return float((p.a + p.b / denom) * rho * E + p.A * mu + p.B * mu * mu)

    def _p_expanded(self, rho: float, E: float) -> float:
        p = self.p
        eta = max(rho / p.rho0, 1e-12)
        mu = eta - 1.0
        inv_eta_m1 = max(1.0 / eta - 1.0, 0.0)
        denom = max(E / max(p.E0 * eta * eta, 1e-30) + 1.0, 1e-30)
        e_alpha = np.exp(-min(p.alpha * inv_eta_m1 * inv_eta_m1, 700.0))
        e_beta = np.exp(-min(p.beta * inv_eta_m1, 700.0))
        return float(p.a * rho * E
                     + (p.b * rho * E / denom + p.A * mu * e_beta) * e_alpha)

    def pressure(self, rho: float, E: float) -> float:
        """Tillotson pressure P(rho, E) [Pa] across all four regions."""
        p = self.p
        if rho <= 0.0:
            return 0.0
        if rho >= p.rho0 or E <= p.E_iv:
            return self._p_condensed(rho, E)
        if E >= p.E_cv:
            return self._p_expanded(rho, E)
        pc = self._p_condensed(rho, E)
        pe = self._p_expanded(rho, E)
        w = (E - p.E_iv) / (p.E_cv - p.E_iv)
        return float((1.0 - w) * pc + w * pe)

    @property
    def spinodal_volume(self) -> float:
        """Cold-branch mechanical spinodal V_sp = V0 / max(1 - A/(2B), 0.2)."""
        p = self.p
        eta_sp = max(1.0 - p.A / (2.0 * p.B), 0.2) if p.B > 0 else 0.5
        return float(p.V0 / eta_sp)

    def _hugoniot_at_eta(self, eta: float) -> dict:
        """Closed-form Rankine-Hugoniot state at compression ratio eta > 1."""
        p = self.p
        mu = eta - 1.0
        if mu <= 0.0:
            c0 = np.sqrt(p.A / p.rho0)
            return {"up": 0.0, "Us": float(c0), "P": 0.0, "rho": p.rho0,
                    "V": p.V0, "E": 0.0}
        E_s = p.E0 * eta * eta
        P_cold = p.A * mu + p.B * mu * mu
        E_cold_term = 0.5 * mu * P_cold / (p.rho0 * eta)

        # (1 - a*mu/2) E^2 + [(1 - (a+b)*mu/2) E_s - E_cold_term] E - E_s*E_cold_term = 0
        c2 = 1.0 - 0.5 * p.a * mu
        if c2 <= 0.0:
            raise ValueError(f"compression eta={eta} exceeds Tillotson limit "
                             f"1 + 2/a = {1.0 + 2.0/p.a:.3f}")
        c1 = (1.0 - 0.5 * (p.a + p.b) * mu) * E_s - E_cold_term
        c0 = -E_s * E_cold_term
        disc = max(c1 * c1 - 4.0 * c2 * c0, 0.0)
        E_H = float((-c1 + np.sqrt(disc)) / (2.0 * c2))
        rho = p.rho0 * eta
        P_H = self._p_condensed(rho, E_H)
        up = float(np.sqrt(max(2.0 * E_H, 0.0)))
        Us = float(up * eta / mu)
        return {"up": up, "Us": Us, "P": P_H, "rho": rho,
                "V": 1.0 / rho, "E": E_H}

    def hugoniot_state(self, up: float) -> dict:
        """Exact Tillotson Rankine-Hugoniot state for particle velocity `up`."""
        p = self.p
        if up <= 0.0:
            return self._hugoniot_at_eta(1.0)
        eta_max = 1.0 + 2.0 / p.a
        hi = 1.0 + 1e-4
        while hi < eta_max - 1e-9:
            if self._hugoniot_at_eta(hi)["up"] >= up:
                break
            hi = min(1.0 + (hi - 1.0) * 1.5, eta_max - 1e-10)
            if hi >= eta_max - 1e-9:
                hi = eta_max * (1.0 - 1e-12)
                break
        lo = 1.0 + 1e-12
        eta = float(brentq(lambda x: self._hugoniot_at_eta(x)["up"] - up,
                           lo, hi, rtol=1e-11, maxiter=200))
        return self._hugoniot_at_eta(eta)

    def particle_velocity_from_pressure(self, P: float) -> float:
        """Invert Tillotson Hugoniot P(up) = P for up [m/s]."""
        if P <= 0.0:
            return 0.0
        eta_max = 1.0 + 2.0 / self.p.a
        hi = 1.0 + 1e-4
        while hi < eta_max - 1e-9:
            if self._hugoniot_at_eta(hi)["P"] >= P:
                break
            hi = min(1.0 + (hi - 1.0) * 1.5, eta_max - 1e-10)
            if hi >= eta_max - 1e-9:
                hi = eta_max * (1.0 - 1e-12)
                break
        eta = float(brentq(lambda x: self._hugoniot_at_eta(x)["P"] - P,
                           1.0 + 1e-12, hi, rtol=1e-11, maxiter=200))
        return self._hugoniot_at_eta(eta)["up"]

    def release_state(self, up: float) -> dict:
        """Exact isentropic release ODE dE/dV = -P(1/V, E) on Tillotson."""
        from scipy.integrate import solve_ivp

        st = self.hugoniot_state(up)
        V_H, E_H = st["V"], st["E"]
        V_sp = self.spinodal_volume
        if up <= 0.0 or V_H >= V_sp:
            return {
                "E_thermal_shock": 0.0, "E_residual": 0.0,
                "V_end": self.p.V0, "V_spinodal": V_sp,
                "vaporised": False, "P_shock": 0.0,
                "V_shock": self.p.V0, "E_shock": 0.0, "up": 0.0,
            }

        def rhs(V, y):
            E_val = max(float(y[0]), 0.0)
            return [-self.pressure(1.0 / V, E_val)]

        def p_zero(V, y):
            return self.pressure(1.0 / V, max(float(y[0]), 0.0))

        p_zero.terminal = True
        p_zero.direction = -1

        sol = solve_ivp(rhs, (V_H, V_sp), [E_H], events=p_zero,
                        method="RK45", rtol=1e-7, atol=1e-3,
                        max_step=(V_sp - V_H) / 20.0)
        if sol.t_events[0].size > 0:
            V_end = float(sol.t_events[0][0])
            E_end = float(max(sol.y_events[0][0][0], 0.0))
            vaporised = False
        else:
            V_end = float(sol.t[-1])
            E_end = float(max(sol.y[0, -1], 0.0))
            vaporised = True

        # Cold energy along the condensed branch (integral of -P_c(1/V, 0) dV)
        # is zero at V0; subtract cold compression energy at V_H for diagnostics.
        eta_H = self.p.rho0 / st["rho"]  # V_H / V0
        return {
            "E_thermal_shock": E_H,
            "E_residual": E_end,
            "V_end": V_end,
            "V_spinodal": V_sp,
            "vaporised": vaporised,
            "P_shock": st["P"],
            "V_shock": V_H,
            "E_shock": E_H,
            "up": up,
            "eos": "tillotson",
        }


class TabularEOS:
    """SESAME / ANEOS / FEOS-compatible tabular equation of state P(rho, E).

    Takes a rectilinear grid of mass densities ``rho_grid`` [kg/m^3], specific
    internal energies ``E_grid`` [J/kg], and pressures ``P_table`` [Pa] of
    shape ``(len(rho_grid), len(E_grid))`` (plus optional ``T_table`` [K]).
    Solves the Rankine-Hugoniot jump conditions and isentropic release ODE
    directly on the bilinear interpolant of the table.
    """

    def __init__(self, rho0: float, rho_grid: np.ndarray, E_grid: np.ndarray,
                 P_table: np.ndarray, T_table: np.ndarray | None = None,
                 V_spinodal: float | None = None, name: str = "tabular"):
        from scipy.interpolate import RegularGridInterpolator

        self.name = name
        self.rho0 = float(rho0)
        self.V0 = 1.0 / self.rho0
        self.rho_grid = np.asarray(rho_grid, dtype=float)
        self.E_grid = np.asarray(E_grid, dtype=float)
        self.P_table = np.asarray(P_table, dtype=float)
        if self.P_table.shape != (len(self.rho_grid), len(self.E_grid)):
            raise ValueError("P_table shape must match (len(rho_grid), len(E_grid))")
        self._p_interp = RegularGridInterpolator(
            (self.rho_grid, self.E_grid), self.P_table,
            bounds_error=False, fill_value=None)
        self._t_interp = (
            RegularGridInterpolator(
                (self.rho_grid, self.E_grid), np.asarray(T_table, dtype=float),
                bounds_error=False, fill_value=None)
            if T_table is not None else None
        )
        self.spinodal_volume = (float(V_spinodal) if V_spinodal is not None
                                else 2.2 * self.V0)

    def pressure(self, rho: float, E: float) -> float:
        r = float(np.clip(rho, self.rho_grid[0], self.rho_grid[-1]))
        e = float(np.clip(E, self.E_grid[0], self.E_grid[-1]))
        return float(self._p_interp((r, e)))

    def temperature(self, rho: float, E: float) -> float:
        if self._t_interp is None:
            raise ValueError(f"{self.name}: no temperature table supplied")
        r = float(np.clip(rho, self.rho_grid[0], self.rho_grid[-1]))
        e = float(np.clip(E, self.E_grid[0], self.E_grid[-1]))
        return float(self._t_interp((r, e)))

    def _hugoniot_at_rho(self, rho: float) -> dict:
        if rho <= self.rho0:
            return {"up": 0.0, "Us": 0.0, "P": 0.0, "rho": self.rho0,
                    "V": self.V0, "E": 0.0}
        dV = self.V0 - 1.0 / rho

        def resid(E):
            return E - 0.5 * self.pressure(rho, E) * dV

        e_lo, e_hi = max(float(self.E_grid[0]), 0.0), float(self.E_grid[-1])
        f_lo, f_hi = resid(e_lo), resid(e_hi)
        if f_lo * f_hi > 0.0:
            raise ValueError(
                f"{self.name}: Hugoniot energy at rho={rho:.2f} lies outside "
                f"E_grid [{e_lo:.2e}, {e_hi:.2e}]")
        E_H = float(brentq(resid, e_lo, e_hi, rtol=1e-9, maxiter=200))
        P_H = self.pressure(rho, E_H)
        up = float(np.sqrt(max(2.0 * E_H, 0.0)))
        Us = float(up * rho / (rho - self.rho0))
        return {"up": up, "Us": Us, "P": P_H, "rho": rho,
                "V": 1.0 / rho, "E": E_H}

    def _compute_max_hugoniot(self) -> None:
        """Find the highest density on rho_grid whose Hugoniot lies in E_grid."""
        if hasattr(self, "_max_up_cache"):
            return
        r_lo = float(self.rho0)
        r_hi = float(self.rho_grid[-1])
        try:
            st = self._hugoniot_at_rho(r_hi)
            self._max_rho_cache = r_hi
            self._max_up_cache = float(st["up"])
            self._max_P_cache = float(st["P"])
            return
        except ValueError:
            pass
        best_rho, best_st = r_lo, self._hugoniot_at_rho(r_lo)
        lo, hi = r_lo, r_hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            try:
                st = self._hugoniot_at_rho(mid)
                best_rho, best_st = mid, st
                lo = mid
            except ValueError:
                hi = mid
        self._max_rho_cache = float(best_rho)
        self._max_up_cache = float(best_st["up"])
        self._max_P_cache = float(best_st["P"])

    @property
    def max_up(self) -> float:
        """Highest particle velocity [m/s] reachable on this table's Hugoniot."""
        self._compute_max_hugoniot()
        return self._max_up_cache

    @property
    def max_pressure(self) -> float:
        """Highest Hugoniot pressure [Pa] reachable on this table."""
        self._compute_max_hugoniot()
        return self._max_P_cache

    def hugoniot_state(self, up: float) -> dict:
        if up <= 0.0:
            return self._hugoniot_at_rho(self.rho0)
        self._compute_max_hugoniot()
        r_max = self._max_rho_cache
        r_lo = self.rho0
        r_hi = min(self.rho0 * 1.02, r_max)
        while r_hi <= r_max:
            st = self._hugoniot_at_rho(r_hi)
            if st["up"] >= up:
                break
            r_lo = r_hi
            if r_hi >= r_max:
                raise ValueError(
                    f"{self.name}: up={up:.1f} m/s exceeds table maximum "
                    f"({st['up']:.1f} m/s at rho={r_max:.1f})")
            r_hi = min(self.rho0 + (r_hi - self.rho0) * 1.4, r_max)
        rho = float(brentq(lambda r: self._hugoniot_at_rho(r)["up"] - up,
                           r_lo, r_hi, rtol=1e-9, maxiter=200))
        return self._hugoniot_at_rho(rho)

    def particle_velocity_from_pressure(self, P: float) -> float:
        """Invert tabular Hugoniot P(up) = P for up [m/s]."""
        if P <= 0.0:
            return 0.0
        self._compute_max_hugoniot()
        r_max = self._max_rho_cache
        r_lo = self.rho0
        r_hi = min(self.rho0 * 1.02, r_max)
        while r_hi <= r_max:
            st = self._hugoniot_at_rho(r_hi)
            if st["P"] >= P:
                break
            r_lo = r_hi
            if r_hi >= r_max:
                raise ValueError(
                    f"{self.name}: P={P/1e9:.1f} GPa exceeds table maximum "
                    f"({st['P']/1e9:.1f} GPa at rho={r_max:.1f})")
            r_hi = min(self.rho0 + (r_hi - self.rho0) * 1.4, r_max)
        rho = float(brentq(lambda r: self._hugoniot_at_rho(r)["P"] - P,
                           r_lo, r_hi, rtol=1e-9, maxiter=200))
        return self._hugoniot_at_rho(rho)["up"]

    def release_state(self, up: float) -> dict:
        from scipy.integrate import solve_ivp

        st = self.hugoniot_state(up)
        V_H, E_H = st["V"], st["E"]
        V_sp = self.spinodal_volume

        def rhs(V, y):
            return [-self.pressure(1.0 / V, max(float(y[0]), 0.0))]

        def p_zero(V, y):
            return self.pressure(1.0 / V, max(float(y[0]), 0.0))

        p_zero.terminal = True
        p_zero.direction = -1
        sol = solve_ivp(rhs, (V_H, V_sp), [E_H], events=p_zero,
                        method="RK45", rtol=1e-6, atol=1e-2)
        if sol.t_events[0].size > 0:
            V_end = float(sol.t_events[0][0])
            E_end = float(max(sol.y_events[0][0][0], 0.0))
            vaporised = False
        else:
            V_end = float(sol.t[-1])
            E_end = float(max(sol.y[0, -1], 0.0))
            vaporised = True
        return {
            "E_thermal_shock": E_H, "E_residual": E_end,
            "V_end": V_end, "V_spinodal": V_sp, "vaporised": vaporised,
            "P_shock": st["P"], "V_shock": V_H, "E_shock": E_H,
            "up": up, "eos": self.name,
        }

    def to_npz(self, path) -> None:
        """Save this table to a NumPy ``.npz`` archive (SI units)."""
        data = {
            "rho0": np.array(self.rho0, dtype=float),
            "rho_grid": self.rho_grid,
            "E_grid": self.E_grid,
            "P_table": self.P_table,
            "V_spinodal": np.array(self.spinodal_volume, dtype=float),
            "name": np.array(self.name),
        }
        if self._t_interp is not None:
            data["T_table"] = self._t_interp.values
        np.savez_compressed(path, **data)

    @classmethod
    def from_npz(cls, path) -> "TabularEOS":
        """Load a `TabularEOS` saved by `to_npz` (or any SESAME/ANEOS export)."""
        with np.load(path, allow_pickle=False) as d:
            return cls(
                rho0=float(d["rho0"]),
                rho_grid=d["rho_grid"],
                E_grid=d["E_grid"],
                P_table=d["P_table"],
                T_table=d["T_table"] if "T_table" in d else None,
                V_spinodal=(float(d["V_spinodal"])
                            if "V_spinodal" in d else None),
                name=str(d["name"]) if "name" in d else "tabular",
            )


#: User-registered tabular (SESAME / ANEOS / FEOS) EOS instances by material name.
TABULAR_LIBRARY: dict[str, TabularEOS] = {}


def register_tabular_eos(name: str, eos: TabularEOS) -> None:
    """Register a `TabularEOS` for material `name` (used by `eos_model='tabular'`/`'auto'`)."""
    TABULAR_LIBRARY[name.lower()] = eos
    phase_thresholds.cache_clear()


def unregister_tabular_eos(name: str) -> None:
    """Remove a registered `TabularEOS` for material `name`."""
    TABULAR_LIBRARY.pop(name.lower(), None)
    phase_thresholds.cache_clear()


def get_tabular_eos(mat_or_name: Material | str) -> TabularEOS | None:
    """Look up a registered `TabularEOS`, or None if unavailable."""
    key = (mat_or_name.name if isinstance(mat_or_name, Material)
           else str(mat_or_name)).lower()
    return TABULAR_LIBRARY.get(key)


def _resolve_tillotson(mat: Material, eos_model: str):
    """Resolve `eos_model` into a `TabularEOS`, `TillotsonEOS`, or None (linear)."""
    if eos_model == "linear":
        return None
    if eos_model == "tabular":
        tab = get_tabular_eos(mat)
        if tab is not None:
            return tab
        raise KeyError(
            f"No TabularEOS registered for {mat.name!r}. "
            f"Registered: {sorted(TABULAR_LIBRARY)}. Supply one with "
            "eos.register_tabular_eos(...) or use eos_model='auto'.")
    if eos_model == "tillotson":
        tp = get_tillotson(mat)
        if tp is not None:
            return TillotsonEOS(tp)
        raise KeyError(
            f"No verified Tillotson EOS registered for {mat.name!r}. "
            f"Registered: {sorted(TILLOTSON_LIBRARY)}. Supply one with "
            "eos.register_tillotson(...) or use eos_model='auto'.")
    if eos_model == "auto":
        tab = get_tabular_eos(mat)
        if tab is not None:
            return tab
        tp = get_tillotson(mat)
        if tp is not None:
            return TillotsonEOS(tp)
        return None
    raise ValueError(
        f"unknown eos_model {eos_model!r}; expected 'linear', 'tillotson', "
        "'tabular', or 'auto'")


__all__ = [
    "ImpactState", "TillotsonParams", "TillotsonEOS", "TabularEOS",
    "TILLOTSON_LIBRARY", "TABULAR_LIBRARY",
    "register_tillotson", "get_tillotson",
    "register_tabular_eos", "unregister_tabular_eos", "get_tabular_eos",
    "vinet_params", "cold_pressure", "cold_energy",
    "compression_limit_velocity", "max_admissible_pressure",
    "cohesive_energy_vinet", "spinodal_volume", "hugoniot_state",
    "hugoniot_P_of_V", "particle_velocity_from_pressure", "impedance_match",
    "release_state", "residual_energy", "residual_energy_from_pressure",
    "pressure_for_residual_energy", "phase_thresholds", "vapour_fraction",
    "melt_fraction",
]
