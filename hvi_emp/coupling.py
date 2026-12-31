"""Stage 4 -- coupling to the spacecraft: charging, ESD, and induced currents.

Three distinct damage pathways, all of which have been invoked for real
on-orbit anomalies:

1.  **Direct plasma charging.**  The plume is a conducting, quasi-neutral
    plasma in contact with spacecraft surfaces.  Electrons reach a surface
    faster than ions (their thermal speed is sqrt(m_i/m_e) larger), so an
    isolated surface charges negative until the fluxes balance at the floating
    potential

        phi_f = -(k T_e / e) ln sqrt(m_i / (2 pi m_e))

    This is the Langmuir sheath result used by Crawford (Procedia Eng. 103, 89,
    2015) inside CTH, and it is the mechanism behind the electrostatic charge
    separation measured at the AVGR.

2.  **Differential charging and ESD.**  Spacecraft exteriors mix grounded
    conductors with dielectrics (coverglass, Kapton MLI, thermal paint).  A
    transient plasma charges them differently; if the resulting differential
    potential exceeds the dielectric breakdown threshold a discharge is
    triggered.  This is precisely the Olympus-1 scenario proposed by Caswell,
    McBride & Taylor (Int. J. Impact Eng. 17, 139, 1995): a Perseid impact
    "may have generated a plasma triggering a discharge of charged surfaces
    entering the grounded spacecraft via the umbilical and an external
    sensor."

3.  **EMP coupling to cabling.**  The radiated pulse induces (i) a loop
    voltage V = -A dB/dt and (ii) an open-circuit voltage V = h_eff E on a
    wire acting as a short monopole.  Because the pulse is broadband, part of
    its energy lies above the shielding effectiveness roll-off of a practical
    Faraday enclosure -- Fletcher (2021): "some of the electromagnetic energy
    could slip past the standard protection".

Thresholds
----------
The upset/damage thresholds used here are representative published values,
not qualification data for any specific hardware.  They are collected in
`UPSET_THRESHOLDS` with sources so they can be replaced with the numbers for
the actual design under study.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._compat import trapezoid
from .constants import (C_LIGHT, E_CHARGE, EPS_0, EV, M_ELECTRON, MU_0)
from .emp import EMPResult
from .expansion import ExpansionResult


# ---------------------------------------------------------------------------
# Reference thresholds
# ---------------------------------------------------------------------------

UPSET_THRESHOLDS = {
    "esd_dielectric_V": (500.0,
                         "Differential potential at which surface ESD is "
                         "commonly assumed to trigger on spacecraft "
                         "dielectrics. NASA-HDBK-4002A, Sec. 5."),
    "esd_trigger_density_m3": (1.0e10,
                               "Minimum impact-plume electron density [m^-3] "
                               "at a pre-charged surface required to bridge "
                               "the sheath and trigger ESD (>> ambient GEO "
                               "~1e6 m^-3; Close et al. 2010)."),
    "esd_breakdown_field_V_per_m": (2.0e7,
                                    "Bulk dielectric strength of Kapton/"
                                    "coverglass, ~20 MV/m (manufacturer data)."),
    "cmos_upset_V": (0.5,
                     "Induced transient on a digital input sufficient to "
                     "cause a logic upset in 3.3 V CMOS (noise margin)."),
    "rf_frontend_damage_dBm": (10.0,
                               "Typical LNA input damage level, +10 dBm."),
}


# ---------------------------------------------------------------------------
# Surface charging
# ---------------------------------------------------------------------------

def floating_potential(T_e_eV: float, m_ion: float,
                       secondary_yield: float = 0.0,
                       Zbar: float = 1.0,
                       v_ram: float = 0.0) -> float:
    """Floating potential [V] of an isolated surface in a plasma.

    Balancing the ion flux (Bohm sound speed combined in quadrature with any
    directed ram speed ``v_ram``) against the *net* electron flux -- incident
    electrons minus the secondaries they knock back out -- gives

        (1 - delta) J_e0 exp(e phi / k T_e) = J_i0
        phi_f = -(k T_e/e) ln[ (1 - delta) v_e0 / sqrt(Z_eff k T_e / m_i + v_ram^2) ]

    where ``v_e0 = sqrt(k T_e / (2 pi m_e))`` and ``Z_eff = max(Zbar, 1)``.
    For ``Zbar <= 1`` and ``v_ram = 0``, this reduces identically to the
    classic Langmuir sheath formula ``-(k T_e/e) ln[(1 - delta) sqrt(m_i / (2 pi m_e))]``.

    Secondary emission and supersonic ram drift both make the surface *less*
    negative. Once the bracket drops below unity the surface would float
    positive (space-charge-limited regime); we clamp at zero rather than
    extrapolating.
    """
    if T_e_eV <= 0 or m_ion <= 0:
        return 0.0
    d = min(max(secondary_yield, 0.0), 0.99)
    kT = T_e_eV * EV
    z_eff = max(float(Zbar), 1.0)
    v_e0 = np.sqrt(kT / (2.0 * np.pi * M_ELECTRON))
    v_ion = np.sqrt(z_eff * kT / m_ion + max(float(v_ram), 0.0) ** 2)
    ratio = (1.0 - d) * (v_e0 / v_ion)
    return float(-T_e_eV * np.log(max(ratio, 1.0)))


def thermal_current_density(n_e: float, T_e_eV: float, m: float,
                            charge: float = -E_CHARGE,
                            potential: float = 0.0) -> float:
    """Random thermal current density [A/m^2] onto a biased surface.

    Repelled species are Boltzmann-suppressed:
      - electrons (``charge < 0``) when ``potential < 0``: ``exp(e phi / k T_e)``
      - ions (``charge > 0``) when ``potential > 0``: ``exp(-|q| phi / k T_e)``
    Attracted species are collected at the unretarded thermal flux
    ``(1/4) |q| n v_th``.
    """
    if n_e <= 0 or T_e_eV <= 0 or m <= 0:
        return 0.0
    v_th = np.sqrt(8.0 * T_e_eV * EV / (np.pi * m))
    J = 0.25 * abs(charge) * n_e * v_th
    if charge < 0 and potential < 0:
        z_mag = abs(charge) / E_CHARGE
        J *= np.exp(max(z_mag * potential / T_e_eV, -700.0))
    elif charge > 0 and potential > 0:
        z_mag = abs(charge) / E_CHARGE
        J *= np.exp(max(-z_mag * potential / T_e_eV, -700.0))
    return float(J)


@dataclass
class ChargingResult:
    """Surface charging produced by the passing plume."""
    t: np.ndarray
    n_e_at_surface: np.ndarray     # m^-3
    T_eV: np.ndarray
    phi_float: np.ndarray          # V
    J_ion: np.ndarray              # A/m^2
    J_electron: np.ndarray         # A/m^2
    Q_surface: np.ndarray          # C/m^2, accumulated on a dielectric (= C V_diel)
    V_dielectric: np.ndarray       # V, across the dielectric
    peak_differential_V: float
    esd_risk: bool
    diagnostics: dict = field(default_factory=dict)

    def summary(self) -> str:
        thr = UPSET_THRESHOLDS["esd_dielectric_V"][0]
        lines = [
            "Surface charging:",
            f"  peak floating potential   {np.min(self.phi_float):10.2f} V",
            f"  peak deposited charge     "
            f"{np.max(np.abs(self.Q_surface)):10.3e} C/m^2",
            f"  peak differential V       {self.peak_differential_V:10.2f} V",
            f"  ESD threshold ({thr:.0f} V)      "
            f"{'EXCEEDED' if self.esd_risk else 'not exceeded'}",
        ]
        v0 = float(self.diagnostics.get("initial_potential", 0.0))
        if v0 != 0.0:
            dv = float(self.diagnostics.get("discharge_delta_V", 0.0))
            i_pk = float(self.diagnostics.get("peak_discharge_current_A", 0.0))
            e_esd = float(self.diagnostics.get("discharge_energy_J", 0.0))
            lines.append(
                f"  pre-charged discharge     dV = {dv:.2f} V, "
                f"I_peak = {i_pk:.3e} A, E_rel = {e_esd:.3e} J "
                f"({'triggered' if self.diagnostics.get('esd_triggered') else 'no plasma trigger'})")
        if self.diagnostics.get("breakdown_saturated"):
            v_bd = self.diagnostics.get("V_breakdown", 0.0)
            lines.append(
                f"  dielectric breakdown      REACHED -- potential clipped at "
                f"{v_bd:.0f} V; beyond this the dielectric discharges and the "
                "capacitor model no longer applies")
        else:
            lines.append("  dielectric breakdown      not reached")
        return "\n".join(lines)


def _surface_currents(n_e: float, T_eV: float, m_ion: float,
                      V: float, secondary_yield: float,
                      Zbar: float = 1.0, v_ram: float = 0.0
                      ) -> tuple[float, float, float]:
    """Self-consistent ion, net-electron, and total current densities [A/m^2].

    Uses the Bohm + ram ion current ``J_i0 = e n_e sqrt(Z_eff k T_e / m_i + v_ram^2)``
    and planar thermal electron current ``J_e0 = e n_e sqrt(k T_e / (2 pi m_e))``,
    which is the exact pair whose balance ``J_i = (1 - delta) J_e(phi_f)``
    defines ``floating_potential(T_eV, m_ion, secondary_yield, Zbar, v_ram)``.
    """
    if n_e <= 0.0 or T_eV <= 0.0 or m_ion <= 0.0:
        return 0.0, 0.0, 0.0
    d = min(max(secondary_yield, 0.0), 0.99)
    kT = T_eV * EV
    z_eff = max(float(Zbar), 1.0)
    vr = max(float(v_ram), 0.0)
    J_i0 = E_CHARGE * n_e * np.sqrt(z_eff * kT / m_ion + vr * vr)
    J_e0 = E_CHARGE * n_e * np.sqrt(kT / (2.0 * np.pi * M_ELECTRON))
    if V <= 0.0:
        J_i = J_i0
        J_e = (1.0 - d) * J_e0 * np.exp(max(V / T_eV, -700.0))
    else:
        E_ram_eV = 0.5 * m_ion * vr * vr / EV
        barrier = max(z_eff * V - E_ram_eV, 0.0)
        J_i = J_i0 * np.exp(max(-barrier / T_eV, -700.0))
        J_e = (1.0 - d) * J_e0
    return float(J_i), float(J_e), float(J_i - J_e)


def _step_charging_implicit(V_prev: float, dt: float, C_area: float,
                            n_e: float, T_eV: float, m_ion: float,
                            secondary_yield: float,
                            Zbar: float = 1.0, v_ram: float = 0.0) -> float:
    """One unconditionally stable backward-Euler step for C dV/dt = J_net(V).

    Because ``J_net(V)`` is monotonically non-increasing in ``V``, the residual
    ``g(V) = V - V_prev - (dt / C_area) * J_net(V)`` is strictly increasing
    with a unique root bracketed between ``V_prev`` and the instantaneous
    floating potential ``phi_eq``. An initially uncharged dielectric can
    therefore never overshoot ``phi_float``.
    """
    if dt <= 0.0 or n_e <= 0.0 or T_eV <= 0.0:
        return V_prev
    from scipy.optimize import brentq

    phi_eq = floating_potential(T_eV, m_ion, secondary_yield,
                                Zbar=Zbar, v_ram=v_ram)
    # If already at equilibrium to round-off, stay there.
    if abs(V_prev - phi_eq) < 1e-12 * max(abs(phi_eq), 1.0):
        return phi_eq

    scale = dt / C_area

    def g(V):
        _, _, J_net = _surface_currents(
            n_e, T_eV, m_ion, V, secondary_yield, Zbar=Zbar, v_ram=v_ram)
        return V - V_prev - scale * J_net

    lo, hi = (min(V_prev, phi_eq), max(V_prev, phi_eq))
    glo, ghi = g(lo), g(hi)
    if glo == 0.0:
        return lo
    if ghi == 0.0:
        return hi
    if glo * ghi > 0.0:
        # Degenerate high secondary_yield / v_ram clamping phi_eq to 0.
        return phi_eq if abs(ghi) < abs(glo) else lo
    return float(brentq(g, lo, hi, xtol=1e-11, rtol=1e-11, maxiter=100))


def simulate_charging(exp: ExpansionResult,
                      standoff: float = 0.10,
                      dielectric_thickness: float = 1.27e-4,
                      dielectric_eps_r: float = 3.4,
                      secondary_yield: float = 0.3,
                      area: float = 1.0,
                      initial_potential: float = 0.0,
                      include_ram_current: bool = False,
                      standoff_angle_deg: float | None = None
                      ) -> ChargingResult:
    """Self-consistent charging of a dielectric surface at ``standoff``.

    Integrates the capacitive charging ODE

        C_area * dV/dt = J_i(V) - (1 - delta) J_e(V),
        C_area = eps0 * eps_r / dielectric_thickness

    with Bohm (and optional supersonic ram) ion current and Boltzmann-retarded
    electron current, matching ``floating_potential`` identically at
    equilibrium (``J_net(phi_f) = 0``).

    An initially uncharged surface (``initial_potential = 0.0``) self-limits
    at the plasma floating potential (a few times ``-T_e``) rather than
    charging without bound. To model plasma-triggered ESD on a pre-charged
    spacecraft dielectric (e.g. GEO substorm charging, the Olympus-1
    mechanism), pass a non-zero ``initial_potential`` (e.g. ``-1000.0`` V).
    Impact-triggered ``esd_risk`` requires the plume to actually reach and
    perturb the pre-charged surface (eliminating false positives at large
    standoffs where ``n_e_at_surface == 0``).

    Parameters
    ----------
    standoff : float
        Distance from the impact point to the surface element [m].
    dielectric_thickness : float
        Coverglass / Kapton thickness [m].  Default 5 mil (127 um) Kapton.
    dielectric_eps_r : float
        Relative permittivity (3.4 for Kapton, ~4 for coverglass).
    secondary_yield : float
        Secondary-electron emission coefficient of the surface material.
    initial_potential : float
        Pre-existing dielectric potential relative to spacecraft ground [V]
        before the plume arrives (default 0.0 V).
    include_ram_current : bool
        Include the plume's directed ion ram flux ``e n_e v_ram`` and local
        ion charge state ``Zbar(t)`` in the surface current balance (default
        False for backward compatibility with pure Bohm charging).
    standoff_angle_deg : float | None
        Optional angle of the surface element from the surface normal [deg]
        (``90`` = adjacent on the impacted panel at ``(r=standoff, z=0)``;
        ``0`` = directly ahead of the plume along ``+z``). When supplied,
        uses the exact anisotropic Gaussian plume profile including bulk
        centre-of-mass drift ``z_cm(t)``. Default None uses the isotropic
        scale ``sqrt(R_r * R_z)``.
    """
    t = exp.t
    Rr = np.maximum(exp.R_r, 1e-12)
    Rz = np.maximum(exp.R_z, 1e-12)
    if standoff_angle_deg is not None:
        th = np.radians(float(standoff_angle_deg))
        r_pt = standoff * np.sin(th)
        z_pt = standoff * np.cos(th)
        v_cm = float(exp.diagnostics.get("v_cm", 0.0))
        z_cm = v_cm * np.maximum(t - float(t[0]), 0.0)
        arg = 0.5 * ((r_pt / Rr) ** 2 + ((z_pt - z_cm) / Rz) ** 2)
        n_surf = exp.n_e * np.exp(-np.minimum(arg, 700.0))
    else:
        sigma = np.sqrt(Rr * Rz)
        n_surf = exp.n_e * np.exp(-np.minimum(0.5 * (standoff / sigma) ** 2, 700.0))

    T_eV = exp.T_eV
    m_ion = exp.material.m_atom
    C_area = EPS_0 * dielectric_eps_r / dielectric_thickness   # F/m^2

    n_pts = len(t)
    if include_ram_current:
        Zbar_arr = np.maximum(np.asarray(exp.Zbar, dtype=float), 1.0)
        v_front = np.sqrt(np.asarray(exp.v_r, dtype=float) ** 2
                          + np.asarray(exp.v_z, dtype=float) ** 2)
        sigma = np.sqrt(Rr * Rz)
        # Local self-similar plume velocity u(r) = (r/R)*Rdot, capped at front speed
        v_ram_arr = v_front * np.minimum(standoff / sigma, 1.0)
    else:
        Zbar_arr = np.ones(n_pts, dtype=float)
        v_ram_arr = np.zeros(n_pts, dtype=float)

    phi = np.array([
        floating_potential(float(T_eV[k]), m_ion, secondary_yield,
                           Zbar=float(Zbar_arr[k]), v_ram=float(v_ram_arr[k]))
        for k in range(n_pts)
    ])

    V_diel_raw = np.empty(n_pts)
    J_i = np.empty(n_pts)
    J_e = np.empty(n_pts)
    J_net = np.empty(n_pts)

    V_cur = float(initial_potential)
    V_diel_raw[0] = V_cur
    J_i[0], J_e[0], J_net[0] = _surface_currents(
        float(n_surf[0]), float(T_eV[0]), m_ion, V_cur, secondary_yield,
        Zbar=float(Zbar_arr[0]), v_ram=float(v_ram_arr[0]))

    for k in range(1, n_pts):
        dt = float(t[k] - t[k - 1])
        V_cur = _step_charging_implicit(
            V_cur, dt, C_area, float(n_surf[k]), float(T_eV[k]),
            m_ion, secondary_yield,
            Zbar=float(Zbar_arr[k]), v_ram=float(v_ram_arr[k]))
        V_diel_raw[k] = V_cur
        J_i[k], J_e[k], J_net[k] = _surface_currents(
            float(n_surf[k]), float(T_eV[k]), m_ion, V_cur, secondary_yield,
            Zbar=float(Zbar_arr[k]), v_ram=float(v_ram_arr[k]))

    # A dielectric cannot hold more than its breakdown field: once
    # |V| / d exceeds E_bd the material breaks down and the stored charge is
    # released. Clip V_dielectric at V_bd and keep Q_surface = C_area * V_diel
    # electrostatically consistent with the clipped potential.
    E_bd = UPSET_THRESHOLDS["esd_breakdown_field_V_per_m"][0]
    V_bd = E_bd * dielectric_thickness
    saturated = bool(np.max(np.abs(V_diel_raw)) > V_bd)
    V_diel = np.clip(V_diel_raw, -V_bd, V_bd)
    Q = C_area * V_diel
    Q_unclipped = C_area * V_diel_raw

    # Differential potential between the dielectric and the plasma-coupled
    # floating potential (or grounded structure for a pre-charged dielectric).
    V_diff = np.maximum(np.abs(V_diel - phi), np.abs(V_diel))
    peak = float(np.max(V_diff)) if V_diff.size else 0.0
    thr = UPSET_THRESHOLDS["esd_dielectric_V"][0]

    # Impact-triggered discharge metrics for pre-charged dielectrics:
    # the impact plasma triggers ESD only if the plume actually reaches the
    # surface at sheath-bridging density (n_surf >= esd_trigger_density_m3)
    # and drives a non-zero surface discharge perturbation.
    delta_V_discharge = float(np.max(np.abs(V_diel_raw - initial_potential)))
    peak_discharge_current_A = float(area * np.max(np.abs(J_net)))
    peak_n_surf = float(np.max(n_surf)) if n_surf.size else 0.0
    n_trig = UPSET_THRESHOLDS["esd_trigger_density_m3"][0]
    V0_eff = float(np.clip(initial_potential, -V_bd, V_bd))
    discharge_energy_J = float(
        0.5 * C_area * area * max(V0_eff**2 - float(V_diel[-1]) ** 2, 0.0))
    if initial_potential != 0.0:
        esd_triggered = bool(peak > thr and peak_n_surf >= n_trig
                             and delta_V_discharge > 0.0)
        esd_risk = esd_triggered
    else:
        esd_triggered = False
        esd_risk = bool(peak > thr)

    return ChargingResult(
        t=t, n_e_at_surface=n_surf, T_eV=T_eV, phi_float=phi,
        J_ion=J_i, J_electron=J_e, Q_surface=Q, V_dielectric=V_diel,
        peak_differential_V=peak, esd_risk=esd_risk,
        diagnostics={
            "standoff": standoff, "area": area,
            "standoff_angle_deg": standoff_angle_deg,
            "include_ram_current": include_ram_current,
            "initial_potential": float(initial_potential),
            "C_area": C_area, "J_net": J_net,
            "Q_total": Q * area,
            "Q_unclipped": Q_unclipped,
            "Q_deposited": (V_diel - V0_eff) * C_area,
            "V_dielectric_unclipped": V_diel_raw,
            "V_breakdown": V_bd,
            "breakdown_saturated": saturated,
            "breakdown_field": float(np.max(np.abs(V_diel))
                                     / dielectric_thickness),
            "breakdown_risk": saturated,
            "esd_triggered": esd_triggered,
            "discharge_delta_V": delta_V_discharge,
            "peak_discharge_current_A": peak_discharge_current_A,
            "discharge_energy_J": discharge_energy_J,
        },
    )


# ---------------------------------------------------------------------------
# EMP coupling to cabling
# ---------------------------------------------------------------------------

@dataclass
class CouplingResult:
    """Induced voltages from the radiated EMP."""
    V_loop_peak: float          # V
    V_monopole_peak: float      # V
    dBdt_peak: float            # T/s
    E_peak: float               # V/m
    power_density: float        # W/m^2
    received_power_dBm: float
    shielded_V: float           # V after enclosure attenuation
    upset_risk: bool
    diagnostics: dict = field(default_factory=dict)

    def summary(self) -> str:
        thr = UPSET_THRESHOLDS["cmos_upset_V"][0]
        lines = [
            "EMP coupling:",
            f"  peak |E|                  {self.E_peak:10.3e} V/m",
            f"  peak dB/dt                {self.dBdt_peak:10.3e} T/s",
            f"  loop-induced voltage      {self.V_loop_peak:10.3e} V",
            f"  monopole voltage          {self.V_monopole_peak:10.3e} V",
            f"  after shielding           {self.shielded_V:10.3e} V",
            f"  received power            {self.received_power_dBm:10.1f} dBm",
        ]
        v_cav = float(self.diagnostics.get("V_cavity_shielded", 0.0))
        if v_cav > 0.0:
            se_cav = float(self.diagnostics.get("cavity_wall_SE_dB", 0.0))
            lines.append(
                f"  cavity coupling (LF)      {v_cav:10.3e} V "
                f"(wall SE = {se_cav:.1f} dB)")
        lines.append(
            f"  CMOS upset ({thr:.1f} V)        "
            f"{'AT RISK' if self.upset_risk else 'below threshold'}")
        return "\n".join(lines)


def wall_shielding_dB(f_Hz: np.ndarray | float,
                      wall_thickness: float = 2.0e-3,
                      conductivity: float = 3.5e7) -> np.ndarray | float:
    """Conductive-wall magnetic diffusion shielding effectiveness [dB].

    Uses the skin-depth absorption law ``SE_wall(f) = 20 log10(cosh(d / delta))``
    where ``delta = sqrt(2 / (mu0 * sigma * 2 pi f))`` (default 2 mm Al wall,
    ``sigma = 3.5e7 S/m``). Approaches 0 dB at DC (low-frequency magnetic
    fields penetrate thin metallic walls) and grows as ``8.686 * d / delta``
    for ``d >> delta``.
    """
    f_arr = np.asarray(f_Hz, dtype=float)
    if wall_thickness <= 0.0 or conductivity <= 0.0:
        se = np.zeros_like(f_arr, dtype=float)
        return float(se) if np.ndim(f_Hz) == 0 else se
    omega = 2.0 * np.pi * np.maximum(f_arr, 0.0)
    x = wall_thickness * np.sqrt(0.5 * MU_0 * conductivity * omega)
    se = np.where(
        x > 20.0,
        20.0 * (x - np.log(2.0)) / np.log(10.0),
        20.0 * np.log10(np.cosh(np.minimum(x, 20.0))),
    )
    return float(se) if np.ndim(f_Hz) == 0 else se


def shielding_effectiveness_dB(f_Hz: np.ndarray | float,
                               shielding_dB: float = 40.0,
                               aperture_length: float = 0.0
                               ) -> np.ndarray | float:
    """Frequency-dependent enclosure shielding effectiveness [dB].

    For ``aperture_length <= 0`` returns a flat ``shielding_dB`` (ideal
    closed enclosure). For a finite slot/seam aperture of length ``l_ap``,
    Bethe/slot-aperture diffraction rolls shielding off as

        SE_ap(f) = 20 log10(lambda / (2 l_ap))

    reaching 0 dB at the half-wave slot resonance ``f_slot = c / (2 l_ap)``,
    so high-frequency EMP energy slips past the shield (Fletcher 2021).
    """
    f_arr = np.asarray(f_Hz, dtype=float)
    se = np.full_like(f_arr, float(shielding_dB), dtype=float)
    if aperture_length > 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where(f_arr > 0.0, C_LIGHT / f_arr, np.inf)
            se_ap = 20.0 * np.log10(np.maximum(lam / (2.0 * aperture_length),
                                               1e-30))
        se = np.clip(np.minimum(se, se_ap), 0.0, float(shielding_dB))
    return float(se) if np.ndim(f_Hz) == 0 else se


def monopole_effective_height(f_Hz: np.ndarray | float,
                              wire_length: float) -> np.ndarray | float:
    """Effective height h_eff(f) [m] of an exposed conductor of length L.

    Reduces to the electrically-short monopole ``L / 2`` for ``L << lambda``
    and saturates smoothly at ``lambda / (2 pi)`` above quarter-wave
    resonance, avoiding unphysical growth at GHz frequencies.
    """
    f_arr = np.asarray(f_Hz, dtype=float)
    lam = np.where(f_arr > 0.0, C_LIGHT / np.maximum(f_arr, 1e-30), np.inf)
    h = (0.5 * wire_length) / np.sqrt(1.0 + (np.pi * wire_length / lam) ** 2)
    return float(h) if np.ndim(f_Hz) == 0 else h


def couple_to_structure(emp: EMPResult,
                        loop_area: float = 1.0e-2,
                        wire_length: float = 0.10,
                        shielding_dB: float = 40.0,
                        antenna_gain_dBi: float = 0.0,
                        aperture_length: float = 0.0,
                        cavity=None,
                        wall_thickness: float = 2.0e-3,
                        wall_conductivity: float = 3.5e7) -> CouplingResult:
    """Induced voltages and received power from EMP (and optional cavity).

    Computes unshielded and shielded harness pickup consistently in the
    frequency domain so that:
      - ``dB/dt`` uses the exact spectral derivative ``i * 2 pi f * B_spec``
        (avoiding central-difference attenuation near Nyquist and preserving
        near-field ``B_spec != E_spec / c``),
      - monopole pickup applies ``monopole_effective_height(f, wire_length)``
        consistently for both ``aperture_length == 0`` and ``aperture_length > 0``
        (eliminating any discontinuity as ``aperture_length -> 0+``),
      - peak instantaneous Poynting flux is ``max(|E * B| / mu0)`` (not half
        that from the monochromatic time-average formula), and received power
        integrates the broadband effective aperture ``A_eff(f)`` across the
        pulse spectrum,
      - when a geomagnetic ``DiamagneticCavityResult`` is supplied, low-
        frequency magnetic penetration through the conductive enclosure wall
        is evaluated via ``wall_shielding_dB``.

    Parameters
    ----------
    emp : EMPResult
    loop_area : float
        Effective area of the worst-case circuit loop [m^2].  1e-2 m^2 is a
        10 cm x 10 cm harness loop.
    wire_length : float
        Length of an exposed conductor acting as a monopole [m].
    shielding_dB : float
        Low-frequency enclosure shielding effectiveness [dB].
    antenna_gain_dBi : float
        Gain of any receiving antenna, for the received-power estimate.
    aperture_length : float
        Largest enclosure seam/slot aperture length [m]. Default 0.0 applies
        flat ``shielding_dB``; positive values apply frequency-dependent
        aperture roll-off directly to ``emp.E_spec(f)`` and ``B_spec(f)`` so
        broadband energy above ``c / (2 * aperture_length)`` leaks through.
    cavity : DiamagneticCavityResult | None
        Optional Stage-3 geomagnetic diamagnetic cavity result (`B0 > 0`).
    wall_thickness : float
        Metallic enclosure wall thickness [m] for low-frequency magnetic
        skin-depth shielding of cavity transients (default 2 mm Al).
    wall_conductivity : float
        Enclosure wall electrical conductivity [S/m] (default 3.5e7 S/m, Al).
    """
    E = np.asarray(emp.E_t, dtype=float)
    B = np.asarray(emp.B_t, dtype=float)
    t = np.asarray(emp.t, dtype=float)
    E_pk = float(np.max(np.abs(E))) if E.size else 0.0
    Z_0 = MU_0 * C_LIGHT

    # Exact instantaneous Poynting flux [W/m^2] and pulse fluence [J/m^2]
    S_t = np.abs(E * B) / MU_0
    S_peak = float(np.max(S_t)) if S_t.size else 0.0
    fluence = float(trapezoid(S_t, t)) if t.size >= 2 else 0.0
    gain = 10.0 ** (antenna_gain_dBi / 10.0)

    # The receiver-band spectra, when present, are what E_t was built from.
    # Falling back to the plotted spectrum supports hand-built results.
    banded = getattr(emp, "band_f", None) is not None
    f = emp.band_f if banded else emp.f
    E_spec = emp.band_E_spec if banded else emp.E_spec
    use_spectral = (f.size >= 2 and E_spec.size == f.size and E.size >= 2)
    if use_spectral:
        df = float(f[1] - f[0])
        n_t = len(E)
        norm_ifft = n_t * df
        B_spec = (emp.band_B_spec if banded
                  else emp.diagnostics.get("B_spec"))
        if B_spec is None or len(B_spec) != len(f):
            if emp.diagnostics.get("include_near_field"):
                B_spec = np.fft.rfft(B) / max(norm_ifft, 1e-300)
            else:
                B_spec = E_spec / C_LIGHT
        else:
            B_spec = np.asarray(B_spec)

        i_omega = 1j * 2.0 * np.pi * f
        h_eff = monopole_effective_height(f, wire_length)

        # Unshielded spectral dB/dt and monopole waveform
        dBdt = np.fft.irfft(i_omega * B_spec, n=n_t) * norm_ifft
        V_loop = float(np.max(np.abs(dBdt)) * loop_area)
        V_mono_t = np.fft.irfft(E_spec * h_eff, n=n_t) * norm_ifft
        V_mono = float(np.max(np.abs(V_mono_t)))

        # Shielded spectral waveforms (identical path for aperture_length == 0
        # and > 0, guaranteeing continuity as aperture_length -> 0+)
        se_f = shielding_effectiveness_dB(f, shielding_dB, aperture_length)
        H_sh = 10.0 ** (-se_f / 20.0)
        dBdt_sh = np.fft.irfft(i_omega * B_spec * H_sh, n=n_t) * norm_ifft
        V_loop_sh = float(np.max(np.abs(dBdt_sh)) * loop_area)
        V_mono_sh_t = np.fft.irfft(E_spec * h_eff * H_sh, n=n_t) * norm_ifft
        V_mono_sh = float(np.max(np.abs(V_mono_sh_t)))

        # Broadband received energy U_rec = (2 / Z0) int A_eff(f) |E(f)|^2 df
        # converted to equivalent peak power over pulse duration tau_eff = fluence / S_peak
        pos = f > 0.0
        lam_f = C_LIGHT / f[pos]
        A_eff_f = (lam_f ** 2 / (4.0 * np.pi)) * gain
        U_rec = float((2.0 / Z_0)
                      * trapezoid(A_eff_f * (np.abs(E_spec[pos]) ** 2),
                                  f[pos]))
        tau_eff = fluence / S_peak if S_peak > 0.0 else 0.0
        P_rec = U_rec / tau_eff if tau_eff > 0.0 else 0.0
        A_eff = U_rec / fluence if fluence > 0.0 else float(
            (C_LIGHT / max(f[int(np.argmax(np.abs(E_spec)))], 1.0)) ** 2
            / (4.0 * np.pi) * gain)
        lam = float(np.sqrt(max(4.0 * np.pi * A_eff / max(gain, 1e-30), 0.0)))
    else:
        dBdt = np.gradient(B, t) if t.size >= 2 else np.zeros_like(B)
        V_loop = float(np.max(np.abs(dBdt)) * loop_area) if dBdt.size else 0.0
        V_mono = float(E_pk * wire_length / 2.0)
        atten = 10.0 ** (-shielding_dB / 20.0)
        V_loop_sh = V_loop * atten
        V_mono_sh = V_mono * atten
        lam = C_LIGHT / max(float(emp.f[int(np.argmax(emp.psd))])
                            if emp.f.size else 1.0, 1.0)
        A_eff = lam**2 / (4.0 * np.pi) * gain
        U_rec = fluence * A_eff
        P_rec = S_peak * A_eff

    V_emp_sh = max(V_loop_sh, V_mono_sh)

    # Optional low-frequency geomagnetic diamagnetic cavity coupling
    V_cav_loop = 0.0
    V_cav_mono = 0.0
    V_cav_sh = 0.0
    se_cav_B = 0.0
    if cavity is not None and len(cavity.t) >= 2:
        dBdt_cav = np.gradient(cavity.B_t, cavity.t)
        V_cav_loop = float(np.max(np.abs(dBdt_cav)) * loop_area)
        h_cav = float(monopole_effective_height(cavity.f_characteristic,
                                                wire_length))
        V_cav_mono = float(cavity.E_peak * h_cav)
        se_wall = float(wall_shielding_dB(cavity.f_characteristic,
                                          wall_thickness, wall_conductivity))
        se_cav_B = min(float(shielding_dB), se_wall)
        se_cav_E = float(shielding_effectiveness_dB(cavity.f_characteristic,
                                                    shielding_dB,
                                                    aperture_length))
        V_cav_sh = max(V_cav_loop * 10.0 ** (-se_cav_B / 20.0),
                       V_cav_mono * 10.0 ** (-se_cav_E / 20.0))

    V_sh = max(V_emp_sh, V_cav_sh)
    P_dBm = 10.0 * np.log10(max(P_rec, 1e-30) * 1e3)
    thr_cmos = UPSET_THRESHOLDS["cmos_upset_V"][0]

    return CouplingResult(
        V_loop_peak=V_loop, V_monopole_peak=V_mono,
        dBdt_peak=float(np.max(np.abs(dBdt))) if dBdt.size else 0.0,
        E_peak=E_pk,
        power_density=S_peak, received_power_dBm=float(P_dBm),
        shielded_V=float(V_sh),
        upset_risk=bool(V_sh > thr_cmos),
        diagnostics={
            "loop_area": loop_area, "wire_length": wire_length,
            "shielding_dB": shielding_dB, "aperture_length": aperture_length,
            "wall_thickness": wall_thickness,
            "wall_conductivity": wall_conductivity,
            "V_monopole_short_peak": float(E_pk * wire_length / 2.0),
            "V_loop_shielded": V_loop_sh, "V_monopole_shielded": V_mono_sh,
            "V_emp_shielded": V_emp_sh,
            "V_cavity_loop_peak": V_cav_loop,
            "V_cavity_monopole_peak": V_cav_mono,
            "V_cavity_shielded": V_cav_sh,
            "cavity_wall_SE_dB": se_cav_B,
            "cavity_upset_risk": bool(V_cav_sh > thr_cmos),
            "emp_upset_risk": bool(V_emp_sh > thr_cmos),
            "bandwidth_Hz": getattr(emp, "bandwidth", None),
            "fluence_J_per_m2": fluence,
            "received_energy_J": U_rec,
            "A_eff": A_eff, "lambda_eff": lam, "lambda_peak": lam,
            "dBdt": dBdt,
            "rf_frontend_damage": bool(
                P_dBm > UPSET_THRESHOLDS["rf_frontend_damage_dBm"][0]),
        },
    )


# ---------------------------------------------------------------------------
# Olympus-style anomaly assessment
# ---------------------------------------------------------------------------

def anomaly_assessment(charging: ChargingResult,
                       coupling: CouplingResult) -> dict:
    """Roll the damage pathways up into a qualitative anomaly verdict.

    Deliberately conservative and explicit: it reports *which* pathway is
    implicated rather than a single opaque score, because the Olympus, Landsat
    5 and ADEOS-II investigations all turned on distinguishing an ESD-triggered
    upset from a directly radiated or magnetic-cavity one.
    """
    paths = []
    if charging.esd_risk:
        if charging.diagnostics.get("esd_triggered"):
            paths.append("plasma-triggered ESD on pre-charged dielectric")
        else:
            paths.append("surface ESD (differential charging exceeds threshold)")
    if charging.diagnostics.get("breakdown_risk"):
        paths.append("dielectric bulk breakdown")
    if coupling.diagnostics.get("emp_upset_risk", coupling.upset_risk):
        paths.append("radiated EMP coupling into cabling")
    if coupling.diagnostics.get("cavity_upset_risk"):
        paths.append("geomagnetic diamagnetic-cavity magnetic coupling")
    if coupling.diagnostics.get("rf_frontend_damage"):
        paths.append("RF front-end overdrive")
    return {
        "pathways": paths,
        "any_risk": bool(paths),
        "peak_differential_V": charging.peak_differential_V,
        "shielded_induced_V": coupling.shielded_V,
        "verdict": ("credible anomaly mechanism identified"
                    if paths else
                    "no threshold exceeded for the assumed configuration"),
    }


__all__ = [
    "UPSET_THRESHOLDS", "ChargingResult", "CouplingResult",
    "floating_potential", "thermal_current_density", "simulate_charging",
    "wall_shielding_dB", "shielding_effectiveness_dB",
    "monopole_effective_height", "couple_to_structure", "anomaly_assessment",
]
