"""Geomagnetic diamagnetic-cavity formation, collapse, and low-frequency EMP.

Why this exists
---------------
When a conducting impact plasma expands into an ambient magnetic field ``B0``
(e.g., Earth's geomagnetic field: ~30 uT in LEO, ~100 nT in GEO), the plume
sweeps magnetic flux out of its interior as long as its kinetic energy density
exceeds the magnetic pressure ``B0^2 / (2 mu0)`` and its magnetic Reynolds
number ``Re_m = mu0 * sigma * R * v`` exceeds unity.

This expels a **diamagnetic cavity** out to the magnetic stopping radius

    R_B = (3 mu0 E_k / (pi B0^2))^(1/3)      (hemisphere above a target panel)

where the excluded magnetic field energy equals the plume's kinetic energy
``E_k``. The cavity expands, arrests at ``R_B`` on the bounce timescale
``tau_B = R_B / v_0``, and collapses / diffuses back in -- generating a
time-varying magnetic dipole moment ``m(t)`` that radiates low-frequency
(kHz - MHz) electromagnetic fields distinct from the GHz electrostatic
plasma-oscillation mechanism in `emp.py`.

References
----------
Raizer, Yu. P., "The deceleration and energy conversions of a plasma expanding
    in a vacuum in the presence of a magnetic field", J. Appl. Mech. Tech.
    Phys. (PMTF) 6, 19-28 (1963).
Winske, D. & Omidi, N., "Plasma expansion in a magnetic field",
    Phys. Plasmas 12, 072514 (2005).
Fletcher, A. C., "Characterizing Electromagnetic Pulses from Hypervelocity
    Impact Plasmas", NRL/MR/6757-20-10,138 (2021), Sec. 3.
Jackson, J. D., *Classical Electrodynamics*, 3rd ed., Wiley (1999), Sec. 9.3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from ._compat import trapezoid
from .constants import C_LIGHT, E_CHARGE, M_ELECTRON, MU_0
from .expansion import ExpansionResult
from .ionization import collision_frequency_ei, collision_frequency_en


def spitzer_conductivity(n_e: float, T_eV: float, Zbar: float = 1.0,
                         nu_en: float = 0.0) -> float:
    """Plasma electrical conductivity sigma = n_e e^2 / (m_e (nu_ei + nu_en)) [S/m]."""
    if n_e <= 0.0 or T_eV <= 0.0:
        return 0.0
    nu_ei = collision_frequency_ei(n_e, T_eV, max(Zbar, 1.0))
    nu_tot = nu_ei + max(float(nu_en), 0.0)
    if nu_tot <= 0.0:
        return 0.0
    return float(n_e * E_CHARGE**2 / (M_ELECTRON * nu_tot))


def magnetic_reynolds_number(sigma: float, length: float, speed: float) -> float:
    """Dimensionless magnetic Reynolds number Re_m = mu0 * sigma * L * v.

    Re_m >> 1: frozen-in flux (efficient diamagnetic expulsion).
    Re_m << 1: resistive diffusion (ambient field penetrates the plume).
    """
    return float(MU_0 * max(sigma, 0.0) * max(length, 0.0) * max(speed, 0.0))


def cavity_stopping_radius(E_kinetic: float, B0: float,
                           hemisphere: bool = True) -> float:
    """Magnetic stopping radius R_B [m] where excluded B0^2/(2 mu0) equals E_k.

    For a hemisphere above a target panel (volume 2/3 pi R_B^3):
        R_B = (3 mu0 E_k / (pi B0^2))^(1/3).
    For a full sphere (volume 4/3 pi R_B^3):
        R_B = (3 mu0 E_k / (2 pi B0^2))^(1/3).
    """
    if E_kinetic <= 0.0 or B0 <= 0.0:
        return 0.0
    geom = 1.0 if hemisphere else 2.0
    return float((3.0 * MU_0 * E_kinetic / (geom * np.pi * B0 * B0)) ** (1.0 / 3.0))


@dataclass
class DiamagneticCavityResult:
    """Evolution and low-frequency magnetic-dipole EMP of a diamagnetic cavity."""
    B0: float                     # T, ambient magnetic field
    r_sensor: float               # m
    theta_deg: float              # deg, angle from B0 axis (90 = equatorial)
    R_stop: float                 # m, theoretical stopping radius R_B
    R_max: float                  # m, peak cavity radius reached
    tau_B: float                  # s, characteristic bounce time R_B / v0
    f_characteristic: float       # Hz, ~ 1 / (2 pi tau_B)
    Re_m_peak: float              # -, peak magnetic Reynolds number
    m_peak: float                 # A m^2, peak excluded magnetic dipole moment
    B_peak: float                 # T, peak magnetic perturbation at sensor
    E_peak: float                 # V/m, peak induced electric field at sensor
    energy_radiated: float        # J, Larmor magnetic-dipole radiated energy
    t: np.ndarray                 # s
    R_cav: np.ndarray             # m
    v_cav: np.ndarray             # m/s
    Re_m: np.ndarray              # -
    chi_m: np.ndarray             # -, flux-exclusion efficiency Re_m/(1+Re_m)
    m_dipole: np.ndarray          # A m^2
    B_t: np.ndarray               # T, transverse magnetic perturbation at r_sensor
    E_t: np.ndarray               # V/m, azimuthal electric field at r_sensor
    diagnostics: dict = field(default_factory=dict)

    def summary(self) -> str:
        return "\n".join([
            f"Diamagnetic cavity in B0 = {self.B0*1e6:.2f} uT "
            f"(sensor r = {self.r_sensor:.3f} m, theta = {self.theta_deg:.0f} deg)",
            f"  stopping radius R_B   {self.R_stop*1e3:.3f} mm "
            f"(peak R_cav = {self.R_max*1e3:.3f} mm)",
            f"  bounce time tau_B     {self.tau_B:.3e} s "
            f"(f_char ~ {self.f_characteristic/1e3:.2f} kHz)",
            f"  peak Re_m             {self.Re_m_peak:.3e}",
            f"  peak |m_dipole|       {self.m_peak:.3e} A m^2",
            f"  peak |dB| at sensor   {self.B_peak:.3e} T",
            f"  peak |E_phi|          {self.E_peak:.3e} V/m",
            f"  radiated energy       {self.energy_radiated:.3e} J",
        ])


def simulate_diamagnetic_cavity(exp: ExpansionResult,
                                B0: float,
                                r_sensor: float = 0.30,
                                theta_deg: float = 90.0,
                                ground_plane: bool = False,
                                hemisphere: bool = True,
                                n_out: int = 600,
                                sigma_en: float = 1.0e-19
                                ) -> DiamagneticCavityResult:
    """Simulate diamagnetic cavity expansion/collapse and magnetic-dipole EMP.

    Solves the exact energy-conserving Raizer (1963) cavity trajectory:

        d^2 R_c / dt^2 = -(3 v_0^2 / (2 R_B^3)) R_c^2

    so that ``1/2 M_pl (dR_c/dt)^2 + V_cav(R_c) B0^2 / (2 mu0) = E_k`` is
    conserved identically through expansion, arrest at ``R_B``, and bounce.
    Finite electrical conductivity enters through the magnetic Reynolds
    number ``Re_m(t) = mu0 * sigma(t) * R_c(t) * v_0`` via the screening
    factor ``chi_m(t) = Re_m(t) / (1 + Re_m(t))``, yielding the excluded
    magnetic dipole moment

        m(t) = -c_geom * (pi / mu0) * R_c(t)^3 * B0 * chi_m(t)

    and its exact near-, induction-, and far-field radiation (Jackson Sec. 9.3).

    Parameters
    ----------
    exp : ExpansionResult
        Stage-2 plume history.
    B0 : float
        Ambient magnetic flux density [T] (must be > 0). Typical orbital values:
        ``30e-6`` T (LEO), ``100e-9`` T (GEO).
    r_sensor : float
        Sensor standoff [m].
    theta_deg : float
        Angle from the ambient B0 axis [deg]. 90 deg is equatorial maximum.
    ground_plane : bool
        If True with ``hemisphere=True``, includes the conducting-panel image
        magnetic dipole (doubling the effective hemispherical moment to match
        a full sphere).
    hemisphere : bool
        True for a surface-impact hemisphere (volume 2/3 pi R^3), False for an
        isolated spherical cloud (volume 4/3 pi R^3).
    """
    if B0 <= 0.0:
        raise ValueError("B0 must be strictly positive [T]")
    if r_sensor <= 0.0:
        raise ValueError("r_sensor must be strictly positive [m]")

    M_pl = float(exp.N_heavy * exp.material.m_atom)
    v_cm = float(exp.diagnostics.get("v_cm", 0.0))
    vr_inf = float(exp.v_r[-1])
    vz_rel = float(exp.v_z[-1]) - v_cm
    # Total asymptotic kinetic energy of the Gaussian plume (expansion + drift)
    v0_sq = 2.0 * vr_inf**2 + vz_rel**2 + v_cm**2
    v0 = float(np.sqrt(max(v0_sq, 1.0)))
    E_k = 0.5 * M_pl * v0**2

    R_B = cavity_stopping_radius(E_k, B0, hemisphere=hemisphere)
    tau_B = R_B / v0
    # Exact turnaround time: t_peak = I_3 * R_B / v0 where
    # I_3 = int_0^1 (1 - x^3)^(-1/2) dx = 1.402182105...
    t_peak_exact = 1.4021821053254546 * tau_B
    t_total = 2.0 * t_peak_exact

    R0 = float(min(np.sqrt(exp.R_r[0] * exp.R_z[0]), 0.1 * R_B))
    v_init = v0 * np.sqrt(max(1.0 - (R0 / R_B) ** 3, 0.0))

    def rhs(_t, y):
        Rc = max(float(y[0]), 0.0)
        vc = float(y[1])
        acc = -1.5 * (v0 * v0 / (R_B ** 3)) * Rc * Rc
        return [vc, acc]

    t_eval = np.linspace(0.0, t_total, n_out)
    sol = solve_ivp(rhs, (0.0, t_total), [R0, v_init], t_eval=t_eval,
                    method="DOP853", rtol=1e-10, atol=1e-15)
    if not sol.success:
        raise RuntimeError(f"Diamagnetic cavity ODE failed: {sol.message}")

    R_c = np.maximum(sol.y[0], 0.0)
    v_c = sol.y[1]

    # Map plume plasma state (n_e, n_h, Zbar, T_eV) onto R_c(t) using exp's
    # geometric radius R_exp(t) = sqrt(R_r * R_z). Past exp's final radius,
    # extrapolate ballistically with frozen Zbar and adiabatic T_e ~ R^-2.
    R_exp = np.sqrt(np.asarray(exp.R_r) * np.asarray(exp.R_z))
    order = np.argsort(R_exp)
    R_s = R_exp[order]
    ne_s = np.asarray(exp.n_e)[order]
    nh_s = np.asarray(exp.n_h)[order]
    Te_s = np.asarray(exp.T_eV)[order]
    Zb_s = np.asarray(exp.Zbar)[order]
    R_max_exp = float(R_s[-1])

    sigma_arr = np.empty_like(t_eval)
    Re_m = np.empty_like(t_eval)
    for k, rc in enumerate(R_c):
        if rc <= 1e-15:
            sigma_arr[k] = 0.0
            Re_m[k] = 0.0
            continue
        if rc <= R_max_exp:
            r_q = max(rc, float(R_s[0]))
            lr = np.log(r_q)
            lRs = np.log(np.maximum(R_s, 1e-30))
            ne = float(np.exp(np.interp(lr, lRs, np.log(np.maximum(ne_s, 1e-30)))))
            nh = float(np.exp(np.interp(lr, lRs, np.log(np.maximum(nh_s, 1e-30)))))
            Te = float(np.exp(np.interp(lr, lRs, np.log(np.maximum(Te_s, 1e-12)))))
            Zb = float(np.interp(lr, lRs, Zb_s))
        else:
            scale = R_max_exp / rc
            ne = float(ne_s[-1]) * (scale ** 3)
            nh = float(nh_s[-1]) * (scale ** 3)
            # Adiabatic monatomic floor at 1e-4 eV
            Te = max(float(Te_s[-1]) * (scale ** 2), 1e-4)
            Zb = float(Zb_s[-1])
        nu_en = collision_frequency_en(nh, Zb, Te, sigma_en=sigma_en)
        sig = spitzer_conductivity(ne, Te, max(Zb, 1.0), nu_en=nu_en)
        sigma_arr[k] = sig
        Re_m[k] = magnetic_reynolds_number(sig, rc, v0)

    chi_m = Re_m / (1.0 + Re_m)

    # Magnetostatic exclusion moment of a conducting sphere in uniform B0 is
    # m = -(2 pi / mu0) R^3 B0 (Jackson Sec. 5.10). An isolated hemisphere has
    # half the excluded volume (pi / mu0), doubled back to 2 pi / mu0 by a
    # conducting ground-plane image.
    c_geom = 2.0 if (not hemisphere or ground_plane) else 1.0
    m_dip = -c_geom * (np.pi / MU_0) * (R_c ** 3) * B0 * chi_m

    dt = float(t_eval[1] - t_eval[0])
    m_dot = np.gradient(m_dip, dt, edge_order=2)
    m_ddot = np.gradient(m_dot, dt, edge_order=2)

    # Exact magnetic-dipole fields outside the cavity (r > R_c, Jackson Sec. 9.3).
    # When the sensor is engulfed inside the cavity (r <= R_c), the exterior
    # point-dipole multipole is invalid; the interior field perturbation is
    # uniform flux exclusion dB_in = -B0 * chi_m (bounded by |dB| <= B0) and
    # Faraday's law gives E_phi = 0.5 * r * sin(theta) * d(B0 * chi_m)/dt.
    sin_th = float(np.sin(np.radians(theta_deg)))
    pref = MU_0 * sin_th / (4.0 * np.pi)
    r = r_sensor
    B_ext = pref * (m_dip / r**3 + m_dot / (C_LIGHT * r**2)
                    + m_ddot / (C_LIGHT**2 * r))
    E_ext = -pref * (m_dot / r**2 + m_ddot / (C_LIGHT * r))

    inside = R_c >= r
    B_in = -B0 * chi_m
    dB_in_dt = np.gradient(B_in, dt, edge_order=2)
    E_in = -0.5 * r * sin_th * dB_in_dt

    B_t = np.where(inside, B_in, B_ext)
    E_t = np.where(inside, E_in, E_ext)

    # Larmor magnetic-dipole radiated energy: U = mu0/(6 pi c^3) int m_ddot^2 dt
    # (half-space factor 0.5 when hemisphere sits on a conducting ground plane)
    U_rad = float((MU_0 / (6.0 * np.pi * C_LIGHT**3))
                  * trapezoid(m_ddot ** 2, t_eval))
    if hemisphere and ground_plane:
        U_rad *= 0.5

    # Energy conservation diagnostic on the cavity ODE
    E_cav_tot = 0.5 * M_pl * v_c**2 + E_k * (R_c / R_B) ** 3
    e_drift = float(np.max(np.abs(E_cav_tot - E_cav_tot[0])) / max(E_k, 1e-300))

    return DiamagneticCavityResult(
        B0=B0, r_sensor=r_sensor, theta_deg=theta_deg,
        R_stop=R_B, R_max=float(np.max(R_c)), tau_B=tau_B,
        f_characteristic=float(1.0 / (2.0 * np.pi * tau_B)),
        Re_m_peak=float(np.max(Re_m)),
        m_peak=float(np.max(np.abs(m_dip))),
        B_peak=float(np.max(np.abs(B_t))),
        E_peak=float(np.max(np.abs(E_t))),
        energy_radiated=U_rad,
        t=t_eval, R_cav=R_c, v_cav=v_c, Re_m=Re_m, chi_m=chi_m,
        m_dipole=m_dip, B_t=B_t, E_t=E_t,
        diagnostics={
            "E_kinetic": E_k,
            "v0": v0,
            "sigma": sigma_arr,
            "hemisphere": hemisphere,
            "ground_plane": ground_plane,
            "sensor_inside_cavity": bool(np.any(inside)),
            "ode_energy_drift": e_drift,
        },
    )


__all__ = [
    "DiamagneticCavityResult",
    "spitzer_conductivity",
    "magnetic_reynolds_number",
    "cavity_stopping_radius",
    "simulate_diamagnetic_cavity",
]
