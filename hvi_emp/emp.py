"""Stage 3 -- charge separation, coherent oscillation and EMP radiation.

Mechanism
---------
Close et al., J. Geophys. Res. 115, A12328 (2010) proposed, and Fletcher &
Close, Phys. Plasmas 24, 053102 (2017) tested with a DG-PIC code, the
following chain:

1.  The expanding plume crosses from collisional to collisionless
    (`expansion` Stage 2), when nu_ei falls below the expansion rate.  This
    is not guaranteed: nu_ei ~ n_e T_e^(-3/2), so it depends on how fast the
    electrons cool, and is constant for adiabatic T_e ~ n^(2/3).
2.  Electrons at the plume edge, no longer collisionally locked to the ions,
    stream ahead over roughly a Debye length.
3.  The resulting ambipolar field is a restoring force: the displaced electron
    shell oscillates at the *local* electron plasma frequency.
4.  Because the displacement is coherent over the shell, the oscillation
    carries a macroscopic dipole moment, and an oscillating dipole radiates.

Implementation
--------------
**Source.**  A shell at density n_j carries a coherently displaced charge
``Q_j = e n_j A_j lambda_D,j`` displaced by ``delta_j = xi lambda_D,j``, giving
a dipole moment ``p_j = Q_j delta_j``.  The displacement scale is set by the
Debye length because that is where the ambipolar field balances the electron
pressure; ``xi`` (`separation_factor`) is the one O(1) parameter of the model
and is exposed explicitly.  An alternative, more aggressive closure follows
Fletcher & Close in assuming the electrons acquire a bulk drift
sqrt(m_i/m_e) times the ion drift; both are selectable, and the difference is
a direct measure of the model uncertainty.

**Spectrum, analytically.**  Each shell contributes a damped sinusoid
``p_j(t) = p_j exp(-Gamma_j t) sin(omega_j t)`` whose Fourier transform is a
Lorentzian.  Summing analytically over the density profile avoids having to
time-step at 1e-15 s for 1e-8 s (1e7 samples); the time-domain waveform is
then recovered by inverse FFT over whatever band the user actually cares
about.  The radiated far field of a dipole is

    E_theta(r, t) = mu_0 sin(theta) p_ddot(t - r/c) / (4 pi r),   B = E/c

so in the frequency domain ``E(omega) = -mu_0 sin(theta) omega^2 P(omega)
/ (4 pi r)``.

**Damping** combines (i) electron-ion collisions nu_ei/2, (ii) Landau damping
when k lambda_D is not small, and (iii) inhomogeneous dephasing -- shells at
different densities oscillate at different frequencies and lose phase
coherence.  The dephasing term dominates and is what converts a narrow
plasma line into the observed broadband pulse.

**Why the predicted frequency is high.**  The peak of the spectrum sits near
omega_pe at the transition, which for a fresh impact plume is 1e13-1e14 rad/s
-- far above the 315/916 MHz at which Close et al. (2013) detect emission.
Fletcher & Close report exactly the same discrepancy ("produces emission at a
frequency higher than that detected in experiments") and it remains the
central open problem in the field.  `emission_at_frequency` therefore also
provides the *resonant-shell* view: an antenna at frequency f responds to
whichever part of the plume has omega_pe = 2 pi f at that instant, which is a
late, tenuous shell.  Both numbers are reported so the discrepancy is visible
rather than hidden.

References
----------
Close, Colestock, Cox, Kelley & Lee, J. Geophys. Res. 115, A12328 (2010).
Close et al., Phys. Plasmas 20, 092102 (2013) (315/916 MHz measurements).
Fletcher & Close, Phys. Plasmas 24, 053102 (2017).
Jackson, *Classical Electrodynamics*, 3rd ed., Ch. 9 (dipole radiation).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .constants import (C_LIGHT, E_CHARGE, EPS_0, EV, M_ELECTRON, MU_0)
from .expansion import ExpansionResult
from .ionization import debye_length, plasma_frequency
from ._compat import trapezoid


# ---------------------------------------------------------------------------
# Charge separation
# ---------------------------------------------------------------------------

@dataclass
class ChargeSeparation:
    """Coherently displaced charge in one plume shell."""
    n_e: float           # m^-3
    T_eV: float
    area: float          # m^2, shell area participating coherently
    lambda_De: float     # m
    Q: float             # C, separated charge
    delta: float         # m, displacement
    p0: float            # C m, dipole moment
    omega: float         # rad/s
    gamma: float         # 1/s, total damping rate
    E_ambipolar: float   # V/m


#: Fixed charge separation, in Debye lengths, of ``closure="calibrated"``.
#:
#: **The calibration claim behind this number is withdrawn.** It was fitted so
#: that a 1e-12 kg (1 ng) Fe -> Al impact gave Close et al.'s (2013) 1.9 mV/m
#: at 916 MHz and 0.30 m. Those shots were 1-100 fg, four to six orders of
#: magnitude lighter, and the fit also relied on an electron temperature that
#: was the 100 K edge of the ionisation table. The closure remains so that old
#: scripts run and as an intermediate illustrative value; it warns when used.
#:
#: Why one amplitude cannot fix xi
#: -------------------------------
#: With Q = e n_e A lambda_D and delta = xi lambda_D the dipole moment is
#:
#:     p = Q delta = eps0 A xi (k T_e / e)
#:
#: and the density cancels. An amplitude at known plume size constrains only
#: the product xi * T_e. Any error in the late-time electron temperature is
#: absorbed one-for-one by xi, so xi needs a kinetic simulation or a separate
#: temperature measurement.
#:
#: How the two first-principles closures are related
#: --------------------------------------------------
#:     debye     delta = xi * lambda_D              (= xi * v_te / omega_pe)
#:     fletcher  delta = xi * sqrt(m_i/m_e) * v_bulk / omega_pe
#:
#: They coincide when the ion velocity is the ion sound speed, because
#: sqrt(m_i/m_e) c_s = v_te. Fletcher & Close apply the mass-ratio factor to
#: the bulk expansion speed instead. Their ratio is therefore v_bulk / c_s,
#: which depends on T_e: it is not a fixed factor.
CALIBRATED_XI = 30.0

CALIBRATION_SOURCE = (
    "Withdrawn. xi = 30 was fitted to Close et al., Phys. Plasmas 20, 092102 "
    "(2013), 1.9e-3 V/m at 916 MHz and 0.30 m, but for a 1e-12 kg projectile; "
    "the measured shots were 1e-18 to 1e-16 kg.")


def _warn_if_calibrated(closure: str) -> None:
    if closure == "calibrated":
        warnings.warn(
            "closure='calibrated' is a fixed xi = 30, not a calibration: it "
            "was fitted at 1 ng to shots of 1-100 fg. Quote the 'debye' to "
            "'fletcher' range instead.", UserWarning, stacklevel=3)


def separation_from_shell(n_e: float, T_eV: float, area: float,
                          nu_ei: float, scale_length: float,
                          separation_factor: float = 1.0,
                          closure: str = "debye",
                          m_ion: float = 4.48e-26,
                          v_drift: float = 0.0) -> ChargeSeparation:
    """Build the dipole source for one shell.

    Parameters
    ----------
    n_e, T_eV : float
        Local electron density [m^-3] and temperature [eV].
    area : float
        Coherent shell area [m^2].
    nu_ei : float
        Electron-ion collision frequency [1/s] (collisional damping).
    scale_length : float
        Density scale length [m], used for the ambipolar field and for the
        inhomogeneous-dephasing damping rate.
    separation_factor : float
        The O(1) coefficient xi in delta = xi * lambda_D.
    closure : {"debye", "calibrated", "fletcher"}
        "debye"      -- displacement of order the Debye length (conservative;
                        follows from ambipolar force balance).
        "calibrated" -- the same form with xi = CALIBRATED_XI = 30. Not a
                        valid calibration; see CALIBRATED_XI.
        "fletcher" -- electrons acquire a bulk drift sqrt(m_i/m_e) times the
                      *ion bulk* drift, as assumed by Fletcher & Close (2017),
                      and are turned around after ~1/omega_pe.  Much larger
                      dipole; read it as an upper bound.
    m_ion : float
        Ion mass [kg], used by the "fletcher" closure.
    v_drift : float
        Ion bulk drift speed [m/s], used by the "fletcher" closure.

    Notes
    -----
    A useful identity: if the ion drift in Fletcher & Close's assumption is
    taken to be the *ion sound speed* c_s = sqrt(kT_e/m_i), then
    sqrt(m_i/m_e) c_s = sqrt(kT_e/m_e) = v_te, and v_te / omega_pe is exactly
    the Debye length.  The two closures then coincide.  They differ only
    because Fletcher & Close apply the sqrt(m_i/m_e) factor to the much larger
    *bulk expansion* velocity (tens of km/s), which is what makes their
    predicted field ~1-2 orders of magnitude larger.
    """
    if n_e <= 0 or T_eV <= 0 or area <= 0:
        return ChargeSeparation(n_e, T_eV, area, np.inf, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0)
    lam = debye_length(n_e, T_eV)
    w_pe = plasma_frequency(n_e)

    if closure == "debye":
        delta = separation_factor * lam
    elif closure == "calibrated":
        delta = separation_factor * CALIBRATED_XI * lam
    elif closure == "fletcher":
        # electrons acquire a bulk drift sqrt(mi/me) x the ion bulk drift and
        # are turned around by the ambipolar field after ~1/omega_pe.  Falls
        # back to the sound speed (== the Debye result) if no drift is given.
        v_i = v_drift if v_drift > 0 else np.sqrt(T_eV * EV / m_ion)
        v_e = min(np.sqrt(m_ion / M_ELECTRON) * v_i, 0.1 * C_LIGHT)
        delta = separation_factor * v_e / w_pe
    else:
        raise ValueError(
            f"unknown closure {closure!r}; expected 'debye' (conservative), "
            f"'calibrated' (fixed xi = 30, calibration withdrawn) or 'fletcher' (aggressive)")

    Q = E_CHARGE * n_e * area * lam
    p0 = Q * delta
    E_amb = T_eV * EV / (E_CHARGE * max(scale_length, lam))

    # damping: collisional + Landau + inhomogeneous dephasing
    g_coll = 0.5 * nu_ei
    k = 2.0 * np.pi / max(scale_length, lam)
    kl = k * lam
    if kl < 1e-3:
        g_landau = 0.0
    else:
        # Landau damping of a Langmuir wave, standard weak-damping form
        g_landau = (np.sqrt(np.pi / 8.0) * w_pe / kl**3
                    * np.exp(-1.0 / (2.0 * kl**2) - 1.5))
    # dephasing: shells within one scale length differ in omega_pe by
    # ~ omega_pe * (lambda/L) / 2 (since omega ~ n^1/2)
    g_deph = 0.5 * w_pe * lam / max(scale_length, lam)

    gamma = g_coll + g_landau + g_deph
    return ChargeSeparation(n_e, T_eV, area, lam, Q, delta, p0, w_pe,
                            gamma, E_amb)


# ---------------------------------------------------------------------------
# EMP result
# ---------------------------------------------------------------------------

@dataclass
class EMPResult:
    """Radiated field from the impact plasma."""
    f: np.ndarray             # Hz, positive frequencies
    E_spec: np.ndarray        # V/m/Hz, complex spectral density at the sensor
    t: np.ndarray             # s, time relative to the retarded trigger
    E_t: np.ndarray           # V/m
    B_t: np.ndarray           # T
    r_sensor: float           # m
    theta_deg: float
    sources: list             # list[ChargeSeparation]
    energy_radiated: float    # J
    peak_field: float         # V/m
    diagnostics: dict = field(default_factory=dict)
    #: Receiver bandwidth [Hz]. ``E_t``, ``B_t``, ``peak_field`` and
    #: ``energy_radiated`` are all the pulse as seen through it.
    bandwidth: float | None = None
    #: Grid and filtered spectra behind the waveform (independent of ``f``,
    #: which only sets how far the plotted spectrum extends).
    band_f: np.ndarray | None = None
    band_E_spec: np.ndarray | None = None
    band_B_spec: np.ndarray | None = None

    @property
    def spectral_peak(self) -> float | None:
        """Frequency of the maximum of |E(f)|, or None if it is not on the grid.

        The source spectrum rises towards the plasma frequency at the
        transition (~1e14 Hz), so on any grid ending below that the largest
        value sits at the last point. That is the edge of the grid, not a
        property of the pulse, and it is reported as None.
        """
        k = int(np.argmax(self.psd))
        return None if k >= int(0.99 * (len(self.f) - 1)) else float(self.f[k])

    @property
    def psd(self) -> np.ndarray:
        """|E(f)|^2, one-sided [V^2 m^-2 Hz^-2]."""
        return np.abs(self.E_spec) ** 2

    def band_fluence(self, f_lo: float, f_hi: float) -> float:
        """Integrated squared field in [f_lo, f_hi] [V^2 s / m^2].

        By Parseval's theorem on the one-sided spectrum,
        ``2 * integral_{f_lo}^{f_hi} |E(f)|^2 df = integral E_band(t)^2 dt``.
        This quantity is strictly invariant to FFT frequency resolution ``df``.
        """
        m = (self.f >= f_lo) & (self.f <= f_hi)
        if m.sum() < 2:
            return 0.0
        return float(2.0 * trapezoid(self.psd[m], self.f[m]))

    def band_field(self, f_lo: float, f_hi: float,
                   duration: float | None = None) -> float:
        """RMS field [V/m] in ``[f_lo, f_hi]`` over the pulse duration.

        Parameters
        ----------
        f_lo, f_hi : float
            Band edges [Hz].
        duration : float, optional
            Integration window [s] over which the RMS is defined. If omitted,
            uses the physical effective pulse duration
            ``T_eff = integral(E(t)^2 dt) / max(|E(t)|)^2`` computed from the
            time-domain waveform, which is invariant to the FFT resolution
            ``n_freq`` (unlike dividing by the arbitrary FFT window ``1/df``).
        """
        fluence = self.band_fluence(f_lo, f_hi)
        if fluence <= 0.0:
            return 0.0
        if duration is None:
            e_int = float(trapezoid(self.E_t ** 2, self.t))
            pk2 = float(self.peak_field ** 2)
            duration = e_int / pk2 if pk2 > 0.0 else 0.0
        if duration <= 0.0:
            return 0.0
        return float(np.sqrt(fluence / duration))

    def summary(self) -> str:
        bw = ("" if self.bandwidth is None
              else f" (0-{self.bandwidth/1e9:.3g} GHz receiver)")
        fpk = self.spectral_peak
        return "\n".join([
            f"EMP at r = {self.r_sensor:.3f} m, theta = {self.theta_deg:.0f} deg",
            f"  peak |E|            {self.peak_field:.3e} V/m{bw}",
            f"  peak |B|            {self.peak_field/C_LIGHT:.3e} T{bw}",
            f"  radiated energy     {self.energy_radiated:.3e} J{bw}",
            "  spectral peak       "
            + (f"{fpk:.3e} Hz" if fpk is not None else
               f"above {self.f[-1]:.1e} Hz (not on this grid)"),
            f"  band 100-500 MHz    {self.band_field(1e8, 5e8):.3e} V/m",
            f"  band 0.5-2 GHz      {self.band_field(5e8, 2e9):.3e} V/m",
        ])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

#: Default receiver bandwidth [Hz]: covers both Close et al. bands (315 and
#: 916 MHz) and is above the pass-band of ordinary spacecraft harness wiring.
DEFAULT_BANDWIDTH = 1.0e9


def _receiver_grid(bandwidth: float, n_freq: int):
    """(f, H): frequency grid and a receiver response flat to `bandwidth`.

    A cosine roll-off from B to 1.25 B rather than a brick wall, which would
    ring in the time domain.
    """
    f = np.linspace(0.0, 1.25 * bandwidth, n_freq)
    u = np.clip((f - bandwidth) / (0.25 * bandwidth), 0.0, 1.0)
    return f, 0.5 * (1.0 + np.cos(np.pi * u))


def _coherent_spectrum(w, p0, w0, gam, t):
    """Phase-coherent sum over the expansion, integrated through resonance.

    Evaluates ``P(w) = int p0 gam w0 / ((gam + i w)^2 + w0^2) dt``. The
    resonance at ``w = w0(t)`` is only ``gam`` wide (1e-2 to 1e-3 of w0), so
    sampling the integrand at a few hundred epochs leaves a comb of
    unresolved lines whose height depends on the sampling. Over one interval
    the coefficient varies slowly while w0 sweeps, and

        int dw0 / (s^2 + w0^2) = arctan(w0 / s) / s,     s = gam + i w,

    is exact. Re s > 0 keeps w0/s off the branch cut of arctan.
    """
    P = np.zeros_like(w, dtype=complex)
    for k in range(len(t) - 1):
        a, b = w0[k], w0[k + 1]
        dt = t[k + 1] - t[k]
        s = np.sqrt(gam[k] * gam[k + 1]) + 1j * w
        c = np.sqrt(p0[k] * p0[k + 1] * gam[k] * gam[k + 1] * a * b) * dt
        if abs(b - a) > 1e-9 * a:
            P += c / (b - a) * (np.arctan(b / s) - np.arctan(a / s)) / s
        else:
            P += c / (s**2 + a * b)
    return P


def simulate_emp(exp: ExpansionResult,
                 r_sensor: float = 0.30,
                 theta_deg: float = 90.0,
                 f_max: float = 5.0e9,
                 n_freq: int = 4096,
                 separation_factor: float = 1.0,
                 closure: str = "debye",
                 coherent: bool = True,
                 n_epochs: int = 120,
                 include_near_field: bool = False,
                 ground_plane: bool = False,
                 apply_plasma_cutoff: bool = False,
                 rng_seed: int = 0,
                 bandwidth: float = DEFAULT_BANDWIDTH) -> EMPResult:
    """Radiated EMP at a sensor, from the Stage-2 expansion history.

    The plume is integrated over `n_epochs` epochs from the collisional ->
    collisionless transition onward. At each epoch the local dipole oscillator
    has lifetime ``1 / gamma``, so an interval ``dt`` contains ``gamma * dt``
    coherence lifetimes:

    * ``coherent=True`` (upper bound): amplitudes sum in phase as the
      continuous integral ``integral P(t, w) gamma(t) dt``, evaluated in
      closed form across each interval (see `_coherent_spectrum`).
    * ``coherent=False`` (lower bound): powers sum incoherently with random
      phases and amplitude weight ``sqrt(gamma * dt)``, converging in mean
      square to ``integral |P(t, w)|^2 gamma(t) dt``. Sampled at the epochs,
      so its spectrum is a comb unless ``n_epochs`` resolves the linewidth.

    Parameters
    ----------
    exp : ExpansionResult
    r_sensor : float
        Sensor standoff [m].  Close et al. (2013) used patch antennas at
        0.30 m, which is why that is the default.
    theta_deg : float
        Angle from the dipole axis (the surface normal).  90 deg is broadside
        (maximum), 0 deg is on-axis (null).
    f_max, n_freq : float, int
        Extent and resolution of the reported spectrum ``E_spec``. They do
        not affect the waveform or any peak value.
    bandwidth : float
        Receiver bandwidth [Hz] through which the waveform, peak fields,
        radiated energy and Stage-4 coupling are evaluated. It has to be
        stated: the source spectrum rises all the way to ~1e14 Hz, so a
        "peak field" without a bandwidth has no definite value.
    separation_factor, closure :
        Passed to `separation_from_shell`.
    coherent : bool
        Sum contributions with a common phase (coherent, upper bound) or
        with random phases (incoherent, lower bound).
    include_near_field : bool
        Include the exact induction (1/r^2) and electrostatic (1/r^3) terms
        in ``E_spec`` and ``B_t``. Default False (pure far-field 1/r,
        ``B = E/c``) for compatibility with far-field reconstructions; see
        ``dipole_field`` and ``emission_at_frequency`` for exact near-field
        narrowband evaluation.
    ground_plane : bool
        Include the 2x conducting-surface image dipole enhancement for a
        dipole oriented normal to a metallic target panel (default False).
    apply_plasma_cutoff : bool
        Attenuate each epoch's radiated spectrum by WKB escape transmission
        through the local plume layer (`propagation.transmission`), enforcing
        evanescence below the local plasma cutoff (default False).
    """
    _warn_if_calibrated(closure)
    if not exp.transition:
        raise ValueError(
            "No collisional->collisionless transition found in the expansion "
            "history; there is no EMP source. Extend t_end or check Stage 1.")

    t0 = exp.transition["t"]
    sel = np.where(exp.t >= t0)[0]
    if sel.size < 4:
        raise ValueError("Too few expansion samples after the transition.")

    idx = np.unique(np.linspace(sel[0], len(exp.t) - 1,
                                min(n_epochs, sel.size)).astype(int))
    ts = exp.t[idx]
    dts = np.empty(len(idx))
    if len(idx) == 1:
        dts[0] = max(float(exp.t[-1] - t0), 1e-30)
    else:
        dts[0] = 0.5 * (ts[1] - ts[0])
        dts[-1] = 0.5 * (ts[-1] - ts[-2])
        if len(idx) > 2:
            dts[1:-1] = 0.5 * (ts[2:] - ts[:-2])

    f = np.linspace(0.0, f_max, n_freq)
    f_band, H = _receiver_grid(bandwidth, n_freq)

    m_ion = exp.material.m_atom
    sources: list[ChargeSeparation] = []
    keep, L_src = [], []
    for k, i in enumerate(idx):
        n_e = exp.n_e[i]
        if n_e <= 0 or exp.T_eV[i] <= 0:
            continue
        Rr, Rz = exp.R_r[i], exp.R_z[i]
        # Coherent area: the leading hemisphere of the ellipsoid.
        area = 2.0 * np.pi * Rr * Rz
        L = np.sqrt(Rr * Rz)                      # density scale length
        v_bulk = float(np.hypot(exp.v_r[i], exp.v_z[i]))
        cs = separation_from_shell(
            n_e, exp.T_eV[i], area, exp.nu_ei[i], L,
            separation_factor=separation_factor, closure=closure,
            m_ion=m_ion, v_drift=v_bulk)
        if cs.p0 <= 0 or cs.omega <= 0:
            continue
        sources.append(cs)
        keep.append(k)
        L_src.append(L)
    if not sources:
        raise ValueError("No radiating shells found.")

    p0s = np.array([c.p0 for c in sources])
    w0s = np.array([c.omega for c in sources])
    gams = np.array([c.gamma for c in sources])
    t_src = ts[keep]

    def escape(w, k):
        """WKB attenuation across one density scale length at epoch k."""
        from .propagation import refractive_index
        i = idx[keep[k]]
        N_ref = refractive_index(np.maximum(w, 1e-30), exp.n_e[i],
                                 exp.nu_ei[i])
        kappa = np.maximum(np.imag(N_ref) * w / C_LIGHT, 0.0)
        return np.exp(-np.minimum(kappa * L_src[k], 700.0))

    def dipole_spectrum(w):
        if coherent:
            if not apply_plasma_cutoff:
                return _coherent_spectrum(w, p0s, w0s, gams, t_src)
            P = np.zeros_like(w, dtype=complex)
            for k in range(len(p0s) - 1):
                sl = slice(k, k + 2)
                P += (_coherent_spectrum(w, p0s[sl], w0s[sl], gams[sl],
                                         t_src[sl])
                      * np.sqrt(escape(w, k) * escape(w, k + 1)))
            return P
        rng = np.random.default_rng(rng_seed)
        P = np.zeros_like(w, dtype=complex)
        for k, (p0, w0, g) in enumerate(zip(p0s, w0s, gams)):
            # Fourier transform of p0 exp(-g t) sin(w0 t) H(t)
            c = p0 * w0 / ((g + 1j * w) ** 2 + w0**2)
            if apply_plasma_cutoff:
                c = c * escape(w, k)
            phase = np.exp(1j * rng.uniform(0, 2 * np.pi))
            P += c * np.sqrt(max(g * float(dts[keep[k]]), 0.0)) * phase
        return P

    image_factor = 2.0 if ground_plane else 1.0
    sin_th = np.sin(np.radians(theta_deg))

    def fields(w, P_eff):
        """(E, B) spectra at the sensor from the dipole spectrum."""
        if include_near_field:
            k_w = w / C_LIGHT
            r = r_sensor
            # Exact dipole transverse field (Jackson eq. 9.18, exp(+iwt) ->
            # -iwt Fourier convention: d/dt -> +i*w, so
            # E_rad = -w^2/(4 pi eps0 c^2 r)).
            E = (sin_th / (4.0 * np.pi * EPS_0)
                 * (-k_w**2 / r + 1j * k_w / r**2 + 1.0 / r**3) * P_eff)
            B = (MU_0 * sin_th / (4.0 * np.pi)
                 * (-w * k_w / r + 1j * w / r**2) * P_eff)
            E[0] = B[0] = 0.0
            return E, B
        # E(w) = -mu0 sin(theta) w^2 P(w) / (4 pi r)
        E = -MU_0 * sin_th * w**2 * P_eff / (4.0 * np.pi * r_sensor)
        return E, E / C_LIGHT

    P_eff = image_factor * dipole_spectrum(2.0 * np.pi * f)
    E_spec, B_spec = fields(2.0 * np.pi * f, P_eff)

    # --- what the receiver sees, on its own grid --------------------------
    w = 2.0 * np.pi * f_band
    P_band = H * image_factor * dipole_spectrum(w)
    E_band, B_band = fields(w, P_band)

    # Inverse FFT, zero-padded 4x so the peak is not missed between samples.
    # The filter has a short acausal precursor, which an FFT wraps to the end
    # of the window; rolling the record puts it before t = 0 where it belongs.
    df = f_band[1] - f_band[0]
    n_t = 8 * (n_freq - 1)
    lead = n_t // 16
    t = (np.arange(n_t) - lead) / (n_t * df)
    E_t = np.roll(np.fft.irfft(E_band, n=n_t) * n_t * df, lead)
    B_t = (np.roll(np.fft.irfft(B_band, n=n_t) * n_t * df, lead)
           if include_near_field else E_t / C_LIGHT)

    # --- radiated energy: Larmor integrated over the source spectrum -----
    # Over the upper half-space (with ground_plane=True) radiated energy is
    # half of the 4 pi integral of the 2x image field = 2x free-space energy.
    half_space = 0.5 if ground_plane else 1.0
    dUdw = half_space * MU_0 * w**4 * np.abs(P_band) ** 2 / (6.0 * np.pi**2 * C_LIGHT)
    U = float(trapezoid(dUdw, w))

    return EMPResult(
        f=f, E_spec=E_spec, t=t, E_t=E_t, B_t=B_t,
        r_sensor=r_sensor, theta_deg=theta_deg, sources=sources,
        energy_radiated=U, peak_field=float(np.max(np.abs(E_t))),
        diagnostics={
            "t_transition": t0, "n_sources": len(sources),
            "closure": closure, "coherent": coherent,
            "include_near_field": include_near_field,
            "ground_plane": ground_plane,
            "apply_plasma_cutoff": apply_plasma_cutoff,
            "separation_factor": separation_factor,
            "omega_peak": float(sources[0].omega),
            # False: the plume was not followed until its plasma frequency
            # fell into the receiver band, so only the off-resonant tail is
            # present. Extend t_end.
            "resonance_in_band": bool(w0s.min() < 2.0 * np.pi * bandwidth),
            "f_pe_transition": exp.transition["f_pe"],
            "dipole_moments": np.array([s.p0 for s in sources]),
            "omegas": np.array([s.omega for s in sources]),
            "gammas": np.array([s.gamma for s in sources]),
            "P_spec": P_eff,
            "B_spec": B_spec,
        },
        bandwidth=float(bandwidth), band_f=f_band,
        band_E_spec=E_band, band_B_spec=B_band,
    )


# ---------------------------------------------------------------------------
# Exact (near + far field) dipole radiation
# ---------------------------------------------------------------------------

def dipole_field(p_amp: float, omega: float, r: float,
                 theta_deg: float = 90.0) -> dict:
    """Exact field of a harmonic point dipole, all terms retained.

    Jackson (3rd ed.) eq. 9.18.  For theta = 90 deg,

        |E| = (p / 4 pi eps0) sqrt[ (k^2/r - 1/r^3)^2 + (k/r^2)^2 ] sin(theta)

    The near-field (1/r^3) and induction (1/r^2) terms are *not* negligible
    for the geometry of real impact experiments: at 315 MHz the free-space
    wavelength is 0.95 m, so a patch antenna 0.30 m away sits at kr ~ 2 and is
    formally in the transition zone.  Reporting only the far-field 1/r term
    there is a ~10% error, and much larger for lower frequencies or closer
    sensors.
    """
    if r <= 0 or omega <= 0 or p_amp == 0:
        return {"E": 0.0, "B": 0.0, "kr": 0.0, "far_field": False}
    k = omega / C_LIGHT
    sin_t = np.sin(np.radians(theta_deg))
    radial = np.sqrt((k**2 / r - 1.0 / r**3) ** 2 + (k / r**2) ** 2)
    E = p_amp * radial * sin_t / (4.0 * np.pi * EPS_0)
    # magnetic field: (1/r) and (1/r^2) terms only
    B = (MU_0 * omega * p_amp * sin_t / (4.0 * np.pi)
         * np.sqrt((k / r) ** 2 + (1.0 / r**2) ** 2))
    return {"E": float(E), "B": float(B), "kr": float(k * r),
            "far_field": bool(k * r > 3.0),
            "far_field_only_E": float(p_amp * k**2 * sin_t
                                      / (4.0 * np.pi * EPS_0 * r))}


# ---------------------------------------------------------------------------
# Resonant-shell view: what an antenna at a given frequency actually sees
# ---------------------------------------------------------------------------

def resonant_density(f_Hz: float) -> float:
    """Electron density [m^-3] whose plasma frequency equals f_Hz."""
    w = 2.0 * np.pi * f_Hz
    return w**2 * EPS_0 * M_ELECTRON / E_CHARGE**2


def emission_at_frequency(exp: ExpansionResult, f_Hz: float,
                          r_sensor: float = 0.30,
                          theta_deg: float = 90.0,
                          separation_factor: float = 1.0,
                          closure: str = "debye",
                          bandwidth_fraction: float = 0.1,
                          ground_plane: bool = False) -> dict:
    """Field a narrowband antenna at `f_Hz` would see.

    Only the part of the plume with omega_pe ~ 2 pi f radiates into that band
    and can escape (a wave below the local plasma frequency is evanescent).
    This function locates the epoch at which the plume's peak electron density
    passes through the resonant value and evaluates the dipole there.

    This is the correct comparison with the Close et al. (2013) patch-antenna
    measurements at 315 MHz and 916 MHz.
    """
    _warn_if_calibrated(closure)
    n_res = resonant_density(f_Hz)
    n_e = exp.n_e
    if n_res > np.nanmax(n_e) or n_res < np.nanmin(n_e[n_e > 0]):
        return {"f": f_Hz, "n_resonant": n_res, "reached": False,
                "E": 0.0, "note": "resonant density never reached"}

    # n_e falls monotonically after the peak; find the crossing.
    k = int(np.argmin(np.abs(np.log(np.maximum(n_e, 1e-300))
                             - np.log(n_res))))
    Rr, Rz = exp.R_r[k], exp.R_z[k]
    area = 2.0 * np.pi * Rr * Rz
    L = np.sqrt(Rr * Rz)
    cs = separation_from_shell(n_e[k], exp.T_eV[k], area, exp.nu_ei[k], L,
                               separation_factor=separation_factor,
                               closure=closure, m_ion=exp.material.m_atom,
                               v_drift=float(np.hypot(exp.v_r[k], exp.v_z[k])))
    w0 = cs.omega
    image_factor = 2.0 if ground_plane else 1.0
    fld = dipole_field(image_factor * cs.p0, w0, r_sensor, theta_deg)

    # Fraction of the pulse energy that falls inside the antenna band.  The
    # emission is a damped oscillation of angular HWHM gamma (rad/s), i.e. a
    # Lorentzian of HWHM gamma/(2 pi) in Hz (FWHM gamma/pi); integrating over
    # [f0 - bw/2, f0 + bw/2] gives (2/pi) arctan((bw/2) / (gamma/(2 pi)))
    # = (2/pi) arctan(pi * bw / gamma).
    bw = bandwidth_fraction * f_Hz
    q_factor = w0 / (2.0 * cs.gamma) if cs.gamma > 0 else np.inf
    frac = float(min(1.0, (2.0 / np.pi)
                     * np.arctan(np.pi * bw / max(cs.gamma, 1e-30))))
    return {
        "f": f_Hz, "n_resonant": n_res, "reached": True,
        "t": float(exp.t[k]), "index": k,
        "n_e": float(n_e[k]), "T_eV": float(exp.T_eV[k]),
        "R_r": float(Rr), "R_z": float(Rz),
        "lambda_De": cs.lambda_De, "Q_separated": cs.Q,
        "delta": cs.delta, "p0": image_factor * cs.p0,
        "ground_plane": ground_plane,
        "omega": w0, "gamma": cs.gamma, "Q_factor": q_factor,
        "E_peak": fld["E"], "E_far_field_only": fld["far_field_only_E"],
        "E_in_band": fld["E"] * np.sqrt(frac), "band_fraction": frac,
        "B_peak": fld["B"], "kr": fld["kr"], "far_field": fld["far_field"],
        "wavelength": C_LIGHT / f_Hz,
        "dipole_approx_valid": bool(L < 0.1 * C_LIGHT / f_Hz),
    }


# ---------------------------------------------------------------------------
# Scaling checks
# ---------------------------------------------------------------------------

def field_decay(E_ref: float, r_ref: float, r: float,
                exponent: float = 1.0) -> float:
    """Field at range r given a reference.

    A true far-field dipole falls as 1/r.  Fletcher & Close measure d^-0.73 in
    their 2D simulations (between the cylindrical d^-1/2 and spherical d^-1
    limits, as expected for a 2D geometry), and Fletcher (2021) quotes r^-1/2
    for the direction perpendicular to the plume axis.  `exponent` lets a
    measured decay law be substituted.
    """
    return E_ref * (r_ref / r) ** exponent


__all__ = ["CALIBRATED_XI", "CALIBRATION_SOURCE",
    "ChargeSeparation", "EMPResult", "separation_from_shell", "simulate_emp",
    "dipole_field", "resonant_density", "emission_at_frequency",
    "field_decay",
]
