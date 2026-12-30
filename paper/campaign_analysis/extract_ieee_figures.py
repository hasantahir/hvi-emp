#!/usr/bin/env python3
"""Extract IEEE Transactions quantitative tables and publication figures from
the completed BLACKBEAR Christmas campaign:
  1. PIConGPU 3D3V velocity scaling (32-72 km/s + 320^3 VV&UQ)
  2. Coupled M2C -> WarpX 25.03 2D-RZ Theta-Implicit EMP waveform & spectrum
  3. miluphcuda CUDA SPH oblique-vs-normal & velocity scaling (non-ideal Saha)
  4. Idefix MHD cavity follow-up (ideal vs resistive vs 3D B_perp vs Raizer)
"""

from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

sys.path.insert(0, "/home/hasan/hvi-emp")
from hvi_emp.constants import C_LIGHT, MU_0
from hvi_emp.emp import simulate_emp
from hvi_emp.pipeline import run_scenario
from hvi_emp.solvers.idefix_stage2 import (
    cavity_radius,
    fletcher_idefix_config,
    read_idefix_vtk,
)
from hvi_emp.solvers.picongpu_stage3 import PIConGPUConfig

OUT = Path("/home/hasan/hvi-emp/runs/christmas_analysis")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

summary_all: dict = {}

# =========================================================================
# 1. PIConGPU 3D3V VELOCITY SCALING (32, 40, 50, 60, 72 km/s + 320^3 VV&UQ)
# =========================================================================
print("=== 1. PIConGPU Velocity Scaling ===", flush=True)
pic_cases = [
    (32.0, "run_ambipolar_v32_256_probes.npz", "256^3"),
    (40.0, "run_ambipolar_v40_256_probes.npz", "256^3"),
    (50.0, "run_ambipolar_256_probes.npz",     "256^3"),
    (60.0, "run_ambipolar_v60_256_probes.npz", "256^3"),
    (72.0, "run_ambipolar_v72_256_probes.npz", "256^3"),
    (50.0, "run_ambipolar_320_probes.npz",     "320^3"),
]
arch = Path("/home/hasan/hvi-emp/full_chain/pic/probes_archive")
pic_rows = []
waveforms = {}

for v_kms, fname, grid_lbl in pic_cases:
    d = np.load(arch / fname)
    t = d["t"].astype(np.float64)
    E = d["E"].astype(np.float64)
    B = d["B"].astype(np.float64)
    pos = d["position"].astype(np.float64)

    sc = run_scenario("Fe", "Al", mass=1e-12, velocity=v_kms * 1e3, angle_deg=0.0, t_end=1e-5)
    mc = 320 if "320" in grid_lbl else 256
    cfg = PIConGPUConfig.from_expansion(sc.expansion, max_cells=mc, gpu_memory_GB=32.0)
    ext = cfg.grid()["extent"]
    centre = np.array([0.5 * ext, 0.15 * ext, 0.5 * ext])

    rvec = pos - centre[None, :]
    rmag = np.linalg.norm(rvec, axis=1)
    rhat = rvec / np.maximum(rmag[:, None], 1e-30)
    cos_th = rhat[:, 1]
    r_target = 0.375 * ext
    cand = (np.abs(cos_th) < 0.08) & (np.abs(rmag - r_target) < 0.04 * ext)
    if not np.any(cand):
        cand = (np.abs(cos_th) < 0.15) & (rmag > 0.25 * ext) & (rmag < 0.45 * ext)
    idxs = np.where(cand)[0]
    best_i = idxs[np.argmin(np.abs(rmag[idxs] - r_target) + 0.2 * ext * np.abs(cos_th[idxs]))]
    r_p = float(rmag[best_i])
    u_r = rhat[best_i]

    E_p = E[best_i]
    B_p = B[best_i]
    E_long = np.sum(E_p * u_r[None, :], axis=-1)
    E_tr = np.linalg.norm(E_p - E_long[:, None] * u_r[None, :], axis=-1)
    cB = C_LIGHT * np.linalg.norm(B_p, axis=-1)

    dt_dump = float(np.median(np.diff(t)))
    freqs = np.fft.rfftfreq(len(t), dt_dump)
    spec_cB = np.abs(np.fft.rfft(cB - cB.mean()))
    f_peak_ghz = float(freqs[1 + int(np.argmax(spec_cB[1:]))]) / 1e9

    E_tr_pk = float(E_tr.max())
    cB_pk = float(cB.max())
    ratio_EB = E_tr_pk / max(cB_pk, 1e-30)
    E_030 = cB_pk * (r_p / 0.30)

    e_deb = float(simulate_emp(sc.expansion, r_sensor=0.30, theta_deg=90.0, closure="debye").peak_field)
    e_cal = float(simulate_emp(sc.expansion, r_sensor=0.30, theta_deg=90.0, closure="calibrated").peak_field)
    e_flt = float(simulate_emp(sc.expansion, r_sensor=0.30, theta_deg=90.0, closure="fletcher").peak_field)

    row = dict(
        v_kms=v_kms, grid=grid_lbl, r_probe_m=r_p, E_tr_peak=E_tr_pk,
        cB_peak=cB_pk, E_tr_over_cB=ratio_EB, E_scaled_030m=E_030,
        f_peak_GHz=f_peak_ghz, red_debye=e_deb, red_calibrated=e_cal, red_fletcher=e_flt,
    )
    pic_rows.append(row)
    print(
        f"  v={v_kms:4.0f} ({grid_lbl}) r={r_p:.3f}m | E_tr={E_tr_pk:.3f} cB={cB_pk:.3f} "
        f"E/cB={ratio_EB:.2f} | E@0.3m={E_030:.3f} V/m | cal={e_cal:.3f} V/m | f_pk={f_peak_ghz:.2f} GHz",
        flush=True,
    )
    if grid_lbl == "256^3" and v_kms in (32.0, 50.0, 72.0):
        waveforms[v_kms] = (t * 1e9, cB * (r_p / 0.30), freqs / 1e9, spec_cB * (r_p / 0.30))

p256 = [r for r in pic_rows if r["grid"] == "256^3"]
vs = np.array([r["v_kms"] for r in p256])
es = np.array([r["E_scaled_030m"] for r in p256])
lv, le = np.log(vs), np.log(es)
slope, intercept = np.polyfit(lv, le, 1)
resid = le - (slope * lv + intercept)
s_err = float(np.sqrt(np.sum(resid**2) / max(len(vs) - 2, 1)) / np.sqrt(np.sum((lv - lv.mean())**2)))
r2 = 1.0 - float(np.sum(resid**2) / np.sum((le - le.mean())**2))

es_cal = np.array([r["red_calibrated"] for r in p256])
slope_cal, _ = np.polyfit(lv, np.log(es_cal), 1)
print(f"  => PIConGPU 3D3V velocity exponent: beta_PIC = {slope:.2f} +/- {s_err:.2f} (R^2 = {r2:.3f})", flush=True)
print(f"  => Reduced calibrated exponent   : beta_red = {slope_cal:.2f}", flush=True)

with open(OUT / "picongpu_velocity_scaling.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(pic_rows[0].keys()))
    w.writeheader()
    w.writerows(pic_rows)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))
v_grid = np.linspace(30.0, 76.0, 100)
ax1.fill_between(
    vs, [r["red_debye"] for r in p256], [r["red_fletcher"] for r in p256],
    color="#cbd5e1", alpha=0.55, label=r"Reduced closure bracket ($\xi = 1\text{--}191$)",
)
ax1.plot(vs, es_cal, "--", color="#0f766e", lw=1.8,
         label=rf"Reduced calibrated ($\xi=30$, $\beta={slope_cal:.2f}$)")
ax1.loglog(vs, es, "o", color="#b91c1c", ms=7, zorder=5,
           label=r"PIConGPU 3D3V ($256^3$, $J_0=0$)")
ax1.loglog(v_grid, np.exp(intercept) * v_grid**slope, "-", color="#b91c1c", lw=1.8,
           label=rf"PIC fit: $E \propto v^{{{slope:.2f}\pm{s_err:.2f}}}$ ($R^2={r2:.2f}$)")
p320 = [r for r in pic_rows if r["grid"] == "320^3"][0]
e320_val = p320["E_scaled_030m"]
ax1.loglog([p320["v_kms"]], [e320_val], "s", color="#1d4ed8", ms=7, zorder=6,
           label=rf"PIConGPU $320^3$ VV&UQ ({e320_val:.2f} V/m)")
e50 = [r["E_scaled_030m"] for r in p256 if r["v_kms"] == 50.0][0]
ax1.loglog(v_grid, e50 * (v_grid / 50.0)**3.48, ":", color="#334155", lw=1.5,
           label=r"Close et al. (2013) slope ($\beta=3.48$)")
ax1.set_xlabel("Impact velocity $v$ [km/s]")
ax1.set_ylabel(r"Broadside radiated $r\cdot c|B|/0.30\,\mathrm{m}$ [V/m]")
ax1.set_title("(a) 3D3V PIConGPU Velocity Scaling vs. Reduced Closures")
ax1.set_xticks([32, 40, 50, 60, 72])
ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
ax1.get_xaxis().set_minor_formatter(mticker.NullFormatter())
ax1.legend(loc="lower right", framealpha=0.92)

colors_wf = {32.0: "#2563eb", 50.0: "#0f766e", 72.0: "#b91c1c"}
for vv in (32.0, 50.0, 72.0):
    t_ns, sig, fg, sp = waveforms[vv]
    ax2.plot(t_ns, sig, color=colors_wf[vv], lw=1.4,
             label=f"{vv:.0f} km/s (peak {sig.max():.2f} V/m)")
ax2.set_xlabel("Time $t$ [ns]")
ax2.set_ylabel(r"Radiated $c|B|$ scaled to $0.30\,\mathrm{m}$ [V/m]")
ax2.set_title(r"(b) Broadside Far-Field Waveforms ($256^3$, Ambipolar)")
ax2.legend(loc="upper right", framealpha=0.92)
plt.tight_layout()
plt.savefig(OUT / "fig_picongpu_velocity_scaling.png")
plt.close(fig)

summary_all["picongpu"] = {
    "beta_pic": float(slope), "beta_pic_se": float(s_err), "r2": float(r2),
    "beta_reduced_cal": float(slope_cal), "rows": pic_rows,
}

# =========================================================================
# 2. WARPX 25.03 COUPLED M2C -> PIC 2D-RZ EMP (warpx_al32_c20)
# =========================================================================
print("=== 2. WarpX 25.03 Coupled M2C -> 2D-RZ EMP ===", flush=True)
import openpmd_api as io

wdir = Path("/home/hasan/hvi-emp/runs/m2c_c20/al_al_v32kms/warpx")
wplan = json.loads((wdir / "plan.json").read_text())["plan"]
probe_rs = [12.0, float(wplan["probe_r"][0]), float(wplan["probe_r"][1])]
probe_z = float(wplan["probe_z"])

series = io.Series(str(wdir / "diags" / "fields" / "openpmd_%T.bp5"), io.Access.read_only)
its = sorted(list(series.iterations))
t_w = np.zeros(len(its))
Er_tr = np.zeros((len(probe_rs), len(its)))
Ez_tr = np.zeros((len(probe_rs), len(its)))
Bt_tr = np.zeros((len(probe_rs), len(its)))

it0 = series.iterations[its[0]]
z_off, r_off = [float(x) for x in it0.meshes["E"].grid_global_offset]
dz_w, dr_w = [float(x) for x in it0.meshes["E"].grid_spacing]
nz_w, nr_w = it0.meshes["E"]["r"].shape[1], it0.meshes["E"]["r"].shape[2]
iz_p = int(np.clip(round((probe_z - z_off) / dz_w), 0, nz_w - 1))
ir_ps = [int(np.clip(round((rp - r_off) / dr_w), 0, nr_w - 1)) for rp in probe_rs]

peak_snap_idx = 0
peak_cB_global = -1.0

for k, it_num in enumerate(its):
    it = series.iterations[it_num]
    t_w[k] = float(it.time * it.time_unit_SI)
    Er = it.meshes["E"]["r"][0, iz_p, :]
    Ez = it.meshes["E"]["z"][0, iz_p, :]
    Bt = it.meshes["B"]["t"][0, iz_p, :]
    series.flush()
    for j, ir in enumerate(ir_ps):
        Er_tr[j, k] = float(Er[ir])
        Ez_tr[j, k] = float(Ez[ir])
        Bt_tr[j, k] = float(Bt[ir])
    if abs(C_LIGHT * Bt_tr[1, k]) > peak_cB_global:
        peak_cB_global = abs(C_LIGHT * Bt_tr[1, k])
        peak_snap_idx = k

it_pk = series.iterations[its[peak_snap_idx]]
Bt_2d = it_pk.meshes["B"]["t"][0, :, :]
series.flush()
snap_cB = C_LIGHT * np.array(Bt_2d, dtype=np.float64)
series.close()

dt_w = float(np.median(np.diff(t_w)))
fw = np.fft.rfftfreq(len(t_w), dt_w)
w_rows = []
for j, rp in enumerate(probe_rs):
    cBt = C_LIGHT * Bt_tr[j]
    Ez_j = Ez_tr[j]
    Er_j = Er_tr[j]
    spec = np.abs(np.fft.rfft(cBt - cBt.mean()))
    f_pk_mhz = float(fw[1 + int(np.argmax(spec[1:]))]) / 1e6
    e_tr_pk = float(np.max(np.abs(Ez_j)))
    cb_pk = float(np.max(np.abs(cBt)))
    er_pk = float(np.max(np.abs(Er_j)))
    ratio_w = e_tr_pk / max(cb_pk, 1e-30)
    row = dict(
        probe_r_m=rp, probe_z_m=probe_z,
        peak_Er_V_m=er_pk, peak_Ez_V_m=e_tr_pk, peak_cBtheta_V_m=cb_pk,
        Ez_over_cB=ratio_w, r_times_cB_V=rp * cb_pk, f_peak_MHz=f_pk_mhz,
    )
    w_rows.append(row)
    print(
        f"  r={rp:5.2f} m: max|Ez|={e_tr_pk:.3e} V/m, max|cB_t|={cb_pk:.3e} V/m, "
        f"|Ez|/|cB|={ratio_w:.2f}, r*cB={rp*cb_pk:.3e} V, f_pk={f_pk_mhz:.2f} MHz",
        flush=True,
    )

with open(OUT / "warpx_al32_c20_emp.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(w_rows[0].keys()))
    w.writeheader()
    w.writerows(w_rows)

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
axes[0].plot(t_w * 1e6, Ez_tr[1], color="#1d4ed8", lw=1.2,
             label=rf"$E_z$ ($r={probe_rs[1]:.1f}\,\mathrm{{m}}$)")
axes[0].plot(t_w * 1e6, C_LIGHT * Bt_tr[1], "--", color="#dc2626", lw=1.2,
             label=rf"$cB_\theta$ ($r={probe_rs[1]:.1f}\,\mathrm{{m}}$)")
axes[0].plot(t_w * 1e6, C_LIGHT * Bt_tr[2], color="#0f766e", lw=1.1, alpha=0.85,
             label=rf"$cB_\theta$ ($r={probe_rs[2]:.1f}\,\mathrm{{m}}$)")
axes[0].set_xlabel(r"Time $t$ [$\mu$s]")
axes[0].set_ylabel("Electric / Magnetic Field [V/m]")
axes[0].set_title("(a) Coupled WarpX 2D-RZ Probe Waveforms")
axes[0].legend(loc="upper right", framealpha=0.92)

for j, col in [(1, "#1d4ed8"), (2, "#0f766e")]:
    cBt = C_LIGHT * Bt_tr[j]
    sp = np.abs(np.fft.rfft(cBt - cBt.mean())) / len(t_w)
    fpk = w_rows[j]["f_peak_MHz"]
    axes[1].semilogy(fw[1:] / 1e6, np.maximum(sp[1:], 1e-12), color=col, lw=1.3,
                     label=rf"$r = {probe_rs[j]:.1f}\,\mathrm{{m}}$ (peak {fpk:.1f} MHz)")
axes[1].set_xlabel("Frequency $f$ [MHz]")
axes[1].set_ylabel(r"Spectral Amplitude $|c\tilde{B}_\theta(f)|$ [V/m]")
axes[1].set_title("(b) Radiated RF Spectrum (Theta-Implicit)")
axes[1].legend(loc="upper right", framealpha=0.92)

z_ax = z_off + (np.arange(nz_w) + 0.5) * dz_w
r_ax = r_off + (np.arange(nr_w) + 0.5) * dr_w
vmax_s = float(np.percentile(np.abs(snap_cB), 99.5)) or 1.0
im = axes[2].pcolormesh(r_ax, z_ax, snap_cB, shading="auto", cmap="RdBu_r",
                        vmin=-vmax_s, vmax=vmax_s)
for rp in probe_rs[1:]:
    axes[2].plot([rp], [probe_z], "k*", ms=8)
axes[2].set_xlabel("Radius $r$ [m]")
axes[2].set_ylabel("Axial $z$ [m] (PEC wall at $z=0$)")
axes[2].set_title(rf"(c) $cB_\theta(r,z)$ at $t={t_w[peak_snap_idx]*1e6:.2f}\,\mu\mathrm{{s}}$")
cb = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
cb.set_label(r"$cB_\theta$ [V/m]")
plt.tight_layout()
plt.savefig(OUT / "fig_warpx_coupled_emp.png")
plt.close(fig)

summary_all["warpx_al32_c20"] = {
    "n_dumps": len(its), "t_end_us": float(t_w[-1] * 1e6), "dt_dump_ns": float(dt_w * 1e9),
    "f_nyq_MHz": float(fw[-1] / 1e6), "probes": w_rows,
}

# =========================================================================
# 3. MILUPHCUDA CUDA SPH OBLIQUE VS NORMAL & VELOCITY SCALING
# =========================================================================
print("=== 3. miluphcuda CUDA SPH Scaling ===", flush=True)
sph_specs = [
    ("al30_normal0",   "30 km/s, 0° (normal)",  "#2563eb", "--"),
    ("al30_oblique30", "30 km/s, 30° (oblique)", "#0f766e", "-"),
    ("al50_oblique30", "50 km/s, 30° (oblique)", "#dc2626", "-"),
]
sph_summary = []
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
for key, lbl, col, ls in sph_specs:
    d = json.loads((Path("/home/hasan/hvi-emp/runs/sph_fletcher") / key / "summary.json").read_text())
    h = d["history"]
    t_ns = np.array([x["time_s"] * 1e9 for x in h])
    Q_mC = np.array([x["total_charge_3d_equiv_C"] * 1e3 for x in h])
    Tm = np.array([x["T_eV_mean"] for x in h])
    Zb = np.array([x["Zbar_mean"] for x in h])
    ve = np.array([x["v_expansion_mean_m_s"] / 1e3 for x in h])

    axes[0, 0].plot(t_ns, Q_mC, color=col, ls=ls, lw=1.8, label=lbl)
    axes[0, 1].plot(t_ns, Tm, color=col, ls=ls, lw=1.8, label=lbl)
    axes[1, 0].plot(t_ns, Zb, color=col, ls=ls, lw=1.8, label=lbl)
    axes[1, 1].plot(t_ns, ve, color=col, ls=ls, lw=1.8, label=lbl)

    bf = d["best_frame"]
    sph_summary.append({
        "case": key, "label": lbl, "t_end_ns": float(t_ns[-1]),
        "n_plume": bf["n_plume"], "Q_3d_equiv_mC": bf["total_charge_3d_equiv_C"] * 1e3,
        "T_eV_mean": bf["T_eV_mean"], "T_eV_max": bf["T_eV_max"],
        "Zbar_mean": bf["Zbar_mean"], "v_exp_kms": bf["v_expansion_mean_m_s"] / 1e3,
    })
    print(f"  {key:16s}: Q={bf['total_charge_3d_equiv_C']*1e3:.3f} mC | T_mean={bf['T_eV_mean']:.2f} eV | Zbar={bf['Zbar_mean']:.4f} | v_exp={bf['v_expansion_mean_m_s']/1e3:.2f} km/s", flush=True)

axes[0, 0].set_ylabel(r"Free Plume Charge $Q_{\mathrm{3D\text{-}eq}}$ [mC]")
axes[0, 0].set_title("(a) Plume Free Charge Evolution")
axes[0, 0].legend(loc="upper left", framealpha=0.92)
axes[0, 1].axhspan(2.0, 6.0, color="#fef08a", alpha=0.35, label="Fletcher (2015) Fig. 6 band")
axes[0, 1].set_ylabel(r"Mean Plume Temperature $T_e$ [eV]")
axes[0, 1].set_title("(b) Non-Ideal Saha Plume Temperature")
axes[0, 1].legend(loc="upper right", framealpha=0.92)
axes[1, 0].set_xlabel("Time $t$ [ns]")
axes[1, 0].set_ylabel(r"Mass-Weighted Mean Charge $\bar{Z}$")
axes[1, 0].set_title("(c) Mean Ionisation State")
axes[1, 1].set_xlabel("Time $t$ [ns]")
axes[1, 1].set_ylabel(r"Mean Plume Expansion $v_{\mathrm{exp}}$ [km/s]")
axes[1, 1].set_title("(d) Plume Expansion Velocity")
plt.tight_layout()
plt.savefig(OUT / "fig_sph_fletcher_scaling.png")
plt.close(fig)

with open(OUT / "sph_fletcher_scaling.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sph_summary[0].keys()))
    w.writeheader()
    w.writerows(sph_summary)
summary_all["sph_fletcher"] = sph_summary

# =========================================================================
# 4. IDEFIX MHD FOLLOW-UP (IDEAL vs RESISTIVE vs 3D B_PERP vs RAIZER THEORY)
# =========================================================================
print("=== 4. Idefix MHD Cavity & Magnetic-Dipole Pulse Analysis ===", flush=True)
idefix_configs = {
    "idefix_fig6":           fletcher_idefix_config("fig6_parallel"),
    "idefix_fig6_resistive": fletcher_idefix_config("fig6_parallel", eta_ohm=5.0),
    "idefix_fig7_3d":        fletcher_idefix_config("fig7_perpendicular", n_r=128, n_theta=128),
}
mhd_series = {}
mhd_rows = []

for name, cfg in idefix_configs.items():
    vtks = sorted(glob.glob(f"/home/hasan/hvi-emp/full_chain/{name}/vtk/data.*.vtk"))
    u = cfg.normalised()
    est = cfg.cavity()
    R_raizer_R0 = est["R_cavity"] / cfg.R0
    t_arr, Rc_arr, Rc_par_arr, Bmax_arr, Bmin_arr, m_SI_arr = [], [], [], [], [], []

    for vp in vtks:
        d = read_idefix_vtk(vp)
        t_code = float(np.squeeze(d.t))
        Bx1, Bx2, Bx3 = d.data["BX1"], d.data["BX2"], d.data["BX3"]
        Bmag = np.sqrt(Bx1**2 + Bx2**2 + Bx3**2)
        if cfg.geometry == "spherical":
            r = d.r
            th = d.theta
            B2d = Bmag[:, :, 0]
            rho2d = d.data["RHO"][:, :, 0]
            cr = cavity_radius(rho2d, B2d, r, th)
            Rc, Bmax, Bmin = cr["R_cavity"], cr["compression"], cr["B_min"]
            Bz = Bx1[:, :, 0] * np.cos(th)[None, :] - Bx2[:, :, 0] * np.sin(th)[None, :]
            dr = np.gradient(r)
            dth = np.gradient(th)
            dV_code = 2.0 * np.pi * (r[:, None]**2) * np.sin(th)[None, :] * dr[:, None] * dth[None, :]
            mask = (r[:, None] <= 8.0) & (Bz < 0.98)
            excl_code = float(np.sum(np.maximum(1.0 - Bz, 0.0) * dV_code * mask))
            m_SI = (1.5 / MU_0) * (u["unit_B"] * (u["unit_length"]**3) * excl_code)
            Rc_par_arr.append(np.nan)
        else:
            x, y, z = d.x, d.y, d.z
            ix0, iy0, iz0 = len(x) // 2, len(y) // 2, len(z) // 2
            cr = cavity_radius(d.data["RHO"][ix0:, iy0, iz0], Bmag[ix0:, iy0, iz0], x[ix0:])
            Rc, Bmax, Bmin = cr["R_cavity"], cr["compression"], cr["B_min"]
            cr_p = cavity_radius(d.data["RHO"][ix0, iy0, iz0:], Bmag[ix0, iy0, iz0:], z[iz0:])
            Rc_par_arr.append(cr_p["R_cavity"])
            dx = float(np.median(np.diff(x)))
            dy = float(np.median(np.diff(y)))
            dz = float(np.median(np.diff(z)))
            R3 = np.sqrt(x[:, None, None]**2 + y[None, :, None]**2 + z[None, None, :]**2)
            mask = (R3 <= 8.0) & (Bx3 < 0.98)
            excl_code = float(np.sum(np.maximum(1.0 - Bx3, 0.0) * mask)) * dx * dy * dz
            m_SI = (1.5 / MU_0) * (u["unit_B"] * (u["unit_length"]**3) * excl_code)

        t_arr.append(t_code)
        Rc_arr.append(Rc)
        Bmax_arr.append(Bmax)
        Bmin_arr.append(Bmin)
        m_SI_arr.append(m_SI)

    t_arr = np.array(t_arr)
    t_SI = t_arr * u["unit_time"]
    Rc_arr = np.array(Rc_arr)
    Bmax_arr = np.array(Bmax_arr)
    Bmin_arr = np.array(Bmin_arr)
    m_SI_arr = np.array(m_SI_arr)
    dm_dt = np.gradient(m_SI_arr, t_SI)
    d2m_dt2 = np.gradient(dm_dt, t_SI)
    E_dip_030 = (MU_0 / (4.0 * np.pi * C_LIGHT * 0.30)) * d2m_dt2

    idx_max = int(np.argmax(Rc_arr))
    row = dict(
        case=name,
        R_raizer_R0=float(R_raizer_R0),
        R_cav_max_R0=float(Rc_arr[idx_max]),
        t_max_tauA=float(t_arr[idx_max]),
        t_max_us=float(t_SI[idx_max] * 1e6),
        R_cav_over_Raizer=float(Rc_arr[idx_max] / R_raizer_R0),
        B_max_over_B0=float(Bmax_arr.max()),
        B_min_at_peak=float(Bmin_arr[idx_max]),
        B_min_late=float(Bmin_arr[-1]),
        m_peak_Am2=float(m_SI_arr.max()),
        E_dip_030_peak_V_m=float(np.max(np.abs(E_dip_030))),
        Rm=float(u["Rm"]),
    )
    mhd_rows.append(row)
    mhd_series[name] = dict(
        t=t_arr, t_us=t_SI * 1e6, Rc=Rc_arr, Rc_par=np.array(Rc_par_arr),
        Bmax=Bmax_arr, Bmin=Bmin_arr, m_SI=m_SI_arr, E_dip=E_dip_030,
        R_raizer=R_raizer_R0,
    )
    print(
        f"  {name:22s}: R_max={row['R_cav_max_R0']:.2f} R0 (Raizer {R_raizer_R0:.2f} R0, "
        f"ratio={row['R_cav_over_Raizer']:.2f}) at t={row['t_max_tauA']:.1f} tauA | "
        f"Bmax/B0={row['B_max_over_B0']:.2f} | Bmin(pk/end)={row['B_min_at_peak']:.3f}/{row['B_min_late']:.3f} | "
        f"m_pk={row['m_peak_Am2']:.3e} A*m^2 | E_dip@0.3m={row['E_dip_030_peak_V_m']:.3e} V/m",
        flush=True,
    )

with open(OUT / "idefix_mhd_cavity.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(mhd_rows[0].keys()))
    w.writeheader()
    w.writerows(mhd_rows)

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
styles = {
    "idefix_fig6":           (r"Ideal 2D $B_\parallel$ ($512\times 256$)", "#1d4ed8", "-"),
    "idefix_fig6_resistive": (r"Resistive 2D $B_\parallel$ ($\eta=5\,\mathrm{m^2/s}$)", "#dc2626", "--"),
    "idefix_fig7_3d":        (r"Ideal 3D $B_\perp$ ($128^3$, $\perp$)", "#0f766e", "-"),
}
for name, (lbl, col, ls) in styles.items():
    s = mhd_series[name]
    axes[0].plot(s["t"], s["Rc"], color=col, ls=ls, lw=1.8, label=lbl)
    if name == "idefix_fig7_3d":
        axes[0].plot(s["t"], s["Rc_par"], color=col, ls=":", lw=1.4,
                     label=r"Ideal 3D $B_\perp$ ($\parallel$)")
    axes[1].plot(s["t"], s["Bmax"], color=col, ls=ls, lw=1.7, label=lbl)
    axes[1].plot(s["t"], s["Bmin"], color=col, ls=":", lw=1.2, alpha=0.85)
    axes[2].plot(s["t"], s["m_SI"] * 1e3, color=col, ls=ls, lw=1.8, label=lbl)

R_rz = mhd_series["idefix_fig6"]["R_raizer"]
axes[0].axhline(R_rz, color="#334155", ls="-.", lw=1.3, label=rf"Raizer theory $R_B = {R_rz:.2f}\,R_0$")
axes[0].set_ylim(0.0, 9.2)
axes[0].set_xlabel(r"Time $t$ [$\tau_A$]")
axes[0].set_ylabel(r"Cavity Radius $R_c / R_0$")
axes[0].set_title("(a) Diamagnetic Cavity vs. Raizer Theory")
axes[0].legend(loc="upper right", fontsize=7.5, framealpha=0.92)

axes[1].axhline(1.0, color="#94a3b8", ls="--", lw=0.9)
axes[1].set_xlabel(r"Time $t$ [$\tau_A$]")
axes[1].set_ylabel(r"Field Ratio $B_{\max}/B_0$ (solid) & $B_{\min}/B_0$ (dotted)")
axes[1].set_title("(b) Shell Compression & Resistive Diffusion")
axes[1].legend(loc="upper right", fontsize=7.5, framealpha=0.92)

axes[2].set_xlabel(r"Time $t$ [$\tau_A$]")
axes[2].set_ylabel(r"Diamagnetic Dipole Moment $m(t)$ [$\mathrm{mA\cdot m^2}$]")
axes[2].set_title("(c) Excluded Magnetic Dipole Moment")
axes[2].legend(loc="upper right", fontsize=7.5, framealpha=0.92)
plt.tight_layout()
plt.savefig(OUT / "fig_idefix_mhd_cavity.png")
plt.close(fig)

summary_all["idefix_mhd"] = mhd_rows
(OUT / "campaign_quantitative_summary.json").write_text(json.dumps(summary_all, indent=2))
print("ALL 4 IEEE FIGURES AND CSV/JSON TABLES WRITTEN TO", OUT, flush=True)
