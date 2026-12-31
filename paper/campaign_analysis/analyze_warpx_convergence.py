#!/usr/bin/env python3
"""WarpX 25.03 2D-RZ Theta-Implicit dx / ppc convergence analysis.

Compares three clean single-process OpenMP runs over identical t_max = 0.456 us:
  1. base   : dx = 0.249 m (264 x 656),  ppc = 8   (baseline)
  2. ppc32  : dx = 0.249 m (264 x 656),  ppc = 32  (4x macroparticles -> tests 1/sqrt(4)=0.5x shot-noise scaling)
  3. dxhalf : dx = 0.124 m (528 x 1304), ppc = 8   (2x finer grid -> tests finite-grid / Debye-underresolution sensitivity)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpmd_api as io

sys.path.insert(0, "/home/hasan/hvi-emp")
from hvi_emp.constants import C_LIGHT

ROOT = Path("/home/hasan/hvi-emp/runs/m2c_c20/al_al_v32kms")
OUT = Path("/home/hasan/hvi-emp/runs/christmas_analysis")
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    ("base",   ROOT / "warpx_conv_base",   r"Baseline ($\Delta x=0.25\,$m, $\mathrm{ppc}=8$)",  "#1d4ed8", "-"),
    ("ppc32",  ROOT / "warpx_conv_ppc32",  r"4× particles ($\Delta x=0.25\,$m, $\mathrm{ppc}=32$)", "#0f766e", "--"),
    ("dxhalf", ROOT / "warpx_conv_dxhalf", r"$\Delta x/2$ ($\Delta x=0.12\,$m, $\mathrm{ppc}=8$)",  "#dc2626", "-"),
]


def load_case(case_dir: Path, probe_r: float | None = None, probe_r2: float | None = None,
              probe_z: float | None = None, f_cut_hz: float = 15e6) -> dict:
    plan = json.loads((case_dir / "plan.json").read_text())["plan"]
    if probe_r is None:
        probe_r = float(plan["probe_r"][0])
    if probe_r2 is None:
        probe_r2 = float(plan["probe_r"][1]) if len(plan["probe_r"]) > 1 else probe_r
    if probe_z is None:
        probe_z = float(plan["probe_z"])
    series = io.Series(str(case_dir / "diags" / "fields" / "openpmd_%T.bp5"), io.Access.read_only)
    its = sorted(list(series.iterations))
    it0 = series.iterations[its[0]]
    z_off, r_off = [float(x) for x in it0.meshes["E"].grid_global_offset]
    dz, dr = [float(x) for x in it0.meshes["E"].grid_spacing]
    nz, nr = it0.meshes["E"]["r"].shape[1], it0.meshes["E"]["r"].shape[2]
    iz = int(np.clip(round((probe_z - z_off) / dz), 0, nz - 1))
    ir1 = int(np.clip(round((probe_r - r_off) / dr), 0, nr - 1))
    ir2 = int(np.clip(round((probe_r2 - r_off) / dr), 0, nr - 1))

    t = np.zeros(len(its))
    Ez1 = np.zeros(len(its))
    cB1 = np.zeros(len(its))
    cB2 = np.zeros(len(its))
    for k, it_num in enumerate(its):
        it = series.iterations[it_num]
        t[k] = float(it.time * it.time_unit_SI)
        Ez = it.meshes["E"]["z"][0, iz, :]
        Bt = it.meshes["B"]["t"][0, iz, :]
        series.flush()
        Ez1[k] = float(Ez[ir1])
        cB1[k] = C_LIGHT * float(Bt[ir1])
        cB2[k] = C_LIGHT * float(Bt[ir2])
    series.close()

    dt = float(np.median(np.diff(t)))
    f = np.fft.rfftfreq(len(t), dt)
    sp1 = np.abs(np.fft.rfft(cB1 - cB1.mean())) / len(t)
    f_mhz = f / 1e6
    rms_total = float(np.sqrt(np.mean(cB1**2)))
    rms_r2 = float(np.sqrt(np.mean(cB2**2)))
    fft_cB = np.fft.rfft(cB1 - cB1.mean())
    w = np.full(len(f), 2.0)
    w[0] = 1.0
    if len(t) % 2 == 0:
        w[-1] = 1.0
    psd = w * (np.abs(fft_cB) ** 2) / (len(t) ** 2)
    rms_low = float(np.sqrt(np.sum(psd[f < f_cut_hz])))
    rms_high = float(np.sqrt(np.sum(psd[f >= f_cut_hz])))
    f_peak_hz = float(f[1 + int(np.argmax(sp1[1:]))]) if len(f) > 1 else 0.0

    return {
        "plan": plan,
        "probe_r": probe_r,
        "t": t,
        "Ez1": Ez1,
        "cB1": cB1,
        "cB2": cB2,
        "f_hz": f,
        "f_mhz": f_mhz,
        "sp1": sp1,
        "peak_Ez1": float(np.max(np.abs(Ez1))),
        "peak_cB1": float(np.max(np.abs(cB1))),
        "peak_cB2": float(np.max(np.abs(cB2))),
        "rms_cB1": rms_total,
        "rms_cB2": rms_r2,
        "rms_low_15MHz": rms_low,
        "rms_high_15MHz": rms_high,
        "f_peak_hz": f_peak_hz,
        "Ez_over_cB1": float(np.max(np.abs(Ez1)) / max(np.max(np.abs(cB1)), 1e-30)),
    }


def main() -> int:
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

    results = {}
    rows = []
    for key, cdir, lbl, col, ls in CASES:
        r = load_case(cdir)
        results[key] = r
        p = r["plan"]
        rows.append({
            "case": key,
            "dx_m": p["dx"],
            "nr": p["nr"],
            "nz": p["nz"],
            "dt_ns": p["dt"] * 1e9,
            "n_steps": p["n_steps"],
            "ppc": 32 if key == "ppc32" else 8,
            "peak_Ez_24m_V_m": r["peak_Ez1"],
            "peak_cB_24m_V_m": r["peak_cB1"],
            "rms_cB_24m_V_m": r["rms_cB1"],
            "rms_cB_48m_V_m": r["rms_cB2"],
            "rms_low_lt15MHz_V_m": r["rms_low_15MHz"],
            "rms_high_ge15MHz_V_m": r["rms_high_15MHz"],
            "Ez_over_cB_24m": r["Ez_over_cB1"],
        })

    base_rms = results["base"]["rms_cB1"]
    base_pk = results["base"]["peak_cB1"]
    for row in rows:
        row["ratio_rms_vs_base"] = row["rms_cB_24m_V_m"] / max(base_rms, 1e-30)
        row["ratio_peak_vs_base"] = row["peak_cB_24m_V_m"] / max(base_pk, 1e-30)
        print(
            f"  {row['case']:7s} (dx={row['dx_m']:.3f}m, ppc={row['ppc']:2d}): "
            f"pk cB@24m={row['peak_cB_24m_V_m']:7.2f} V/m ({row['ratio_peak_vs_base']:.2f}x) | "
            f"rms cB@24m={row['rms_cB_24m_V_m']:6.2f} V/m ({row['ratio_rms_vs_base']:.2f}x) | "
            f"rms(<15/≥15 MHz)={row['rms_low_lt15MHz_V_m']:.2f}/{row['rms_high_ge15MHz_V_m']:.2f} V/m | "
            f"Ez/cB={row['Ez_over_cB_24m']:.2f}",
            flush=True,
        )

    with open(OUT / "warpx_convergence.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    for key, _cdir, lbl, col, ls in CASES:
        r = results[key]
        axes[0].plot(r["t"] * 1e6, r["cB1"], color=col, ls=ls, lw=1.15, alpha=0.88, label=lbl)
        axes[1].semilogy(r["f_mhz"][1:], np.maximum(r["sp1"][1:], 1e-6),
                         color=col, ls=ls, lw=1.2, alpha=0.9, label=lbl)

    axes[0].set_xlabel(r"Time $t$ [$\mu$s]")
    axes[0].set_ylabel(r"$cB_\theta(r=23.9\,\mathrm{m})$ [V/m]")
    axes[0].set_title(r"(a) Probe Waveform vs. $\Delta x$ and $\mathrm{ppc}$")
    axes[0].legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    axes[1].set_xlim(0.0, 120.0)
    axes[1].set_xlabel("Frequency $f$ [MHz]")
    axes[1].set_ylabel(r"Spectral Amplitude $|c\tilde{B}_\theta(f)|$ [V/m]")
    axes[1].set_title("(b) Spectrum Sensitivity (Shot Noise vs. Grid)")
    axes[1].legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    labels = ["Base\n(dx, ppc=8)", "4× Particles\n(dx, ppc=32)", "2× Finer Grid\n(dx/2, ppc=8)"]
    x = np.arange(len(labels))
    w_bar = 0.34
    rms_all = [r["rms_cB_24m_V_m"] for r in rows]
    rms_lo = [r["rms_low_lt15MHz_V_m"] for r in rows]
    axes[2].bar(x - w_bar / 2, rms_all, w_bar, color="#1d4ed8", label="Total RMS ($r=23.9\\,$m)")
    axes[2].bar(x + w_bar / 2, rms_lo, w_bar, color="#0f766e", label="Low-freq RMS ($f<15\\,$MHz)")
    # Reference 1/sqrt(4) = 0.5x shot-noise line on ppc=32 bar
    axes[2].axhline(0.5 * rms_all[0], color="#dc2626", ls="--", lw=1.2,
                    label=r"Pure shot-noise $1/\sqrt{4}$ level")
    axes[2].set_ylim(0.0, max(rms_all) * 1.32)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.2)
    axes[2].set_ylabel(r"RMS $cB_\theta$ [V/m]")
    axes[2].set_title("(c) VV&UQ Convergence Diagnostic")
    axes[2].legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(OUT / "fig_warpx_convergence.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_warpx_convergence.png", "AND", OUT / "warpx_convergence.csv")

    # Optional 300 kHz low-density Debye-reduced check (dx/lamD = 82.1 -> 41.1, 29x reduction)
    low_cases = [
        ("lowdens_cpr48", ROOT / "warpx_conv_lowdens_300kHz_cpr48",
         r"300 kHz ($\Delta x/\lambda_D=82$, $\omega_{pe}\Delta t=0.19$)", "#1d4ed8", "-"),
        ("lowdens_cpr96", ROOT / "warpx_conv_lowdens_300kHz_cpr96",
         r"300 kHz $\Delta x/2$ ($\Delta x/\lambda_D=41$, $\omega_{pe}\Delta t=0.10$)", "#dc2626", "-"),
    ]
    if all(cdir.is_dir() for _, cdir, _, _, _ in low_cases):
        low_res = {}
        low_rows = []
        for key, cdir, lbl, col, ls in low_cases:
            r = load_case(cdir, f_cut_hz=75e3)
            low_res[key] = r
            p = r["plan"]
            low_rows.append({
                "case": key,
                "band_hi_MHz": 0.30,
                "dx_m": p["dx"],
                "dx_over_lambda_D": p["dx"] / p["lambda_D_peak"],
                "omega_pe_dt_peak": p["omega_pe_peak"] * p["dt"],
                "nr": p["nr"],
                "nz": p["nz"],
                "probe_r_m": r["probe_r"],
                "peak_Ez_V_m": r["peak_Ez1"],
                "peak_cB_V_m": r["peak_cB1"],
                "rms_cB_V_m": r["rms_cB1"],
                "rms_low_lt75kHz_V_m": r["rms_low_15MHz"],
                "r_times_rms_low_V": r["probe_r"] * r["rms_low_15MHz"],
                "f_peak_kHz": r["f_peak_hz"] / 1e3,
                "Ez_over_cB": r["Ez_over_cB1"],
            })
            print(
                f"  {key:14s}: dx/lamD={p['dx']/p['lambda_D_peak']:5.1f} | "
                f"wpe*dt={p['omega_pe_peak']*p['dt']:.3f} | "
                f"rms_low(<75kHz)={r['rms_low_15MHz']:.4f} V/m (r*RMS={r['probe_r']*r['rms_low_15MHz']:.1f} V) | "
                f"f_pk={r['f_peak_hz']/1e3:.1f} kHz | Ez/cB={r['Ez_over_cB1']:.2f}",
                flush=True,
            )

        with open(OUT / "warpx_lowdens_convergence.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(low_rows[0].keys()))
            w.writeheader()
            w.writerows(low_rows)

        fig2, ax2 = plt.subplots(1, 3, figsize=(13.2, 4.1))
        for key, _cdir, lbl, col, ls in low_cases:
            r = low_res[key]
            ax2[0].plot(r["t"] * 1e6, r["cB1"] * 1e3, color=col, ls=ls, lw=1.15, alpha=0.88, label=lbl)
            ax2[1].semilogy(r["f_hz"][1:] / 1e3, np.maximum(r["sp1"][1:] * 1e3, 1e-4),
                            color=col, ls=ls, lw=1.25, alpha=0.9, label=lbl)

        ax2[0].set_xlabel(r"Time $t$ [$\mu$s]")
        ax2[0].set_ylabel(r"$cB_\theta(r=5.02\,\mathrm{km})$ [mV/m]")
        ax2[0].set_title(r"(a) 300 kHz Low-Density Probe Waveform")
        ax2[0].legend(loc="upper left", fontsize=7.3, framealpha=0.92)

        ax2[1].axvline(75.0, color="#0f766e", ls=":", lw=1.2, label="Coherent cutoff (75 kHz)")
        ax2[1].set_xlim(0.0, 500.0)
        ax2[1].set_xlabel("Frequency $f$ [kHz]")
        ax2[1].set_ylabel(r"Spectral Amplitude $|c\tilde{B}_\theta(f)|$ [mV/m]")
        ax2[1].set_title(r"(b) 300 kHz Spectrum ($228 \to 394\,$kHz Grid Shift)")
        ax2[1].legend(loc="lower right", fontsize=7.3, framealpha=0.92)

        # Panel (c): Cross-epoch Debye resolution & coherent invariance across 6 decades of density
        dx_ld = [
            results["base"]["plan"]["dx"] / results["base"]["plan"]["lambda_D_peak"],
            results["dxhalf"]["plan"]["dx"] / results["dxhalf"]["plan"]["lambda_D_peak"],
            low_rows[0]["dx_over_lambda_D"],
            low_rows[1]["dx_over_lambda_D"],
        ]
        r_rms_low = [
            23.852914 * results["base"]["rms_low_15MHz"],
            23.852914 * results["dxhalf"]["rms_low_15MHz"],
            low_rows[0]["r_times_rms_low_V"],
            low_rows[1]["r_times_rms_low_V"],
        ]
        r_rms_tot = [
            23.852914 * results["base"]["rms_cB1"],
            23.852914 * results["dxhalf"]["rms_cB1"],
            low_rows[0]["probe_r_m"] * low_rows[0]["rms_cB_V_m"],
            low_rows[1]["probe_r_m"] * low_rows[1]["rms_cB_V_m"],
        ]
        ax2[2].loglog(dx_ld[:2], r_rms_tot[:2], "s--", color="#1d4ed8", ms=6.5, lw=1.2, label="Total $r\\cdot\\mathrm{RMS}$ (916 MHz)")
        ax2[2].loglog(dx_ld[2:], r_rms_tot[2:], "s-", color="#dc2626", ms=6.5, lw=1.2, label="Total $r\\cdot\\mathrm{RMS}$ (300 kHz)")
        ax2[2].loglog(dx_ld[:2], r_rms_low[:2], "o--", color="#0f766e", ms=7.0, lw=1.6, label="Coherent $r\\cdot\\mathrm{RMS}_{\\mathrm{low}}$ (916 MHz)")
        ax2[2].loglog(dx_ld[2:], r_rms_low[2:], "o-", color="#059669", ms=7.0, lw=1.6, label="Coherent $r\\cdot\\mathrm{RMS}_{\\mathrm{low}}$ (300 kHz)")
        ax2[2].invert_xaxis()
        ax2[2].set_xlabel(r"Debye Under-Resolution $\Delta x / \lambda_D$ (finer $\rightarrow$)")
        ax2[2].set_ylabel(r"Radiation-Scaled $r \cdot \mathrm{RMS}(cB_\theta)$ [V]")
        ax2[2].set_title(r"(c) 29× $\Delta x/\lambda_D$ Reduction Across 6 Decades of $n_e$")
        ax2[2].legend(loc="lower left", fontsize=7.0, framealpha=0.92)

        plt.tight_layout()
        plt.savefig(OUT / "fig_warpx_lowdens_debye.png")
        plt.close(fig2)
        print("WROTE", OUT / "fig_warpx_lowdens_debye.png", "AND", OUT / "warpx_lowdens_convergence.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
