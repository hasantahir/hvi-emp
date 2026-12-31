#!/usr/bin/env python3
"""PIConGPU 3D3V follow-up analysis: near-threshold v28 (Tillotson), material & oblique sweeps.

Reads archived probe time series under `full_chain/pic/probes_archive/` and writes:
  - `picongpu_followup_sweep.csv`
  - `fig_picongpu_followup_sweep.png` (3-panel IEEE Transactions figure)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/home/hasan/hvi-emp")
from hvi_emp.constants import C_LIGHT
from hvi_emp.pipeline import run_scenario
from hvi_emp.solvers.picongpu_stage3 import PIConGPUConfig

ARCH = Path("/home/hasan/hvi-emp/full_chain/pic/probes_archive")
OUT = Path("/home/hasan/hvi-emp/runs/christmas_analysis")
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    # (group, label, npz_name, proj, targ, v_kms, angle_deg, eos)
    ("velocity", "Fe->Al 28 km/s (Tillotson)", "run_ambipolar_v28_tillotson_256_probes.npz", "Fe", "Al", 28.0, 0.0, "tillotson"),
    ("velocity", "Fe->Al 32 km/s",             "run_ambipolar_v32_256_probes.npz",           "Fe", "Al", 32.0, 0.0, "linear"),
    ("velocity", "Fe->Al 40 km/s",             "run_ambipolar_v40_256_probes.npz",           "Fe", "Al", 40.0, 0.0, "linear"),
    ("velocity", "Fe->Al 50 km/s",             "run_ambipolar_256_probes.npz",               "Fe", "Al", 50.0, 0.0, "linear"),
    ("velocity", "Fe->Al 60 km/s",             "run_ambipolar_v60_256_probes.npz",           "Fe", "Al", 60.0, 0.0, "linear"),
    ("velocity", "Fe->Al 72 km/s",             "run_ambipolar_v72_256_probes.npz",           "Fe", "Al", 72.0, 0.0, "linear"),
    ("material", "Al->Al 50 km/s",             "run_ambipolar_al_al_v50_256_probes.npz",     "Al", "Al", 50.0, 0.0, "linear"),
    ("material", "Fe->W 50 km/s",              "run_ambipolar_fe_w_v50_256_probes.npz",      "Fe", "W",  50.0, 0.0, "linear"),
    ("oblique",  "Fe->Al 50 km/s (30 deg)",    "run_ambipolar_v50_a30_256_probes.npz",       "Fe", "Al", 50.0, 30.0, "linear"),
    ("oblique",  "Fe->Al 60 km/s (45 deg)",    "run_ambipolar_v60_a45_256_probes.npz",       "Fe", "Al", 60.0, 45.0, "linear"),
]


def _extract_broadside(npz_path: Path, proj: str, targ: str, v_kms: float,
                       angle_deg: float, eos: str) -> dict:
    sc = run_scenario(proj, targ, mass=1e-12, velocity=v_kms * 1e3,
                      angle_deg=angle_deg, t_end=1e-5, eos_model=eos)
    cfg = PIConGPUConfig.from_expansion(
        sc.expansion, max_cells=256, gpu_memory_GB=32.0, electron_drift_ratio=1.0)
    g = cfg.grid()
    z = np.load(npz_path)
    pos = np.asarray(z["position"], float)
    c = 0.5 * g["extent"]
    centre = np.array([c, c - 0.35 * g["extent"], c])
    # Broadside probe at r = 0.135 m (same geometry as extract_ieee_figures.py)
    bside = np.array([c + 0.135, centre[1], c])
    idx = int(np.argmin(np.linalg.norm(pos - bside, axis=1)))
    r_vec = pos[idx] - centre
    r_dist = float(np.linalg.norm(r_vec))
    r_hat = r_vec / max(r_dist, 1e-30)

    E_all = np.asarray(z["E"], float)
    B_all = np.asarray(z["B"], float)
    E = E_all[idx] if E_all.shape[0] == len(pos) else E_all[:, idx, :]
    B = B_all[idx] if B_all.shape[0] == len(pos) else B_all[:, idx, :]

    E_long = np.einsum("ij,j->i", E, r_hat)
    E_tr = np.linalg.norm(E - E_long[:, None] * r_hat[None, :], axis=1)
    cB = C_LIGHT * np.linalg.norm(B, axis=1)

    t = np.asarray(z["t"], float)
    dt = float(np.median(np.diff(t)))
    freqs = np.fft.rfftfreq(len(t), dt)
    sp = np.abs(np.fft.rfft(cB - cB.mean()))
    f_pk_ghz = float(freqs[1 + int(np.argmax(sp[1:]))]) / 1e9 if len(freqs) > 1 else 0.0

    E_tr_pk = float(E_tr.max())
    cB_pk = float(cB.max())
    scaled_030 = cB_pk * r_dist / 0.30
    return {
        "Q_free_C": float(sc.expansion.Q_free[-1]),
        "r_probe_m": r_dist,
        "E_tr_V_m": E_tr_pk,
        "cB_V_m": cB_pk,
        "E_tr_over_cB": E_tr_pk / max(cB_pk, 1e-30),
        "E_scaled_030m_V_m": scaled_030,
        "reduced_cal_030m_V_m": float(sc.emp.peak_field),
        "f_peak_GHz": f_pk_ghz,
    }


def main() -> int:
    rows = []
    for group, label, npz_name, proj, targ, v_kms, ang, eos in CASES:
        p = ARCH / npz_name
        if not p.is_file():
            print(f"  [skip] missing {npz_name}", flush=True)
            continue
        m = _extract_broadside(p, proj, targ, v_kms, ang, eos)
        row = {
            "group": group,
            "label": label,
            "projectile": proj,
            "target": targ,
            "v_kms": v_kms,
            "angle_deg": ang,
            "eos": eos,
            **m,
        }
        rows.append(row)
        print(
            f"  {label:28s} | Q={row['Q_free_C']:.2e} C | E_tr/cB={row['E_tr_over_cB']:.2f} | "
            f"E@0.30m={row['E_scaled_030m_V_m']:.4f} V/m | red={row['reduced_cal_030m_V_m']:.4f} V/m | "
            f"f_pk={row['f_peak_GHz']:.2f} GHz",
            flush=True,
        )

    csv_path = OUT / "picongpu_followup_sweep.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2))

    # Panel (a): Velocity scaling including v28 Tillotson
    vel_lin = [r for r in rows if r["group"] == "velocity" and r["eos"] == "linear"]
    vel_til = [r for r in rows if r["group"] == "velocity" and r["eos"] == "tillotson"]
    vl = np.array([r["v_kms"] for r in vel_lin])
    el = np.array([r["E_scaled_030m_V_m"] for r in vel_lin])
    slope_lin, intercept_lin = np.polyfit(np.log(vl), np.log(el), 1)
    v_all = np.array([r["v_kms"] for r in vel_lin + vel_til])
    e_all = np.array([r["E_scaled_030m_V_m"] for r in vel_lin + vel_til])
    slope_all, intercept_all = np.polyfit(np.log(v_all), np.log(e_all), 1)

    v_grid = np.linspace(26.0, 76.0, 100)
    axes[0].loglog(vl, el, "o", color="#1d4ed8", ms=7, label=r"3D3V PIConGPU (linear EOS, 32–72 km/s)")
    if vel_til:
        axes[0].loglog(
            [r["v_kms"] for r in vel_til], [r["E_scaled_030m_V_m"] for r in vel_til],
            "D", color="#dc2626", ms=7.5, zorder=5,
            label=r"Near-threshold 28 km/s (Tillotson EOS)",
        )
    axes[0].loglog(v_grid, np.exp(intercept_lin) * v_grid**slope_lin, "--", color="#1d4ed8", lw=1.3,
                   label=rf"Fit 32–72 km/s: $\beta={slope_lin:.2f}$")
    axes[0].loglog(v_grid, np.exp(intercept_all) * v_grid**slope_all, ":", color="#dc2626", lw=1.4,
                   label=rf"Fit 28–72 km/s: $\beta={slope_all:.2f}$")
    axes[0].set_xlabel("Impact Velocity $v$ [km/s]")
    axes[0].set_ylabel(r"Scaled Radiation Field $r \cdot cB / 0.30\,\mathrm{m}$ [V/m]")
    axes[0].set_title(r"(a) Velocity Scaling + 28 km/s Threshold")
    axes[0].legend(loc="lower right", fontsize=7.2, framealpha=0.92)

    # Panel (b): Material sweep at 50 km/s (Al->Al, Fe->Al, Fe->W)
    by_lbl = {r["label"]: r for r in rows}
    mat_keys = ["Al->Al 50 km/s", "Fe->Al 50 km/s", "Fe->W 50 km/s"]
    mat_rows = [by_lbl[k] for k in mat_keys if k in by_lbl]
    x_m = np.arange(len(mat_rows))
    e_m = [r["E_scaled_030m_V_m"] for r in mat_rows]
    colors_m = ["#0f766e", "#1d4ed8", "#b45309"][:len(mat_rows)]
    bars_m = axes[1].bar(x_m, e_m, width=0.52, color=colors_m)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x_m)
    axes[1].set_xticklabels([r["label"].replace(" 50 km/s", "\n50 km/s") for r in mat_rows])
    axes[1].set_ylabel(r"Scaled Radiation Field at $0.30\,\mathrm{m}$ [V/m]")
    axes[1].set_title("(b) Projectile/Target Material Sweep (50 km/s)")
    axes[1].set_ylim(0.05, max(e_m) * 4.5)
    for b, r in zip(bars_m, mat_rows):
        axes[1].text(
            b.get_x() + b.get_width() / 2, b.get_height() * 1.25,
            f"{r['E_scaled_030m_V_m']:.2f} V/m\n($E_\\perp/cB={r['E_tr_over_cB']:.2f}$)",
            ha="center", va="bottom", fontsize=7.4,
        )

    # Panel (c): Oblique incidence comparison (50 km/s 0 vs 30 deg; 60 km/s 0 vs 45 deg)
    obl_pairs = [
        ("Fe->Al 50 km/s", "Fe->Al 50 km/s (30 deg)", "50 km/s\n(0° vs 30°)"),
        ("Fe->Al 60 km/s", "Fe->Al 60 km/s (45 deg)", "60 km/s\n(0° vs 45°)"),
    ]
    valid_pairs = [(by_lbl[a], by_lbl[b], lbl) for a, b, lbl in obl_pairs if a in by_lbl and b in by_lbl]
    if valid_pairs:
        xo = np.arange(len(valid_pairs))
        w = 0.34
        e_norm = [p[0]["E_scaled_030m_V_m"] for p in valid_pairs]
        e_obl = [p[1]["E_scaled_030m_V_m"] for p in valid_pairs]
        b1 = axes[2].bar(xo - w / 2, e_norm, w, color="#1d4ed8", label=r"Normal ($0^\circ$)")
        b2 = axes[2].bar(xo + w / 2, e_obl, w, color="#7c3aed", label=r"Oblique ($30^\circ / 45^\circ$)")
        axes[2].set_xticks(xo)
        axes[2].set_xticklabels([p[2] for p in valid_pairs])
        axes[2].set_ylabel(r"Scaled Radiation Field at $0.30\,\mathrm{m}$ [V/m]")
        axes[2].set_title("(c) Oblique Incidence (3D3V PIConGPU)")
        axes[2].set_ylim(0.0, max(e_norm + e_obl) * 1.38)
        axes[2].legend(loc="upper left", fontsize=7.5, framealpha=0.92)
        for b in list(b1) + list(b2):
            axes[2].text(
                b.get_x() + b.get_width() / 2, b.get_height() + 0.03 * max(e_norm + e_obl),
                f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8,
            )

    plt.tight_layout()
    fig_path = OUT / "fig_picongpu_followup_sweep.png"
    plt.savefig(fig_path)
    plt.close(fig)
    print(f"WROTE {fig_path} AND {csv_path} (beta_32_72={slope_lin:.2f}, beta_28_72={slope_all:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
