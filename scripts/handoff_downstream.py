#!/usr/bin/env python3
"""Wire a canonical M2C handoff bundle into Idefix + PIConGPU + conservation audit.

    python scripts/handoff_downstream.py runs/m2c/al_al_v32kms/handoff/plume --ion Al
    python scripts/handoff_downstream.py <stem> --ion Al --out runs/m2c/al_al_v32kms/downstream

Reads ``<stem>.npz`` + ``<stem>.json`` produced by ``scripts/m2c_handoff.py`` and
writes:

  * ``<out>/idefix/``       -- Idefix MHD problem directory on the exact M2C clock
  * ``<out>/picongpu/``     -- PIConGPU overlay conserving total M2C free charge Q
  * ``<out>/handoff_audit.json`` and ``handoff_audit.md`` -- quantitative mass,
    charge, kinetic/thermal energy continuity and physical time-overlap report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from hvi_emp import get_material
from hvi_emp.handoff import handoff_conservation_audit, load_handoff
from hvi_emp.solvers.idefix_stage2 import (IdefixConfig, detect_gpu,
                                           KOKKOS_ARCH, write_problem_directory)
from hvi_emp.solvers.picongpu_stage3 import PIConGPUConfig, write_input_set


def _format_audit_md(audit: dict) -> str:
    src = audit["source"]
    lines = [
        "# Multi-Physics Handoff Conservation & Time-Overlap Audit",
        "",
        "## Source Hydrocode Plume",
        f"- **Code:** `{src['hydrocode']}` at `t_handoff = {src['time_s']:.4e} s`",
        f"- **Total free charge $Q$:** `{src['total_charge_C']:.4e} C`",
        f"- **Plume mass $M$:** `{src['plume_mass_kg']:.4e} kg`",
        f"- **Mean $T_e$, $\\bar{{Z}}$, $v_{{\\text{{exp}}}}$:** "
        f"`{src['T_e_eV_mean']:.3g} eV`, `{src['Zbar_mean']:.3g}`, "
        f"`{src['v_expansion_m_s']:.3e} m/s`",
        f"- **Collisionless fraction ($\\omega_{{pe}} > \\nu_{{ei}}$):** "
        f"`{src['collisionless_fraction']:.1%}` "
        f"(still-collisional residual: `{src['still_collisional_fraction']:.1%}`)",
        f"- **Kinetic-to-magnetic ratio $\\beta_{{\\text{{kin}}}}$:** "
        f"`{src['beta_kin_to_B0']:.3e}`",
        "",
        "## Downstream Handover Continuity & Physical Overlap",
        "",
        "| Downstream Solver | Start $t$ (s) | End $t$ (s) | Key Invariant | Relative Residual |",
        "| :--- | :---: | :---: | :--- | :---: |",
    ]
    ds = audit.get("downstream", {})
    if "idefix" in ds:
        d = ds["idefix"]
        lines.append(
            f"| **Idefix MHD** | `{d['t_start_s']:.3e}` | `{d['t_end_s']:.3e}` "
            f"| Mass $M = {d['plume_mass_kg']:.3e}$ kg ($R_c \\approx {d['R_cavity_analytic_m']:.3g}$ m) "
            f"| `{d['rel_mass_diff']:+.2%}` |"
        )
    if "picongpu" in ds:
        d = ds["picongpu"]
        lines.append(
            f"| **PIConGPU** | `{d['t_start_s']:.3e}` | `{d['t_end_s']:.3e}` "
            f"| Charge $Q = {d['total_charge_C']:.3e}$ C ($\\Delta x/\\lambda_D$ OK={d['debye_resolved']}) "
            f"| `{d['rel_charge_diff']:+.2%}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("handoff", help="handoff stem written by m2c_handoff.py")
    ap.add_argument("--ion", default="Al", help="plume material symbol (default Al)")
    ap.add_argument("--out", help="output directory (default: <handoff>/../downstream)")
    ap.add_argument("--B0", type=float, default=3.0e-5, help="ambient B0 [T]")
    ap.add_argument("--freq", type=float, default=916e6,
                    help="target PIConGPU resonant band [Hz]")
    ap.add_argument("--resistive", action="store_true", default=True)
    ap.add_argument("--ideal", dest="resistive", action="store_false")
    args = ap.parse_args(argv)

    h = load_handoff(args.handoff)
    mat = get_material(args.ion)
    stem = args.handoff[:-4] if args.handoff.endswith((".npz", ".json")) else args.handoff
    out_dir = Path(args.out or os.path.join(
        os.path.dirname(os.path.abspath(stem)), "..", "downstream")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu = detect_gpu()
    arch = KOKKOS_ARCH.get(gpu or "", "BLACKWELL120")

    idefix_cfg = IdefixConfig.from_handoff(
        h, ion_mass_kg=mat.m_atom, B0=args.B0, resistive=args.resistive,
        n_r=512, n_theta=256, n_outputs=60)
    write_problem_directory(idefix_cfg, str(out_dir / "idefix"), gpu_arch=arch)

    pic_cfg = PIConGPUConfig.from_handoff(
        h, ion_mass_kg=mat.m_atom, at_frequency=args.freq,
        max_cells=256, particles_per_cell=4, gpu_memory_GB=32.0,
        probes_only=True)
    write_input_set(pic_cfg, str(out_dir / "picongpu"), devices=(1, 1, 1),
                    gpu=gpu or "RTX5090",
                    picongpu_root=os.environ.get("PICSRC"))

    audit = handoff_conservation_audit(
        h, idefix_cfg=idefix_cfg, pic_cfg=pic_cfg,
        m_ion_kg=mat.m_atom, B0=args.B0)
    (out_dir / "handoff_audit.json").write_text(json.dumps(audit, indent=2))
    md = _format_audit_md(audit)
    (out_dir / "handoff_audit.md").write_text(md)
    print(md)
    print(f"Wrote downstream decks + audit to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
