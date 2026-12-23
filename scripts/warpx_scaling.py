#!/usr/bin/env python3
"""Plume-scaling runs in WarpX: write them, and read them back.

    python scripts/warpx_scaling.py list
    python scripts/warpx_scaling.py write A B --out runs/warpx
    python scripts/warpx_scaling.py shots shots.csv --out runs/warpx
    python scripts/warpx_scaling.py analyse runs/warpx/C_* --csv scan.csv
    python scripts/warpx_scaling.py benchmark runs/warpx/A_*

Run each written case with ``cd <case> && python run.py``; the module
docstring of hvi_emp/solvers/warpx_scaling.py explains what is simulated.

``shots.csv`` (set E) has the columns name, projectile, target, mass_kg,
velocity_m_s, target_field_V_m.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hvi_emp.solvers.warpx_scaling import (  # noqa: E402
    RUN_SETS, analyse, case_from_expansion, expected_gaussian_expansion,
    gpu_hours, load_run, plan, run_set, write_case)


def _table(cases) -> None:
    print(f"{'case':22s} {'N':>5s} {'U':>6s} {'bias':>5s} {'grid':>11s} "
          f"{'steps':>8s} {'GPU h, est.':>12s}")
    lo = hi = 0.0
    for c in cases:
        p = plan(c)
        a, b = gpu_hours(p), gpu_hours(p, 10.0, 20.0)
        lo, hi = lo + a, hi + b
        grid = f"{p['nr']}x{p['nz']}"
        print(f"{c.name:22s} {c.N:5.0f} {c.U:6.3f} {c.bias:5.1f} "
              f"{grid:>11s} {p['n_steps']:8d} {a:5.1f}-{b:<5.1f}")
    print(f"total {lo:.0f}-{hi:.0f} GPU h, assuming 3-10 ns per "
          f"particle-step; read timing.json of a finished run for the "
          f"real figure\n")


def _shots(path: str) -> list:
    from hvi_emp import run_scenario
    cases = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            sc = run_scenario(r["projectile"], r["target"],
                              mass=float(r["mass_kg"]),
                              velocity=float(r["velocity_m_s"]),
                              expansion_model="2T")
            cases.append(case_from_expansion(
                r["name"], sc.expansion, float(r["target_field_V_m"] or 0)))
    return cases


def _benchmark(dirs) -> int:
    failed = 0
    for d in dirs:
        r = load_run(d)
        th, p, c = r["thermal"], r["plan"], r["case"]
        s, T = expected_gaussian_expansion(th["t"], p["R_r"], c.T_eV,
                                           p["m_ion"])
        size = np.max(np.abs((th["R_r"]**2 * th["R_z"])**(1/3) / s - 1))
        temp = np.max(np.abs(th["T_e"] / T - 1))
        ok = size < 0.05 and temp < 0.05
        failed += not ok
        print(f"{c.name:20s} worst error: size {size:6.1%}, electron "
              f"temperature {temp:6.1%}   {'pass' if ok else 'FAIL'} (5%)")
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="every run set, with estimated cost")
    w = sub.add_parser("write", help="write run directories for sets")
    w.add_argument("sets", nargs="+", choices=sorted(RUN_SETS))
    s = sub.add_parser("shots", help="write set E from a table of real shots")
    s.add_argument("csv")
    for q in (w, s):
        q.add_argument("--out", default="runs/warpx")
    a = sub.add_parser("analyse", help="xi, cooling and field of runs")
    a.add_argument("dirs", nargs="+")
    a.add_argument("--csv", help="also write the results here")
    a.add_argument("--cycles", type=float, default=10.0,
                   help="analysis window, receiver periods")
    b = sub.add_parser("benchmark", help="compare set A with the exact result")
    b.add_argument("dirs", nargs="+")
    args = ap.parse_args(argv)

    if args.cmd == "list":
        for k in RUN_SETS:
            print(f"Set {k}")
            _table(run_set(k))
        return 0
    if args.cmd in ("write", "shots"):
        cases = _shots(args.csv) if args.cmd == "shots" else \
            [c for k in args.sets for c in run_set(k)]
        for c in cases:
            write_case(c, args.out)
        _table(cases)
        print(f"wrote {len(cases)} run directories to {args.out}")
        return 0
    if args.cmd == "benchmark":
        return _benchmark(args.dirs)

    rows, bad = [], 0
    for d in args.dirs:
        try:
            rows.append(analyse(load_run(d), cycles=args.cycles))
        except (ValueError, OSError) as e:
            bad += 1
            print(f"{d}: {e}", file=sys.stderr)
    for r in rows:
        print(f"{r['name']:22s} N={r['N']:5.0f} U={r['U']:.3f} "
              f"bias={r['bias']:3.1f}  xi_rf={r['xi_rf']:8.3g} "
              f"xi_slow={r['xi_slow']:8.3g}  T_e~n^{r['cooling_exponent']:.2f}"
              f"  E={r['E_rf_V_m']:.2e} V/m  lost "
              f"{r['electron_charge_lost']:.0%}")
    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
