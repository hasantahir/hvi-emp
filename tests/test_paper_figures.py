"""paper/make_figures.py: data, 4-format export, and manifest verification."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location(
        "make_figures", ROOT / "paper" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_data_and_manifest(tmp_path):
    mod = _module()
    m = mod.build(["closure_bracket", "pulse_spectrum", "warpx_vvuq"],
                  tmp_path, plots=False)
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert on_disk["figures"].keys() == m["figures"].keys()
    assert on_disk["versions"]["hvi_emp"]
    for name, entry in on_disk["figures"].items():
        assert entry["files"], name
        for rel, sha in entry["files"].items():
            p = tmp_path / rel
            assert p.is_file()
            assert mod._sha256(p) == sha
    br = on_disk["figures"]["closure_bracket"]["params"]
    # documented in docs/physics/validation.md, section 2.3
    inside = br["contains_measurement"]
    assert inside["2T 100 fg"] and not inside["1T 100 fg"]
    assert (tmp_path / "data" / "pulse_spectrum_time.csv").is_file()
    assert (tmp_path / "data" / "pulse_spectrum_spectrum.csv").is_file()
    assert (tmp_path / "data" / "warpx_vvuq_conv300.csv").is_file()


def test_every_figure_is_listed():
    mod = _module()
    assert set(mod.FIGURES) == {
        "validation",
        "charge_yield_vs_velocity",
        "closure_bracket",
        "pulse_spectrum",
        "sensitivity",
        "multiscale_architecture",
        "picongpu_scaling",
        "warpx_vvuq",
        "mhd_sph_multiphysics",
    }
    assert set(mod.DEFAULT_FORMATS) == {"svg", "pdf", "eps", "png"}
