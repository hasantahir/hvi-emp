"""Tests for thin-plate & Whipple-shield hypervelocity perforation (Option A MD + Option B OpenRadioss SPH)."""

from __future__ import annotations

from hvi_emp.solvers.lammps_stage1 import (
    generate_input_deck,
    plate_perforation_config,
)
from hvi_emp.solvers.openradioss_plate import (
    OpenRadiossPlateConfig,
    write_opencourant_scene_script,
    write_plate_deck,
)
from hvi_emp.viz.paraview_scene import write_particle_scene_script


def test_lammps_thin_plate_and_whipple_deck():
    single = plate_perforation_config(material="Al", velocity=10e3, whipple=False)
    deck = generate_input_deck(single, potential_dir="/pots")
    assert "boundary        f f f" in deck
    assert "create_box      2 simbox" in deck
    assert "Thin-plate perimeter clamp" in deck
    assert "region          rear_plate" not in deck
    # Free rear face: rcore0 starts below z=0 (no bottom clamp)
    core0 = [ln for ln in deck.splitlines() if ln.startswith("region          rcore0")][0]
    assert "-0.50" in core0

    whipple = plate_perforation_config(material="Al", velocity=12e3, whipple=True)
    wdeck = generate_input_deck(whipple, potential_dir="/pots")
    assert "create_box      3 simbox" in wdeck
    assert "region          rear_plate" in wdeck
    assert "create_atoms    3 region rear_plate" in wdeck
    assert "group           gtarget type 1 3" in wdeck
    assert "Al Al Al" in wdeck


def test_paraview_fraunhofer_side_on_camera(tmp_path):
    pvd = tmp_path / "md_atoms.pvd"
    pvd.write_text("<VTKFile/>")
    out = tmp_path / "scene_plate.py"
    txt = write_particle_scene_script(
        str(pvd), str(out), colour_by="fragment_id",
        preset="paper", camera="fraunhofer",
    )
    assert "view.Background = [0.0, 0.0, 0.0]" in txt
    assert "view.CameraViewUp = [1.0, 0.0, 0.0]" in txt
    assert "view.OrientationAxesVisibility = 0" in txt


def test_openradioss_sph_plate_and_whipple_decks(tmp_path):
    cfg = OpenRadiossPlateConfig(
        plate_material="Al",
        plate_width_mm=20.0,
        plate_thickness_mm=2.0,
        projectile_diameter_mm=4.0,
        dx_mm=1.0,
        whipple=True,
        rear_gap_mm=8.0,
        rear_thickness_mm=2.0,
        t_end_ms=0.005,
        n_frames=10,
    )
    res = write_plate_deck(cfg, str(tmp_path))
    assert res["n_front_plate"] > 0
    assert res["n_projectile"] > 0
    assert res["n_rear_plate"] > 0

    s_txt = open(res["starter"]).read()
    e_txt = open(res["engine"]).read()
    assert "/MAT/LAW4/1" in s_txt
    assert "/EOS/GRUNEISEN/1" in s_txt
    assert "/PROP/TYPE34/1" in s_txt
    assert "/SPHCEL/3" in s_txt
    # Column 2 of /SPHCEL must be Flag=0 so every particle inherits Mp from /PROP/TYPE34
    sph_lines = s_txt.split("/SPHCEL/1\n")[1].splitlines()
    assert sph_lines[0].split() == ["1", "0"]
    assert sph_lines[1].split() == ["2", "0"]
    assert "/INIVEL/TRA/1" in s_txt
    assert "/BCS/1" in s_txt
    assert "/ANIM/ELEM/EPSP" in e_txt

    scene_py = tmp_path / "render_sph.py"
    txt = write_opencourant_scene_script(
        str(tmp_path / "vtk"), str(scene_py),
        dx_mm=1.0, colour_by="SPHELEM_Plastic_Strain",
        movie_path=str(tmp_path / "plate.mp4"),
    )
    assert "LegacyVTKReader" in txt
    assert "view.CameraViewUp = [1.0, 0.0, 0.0]" in txt
    assert "SPHELEM_Plastic_Strain" in txt
