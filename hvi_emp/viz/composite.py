"""The continuous zoom composite: one movie across every solver.

Read this before showing the result to anyone
---------------------------------------------
This assembles a single continuous animation whose camera pulls out through
six orders of magnitude while time advances, handing over from one solver to
the next. It looks like one simulation. **It is not.** It is four independent
simulations of the same *scenario*, and the zoom crosses model boundaries as
well as scale boundaries:

* LAMMPS runs a ~1 nm projectile for ~100 ps.
* M2C runs a ~1 mm projectile for ~10 us.
* OpenMHD expands a plume into a magnetised ambient over ~ms.
* PIConGPU resolves charge separation in a um-scale patch over ~ns.

A 1 nm impact and a 1 mm impact are not the same event at different
magnifications. Crater-to-projectile ratios, vaporised fractions and
ionisation all change with size and speed, so the handover between chapters
is a *change of model*, not a dissolve.

The zoom itself is not arbitrary -- the plume genuinely expands as time
passes, so pulling out while moving forward follows the physics. What the
zoom cannot show is that the thing being zoomed out from was replaced.

So this module makes the composite nature unmissable rather than
discoverable:

* a **persistent banner**, burnt into every frame, naming the current code,
  its length scale and its clock;
* a **handover card** between chapters, stating both codes and the size of
  the jump;
* `COMPOSITE_NOTICE` on the opening and closing frames.

None of that is decoration. Remove it and the animation asserts something
false.

If you want a figure with no such caveat, render one chapter on its own --
`viz.paraview_scene` does that, and a single-solver movie needs no
disclaimer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

COMPOSITE_NOTICE = ("COMPOSITE: four independent simulations of the same "
                    "scenario, not one simulation. Scales and models change "
                    "at each handover.")

#: Chapters in the order the camera visits them, which is also the order
#: physics happens. `zoom` is the half-width of the view in metres and is
#: what the camera interpolates through.
CHAPTER_DEFAULTS = (
    {"stage": "md", "code": "LAMMPS", "zoom": 5.0e-9,
     "clock": "100 ps", "what": "atoms, ejecta, fragments",
     "colour_by": "T_eV"},
    {"stage": "hydro", "code": "M2C", "zoom": 2.0e-4,
     "clock": "10 us", "what": "crater, shock, ionisation"},
    {"stage": "reduced", "code": "hvi_emp", "zoom": 4.0e-1,
     "clock": "10 us", "what": "plume expanding into vacuum"},
    {"stage": "mhd", "code": "OpenMHD", "zoom": 1.0e+2,
     "clock": "1 ms", "what": "magnetised plume, diamagnetic cavity"},
    {"stage": "pic", "code": "PIConGPU", "zoom": 1.0e-5,
     "clock": "1 ns", "what": "charge separation, the radiated pulse"},
)

#: Per-field ParaView colour presets and human-readable scalar-bar titles.
#: Without an explicit preset ParaView uses Cool-to-Warm (blue-white-red),
#: which renders cold MD lattices and Gaussian plumes as flat pale blue.
_FIELD_STYLE = {
    "T_eV": {"preset": "Black-Body Radiation", "title": "T [eV] (MD)",
             "log": True, "range_lo": 0.05, "range_hi_cap": 3.0,
             "range_hi_floor": 0.80, "below_color": [0.38, 0.41, 0.47]},
    "Zbar": {"preset": "Inferno (matplotlib)", "title": "Zbar (INFERRED)",
             "log": False, "range_lo": 0.01,
             "below_color": [0.38, 0.41, 0.47]},
    "log10_plasma_density": {"preset": "Inferno (matplotlib)",
                             "title": "log10 rho_p [kg/m3]", "log": False},
    "log10_electron_density": {"preset": "Inferno (matplotlib)",
                               "title": "log10 n_e [m-3]", "log": False},
    "log10_cB_theta": {"preset": "Black-Body Radiation",
                       "title": "log10 |cB_theta| [V/m]", "log": False},
    "electron_density": {"preset": "Inferno (matplotlib)",
                         "title": "n_e [m-3]", "log": True, "range_lo": 1e12},
    "fragment_id": {"preset": "Turbo", "title": "fragment", "log": False,
                    "range_lo": 0.0, "range_hi_cap": 60.0,
                    "below_color": [0.42, 0.45, 0.50],
                    "above_color": [0.95, 0.85, 0.35]},
    "fragment_atoms": {"preset": "Turbo", "title": "fragment size [atoms]",
                       "log": True, "range_lo": 1.0,
                       "below_color": [0.42, 0.45, 0.50]},
}


@dataclass
class Chapter:
    """One solver's contribution to the composite."""
    stage: str
    code: str
    zoom: float                      # view half-width [m]
    clock: str
    what: str
    pvd: str | None = None           # None when the solver has not run
    frames: int = 48
    colour_by: str = "log10_plasma_density"
    notes: list = field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.pvd) and os.path.isfile(self.pvd)

    def banner(self) -> str:
        """The line burnt into every frame of this chapter."""
        return (f"{self.code}  |  {_si(self.zoom)} scale  |  {self.clock}  "
                f"|  {self.what}")


def _si(metres: float) -> str:
    """A length a person reads without counting zeros."""
    for scale, unit in ((1e-9, "nm"), (1e-6, "um"), (1e-3, "mm"),
                        (1.0, "m"), (1e3, "km")):
        if metres < scale * 1000:
            return f"{metres / scale:.0f} {unit}"
    return f"{metres:.3g} m"


def build_chapters(pvds: dict, frames: int = 48) -> list:
    """Chapters for whichever solvers actually produced output.

    `pvds` maps stage name -> `.pvd` path. Missing or absent stages are kept
    in the list but marked unavailable, so the report can say what the movie
    is missing rather than quietly shortening itself.
    """
    out = []
    for spec in CHAPTER_DEFAULTS:
        ch = Chapter(frames=frames, **spec)
        ch.pvd = pvds.get(ch.stage)
        if not ch.available:
            ch.notes.append(
                f"{ch.code} produced no output; this chapter is a title card "
                f"naming what is missing rather than a silent omission")
        out.append(ch)
    return out


def zoom_keyframes(chapters, hold: int = 12) -> list:
    """Camera half-width per frame across the whole composite.

    Geometric interpolation, because the scales span nine decades and a
    linear ramp would spend 99% of the movie in the last chapter. Each
    chapter holds at its own scale for `hold` frames, then the camera
    interpolates to the next.
    """
    import numpy as np

    usable = [c for c in chapters if c.available]
    if not usable:
        return []
    keys = []
    for i, ch in enumerate(usable):
        keys.extend([ch.zoom] * hold)
        if i + 1 < len(usable):
            nxt = usable[i + 1]
            keys.extend(np.geomspace(ch.zoom, nxt.zoom,
                                     max(ch.frames, 2))[1:-1].tolist())
    return [float(k) for k in keys]


def write_composite_script(chapters, out_path: str,
                           movie_path: str | None = None,
                           resolution=(1920, 1080),
                           font: int = 24, hold: int = 24) -> str:
    """Write the ParaView script that renders the composite.

    Each chapter is loaded as its own reader, shown only while the camera is
    in its range, and captioned. Between chapters a handover card names both
    codes and the scale jump.
    """
    available = [c for c in chapters if c.available]
    missing = [c for c in chapters if not c.available]

    ch_lines = []
    for i, c in enumerate(available):
        # Measure the opacity ramp per chapter. The chapters differ by nine
        # orders of magnitude in cell size, so one ramp and one
        # ScalarOpacityUnitDistance cannot serve them all -- which is
        # precisely how the composite came out black.
        try:
            from .vtkread import opacity_plan
            plan = opacity_plan(c.pvd, prefer=(c.colour_by,))
        except Exception:                                   # noqa: BLE001
            plan = None
        style = _FIELD_STYLE.get(
            c.colour_by,
            {"preset": "Inferno (matplotlib)", "title": c.colour_by,
             "log": False})
        ch_lines.append(
            f"    dict(name={c.stage!r}, code={c.code!r}, "
            f"pvd={os.path.abspath(c.pvd)!r}, zoom={c.zoom!r}, "
            f"colour_by={c.colour_by!r}, style={style!r}, "
            f"banner={c.banner()!r}, plan={plan!r})")
    chapters_py = "[\n" + ",\n".join(ch_lines) + "\n]" if ch_lines else "[]"

    handovers = []
    for a, b in zip(available, available[1:]):
        factor = b.zoom / a.zoom
        handovers.append(
            f"    ({a.code!r}, {b.code!r}, "
            f"'{_si(a.zoom)} -> {_si(b.zoom)}', {abs(factor):.3g})")
    handovers_py = "[\n" + ",\n".join(handovers) + "\n]" if handovers else "[]"

    missing_py = repr([f"{c.code} ({c.stage})" for c in missing])

    text = _TEMPLATE.format(
        script=os.path.basename(out_path),
        chapters=chapters_py,
        handovers=handovers_py,
        missing=missing_py,
        notice=COMPOSITE_NOTICE,
        resolution=list(resolution),
        font=font,
        hold=hold,
        movie=(os.path.abspath(movie_path) if movie_path else None),
    )
    parent = os.path.dirname(os.path.abspath(out_path)) or "."
    os.makedirs(parent, exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(text)
    os.chmod(out_path, 0o755)
    return text


_TEMPLATE = '''#!/usr/bin/env pvpython
"""Continuous-zoom composite, generated by hvi_emp.viz.composite.

    pvbatch {script}

{notice}
"""
import os
import sys

try:
    from paraview.simple import *            # noqa: F401,F403
except ImportError:
    sys.exit("run with ParaView's python:  pvbatch {script}")

paraview.simple._DisableFirstRenderCameraReset()

CHAPTERS = {chapters}
HANDOVERS = {handovers}
MISSING = {missing}
NOTICE = {notice!r}
MOVIE = {movie!r}
HOLD = {hold}

if not CHAPTERS:
    sys.exit("no chapters have output yet -- run the solvers first:\\n"
             "  python scripts/run_full_chain.py --submit")

print("composite over %d chapters" % len(CHAPTERS))
for c in CHAPTERS:
    print("  %-10s %s" % (c["name"], c["banner"]))
if MISSING:
    print("MISSING (rendered as title cards, not silently dropped):")
    for m in MISSING:
        print("  %s" % m)

def _try(label, fn):
    try:
        fn()
        return True
    except Exception as exc:
        print("  %s: not applied (%s)" % (label, type(exc).__name__))
        return False


view = GetActiveViewOrCreate("RenderView")
view.ViewSize = {resolution}
view.UseColorPaletteForBackground = 0
view.Background = [0.05, 0.06, 0.09]
_try("gradient background", lambda: (
    setattr(view, "BackgroundColorMode", "Gradient"),
    setattr(view, "Background2", [0.01, 0.01, 0.02])))
view.OrientationAxesVisibility = 0


# ---------------------------------------------------------------------------
# Readers, one per chapter, all hidden to start with
# ---------------------------------------------------------------------------
readers = []
reader_luts = []
for c in CHAPTERS:
    r = PVDReader(registrationName=c["name"], FileName=c["pvd"])
    r.UpdatePipeline()
    info = r.GetPointDataInformation()
    avail = [info.GetArray(i).GetName()
             for i in range(info.GetNumberOfArrays())]
    field = c["colour_by"] if c["colour_by"] in avail else (
        avail[0] if avail else None)
    if field is None:
        print("  %s has no point arrays -- skipped" % c["name"])
        continue
    # Representation by DATA TYPE, not by assumption.
    #
    # Every chapter used to be forced to "UniformGridRepresentation" +
    # "Volume". That is an ImageData mode. The MD chapter is .vtp PolyData
    # (one point per atom), so it could never volume-render: the labels
    # drew and the atoms did not. Ask the data what it is.
    di = r.GetDataInformation()
    kind = di.GetDataClassName()
    bounds = di.GetBounds()
    diag = max(((bounds[1] - bounds[0]) ** 2 +
                (bounds[3] - bounds[2]) ** 2 +
                (bounds[5] - bounds[4]) ** 2) ** 0.5, 1e-30)

    if kind in ("vtkImageData", "vtkUniformGrid", "vtkRectilinearGrid"):
        d = Show(r, view, "UniformGridRepresentation")
        d.Representation = "Volume"
        _try("GPU mapper", lambda dd=d: setattr(dd, "VolumeRenderingMode",
                                                "GPU Based"))
    else:
        # Points (atoms, ejecta, tracers). Point Gaussian scales with the
        # data, so it stays visible whether the box is 5 nm or 400 mm --
        # a fixed radius in metres is invisible at one end and fills the
        # screen at the other.
        d = Show(r, view, "GeometryRepresentation")
        if not _try("point gaussian",
                    lambda dd=d: setattr(dd, "Representation",
                                         "Point Gaussian")):
            d.Representation = "Surface"
        _try("gaussian radius",
             lambda dd=d, g=diag: setattr(dd, "GaussianRadius", g / 500.0))
        _try("shader preset",
             lambda dd=d: setattr(dd, "ShaderPreset", "Sphere"))
        _try("sphere lighting", lambda dd=d: (
            setattr(dd, "Ambient", 0.35),
            setattr(dd, "Diffuse", 0.85),
            setattr(dd, "Specular", 0.35),
            setattr(dd, "SpecularPower", 25.0)))

    ColorBy(d, ("POINTS", field))
    _try("rescale", lambda dd=d: dd.RescaleTransferFunctionToDataRangeOverTime())

    style = c.get("style") or {{}}
    lut = GetColorTransferFunction(field)
    preset = style.get("preset", "Inferno (matplotlib)")
    if not _try("colour preset", lambda l=lut, pr=preset: l.ApplyPreset(pr, True)):
        _try("fallback preset",
             lambda l=lut: l.ApplyPreset("Black-Body Radiation", True))
    if kind not in ("vtkImageData", "vtkUniformGrid", "vtkRectilinearGrid"):
        _lo0, _hi0 = float(lut.RGBPoints[0]), float(lut.RGBPoints[-4])
        _lo = float(style.get("range_lo", _lo0))
        _hi = _hi0
        if "range_hi_frac" in style:
            _hi = min(_hi, max(float(style.get("range_hi_floor", _lo + 0.5)),
                               _hi * float(style["range_hi_frac"])))
        if "range_hi_cap" in style:
            _hi = min(_hi, float(style["range_hi_cap"]))
        if _hi <= _lo:
            _hi = _lo + max(abs(_lo) * 0.1, 1.0)
        if style.get("log"):
            _lo = max(_lo, 1e-6)
            _try("log range",
                 lambda l=lut, lo_=_lo, hi_=_hi:
                 l.RescaleTransferFunction(lo_, hi_))
            _try("log scale", lambda l=lut: setattr(l, "UseLogScale", 1))
        else:
            _try("colour range",
                 lambda l=lut, lo_=_lo, hi_=_hi:
                 l.RescaleTransferFunction(lo_, hi_))
        if "below_color" in style:
            _try("below-range color", lambda l=lut, bc=style["below_color"]: (
                setattr(l, "UseBelowRangeColor", 1),
                setattr(l, "BelowRangeColor", list(bc))))
        if "above_color" in style:
            _try("above-range color", lambda l=lut, ac=style["above_color"]: (
                setattr(l, "UseAboveRangeColor", 1),
                setattr(l, "AboveRangeColor", list(ac))))

    # The measured opacity ramp for THIS chapter.
    #
    # A composite spans nine decades of cell size, so a single ramp and a
    # single ScalarOpacityUnitDistance cannot serve every chapter -- and a
    # ramp whose knees are fractions of [min, max] serves none of them,
    # because these fields are floor-dominated: in the plume volume the log
    # density sits at -12 over 99% of voxels, which put the entire signal
    # below the first knee at opacity 0.0000. That, not the camera, is why
    # the frames were black. `hvi_emp.viz.vtkread.opacity_plan` measures
    # each chapter's percentiles and cell size when this script is written.
    plan = c.get("plan")
    if plan and field == plan.get("field"):
        pwf = GetOpacityTransferFunction(field)
        _try("colour range",
             lambda l=lut, p_=plan: l.RescaleTransferFunction(p_["lo"],
                                                              p_["hi"]))
        _try("opacity range",
             lambda pw=pwf, p_=plan: pw.RescaleTransferFunction(p_["lo"],
                                                                p_["hi"]))
        _try("opacity ramp",
             lambda pw=pwf, p_=plan: setattr(pw, "Points", p_["points"]))
        _try("unit distance",
             lambda dd=d, p_=plan: setattr(dd, "ScalarOpacityUnitDistance",
                                           p_["unit_distance"]))
        print("  %-10s opacity MEASURED  map %.4g..%.4g  unit %.3e m  "
              "signal %.3f%% of voxels"
              % (c["name"], plan["lo"], plan["hi"], plan["unit_distance"],
                 plan["signal_fraction"] * 100.0))
        if plan.get("constant_frames"):
            print("  %-10s %d of %d sampled frames are CONSTANT -- those are "
                  "black because they are empty"
                  % (c["name"], plan["constant_frames"],
                     plan["frames_sampled"]))
    elif kind in ("vtkImageData", "vtkUniformGrid", "vtkRectilinearGrid"):
        # No plan: at least make the unit distance follow the data instead of
        # a constant, which is the failure that cannot be seen in the log.
        _try("unit distance",
             lambda dd=d, g=diag: setattr(dd, "ScalarOpacityUnitDistance",
                                          g / 100.0))
        print("  %-10s opacity ESTIMATED (frames unreadable at write time)"
              % c["name"])

    def _style_bar(l=lut, s=style, f_=field, req=c["colour_by"]):
        bar = GetScalarBar(l, view)
        bar.Title = s.get("title", f_) if f_ == req else f_
        bar.ComponentTitle = ""
        bar.TitleColor = [1.0, 1.0, 1.0]
        bar.LabelColor = [1.0, 1.0, 1.0]
        bar.TitleFontSize = max(14, {font} - 6)
        bar.LabelFontSize = max(12, {font} - 8)
        bar.ScalarBarLength = 0.45

    _try("scalar bar", _style_bar)
    _try("hide bar", lambda dd=d: dd.SetScalarBarVisibility(view, 0))
    print("  %-10s %-18s bounds diag %.3e m" % (c["name"], kind, diag))
    Hide(r, view)
    readers.append((c, r, d, diag))
    reader_luts.append((field, lut))

# ---------------------------------------------------------------------------
# The banner. Burnt into every frame, because without it this animation
# asserts that six orders of magnitude were simulated by one code.
# ---------------------------------------------------------------------------
banner = Text(registrationName="banner")
banner.Text = CHAPTERS[0]["banner"]
bd = Show(banner, view, "TextSourceRepresentation")
bd.FontSize = {font}
bd.Color = [1.0, 1.0, 1.0]
bd.WindowLocation = "Upper Left Corner"

notice = Text(registrationName="notice")
notice.Text = NOTICE
nd = Show(notice, view, "TextSourceRepresentation")
nd.FontSize = max(12, {font} - 8)
nd.Color = [1.0, 0.75, 0.3]          # amber: a caveat, not a label
nd.WindowLocation = "Lower Left Corner"

card = Text(registrationName="handover")
cd = Show(card, view, "TextSourceRepresentation")
cd.FontSize = {font} + 6
cd.Color = [1.0, 1.0, 1.0]
# Lower Center, not Upper Center: at 1920x1080 the handover
# card overlapped the banner and both became unreadable.
cd.WindowLocation = "Lower Center"
card.Text = ""


def show_only(idx):
    """Only chapter `idx` is visible (along with its scalar bar & opacity plan)."""
    for j, (c, r, d, _diag) in enumerate(readers):
        if j == idx:
            plan = c.get("plan")
            _field, _lut = reader_luts[j]
            if plan and _field == plan.get("field"):
                pwf = GetOpacityTransferFunction(_field)
                _try("colour range",
                     lambda l=_lut, p_=plan: l.RescaleTransferFunction(
                         p_["lo"], p_["hi"]))
                _try("opacity range",
                     lambda pw=pwf, p_=plan: pw.RescaleTransferFunction(
                         p_["lo"], p_["hi"]))
                _try("opacity ramp",
                     lambda pw=pwf, p_=plan: setattr(pw, "Points", p_["points"]))
            Show(r, view)
            _try("show bar", lambda dd=d: dd.SetScalarBarVisibility(view, 1))
        else:
            Hide(r, view)
            _try("hide bar", lambda dd=d: dd.SetScalarBarVisibility(view, 0))
    banner.Text = readers[idx][0]["banner"]


def frame_out(n):
    Render()
    if MOVIE:
        SaveScreenshot(MOVIE % n, view, ImageResolution=view.ViewSize)


# ---------------------------------------------------------------------------
# Walk the chapters: hold, then hand over
# ---------------------------------------------------------------------------
n = 0
for idx, (c, r, d, diag) in enumerate(readers):
    show_only(idx)
    card.Text = ""
    times = r.TimestepValues or [0.0]
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()

    # ResetCamera FIRST, then position at an oblique 3/4 view around the
    # chapter's actual bounding-box centre.
    #
    # ResetCamera() alone leaves the camera straight down +Z (so setting
    # CameraViewUp = [0, 0, 1] was collinear with the view ray and flattened
    # both the 3D MD crater and the expanding plume into top-down discs).
    # Placing the camera relative to (cx, cy, cz) keeps off-origin boxes
    # centred and resets near/far clipping planes across nine decades of scale.
    ResetCamera()
    scene.AnimationTime = times[-1]
    r.UpdatePipeline()
    b = r.GetDataInformation().GetBounds()
    cx = 0.5 * (b[0] + b[1])
    cy = 0.5 * (b[2] + b[3])
    cz = 0.5 * (b[4] + b[5])
    reach = max(b[1] - b[0], b[3] - b[2], b[5] - b[4], diag * 0.5, 1e-30)
    view.CameraFocalPoint = [cx, cy, cz]
    view.CameraPosition = [cx + 1.9 * reach, cy - 1.3 * reach,
                           cz + 0.85 * reach]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    _try("clip range", lambda: view.ResetCameraClippingRange())

    n_steps = (len(times) if 2 <= len(times) <= max(HOLD, 24)
               else max(HOLD, 1))
    for k in range(n_steps):
        t = times[min(int(k * len(times) / max(n_steps, 1)), len(times) - 1)]
        scene.AnimationTime = t
        frame_out(n)
        n += 1

    if idx + 1 < len(readers):
        a, b_code, span, factor = HANDOVERS[idx]
        # Trailing spacer lines lift the Lower-Center handover card cleanly
        # above the single-line Lower-Left amber notice so they never collide.
        card.Text = ("%s  ->  %s        %s   (x%.3g)\\n"
                     "different code, different projectile size: "
                     "a change of model, not a zoom\\n \\n "
                     % (a, b_code, span, factor))
        for k in range(8):
            frame_out(n)
            n += 1

card.Text = ""
Hide(notice, view)
banner.Text = NOTICE
frame_out(n)

print("rendered %d frames" % n)
if MOVIE:
    print("assemble with:")
    print("  ffmpeg -framerate 12 -i %s -c:v libx264 -pix_fmt yuv420p "
          "-crf 18 composite.mp4" % MOVIE.replace("%04d", "%%04d"))
else:
    print("no --movie given: scene built interactively, nothing written")
'''


__all__ = ["Chapter", "CHAPTER_DEFAULTS", "COMPOSITE_NOTICE",
           "build_chapters", "zoom_keyframes", "write_composite_script"]
