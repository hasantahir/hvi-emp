#!/usr/bin/env bash
#
# Run the chain and render the composite, end to end.
#
#   scripts/pipeline.sh                        # run what is cheap, then render
#   scripts/pipeline.sh --render-only          # re-render existing data, run nothing
#   scripts/pipeline.sh --render-only \
#       --render-env ablation \
#       --ffmpeg-env ffmpeg-env                # explicit two-environment run
#   scripts/pipeline.sh --dry-run
#
# Options:
#   --render-only            Reuse existing solver output; only render & encode
#   --quicklook              Also draw ParaView-free quicklook previews
#   --dry-run, -n            Print commands without executing them
#   --out DIR                Run directory (default: $HVI_OUT or <repo>/full_chain)
#   --fps N                  Output framerate (default: $HVI_FPS or 12)
#   --render-env NAME|PATH   Conda/mamba env with python & pvbatch (env: HVI_RENDER_ENV)
#   --ffmpeg-env NAME|PATH   Conda/mamba env with working ffmpeg (env: HVI_FFMPEG_ENV)
#   --ffmpeg PATH            Explicit ffmpeg binary (env: HVI_FFMPEG; overrides --ffmpeg-env)
#   -h, --help               Show this help
#
# Based on Hasan's workflow script, with five changes:
#
#   * --render-only. Re-rendering is pure post-processing: the solver data
#     is untouched and no stage re-runs. When the scene was wrong and the
#     physics was fine, this is all you need, and it takes seconds.
#   * A data check before pvbatch. Black frames have two causes that look
#     identical in the log -- a wrong scene, or empty data -- and only one
#     is worth re-rendering for. check_render_data.py tells them apart in
#     under a second.
#   * Paths resolved from the repository, not hardcoded. The original had
#     /home/hasan/hvi_emp_29-9-17/... baked in, which breaks on the next
#     checkout, on another machine, and for anyone else.
#   * Two-environment rendering & assembly. ParaView/solver stacks often pin
#     legacy media libraries that break ffmpeg/libx264. The script validates
#     ffmpeg before use and can pull it from a separate conda/mamba env.
#   * ffmpeg at the end, so the result is a movie rather than 300 PNGs.
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${HVI_OUT:-$REPO/full_chain}"
FRAMES="${HVI_FRAMES:-$OUT/frames}"
FPS="${HVI_FPS:-12}"
RENDER_ENV="${HVI_RENDER_ENV:-}"
FFMPEG_ENV="${HVI_FFMPEG_ENV:-}"
FFMPEG_SPEC="${HVI_FFMPEG:-}"
RENDER_ONLY=0
DRY=0
QUICKLOOK=0
EXTRA=()

RED=$'\033[31m'; GRN=$'\033[32m'; YLW=$'\033[33m'; BLD=$'\033[1m'; RST=$'\033[0m'
say()  { printf '%s\n' "$*"; }
ok()   { printf '  %s[ ok ]%s %s\n' "$GRN" "$RST" "$*"; }
warn() { printf '  %s[warn]%s %s\n' "$YLW" "$RST" "$*"; }
bad()  { printf '  %s[FAIL]%s %s\n' "$RED" "$RST" "$*"; }
step() { printf '\n%s==> %s%s\n' "$BLD" "$*" "$RST"; }
have() { command -v "$1" >/dev/null 2>&1; }

run() {
    if [[ $DRY -eq 1 ]]; then printf '  would run: %s\n' "$*"; return 0; fi
    printf '  + %s\n' "$*"
    "$@"
}

usage() { sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//;$d'; }

# Resolve a conda/mamba environment name or prefix path to its directory.
resolve_env_prefix() {
    local spec="$1"
    local base="" pm="" envs_out="" found=""

    if [[ -d "$spec" ]]; then
        (cd "$spec" && pwd)
        return 0
    fi

    # Fast path: sibling of the currently active environment.
    if [[ -n "${CONDA_PREFIX:-}" ]]; then
        base="$(dirname "$CONDA_PREFIX")"
        if [[ "$(basename "$base")" == "envs" && -d "$base/$spec" ]]; then
            printf '%s\n' "$base/$spec"
            return 0
        fi
    fi

    # Common user environment directories (avoids slow package-manager startup).
    for base in \
        "${MAMBA_ROOT_PREFIX:+$MAMBA_ROOT_PREFIX/envs}" \
        "$HOME/.conda/envs" \
        "$HOME/micromamba/envs" \
        "$HOME/miniforge3/envs" \
        "$HOME/mambaforge/envs" \
        "$HOME/miniconda3/envs" \
        "$HOME/anaconda3/envs"
    do
        if [[ -n "$base" && -d "$base/$spec" ]]; then
            printf '%s\n' "$base/$spec"
            return 0
        fi
    done

    # Fallback: query installed package managers (micromamba > mamba > conda).
    for pm in micromamba mamba conda; do
        if have "$pm"; then
            envs_out="$("$pm" info --envs 2>/dev/null)" || true
            found="$(awk -v t="$spec" '
                $1 == t {
                    sub(/^[[:space:]]*[^[:space:]]+[[:space:]]+(\*[[:space:]]+)?/, "")
                    print
                    exit
                }
            ' <<<"$envs_out")"
            if [[ -n "$found" && -d "$found" ]]; then
                printf '%s\n' "$found"
                return 0
            fi
        fi
    done

    return 1
}

activate_render_env() {
    local spec="$1"
    local prefix="" target=""

    prefix="$(resolve_env_prefix "$spec")" || true
    target="${prefix:-$spec}"

    if [[ -n "$prefix" && "${CONDA_PREFIX:-}" == "$prefix" ]]; then
        return 0
    fi

    # Conda/mamba activate hooks frequently reference unset variables; guard set -u.
    if have conda; then
        set +u
        eval "$(conda shell.bash hook)"
        conda activate "$target" || { set -u; bad "failed to activate render env: $spec"; exit 1; }
        set -u
        hash -r
        return 0
    elif have micromamba; then
        set +u
        eval "$(micromamba shell hook --shell bash)"
        micromamba activate "$target" || { set -u; bad "failed to activate render env: $spec"; exit 1; }
        set -u
        hash -r
        return 0
    elif [[ -n "$prefix" && -d "$prefix/bin" ]]; then
        export CONDA_PREFIX="$prefix"
        export PATH="$prefix/bin:$PATH"
        hash -r
        return 0
    fi

    bad "could not find or activate render environment: $spec"
    exit 1
}

# Verify that an ffmpeg binary actually loads its shared libraries and has libx264.
ffmpeg_ok() {
    local bin="$1"
    local out=""
    [[ -n "$bin" && -x "$bin" ]] || return 1
    out="$(env -u LD_LIBRARY_PATH "$bin" -hide_banner -encoders 2>/dev/null)" || return 1
    [[ "$out" == *libx264* ]]
}

FFMPEG_BIN=""
resolve_ffmpeg() {
    local cand="" prefix="" name=""

    # 1. Explicit binary (--ffmpeg / HVI_FFMPEG)
    if [[ -n "$FFMPEG_SPEC" ]]; then
        if ffmpeg_ok "$FFMPEG_SPEC"; then
            FFMPEG_BIN="$FFMPEG_SPEC"
            return 0
        fi
        bad "requested ffmpeg is missing or cannot load libx264: $FFMPEG_SPEC"
        exit 1
    fi

    # 2. Explicit environment (--ffmpeg-env / HVI_FFMPEG_ENV)
    if [[ -n "$FFMPEG_ENV" ]]; then
        prefix="$(resolve_env_prefix "$FFMPEG_ENV")" || {
            bad "could not find ffmpeg environment: $FFMPEG_ENV"
            exit 1
        }
        cand="$prefix/bin/ffmpeg"
        if ffmpeg_ok "$cand"; then
            FFMPEG_BIN="$cand"
            return 0
        fi
        bad "ffmpeg in '$FFMPEG_ENV' ($cand) is missing or cannot load libx264"
        exit 1
    fi

    # 3. Healthy ffmpeg already on PATH
    if cand="$(command -v ffmpeg 2>/dev/null)" && ffmpeg_ok "$cand"; then
        FFMPEG_BIN="$cand"
        return 0
    fi

    # 4. Auto-discover a sibling dedicated media environment
    for name in ffmpeg-env ffmpeg media; do
        if prefix="$(resolve_env_prefix "$name")"; then
            cand="$prefix/bin/ffmpeg"
            if ffmpeg_ok "$cand"; then
                FFMPEG_BIN="$cand"
                return 0
            fi
        fi
    done

    FFMPEG_BIN=""
    return 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --render-only) RENDER_ONLY=1 ;;
        --quicklook)   QUICKLOOK=1 ;;
        --dry-run|-n)  DRY=1 ;;
        --out)         shift; OUT="${1:?--out requires a directory}"; FRAMES="$OUT/frames" ;;
        --fps)         shift; FPS="${1:?--fps requires a number}" ;;
        --render-env)  shift; RENDER_ENV="${1:?--render-env requires an env name or path}" ;;
        --ffmpeg-env)  shift; FFMPEG_ENV="${1:?--ffmpeg-env requires an env name or path}" ;;
        --ffmpeg)      shift; FFMPEG_SPEC="${1:?--ffmpeg requires a path}" ;;
        -h|--help)     usage; exit 0 ;;
        *)             EXTRA+=("$1") ;;      # passed through to run_full_chain
    esac
    shift
done

# Activate the render environment before resolving tools so PATH/CONDA_PREFIX are final.
if [[ -n "$RENDER_ENV" ]]; then
    activate_render_env "$RENDER_ENV"
fi
resolve_ffmpeg

CHAIN="$REPO/scripts/run_full_chain.py"
CHECK="$REPO/scripts/check_render_data.py"
REPAIR="$REPO/scripts/repair_pvd.py"
COMPOSITE="$OUT/composite.py"
PATTERN="$FRAMES/composite.%04d.png"

say "${BLD}HVI-EMP pipeline${RST}"
say "  repo       : $REPO"
say "  out        : $OUT"
say "  frames     : $FRAMES"
say "  render env : ${CONDA_PREFIX:-<system/PATH>}"
say "  ffmpeg     : ${FFMPEG_BIN:-<none found>}"
[[ ${#EXTRA[@]} -gt 0 ]] && say "  extra      : ${EXTRA[*]}"

# ---------------------------------------------------------------------------
if [[ $RENDER_ONLY -eq 0 ]]; then
    step "Solver stages"
    run python "$CHAIN" --out "$OUT" --run ${EXTRA[@]+"${EXTRA[@]}"}
else
    step "Solver stages -- SKIPPED (--render-only)"
    say "  Existing solver output is reused. Re-rendering does not"
    say "  recompute anything: no stage re-runs and no data is rewritten."
fi

# ---------------------------------------------------------------------------
step "Is there anything to render?"
if [[ -f "$CHECK" ]]; then
    if ! run python "$CHECK" "$OUT"; then
        # A missing index is recoverable without re-running anything: the
        # frames are the expensive part, the .pvd is a few hundred bytes of
        # XML. Offer the repair before telling anyone to re-run a solver.
        if [[ -f "$REPAIR" ]] && find "$OUT" \( -name '*.vti' -o -name '*.vtp' \) \
             -print -quit 2>/dev/null | grep -q .; then
            warn "frames exist but the index does not -- that is repairable"
            say "  Rebuilding the .pvd from the frames already on disk:"
            if run python "$REPAIR" "$OUT" && run python "$CHECK" "$OUT"; then
                ok "index rebuilt; the frames were not touched"
            else
                bad "repair did not recover it"
                say "  Re-run the stage that produced this data."
                exit 1
            fi
        else
            bad "the data is unusable -- re-rendering cannot fix this"
            say "  Fix the stage that produced it, then run again."
            exit 1
        fi
    fi
else
    warn "check_render_data.py not found; skipping the pre-flight"
fi

# ---------------------------------------------------------------------------
step "Composite scene"
run mkdir -p "$FRAMES"
run python "$CHAIN" --out "$OUT" --render --movie "$PATTERN"

if [[ $DRY -eq 0 && ! -f "$COMPOSITE" ]]; then
    bad "no composite script at $COMPOSITE"
    say "  --render writes it only when at least one chapter has data."
    exit 1
fi

# ---------------------------------------------------------------------------
step "Quicklook (no ParaView)"
# Cheap, and it settles the question pvbatch cannot answer: is the picture
# black because the scene is wrong, or because the colour field is empty?
# This reads the arrays directly, so whatever it draws is what is in the
# file. Run it before pvbatch, not after, so there is always something to
# look at.
QL="$REPO/scripts/quicklook.py"
if [[ -f "$QL" ]] && { [[ $QUICKLOOK -eq 1 ]] || ! have pvbatch; }; then
    run python "$QL" --run-dir "$OUT" || warn "quicklook reported problems"
else
    say "  skipped (pass --quicklook to draw ParaView-free previews)"
fi

# ---------------------------------------------------------------------------
step "Render (pvbatch)"
if ! have pvbatch; then
    bad "pvbatch not on PATH (active env: ${CONDA_PREFIX:-none})"
    say "  Pass --render-env <env> (or set HVI_RENDER_ENV), or install ParaView:"
    say "      micromamba install -p \$CONDA_PREFIX -c conda-forge paraview"
    say "  The scene is written; run it later with:"
    say "      pvbatch --force-offscreen-rendering $COMPOSITE"
    say "  Quicklook above already drew previews without it."
    exit 1
fi
# Clear stale frames from any earlier longer render before writing new ones.
run rm -f "$FRAMES"/composite.*.png
run pvbatch --force-offscreen-rendering "$COMPOSITE"

if [[ $DRY -eq 0 ]]; then
    n=$(find "$FRAMES" -name 'composite.*.png' 2>/dev/null | wc -l)
    if [[ "$n" -eq 0 ]]; then
        bad "pvbatch wrote no frames"
        exit 1
    fi
    ok "$n frames in $FRAMES"

    # A frame that is entirely one colour is the black-frame failure. Worth
    # saying so here rather than after you have watched the movie.
    if have python; then
        # Exit 3 from the probe means "blank". Capture it rather than `|| true`,
        # which would discard the very signal being tested for, while still
        # not tripping `set -e`.
        blank_rc=0
        python - "$FRAMES" <<'PY' || blank_rc=$?
import glob, os, sys
d = sys.argv[1]
fs = sorted(glob.glob(os.path.join(d, "composite.*.png")))
if fs:
    mid = fs[len(fs) // 2]
    sz = os.path.getsize(mid)
    # A 1920x1080 PNG of a single flat colour compresses to a few kB.
    if sz < 20000:
        print("  \033[33m[warn]\033[0m %s is only %d bytes -- that is what a "
              "blank\n         frame looks like." % (os.path.basename(mid), sz))
        sys.exit(3)
PY
        if [[ $blank_rc -eq 3 ]]; then
            warn "falling back to quicklook to find out WHY it is blank"
            say "  If quicklook shows structure, the scene is wrong."
            say "  If quicklook is empty too, the colour field has no signal"
            say "  in those frames and no camera change will help."
            [[ -f "$QL" ]] && run python "$QL" --run-dir "$OUT" || true
        fi
    fi
fi

# ---------------------------------------------------------------------------
step "Assemble"
MP4="$OUT/composite.mp4"
if [[ -n "$FFMPEG_BIN" ]]; then
    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
        run env -u LD_LIBRARY_PATH "$FFMPEG_BIN" -y -loglevel error -framerate "$FPS" \
            -i "$PATTERN" -c:v libx264 -pix_fmt yuv420p -crf 18 "$MP4"
    else
        run "$FFMPEG_BIN" -y -loglevel error -framerate "$FPS" \
            -i "$PATTERN" -c:v libx264 -pix_fmt yuv420p -crf 18 "$MP4"
    fi
    [[ $DRY -eq 0 ]] && ok "$MP4"
else
    warn "no working ffmpeg with libx264 found -- frames written, movie not assembled"
    say "  Create an isolated GPL ffmpeg env (leaves the render env untouched):"
    say "      conda create -n ffmpeg-env -c conda-forge 'ffmpeg=*=gpl_*' -y"
    say "  Then re-run with --ffmpeg-env ffmpeg-env, or assemble manually:"
    say "      ffmpeg -framerate $FPS -i '$PATTERN' \\"
    say "             -c:v libx264 -pix_fmt yuv420p -crf 18 '$MP4'"
fi

step "Done"
