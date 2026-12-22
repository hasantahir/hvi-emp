#!/usr/bin/env bash
# Install and compile miluphcuda (CUDA SPH for hypervelocity impacts) on Linux GPUs.
#
# Usage:
#   scripts/install_miluphcuda.sh               # default: 2D, auto-detect GPU arch
#   scripts/install_miluphcuda.sh --dim 3       # 3D build
#   scripts/install_miluphcuda.sh --arch sm_120 # explicit Blackwell RTX 5090 target
#
set -euo pipefail

DIM=2
ARCH=""
SRC_DIR="${MILUPHCUDA_DIR:-$HOME/src/miluphcuda}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dim)  shift; DIM="${1:?--dim requires 2 or 3}" ;;
        --arch) shift; ARCH="${1:?--arch requires e.g. sm_120 or sm_86}" ;;
        --dir)  shift; SRC_DIR="${1:?--dir requires a path}" ;;
        -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

if [[ -z "$ARCH" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')"
        ARCH="sm_${cc}"
    else
        ARCH="sm_86"
    fi
fi

echo "==> miluphcuda CUDA SPH installer (DIM=${DIM}, ARCH=${ARCH}, DIR=${SRC_DIR})"

if [[ ! -d "$SRC_DIR/.git" ]]; then
    mkdir -p "$(dirname "$SRC_DIR")"
    git clone https://github.com/christophmschaefer/miluphcuda.git "$SRC_DIR"
else
    echo "  [ ok ] already cloned at $SRC_DIR"
fi

# libconfig is required by miluphcuda to read material.cfg
if [[ -n "${CONDA_PREFIX:-}" ]] && [[ ! -f "$CONDA_PREFIX/include/libconfig.h" ]]; then
    echo "==> Installing libconfig into active conda env ($CONDA_PREFIX)"
    conda install --override-channels -c conda-forge libconfig -y
fi

cd "$SRC_DIR"

# Configure parameter.h for hypervelocity solid-to-vapour Tillotson impacts
if [[ -f include/parameter.h ]]; then
    sed -i -E "s/^#define[[:space:]]+DIM[[:space:]]+.*/#define DIM ${DIM}/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+SOLID[[:space:]]+.*/#define SOLID 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+PLASTICITY[[:space:]]+.*/#define PLASTICITY 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+GRAVITATING_POINT_MASSES[[:space:]]+.*/#define GRAVITATING_POINT_MASSES 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+GRAVITY_SIM[[:space:]]+.*/#define GRAVITY_SIM 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+INTEGRATE_ENERGY[[:space:]]+.*/#define INTEGRATE_ENERGY 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+INTEGRATE_DENSITY[[:space:]]+.*/#define INTEGRATE_DENSITY 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+INTEGRATE_SML[[:space:]]+.*/#define INTEGRATE_SML 1/" include/parameter.h
fi

EXTRA_INC=""
EXTRA_LIB=""
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    EXTRA_INC="-I${CONDA_PREFIX}/include"
    EXTRA_LIB="-L${CONDA_PREFIX}/lib -Wl,-rpath,${CONDA_PREFIX}/lib"
fi

make clean || true
make -j "$(nproc)" \
    CUDA_ARCH="${ARCH}" \
    NVCCFLAGS="-O3 -arch=${ARCH} ${EXTRA_INC}" \
    LDFLAGS="${EXTRA_LIB} -lconfig -lm"

if [[ -x "$SRC_DIR/miluphcuda" ]]; then
    echo "  [ ok ] built $SRC_DIR/miluphcuda"
    echo "  Export: export MILUPHCUDA_BIN=$SRC_DIR/miluphcuda"
else
    echo "  [FAIL] build did not produce $SRC_DIR/miluphcuda" >&2
    exit 1
fi
