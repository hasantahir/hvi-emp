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

NVCC_BIN="$(command -v nvcc || true)"
if [[ -z "$NVCC_BIN" ]]; then
    echo "  [FAIL] nvcc not found on PATH; activate a CUDA toolkit >= 12.8 environment first." >&2
    exit 1
fi
CUDA_BIN_DIR="$(dirname "$NVCC_BIN")"
CUDA_ROOT="$(dirname "$CUDA_BIN_DIR")"

# Detect CUDA include/lib dirs (handles both standard /usr/local/cuda and conda-forge layout)
if [[ -d "${CUDA_ROOT}/targets/x86_64-linux/include" ]]; then
    CUDA_INC="${CUDA_ROOT}/targets/x86_64-linux/include"
    CUDA_LIB="${CUDA_ROOT}/targets/x86_64-linux/lib"
else
    CUDA_INC="${CUDA_ROOT}/include"
    CUDA_LIB="${CUDA_ROOT}/lib64"
fi

# Host compiler (prefer system g++ for nvcc compatibility if present)
HOST_CXX="${HOST_CXX:-$(command -v /usr/bin/g++ || command -v g++ || command -v c++)}"

echo "==> miluphcuda CUDA SPH installer (DIM=${DIM}, ARCH=${ARCH}, DIR=${SRC_DIR})"
echo "    nvcc     : ${NVCC_BIN}"
echo "    host cxx : ${HOST_CXX}"

if [[ ! -d "$SRC_DIR/.git" ]]; then
    mkdir -p "$(dirname "$SRC_DIR")"
    git clone https://github.com/christophmschaefer/miluphcuda.git "$SRC_DIR"
else
    echo "  [ ok ] already cloned at $SRC_DIR"
fi

# libconfig is required by miluphcuda to read material.cfg
CONDA_BASE="${CONDA_PREFIX:-$CUDA_ROOT}"
if [[ -f "${CONDA_BASE}/conda-meta/history" ]] && [[ ! -f "${CONDA_BASE}/include/libconfig.h" ]]; then
    echo "==> Installing libconfig into conda env (${CONDA_BASE})"
    conda install -p "${CONDA_BASE}" -c conda-forge libconfig -y
fi

cd "$SRC_DIR"

# Configure parameter.h for hypervelocity solid-to-vapour Tillotson impacts
if [[ -f include/parameter.h ]]; then
    sed -i -E "s/^#define[[:space:]]+DIM[[:space:]]+.*/#define DIM ${DIM}/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+SOLID[[:space:]]+.*/#define SOLID 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+HYDRO[[:space:]]+.*/#define HYDRO 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+VON_MISES_PLASTICITY[[:space:]]+.*/#define VON_MISES_PLASTICITY 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+COLLINS_PLASTICITY_SIMPLE[[:space:]]+.*/#define COLLINS_PLASTICITY_SIMPLE 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+COLLINS_PLASTICITY[[:space:]]+.*/#define COLLINS_PLASTICITY 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+DRUCKER_PRAGER_PLASTICITY[[:space:]]+.*/#define DRUCKER_PRAGER_PLASTICITY 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+MOHR_COULOMB_PLASTICITY[[:space:]]+.*/#define MOHR_COULOMB_PLASTICITY 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+JC_PLASTICITY[[:space:]]+.*/#define JC_PLASTICITY 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+PALPHA_POROSITY[[:space:]]+.*/#define PALPHA_POROSITY 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+STRESS_PALPHA_POROSITY[[:space:]]+.*/#define STRESS_PALPHA_POROSITY 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+FAST_INTEGRATION_SCHEME[[:space:]]+.*/#define FAST_INTEGRATION_SCHEME 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+GRAVITATING_POINT_MASSES[[:space:]]+.*/#define GRAVITATING_POINT_MASSES 0/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+INTEGRATE_ENERGY[[:space:]]+.*/#define INTEGRATE_ENERGY 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+INTEGRATE_DENSITY[[:space:]]+.*/#define INTEGRATE_DENSITY 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+VARIABLE_SML[[:space:]]+.*/#define VARIABLE_SML 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+INTEGRATE_SML[[:space:]]+.*/#define INTEGRATE_SML 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+READ_INITIAL_SML_FROM_PARTICLE_FILE[[:space:]]+.*/#define READ_INITIAL_SML_FROM_PARTICLE_FILE 1/" include/parameter.h
    sed -i -E "s/^#define[[:space:]]+HDF5IO[[:space:]]+.*/#define HDF5IO 1/" include/parameter.h
fi

INC_FLAGS="-Iinclude -I${CUDA_INC}"
LIB_FLAGS="-L${CUDA_LIB} -Xlinker -rpath=${CUDA_LIB}"
if [[ -d "${CONDA_BASE}/include" ]]; then
    INC_FLAGS="${INC_FLAGS} -I${CONDA_BASE}/include"
    LIB_FLAGS="${LIB_FLAGS} -L${CONDA_BASE}/lib -Xlinker -rpath=${CONDA_BASE}/lib"
fi
if [[ -d "/usr/include/hdf5/serial" ]]; then
    INC_FLAGS="${INC_FLAGS} -I/usr/include/hdf5/serial"
    LIB_FLAGS="${LIB_FLAGS} -L/usr/lib/x86_64-linux-gnu/hdf5/serial"
fi

make clean || true
make -j "$(nproc)" \
    CC="${HOST_CXX}" \
    CUDA_DIR="${CUDA_ROOT}" \
    NVCC="${NVCC_BIN}" \
    GPU_ARCH="-arch=${ARCH}" \
    INCLUDE_DIRS="${INC_FLAGS}" \
    LDFLAGS="-lm -ccbin ${HOST_CXX} ${LIB_FLAGS} -lcudart -lpthread -lconfig -lhdf5"

if [[ -x "$SRC_DIR/build/miluphcuda" ]]; then
    ln -sf build/miluphcuda "$SRC_DIR/miluphcuda"
    echo "  [ ok ] built $SRC_DIR/build/miluphcuda (linked at $SRC_DIR/miluphcuda)"
    echo "  Export: export MILUPHCUDA_BIN=$SRC_DIR/miluphcuda"
elif [[ -x "$SRC_DIR/miluphcuda" ]]; then
    echo "  [ ok ] built $SRC_DIR/miluphcuda"
    echo "  Export: export MILUPHCUDA_BIN=$SRC_DIR/miluphcuda"
else
    echo "  [FAIL] build did not produce $SRC_DIR/build/miluphcuda" >&2
    exit 1
fi
