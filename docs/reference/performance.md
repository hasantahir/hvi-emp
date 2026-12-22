# Performance & Scaling

Run the built-in benchmark suite on your machine to measure CPU, memory, and optional CuPy throughput:

```bash
python scripts/benchmark.py            # CPU benchmarks
python scripts/benchmark.py --gpu      # include CuPy CUDA paths
HVI_EMP_WORKERS=1 python -m hvi_emp doctor
```

---

## 1. Where Hardware Scaling Applies

A **single reduced-chain scenario** is inherently sequential: Stage 2 integrates ~44,000 stiff ODE steps over a 24-element state vector. Adding CPU cores or a GPU cannot speed up a single trajectory (CUDA kernel launch latency exceeds the ODE right-hand side). Single-run speed comes from algorithmic vectorisation (branch-free bilinear log-grid Saha lookup: ~2.4 s for 2T expansion, 17 µs per 24-shell lookup).

Hardware parallelism accelerates workloads **around** the single ODE:

| Workload | Mechanism | Scaling Behaviour |
| :--- | :--- | :--- |
| **Ionisation table build** (64 density rows) | Multiprocessing (`parallel_map`) | ~3.4× on 4 cores; ~12.8× on 64 cores |
| **Parameter / velocity sweeps** | Multiprocessing (`parallel_map`) | Linear up to `min(n_items, n_cores)`; worker pool is automatically capped at item count |
| **MD frame post-processing** ($10^6\text{–}10^8$ atoms) | NumPy vectorised / optional CuPy | Streaming frame-by-frame; ~22 s/frame for 11.2M atoms on CPU |
| **`.vti` volume sampling** ($10^6\text{–}10^8$ voxels) | Broadcast views / optional CuPy | Sparse coordinate views cut coordinate RAM 5× (671 MB → 134 MB at $256^3$) |
| **Production solvers** (LAMMPS, M2C, Idefix, PIConGPU, WarpX) | MPI / Kokkos CUDA / alpaka | True multi-core and GPU-accelerated physics |

---

## 2. CPU Parallelism (`hvi_emp.parallel`)

`parallel_map` powers `velocity_sweep` and Saha table construction with four guarantees:

1. **Deterministic ordering:** Results are returned in input index order regardless of completion order.
2. **Bit-identical to serial:** Independent task execution guarantees zero floating-point drift relative to `workers=1`.
3. **Explicit failure tracking:** Exceptions inside a sweep item return `None` / `0` and increment `res["n_failed"]` instead of silently hiding non-convergence.
4. **No nested pools:** Workers automatically run inline if called inside an existing pool.

Control concurrency via the `workers` argument or `HVI_EMP_WORKERS`:

```bash
export HVI_EMP_WORKERS=16   # or 1 inside MPI / Slurm single-core tasks
```

---

## 3. Optional CuPy GPU Acceleration (`hvi_emp.accel`)

`hvi_emp.accel` transparently selects NumPy or CuPy based on array size, falling back cleanly to NumPy whenever CuPy or a GPU is absent:

```python
from hvi_emp.accel import get_namespace, accel_selftest

xp, on_gpu = get_namespace(prefer_gpu=True, n_elements=arr.size)
print(accel_selftest())   # verify GPU vs CPU agreement on 4M table lookups
```

- **Crossover threshold:** `GPU_MIN_ELEMENTS = 1_000_000`. Below $10^6$ elements, PCIe transfer overhead exceeds kernel savings, so `get_namespace` returns NumPy.
- **Matching CUDA wheel:** Install the CuPy wheel matching your CUDA major version (`cupy-cuda12x` for CUDA 12.x, `cupy-cuda13x` for CUDA 13.x). `doctor` reports the matching wheel for your `nvcc`.
- **Precision:** GPU reductions agree with CPU to floating-point tolerance (not bitwise). Callers opt in explicitly.

---

## 4. Production Solver Sizing & Multi-GPU Planning

### LAMMPS MD Cost Model

`hvi_emp.solvers.lammps_stage1.scale_table()` reports atom counts and rough wall-clock estimates for all presets (`tiny`, `small`, `medium`, `paper` ≈ 11.2M atoms, `fraile` ≈ 40M atoms). Single-GPU Kokkos performance depends strongly on neighbor skin (`neighbor 1.0 bin` vs `2.0 bin`) and compute capability (`Kokkos_ARCH_BLACKWELL120` vs PTX JIT).

### M2C Continuum Hydrocode Cost

With coupled non-ideal Saha ionisation, M2C wall time is **compute-bound, not memory-bound** (~1.2 ms per cell-step per core). On 64 cores, 2D axisymmetric runs (50 cells/$r_p$) take ~10–40 h per velocity case (longer at higher speeds due to explicit CFL shrinkage). Size 3D oblique cases by wall time (default 20 cells/$r_p$, ~12M cells, ~2 GB RAM) rather than memory capacity.

### Multi-GPU Idefix Planning (`gpu_plan`)

`hvi_emp.solvers.idefix_stage2.gpu_plan` computes optimal cubic MPI domain decompositions, checks device VRAM (~400 B/cell against 75% of GPU memory), and flags CUDA-aware MPI requirements:

```python
from hvi_emp.solvers.idefix_stage2 import fletcher_idefix_config, gpu_plan

plan = gpu_plan(fletcher_idefix_config("fig6_parallel"), "RTX5090", n_gpu=4)
print(plan["command"])       # mpirun -np 4 ... ./idefix -dec 4 1 1
print(plan["kokkos_arch"])   # BLACKWELL120
```

Verify CUDA-aware MPI before multi-GPU runs (without it, halo exchanges round-trip through host RAM):

```bash
ompi_info --parsable --all | grep mpi_built_with_cuda_support
```
