# kint

Gaussian integrals and the operations built on them (Coulomb and exchange
matrices, density fitting, seminumerical exchange, DFT exchange-correlation,
and their nuclear gradients and Hessian terms), written once in C++20 and Kokkos and run on
NVIDIA GPUs (CUDA), AMD GPUs (HIP) or CPUs (OpenMP with explicit SIMD).

The interface works at the level a quantum chemistry program needs: give it
a basis and a density, get back J, K, V_xc, a gradient or a Hessian term. It does not hand
out shell quartets one at a time. Everything is planned once per geometry
(shell pairs sorted by class, screening data, device uploads, workspace),
after which each call is a sequence of kernel launches and vendor GEMMs.

kint is the integral backend for [occ](https://github.com/peterspackman/occ),
and that is where it gets its end-to-end testing. It is early software and
the API will change.

## What it computes

Shells up to l = 4 (g) in the orbital basis and l = 6 (i) in auxiliary
bases, Cartesian or spherical.

| | Energy / matrix | Nuclear gradient | Hessian terms |
|---|---|---|---|
| Overlap, kinetic, nuclear attraction (point charges) | yes | yes | yes |
| Multipole moments to order 4 | yes | | |
| Effective core potentials (semilocal and local) | yes | | |
| Two- and three-centre Coulomb, (P\|Q) and (ab\|P) | yes | yes | yes |
| Four-centre Coulomb and exchange, J[D] and K[D] | yes | yes | yes |
| Density-fitted J (split-RI-J, nothing stored) and K | yes | yes | |
| Seminumerical (COSX) exchange | yes | yes | yes |
| DFT exchange-correlation: LDA, GGA, meta-GGA | yes | yes | yes |
| VV10 nonlocal correlation | yes | yes | |

Hessian terms are the second derivatives at fixed orbitals, with the Fock
matrix derivatives and the exchange-correlation response that a
coupled-perturbed SCF needs. Solving those equations is left to the caller.
Density-fitted Hessians are assembled from the two- and three-centre terms.
The two- to four-centre Coulomb ones run on the CPU in every build; the
rest run on the device.

The two-electron integrals also come in a long-range form,
erf(ω r₁₂)/r₁₂, for range-separated hybrids. The exchange-correlation
functionals follow libxc's definitions and ids. Implemented: Slater, VWN,
PW92, PBE, B88, PW91, LYP, P86, B97, TPSS, r²SCAN, M06-2X, the ωB97 family
(ωB97, ωB97X, ωB97X-D, ωB97X-D3, ωB97X-V, ωB97M-V), CAM-B3LYP, and the usual
hybrids built from them (B3LYP, B3PW91, PBE0). `kint::xc::supported(id)`
says whether an id is covered.

Grids: Lebedev angular grids, Becke partitioning with Treutler-Ahlrichs
radii, and seminumerical-exchange grids at three levels (Gauss-Chebyshev
radial quadrature with the M3 mapping, Lebedev orders varying by shell). A
grid made elsewhere, such as a DFT grid, can be passed in point by point.

## Building

Requires CMake 3.25 and a C++20 compiler. Kokkos 4.4 or later is used if
CMake can find it; otherwise Kokkos 5.2.2 is fetched and configured for the
backend chosen below. Linear algebra is cuBLAS/cuSOLVER, rocBLAS/rocSOLVER
or LAPACK, depending on the backend.

```sh
cmake --preset cpu     # OpenMP, -march=native
cmake --preset cuda    # NVIDIA; Ada (sm_89) unless e.g. -DKokkos_ARCH_HOPPER90=ON
cmake --preset hip     # AMD, with hipcc; MI250X (gfx90a) unless e.g. -DKokkos_ARCH_AMD_GFX942=ON
cmake --build build/cuda
```

The presets put each build in `build/<preset>`. Without them, the same
options apply, e.g. `cmake -B build -G Ninja -DKINT_ENABLE_CUDA=ON`.

A full GPU build compiles several thousand kernel instantiations and takes
about 15 minutes on 8 cores. While working on the four-centre device kernels,
`-DKINT_DEV_MAX_L=2` compiles only the classes up to d, which is much
faster; the classes left out throw when called.

Options:

| Option | Default | |
|---|---|---|
| `KINT_ENABLE_CUDA`, `KINT_ENABLE_HIP` | OFF | GPU backend, when kint fetches Kokkos |
| `KINT_ENABLE_OPENMP` | ON | OpenMP host backend (serial if OFF) |
| `KINT_BUILD_TESTS` | ON | tests (fetches Catch2, libcint and libxc) |
| `KINT_BUILD_BENCH` | ON | benchmarks |
| `KINT_DEV_MAX_L` | 6 | highest l of the compiled four-centre device classes |
| `KINT_USE_CCACHE` | OFF | compile through ccache when it is found |

### Using it from another CMake project

```cmake
CPMAddPackage(NAME kint GITHUB_REPOSITORY peterspackman/kints GIT_TAG <tag>
              OPTIONS "KINT_BUILD_TESTS OFF" "KINT_BUILD_BENCH OFF")
target_link_libraries(myprogram PRIVATE kint::host)
```

or `add_subdirectory` on a checkout. There are two targets:

- `kint::kint` is the full API (`<kint/eri.h>`, `<kint/df.h>`,
  `<kint/cosx.h>`, `<kint/xc.h>`, ...). It works on Kokkos views, so code
  that uses it compiles with the device compiler.
- `kint::host` (`<kint/host.h>`) takes plain shell data and column-major
  `double*` arrays in host memory, and copies to and from the device itself.
  No Kokkos headers or device compiler are needed. occ uses this one.

```cpp
#include <kint/host.h>

std::vector<kint::host::Shell> shells = ...;  // l, centre (bohr), exponents, coefficients
kint::host::TwoElectron eri(shells, /*pure=*/true);
std::vector<double> J(n * n), K(n * n);
eri.jk(D.data(), J.data(), K.data());
```

kint applies no normalisation of its own: a shell's functions are
Σᵢ cᵢ xᵃyᵇzᶜ e^(−eᵢr²) (Cartesian) or Σᵢ cᵢ rˡ Y_lm e^(−eᵢr²) (spherical)
with the coefficients exactly as given. Cartesian functions are ordered xx,
xy, xz, yy, yz, zz, ...; spherical ones m = −l..l. Matrices are column-major.

## Precision

GPUs differ by up to 64x in fp64 throughput, so kint chooses precision per
device. GPUs with full-rate fp64 (data-centre parts such as the MI250X) run
in fp64. On consumer GPUs, whose fp64 rate is a small fraction of fp32
(`kint::host::fp64_weak()`), the work whose error can be bounded moves to
fp32:

- Four-centre integrals whose Schwarz bound times the largest density
  element falls below a threshold run in fp32 and are accumulated in fp64
  (`set_jk_fp32`, `set_gradient_fp32`). The rest stay in fp64.
- COSX potential integrals run in fp32 with fp64 accumulation.
- Large GEMMs can use fp64 emulation: the vendor's, or kint's own Ozaki
  scheme on int8 products (`<kint/ozaki.h>`).

The fp32 J/K, gradients and COSX are tested against their fp64 results.

## Layout

```
include/kint/        public API: one header per operation, plus host.h
include/kint/core/   Boys function, Rys roots, Hermite tables, SIMD, workspace
include/kint/generated/   generated headers (checked in)
src/core/            basis, Boys/Rys tables, shared kernel building blocks
src/integrals/       one-electron, (P|Q), (ab|P) and their derivatives
src/ecp/             effective core potentials
src/eri/             four-centre J, K and gradients (host and device kernels)
src/df/              density fitting
src/cosx/            seminumerical exchange, its gradient and Hessian terms
src/xc/              functionals, XC matrix, gradient, response, Hessian terms, VV10
src/grid/            molecular grids
src/linalg/          BLAS/LAPACK wrappers per backend, Ozaki GEMM
src/host/            the kint::host facade, and the CPU-only derivative integrals
                     behind it (md_integrals)
codegen/             kernel generator
cmake/               kernel instantiation lists and compile-cost tables
tests/, bench/
```

Within a feature directory:

- `<feature>.cpp` is the driver, shared by every backend.
- `<feature>_host.cpp` and `<feature>_device.cpp` hold the parts that differ
  between the CPU SIMD kernels and the GPU kernels. Only one of the pair is
  built.
- `kernels_*.h` hold kernel bodies.
- `*_impl.h` are explicit-instantiation headers, included only by the
  generated instantiation files (below).

## How the kernels are generated

Two layers produce the kernels.

**Generated recursions (`codegen/kintgen.py`).** A standalone Python script,
standard library only, writes the headers in `include/kint/generated/`:

- `rints_0.h` to `rints_17.h`, included through `rints.h`: the Hermite
  Coulomb integrals R_tuv up to t+u+v = 17, as straight-line code, one
  file and function per total angular momentum. They come from
  the McMurchie-Davidson recursion
  R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + X R^{n+1}_{t,u,v}, with every
  intermediate evaluated once and in dependency order. The generator also
  records the multiply-add count of each.
- `solid_harmonics.h`: the Cartesian-to-spherical transformation up to
  l = 8 as sparse coefficient tables. Each coefficient is also split into a
  float pair (hi + lo), so the fp32 kernels transform without the rounding
  error of a single float.

The output is checked in, so building kint doesn't need Python. After
changing the generator, run `cmake --build build --target kint_codegen` (or
`python3 codegen/kintgen.py`) and commit the result.

**Per-class instantiation (`cmake/KintKernels.cmake`).** The integral
kernels are C++ templates on the angular momenta of their shells (and on
precision and Cartesian/spherical). Each angular momentum class compiles to
code with fixed loop bounds, fixed array sizes and the matching R_tuv
recursion. `kint_kernel_sources()` lists the classes each family needs, for
example every (la, lb, lc, ld) with l ≤ 4 for four-centre integrals. It then
writes explicit-instantiation files into the build tree:

```cpp
#include "eri/eri_j_dev_impl.h"
namespace kint::detail {
KINT_INSTANTIATE_ERI_J_DEV(4, 2, double)
KINT_INSTANTIATE_ERI_J_DEV(3, 3, float)
...
}
```

Classes are packed into files by estimated compile time (first-fit
decreasing, `KINT_TU_BUDGET`). Cheap classes then share the fixed per-file
cost of the Kokkos headers, and expensive ones get files of their own and
compile in parallel. The estimates are in `cmake/KintCompileCosts.cmake`.
`tools/compile_costs.sh` regenerates them from a build configured with
`-DKINT_TU_BUDGET=0` (one class per file). At run time the drivers dispatch
on the class (`src/core/dispatch.h`), which turns the run-time angular
momenta into a call of the matching instance.

Drivers include only launch declarations, never kernel bodies. Editing a
kernel therefore rebuilds only its own instantiation files, and editing a
driver rebuilds no kernels.

**Algorithms.** Integrals are McMurchie-Davidson throughout (Hermite
expansion, then R_tuv), except the one-centre potential integrals used by
nuclear attraction and COSX. For those, each (la, lb) class picks
Obara-Saika or Rys quadrature, whichever measured faster, and the choice
differs between CPU and GPU (`src/integrals/potential_algo.h`). On the CPU,
the four- and three-centre kernels run several shell quartets (or aux
shells) at once in SIMD lanes. On the GPU, the four-centre gradient kernels
work from the quartet's two-particle density; J is a J-engine, which
contracts the ket density in Hermite space before the R integrals; and K
keeps a block of bra primitives' intermediates in team scratch memory. Writes are partitioned
so that no two threads add to the same output, which keeps every result
deterministic without atomics.

More detail on the COSX screening is in `docs/cosx_screening.md`.

## Tests and benchmarks

```sh
cmake --build build --target kint_tests && ./build/tests/kint_tests
```

The tests compare the integrals and J/K with libcint, the functionals with
libxc, density fitting and COSX with exact results, and every gradient with
finite differences. ECPs are checked against limits with known answers (a
vanishing exponent gives the overlap; equal semilocal channels give a local
term). The fp32 and emulated paths are compared with their fp64 results.
The same tests run on each backend.

The benchmarks in `bench/` (`kint_ints_bench`, `kint_df_bench`,
`kint_cosx_bench`, `kint_xc_bench`, `kint_gemm_bench`) read molecules from
`bench/molecules/` and basis sets in the Basis Set Exchange's JSON format
from `$KINT_BASIS_DIR`.

## Licence

kint is free software: you can redistribute it and/or modify it under the
terms of the GNU Lesser General Public License, version 3 or (at your
option) any later version, as published by the Free Software Foundation.
The LGPL is a set of additional permissions on top of the GNU General Public
License version 3: see `COPYING.LESSER` and `COPYING`.

`src/grid/lebedev.cpp` is derived from PySCF and Gerald Knizia's
CxLebedevGrid, after Dmitri Laikov's original, under the Apache License 2.0;
its header carries the notices.
