# Layout: one directory per feature (core, integrals, ecp, eri, df, cosx, xc,
# grid, linalg), each holding its drivers and private headers; includes are
# relative to this directory. <feature>.cpp drives a feature on every
# backend, with what differs between the host SIMD and the device kernels in
# <feature>_host.cpp and <feature>_device.cpp, only one of which is built.
# *_plan.h, *_data.h and eri_dev.h hold state and launch arguments and are
# cheap to include; kernels_*.h hold kernel bodies; *_impl.h are the
# explicit-instantiation headers, included only by the generated per-class
# TUs (cmake/KintKernels.cmake), so drivers never compile kernels and a
# kernel edit rebuilds only its own instances. host/ is the Kokkos-free
# facade (kint/host.h).

# Sources for every backend, then those of the host (SIMD kernels) or device
# path; each Kokkos-including source compiles as the device language.
set(KINT_SOURCES
  core/basis.cpp core/boys.cpp core/rys.cpp core/grad_reduce.cpp
  integrals/plan.cpp integrals/potential.cpp integrals/one_electron_grad.cpp
  integrals/one_electron_deriv.cpp
  ecp/ecp.cpp
  eri/eri.cpp
  df/df.cpp df/srij.cpp
  cosx/cosx.cpp cosx/cosx_hess_device.cpp
  xc/xc.cpp xc/xc_hessian.cpp xc/xc_hessian_common.cpp xc/xc_hessian_gga.cpp
  xc/xc_hessian_gga_pol.cpp xc/xc_hessian_mgga.cpp xc/xc_hessian_mgga_pol.cpp
  xc/xc_functional.cpp xc/xc_functional_lda.cpp xc/xc_functional_gga.cpp
  xc/xc_kernel_lda.cpp xc/xc_kernel_gga.cpp xc/xc_kernel_mgga.cpp xc/xc_kernel_mgga_pol.cpp
  xc/xc_functional_mgga.cpp
  grid/molecular_grid.cpp grid/cosx_tables.cpp grid/becke_hessian.cpp
  linalg/ozaki.cpp)
if(KINT_DEVICE_BACKEND)
  list(APPEND KINT_SOURCES eri/eri_device.cpp integrals/coulomb_grad_device.cpp
       cosx/cosx_grad_device.cpp)
else()
  list(APPEND KINT_SOURCES eri/eri_host.cpp integrals/coulomb_grad_host.cpp
       cosx/cosx_grad_host.cpp)
endif()
if(Kokkos_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  list(APPEND KINT_SOURCES linalg/linalg_cuda.cpp)
  set(KINT_LINALG_LIBS CUDA::cublas CUDA::cusolver)
elseif(Kokkos_ENABLE_HIP)
  find_package(rocblas REQUIRED)
  find_package(rocsolver REQUIRED)
  list(APPEND KINT_SOURCES linalg/linalg_hip.cpp)
  set(KINT_LINALG_LIBS roc::rocblas roc::rocsolver)
else()
  find_package(LAPACK REQUIRED)
  list(APPEND KINT_SOURCES linalg/linalg_host.cpp)
  set(KINT_LINALG_LIBS LAPACK::LAPACK)
endif()
include(${PROJECT_SOURCE_DIR}/cmake/KintKernels.cmake)
kint_kernel_sources(_kernels)
list(APPEND KINT_SOURCES ${_kernels})
# plain C++ tables too: Kokkos' usage requirements (HIP's -x hip) reach every
# source of the library, so they compile as the device language as well
list(APPEND KINT_SOURCES grid/lebedev.cpp ecp/ecp_tables.cpp)
kint_device_sources(${KINT_SOURCES})

option(KINT_ALGORITHM_SWEEP "Compile every integral algorithm per class, chosen at run time (benchmarking)" OFF)

add_library(kint ${KINT_SOURCES})
add_library(kint::kint ALIAS kint)
if(KINT_ALGORITHM_SWEEP)
  target_compile_definitions(kint PRIVATE KINT_ALGORITHM_SWEEP)
endif()
if(KINT_DEVICE_BACKEND)
  # only the launcher reads it, so changing it rebuilds just that
  set_property(SOURCE eri/eri_device.cpp APPEND PROPERTY COMPILE_DEFINITIONS
               KINT_DEV_MAX_L=${KINT_DEV_MAX_L})
endif()
option(KINT_LINEINFO "Device line tables in kint's kernels (profiling with source lines)" OFF)
if(KINT_LINEINFO)
  target_compile_options(kint PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()
target_include_directories(kint
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kint PUBLIC Kokkos::kokkos PRIVATE ${KINT_LINALG_LIBS})
if(Kokkos_ENABLE_CUDA)
  # Kokkos compiled as the CUDA language leaves the runtime to the final link,
  # which a host-language consumer does not add by itself.
  target_link_libraries(kint PUBLIC CUDA::cudart)
elseif(Kokkos_ENABLE_HIP)
  # likewise the HIP runtime, and the HIP compiler's OpenMP runtime, which
  # only a HIP link adds by itself
  find_package(hip REQUIRED)
  target_link_libraries(kint PUBLIC hip::host)
  if(Kokkos_ENABLE_OPENMP)
    get_filename_component(_hip_bin ${CMAKE_HIP_COMPILER} DIRECTORY)
    find_library(KINT_HIP_LIBOMP omp HINTS ${_hip_bin}/../lib NO_DEFAULT_PATH REQUIRED)
    target_link_libraries(kint PUBLIC ${KINT_HIP_LIBOMP})
  endif()
endif()

# Host-only facade: callers include <kint/host.h> and link kint::host; Kokkos
# and the device toolchain stay private to kint.
set(KINT_HOST_SOURCES host/one_electron.cpp host/jk.cpp host/linalg.cpp host/two_electron.cpp
  host/xc.cpp host/md_integrals.cpp)
kint_device_sources(${KINT_HOST_SOURCES})
add_library(kint_host ${KINT_HOST_SOURCES})
add_library(kint::host ALIAS kint_host)
target_include_directories(kint_host
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kint_host PRIVATE kint)
