cmake_minimum_required(VERSION 3.25)
project(kint VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(KINT_ENABLE_CUDA "Kokkos CUDA backend (when Kokkos is fetched)" OFF)
option(KINT_ENABLE_HIP "Kokkos HIP backend (when Kokkos is fetched)" OFF)
option(KINT_ENABLE_OPENMP "Kokkos OpenMP host backend (when Kokkos is fetched)" ON)
option(KINT_BUILD_TESTS "Build tests (needs libcint, fetched)" ON)
option(KINT_BUILD_BENCH "Build benchmarks" ON)
option(KINT_USE_CCACHE "Use ccache as CXX/CUDA compiler launcher when found" OFF)

if(KINT_USE_CCACHE)
  find_program(KINT_CCACHE_PROGRAM ccache)
  if(KINT_CCACHE_PROGRAM)
    message(STATUS "kint: using ccache (${KINT_CCACHE_PROGRAM})")
    if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
      set(CMAKE_CXX_COMPILER_LAUNCHER "${KINT_CCACHE_PROGRAM}")
    endif()
    if(NOT CMAKE_CUDA_COMPILER_LAUNCHER)
      set(CMAKE_CUDA_COMPILER_LAUNCHER "${KINT_CCACHE_PROGRAM}")
    endif()
  endif()
endif()

include(cmake/CPM.cmake)

# ---------------------------------------------------------------------------
# Kokkos: an installed one wins; otherwise fetch and configure it here.
# Backend and architecture are Kokkos' own options (Kokkos_ARCH_*), so a user
# targeting gfx90a / sm_70 / sm_90 passes e.g. -DKokkos_ARCH_AMD_GFX90A=ON.
# ---------------------------------------------------------------------------
find_package(Kokkos 4.4 QUIET)
if(NOT Kokkos_FOUND)
  if(KINT_ENABLE_CUDA)
    enable_language(CUDA)
    set(Kokkos_ENABLE_CUDA ON CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_CUDA_CONSTEXPR ON CACHE BOOL "" FORCE)
    if(NOT DEFINED Kokkos_ARCH_ADA89 AND NOT DEFINED Kokkos_ARCH_VOLTA70
       AND NOT DEFINED Kokkos_ARCH_HOPPER90 AND NOT DEFINED Kokkos_ARCH_AMPERE80)
      set(Kokkos_ARCH_ADA89 ON CACHE BOOL "" FORCE)
    endif()
  endif()
  if(KINT_ENABLE_HIP)
    enable_language(HIP)
    set(Kokkos_ENABLE_HIP ON CACHE BOOL "" FORCE)
    if(NOT DEFINED Kokkos_ARCH_AMD_GFX90A AND NOT DEFINED Kokkos_ARCH_AMD_GFX942)
      set(Kokkos_ARCH_AMD_GFX90A ON CACHE BOOL "" FORCE)
    endif()
  endif()
  if(KINT_ENABLE_CUDA OR KINT_ENABLE_HIP)
    # Compile device TUs through CMake's own CUDA/HIP language, not Kokkos'
    # launch-compiler wrapper (which would reroute every TU of every consumer).
    set(Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE ON CACHE BOOL "" FORCE)
  endif()
  if(KINT_ENABLE_OPENMP)
    set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
  else()
    set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
  endif()
  CPMAddPackage(NAME kokkos GITHUB_REPOSITORY kokkos/kokkos GIT_TAG 5.2.2
                VERSION 5.2.2)
  if(KINT_ENABLE_HIP)
    # Kokkos' HIP link requirements (its link options, and ROCm's hip::device
    # through rocThrust, which adds --hip-link and the offload arch to any C++
    # link) assume a HIP-capable linker: keep them to HIP links, so a consumer
    # whose own code is host C++ links with its host compiler (kint links the
    # runtime; rocThrust is header-only, its headers on the HIP include path).
    # Likewise OpenMP: Kokkos' OpenMP code is compiled by the HIP compiler,
    # so its runtime is that compiler's libomp, not the host compiler's.
    foreach(t kokkos kokkoscore kokkoscontainers kokkosalgorithms kokkossimd)
      if(TARGET ${t})
        get_target_property(_opts ${t} INTERFACE_LINK_OPTIONS)
        if(_opts)
          set_target_properties(${t} PROPERTIES INTERFACE_LINK_OPTIONS
                                "$<$<LINK_LANGUAGE:HIP>:${_opts}>")
        endif()
        get_target_property(_libs ${t} INTERFACE_LINK_LIBRARIES)
        if(_libs)
          list(TRANSFORM _libs REPLACE "^(hip::device|Kokkos::ROCTHRUST|OpenMP::OpenMP_CXX)$"
                                       "$<$<LINK_LANGUAGE:HIP>:\\1>")
          set_target_properties(${t} PROPERTIES INTERFACE_LINK_LIBRARIES "${_libs}")
        endif()
      endif()
    endforeach()
  endif()
endif()

# The language device TUs compile as. Everything that includes Kokkos and
# launches kernels goes through kint_device_sources().
if(Kokkos_ENABLE_CUDA)
  # Device code for the architecture Kokkos targets, whatever an enclosing
  # project left in CMAKE_CUDA_ARCHITECTURES: CMake's default is the
  # compiler's oldest, whose PTX the driver would JIT on first use of every
  # kernel.
  foreach(arch VOLTA70 VOLTA72 TURING75 AMPERE80 AMPERE86 AMPERE87 ADA89 HOPPER90
          BLACKWELL100 BLACKWELL120)
    if(Kokkos_ARCH_${arch})
      string(REGEX MATCH "[0-9]+$" KINT_CUDA_ARCH ${arch})
    endif()
  endforeach()
  if(KINT_CUDA_ARCH)
    set(CMAKE_CUDA_ARCHITECTURES ${KINT_CUDA_ARCH})
  endif()
  set(KINT_DEVICE_LANG CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
elseif(Kokkos_ENABLE_HIP)
  # Device code for the architecture Kokkos targets only: CMake's default
  # HIP architecture would compile every kernel a second time.
  foreach(arch GFX906 GFX908 GFX90A GFX940 GFX942 GFX950 GFX1030 GFX1100)
    if(Kokkos_ARCH_AMD_${arch})
      string(TOLOWER ${arch} KINT_HIP_ARCH)
    endif()
  endforeach()
  if(KINT_HIP_ARCH)
    set(CMAKE_HIP_ARCHITECTURES ${KINT_HIP_ARCH})
  endif()
  set(KINT_DEVICE_LANG HIP)
  set(CMAKE_HIP_STANDARD 20)
else()
  set(KINT_DEVICE_LANG CXX)
endif()
# The backend kint's kernels target (KINT_DEVICE in kint/core/config.h).
if(Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL)
  set(KINT_DEVICE_BACKEND ON)
else()
  set(KINT_DEVICE_BACKEND OFF)
endif()
message(STATUS "kint: device TUs compile as ${KINT_DEVICE_LANG}")

function(kint_device_sources)
  set_source_files_properties(${ARGN} PROPERTIES LANGUAGE ${KINT_DEVICE_LANG})
endfunction()

# ---------------------------------------------------------------------------
# Generated kernels. The generator is stdlib-only Python and its output is
# checked in, so a build never needs Python; `kint_codegen` regenerates.
# ---------------------------------------------------------------------------
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
  add_custom_target(kint_codegen
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/codegen/kintgen.py
            --out ${CMAKE_CURRENT_SOURCE_DIR}/include/kint/generated
    COMMENT "Regenerating kint kernels")
endif()

add_subdirectory(src)
if(KINT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(KINT_BUILD_BENCH)
  add_subdirectory(bench)
endif()
