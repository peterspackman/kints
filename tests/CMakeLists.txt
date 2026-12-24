CPMAddPackage(NAME Catch2 GITHUB_REPOSITORY catchorg/Catch2 VERSION 3.7.1)
CPMAddPackage(
  NAME libcint
  GITHUB_REPOSITORY sunqm/libcint
  VERSION 6.1.2
  OPTIONS "WITH_FORTRAN OFF" "WITH_CINT2_INTERFACE OFF" "ENABLE_STATIC ON"
          "BUILD_SHARED_LIBS OFF" "PYPZPX ON" "WITH_RANGE_COULOMB ON")
# libxc, the reference for the XC functionals
CPMAddPackage(
  NAME Libxc
  URL "https://gitlab.com/libxc/libxc/-/archive/6.2.2/libxc-6.2.2.tar.gz"
  OPTIONS "BUILD_TESTING OFF" "ENABLE_XHOST OFF" "BUILD_SHARED_LIBS OFF" "DISABLE_FXC OFF"
          "CMAKE_POLICY_VERSION_MINIMUM 3.5")
if(TARGET cint)
  target_compile_options(cint PRIVATE -Wno-implicit-function-declaration)
endif()

set(KINT_TEST_SOURCES test_main.cpp test_reference.cpp test_linalg.cpp test_df.cpp test_ozaki.cpp test_cosx.cpp test_rys.cpp test_ecp.cpp test_gradients.cpp test_1e_deriv.cpp test_md_integrals.cpp test_xc.cpp test_xc_gradient.cpp test_xc_kernel.cpp)
kint_device_sources(${KINT_TEST_SOURCES})
add_executable(kint_tests ${KINT_TEST_SOURCES})
target_link_libraries(kint_tests PRIVATE kint kint::host Catch2::Catch2 cint xc)
target_include_directories(kint_tests PRIVATE ${libcint_SOURCE_DIR}/include
                                              ${libcint_BINARY_DIR}/include
                                              ${Libxc_SOURCE_DIR}/src ${Libxc_BINARY_DIR}/src
                                              ${Libxc_BINARY_DIR})
add_test(NAME kint_tests COMMAND kint_tests)
