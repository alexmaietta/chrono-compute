# chrono-compute-libs

The C++ shared libraries, headers, CMake package and pkg-config file of [Chrono Compute](https://github.com/alexmaietta/chrono-compute). The `chrono-compute` Python bindings load these at runtime.

C++ projects built with scikit-build-core can depend on this package and call `find_package(chrono_compute)`, since it registers its install prefix through the `cmake.prefix` entry point.
