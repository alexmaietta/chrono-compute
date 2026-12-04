> 🚧 **This project is in active beta development.** This means the API is unstable, features may be added or removed, and breaking changes are likely to occur frequently and without notice as the design is refined.

[![CI](https://github.com/alexmaietta/chrono-compute/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/alexmaietta/chrono-compute/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Falexmaietta.github.io%2Fchrono-compute%2Fdev%2Fcoverage%2Freport%2Fbadge.json)](https://alexmaietta.github.io/chrono-compute/dev/coverage/)
[![Release](https://img.shields.io/github/v/release/alexmaietta/chrono-compute?include_prereleases&sort=semver&color=orange)](https://github.com/alexmaietta/chrono-compute/releases)
[![PyPI](https://img.shields.io/pypi/v/chrono-compute?color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/chrono-compute/)
[![Docs](https://img.shields.io/badge/docs-latest-8A2BE2)](https://alexmaietta.github.io/chrono-compute/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-2E8B57)](LICENSE)

# Chrono Compute

Chrono Compute is a cross-platform, vendor-agnostic GPU compute and render hardware interface for simulation and rendering.

- **Supported Platforms** - Linux, Windows and macOS on x86_64 and aarch64.
- **Supported Hardware** - NVIDIA, AMD, Intel and Apple GPUs through Vulkan, Metal, WebGPU, CUDA and HIP, with a CPU fallback.

Chrono Compute is generally broken up into the following modules:

- **Util** - Logging, errors, thread pool, disk cache and a C API layer.
- **Profiler** - CPU and GPU zones, frames, tracks and trace export.
- **Math** - Vectors, matrices, quaternions, transforms and geometric primitives shared between C++ and Slang.
- **Noise** - Perlin, simplex, value and Worley noise with fractals, curl and analytic derivatives.
- **Random** - Counter-based Philox generators, distributions and low-discrepancy sequences.
- **Device** - Adapters, devices, memory, kernels and interop with CUDA, HIP, Metal, Vulkan and DLPack.
- **Parallel** - Scan, sort, select, segmented and deterministic reductions, and GPU hash maps.
- **Autodiff** - Gradient tapes, differentiable kernels and optimizers.
- **NN** - MLPs, linear layers, hash and dense grid encodings, losses and a trainer for neural networks that run inside kernels.
- **Graphics** - Ray tracing and raster pipelines, acceleration structures, micromaps and surfaces.
- **Geometry** - Meshes, BVH and LBVH builds, hash grids, cluster LOD and spatial queries.
- **Linalg** - (Future work) Batched dense and sparse matrices, Cholesky factorizations, Krylov and complementarity solvers, with an optional cuDSS plugin.
- **Collision** - (Future work) Broad and narrow phase collision detection, contact generation and distance queries.

## Quick Start

## Citation

If you use Chrono Compute in your research, please cite:

```bibtex
@software{maietta2026chronocompute,
  author  = {Maietta, Alex},
  title   = {Chrono Compute},
  year    = {2026},
  url     = {https://github.com/alexmaietta/chrono-compute},
  license = {BSD-3-Clause}
}
```

## License

Chrono Compute is released under the [BSD 3-Clause License](LICENSE). Copyright (c) 2026, Simulation-Based Engineering Laboratory, University of Wisconsin-Madison.

Bundled and fetched third-party components retain their own licenses.
