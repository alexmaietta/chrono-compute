// SPDX-License-Identifier: BSD-3-Clause

#include <cstdlib>

#include <benchmark/benchmark.h>

#include "support/DeviceBenchmark.h"

int main(int argument_count, char** arguments)
{
    benchmark::Initialize(&argument_count, arguments);
    if (benchmark::ReportUnrecognizedArguments(argument_count, arguments))
        return EXIT_FAILURE;

    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    chrono_compute::BenchmarkDevice::Release();
    return EXIT_SUCCESS;
}
