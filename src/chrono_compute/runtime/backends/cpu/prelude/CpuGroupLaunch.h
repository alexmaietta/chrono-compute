// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <stdint.h>

namespace chrono_compute {

struct CpuBlockThreads {
    void (*run_thread)(const void* block, uint32_t thread);
    const void* block;
    uint32_t count;
};

class CpuBlockScheduler {
  public:
    virtual void Run(const CpuBlockThreads& threads) = 0;
    virtual void WaitAtBarrier() = 0;

  protected:
    ~CpuBlockScheduler() = default;
};

struct CpuGroupLaunch {
    uint32_t grid[3];
    int64_t begin;
    int64_t end;
    const void* parameters;
    const void* globals;
    CpuBlockScheduler& (*get_block_scheduler)();
};

using CpuGroupRunner = void (*)(const CpuGroupLaunch& launch);

}  // namespace chrono_compute
