// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuBlocks.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "chrono_compute/runtime/backends/cpu/CpuFiber.h"

namespace chrono_compute {

namespace {

class FiberQueue {
  public:
    void SetCapacity(size_t capacity)
    {
        m_fibers.resize(capacity);
        m_first = 0;
    }

    bool IsEmpty() const
    {
        return m_count == 0;
    }

    void Push(CpuFiber& fiber)
    {
        m_fibers[Wrap(m_first + m_count)] = &fiber;
        ++m_count;
    }

    CpuFiber& Pop()
    {
        CpuFiber& fiber = *m_fibers[m_first];
        m_first = Wrap(m_first + 1);
        --m_count;
        return fiber;
    }

  private:
    size_t Wrap(size_t slot) const
    {
        return slot < m_fibers.size() ? slot : slot - m_fibers.size();
    }

    std::vector<CpuFiber*> m_fibers;
    size_t m_first = 0;
    size_t m_count = 0;
};

class FiberScheduler : public CpuBlockScheduler {
  public:
    static FiberScheduler& Get()
    {
        thread_local FiberScheduler scheduler;
        return scheduler;
    }

    void Run(const CpuBlockThreads& threads) override
    {
        if (m_fibers.size() < threads.count)
            AddFibers(threads.count);

        m_threads = threads;
        m_next_thread = 0;
        Resume(m_host, TakeIdle());
    }

    void WaitAtBarrier() override
    {
        CpuFiber& waiting = *m_current;
        m_waiting.Push(waiting);
        Resume(waiting, FindNext());
    }

  private:
    [[noreturn]] static void RunFiber(void* source)
    {
        FiberScheduler& scheduler = *static_cast<FiberScheduler*>(source);
        while (true)
        {
            scheduler.RunUnstartedThreads();
            scheduler.Finish();
        }
    }

    void AddFibers(size_t count)
    {
        while (m_fibers.size() < count)
        {
            const CpuFiber::Work work = {RunFiber, this};
            m_fibers.push_back(std::make_unique<CpuFiber>(work, m_fibers.size()));
            m_idle.push_back(m_fibers.back().get());
        }
        m_waiting.SetCapacity(count);
    }

    void RunUnstartedThreads()
    {
        while (HasUnstartedThreads())
            m_threads.run_thread(m_threads.block, m_next_thread++);
    }

    void Finish()
    {
        CpuFiber& finished = *m_current;
        m_idle.push_back(&finished);
        Resume(finished, m_waiting.IsEmpty() ? m_host : m_waiting.Pop());
    }

    bool HasUnstartedThreads() const
    {
        return m_next_thread < m_threads.count;
    }

    CpuFiber& FindNext()
    {
        return HasUnstartedThreads() ? TakeIdle() : m_waiting.Pop();
    }

    CpuFiber& TakeIdle()
    {
        CpuFiber& fiber = *m_idle.back();
        m_idle.pop_back();
        return fiber;
    }

    void Resume(CpuFiber& current, CpuFiber& next)
    {
        m_current = &next;
        if (&current != &next)
            current.SwitchTo(next);
    }

    CpuFiber m_host;
    std::vector<std::unique_ptr<CpuFiber>> m_fibers;
    std::vector<CpuFiber*> m_idle;
    FiberQueue m_waiting;
    CpuFiber* m_current = nullptr;

    CpuBlockThreads m_threads = {};
    uint32_t m_next_thread = 0;
};

}  // namespace

CpuBlockScheduler& GetCpuBlockScheduler()
{
    return FiberScheduler::Get();
}

}  // namespace chrono_compute
