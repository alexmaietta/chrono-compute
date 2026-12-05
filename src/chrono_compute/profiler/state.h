// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "chrono_compute/profiler/frame.h"
#include "chrono_compute/profiler/sink.h"
#include "chrono_compute/profiler/track.h"
#include "chrono_compute/profiler/zone.h"

namespace chrono_compute::profiler {

struct SinkSlot {
    std::shared_ptr<Sink> sink;

    std::shared_ptr<Sink> Load() const {
        return std::atomic_load(&sink);
    }
};

struct SinkList {
    std::vector<std::shared_ptr<SinkSlot>> slots;

    template <class Visit> void ForEach(const Visit& visit) const {
        for (const std::shared_ptr<SinkSlot>& slot : slots) {
            if (const std::shared_ptr<Sink> sink = slot->Load()) {
                visit(*sink);
            }
        }
    }

    template <class Visit> void ForEachReversed(const Visit& visit) const {
        for (auto slot = slots.rbegin(); slot != slots.rend(); ++slot) {
            if (const std::shared_ptr<Sink> sink = (*slot)->Load()) {
                visit(*sink);
            }
        }
    }
};

namespace detail {

struct Names {
    std::mutex mutex;
    std::deque<std::string> names;
    std::unordered_map<std::string_view, uint32_t> indices;
    std::atomic<uint32_t> count{0};
};

struct TrackEntry {
    Track track;
    uint32_t osThread = 0;
};

struct DomainState {
    std::string name;
    Frame current;
    std::deque<Frame> frames;
    std::atomic<uint64_t> index{0};
};

enum class RecordKind : uint8_t { Zone, Sample, Marker };

struct Record {
    Record(RecordKind recordKind, ZoneId zone, uint32_t onTrack, uint64_t atNs)
        : kind(recordKind), id(zone), track(onTrack), startNs(atNs) {}

    RecordKind kind;
    uint32_t domain = 0;
    uint64_t frame = 0;
    ZoneId id;
    uint32_t track;
    uint32_t depth = 0;
    uint64_t startNs;
    uint64_t endNs = 0;
    double value = 0;
};

class SpinLock {
  public:
    void lock() {
        while (m_held.exchange(true, std::memory_order_acquire)) {
            while (m_held.load(std::memory_order_relaxed)) {
                std::this_thread::yield();
            }
        }
    }

    void unlock() {
        m_held.store(false, std::memory_order_release);
    }

  private:
    std::atomic<bool> m_held{false};
};

struct ThreadBuffer {
    SpinLock mutex;
    std::vector<Record> records;
};

struct State {
    std::mutex mutex;
    std::deque<DomainState> domains;
    size_t history = 300;
    std::vector<TrackEntry> tracks;
    std::vector<ThreadBuffer*> buffers;
    std::vector<Record> orphans;
    std::unordered_map<uint32_t, int64_t> offsets;

    State();
};

Names& GetNames();
State& GetState();

uint32_t& ThreadDomainIndex();
uint32_t& ThreadDepth();
void SetThreadDomainState(DomainState* domain);
uint32_t ThreadTrack();
uint32_t OsThread();

void Push(Record record);
Frame* FindFrame(DomainState& domain, uint64_t frame);
void Drain(State& state);
void DropOldFrames(State& state);

const SinkList& CurrentSinks();

Track DescribeTrack(const std::vector<Track>& tracks, uint32_t index);

} // namespace detail
} // namespace chrono_compute::profiler
