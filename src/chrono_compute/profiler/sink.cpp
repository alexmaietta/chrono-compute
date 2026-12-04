// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/sink.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/profiler/state.h"

namespace chrono_compute::profiler {
namespace {

struct Sinks {
    std::mutex mutex;
    std::deque<std::unique_ptr<SinkList>> lists;
    std::atomic<const SinkList*> current{nullptr};
};

Sinks& GetSinks() {
    static Sinks& sinks = *new Sinks();
    return sinks;
}

const SinkList& Publish(Sinks& sinks, std::vector<std::shared_ptr<SinkSlot>> list) {
    sinks.lists.push_back(std::make_unique<SinkList>(SinkList{std::move(list)}));
    sinks.current.store(sinks.lists.back().get(), std::memory_order_release);
    return *sinks.lists.back();
}

const SinkList& Started(Sinks& sinks) {
    if (const SinkList* current = sinks.current.load(std::memory_order_acquire)) {
        return *current;
    }
    return Publish(sinks, {});
}

} // namespace

Sink::~Sink() = default;

const SinkList& detail::CurrentSinks() {
    Sinks& sinks = GetSinks();
    if (const SinkList* current = sinks.current.load(std::memory_order_acquire)) {
        return *current;
    }
    const std::lock_guard<std::mutex> lock(sinks.mutex);
    return Started(sinks);
}

void AddSink(std::shared_ptr<Sink> sink) {
    if (!sink) {
        return;
    }
    Sinks& sinks = GetSinks();
    const std::lock_guard<std::mutex> lock(sinks.mutex);
    std::vector<std::shared_ptr<SinkSlot>> list = Started(sinks).slots;
    auto slot = std::make_shared<SinkSlot>();
    std::atomic_store(&slot->sink, std::move(sink));
    list.push_back(std::move(slot));
    Publish(sinks, std::move(list));
}

void RemoveSink(const std::shared_ptr<Sink>& sink) {
    Sinks& sinks = GetSinks();
    const std::lock_guard<std::mutex> lock(sinks.mutex);
    std::vector<std::shared_ptr<SinkSlot>> list = Started(sinks).slots;
    const auto removed =
        std::remove_if(list.begin(), list.end(),
                       [&](const std::shared_ptr<SinkSlot>& slot) { return slot->Load() == sink; });
    for (auto slot = removed; slot != list.end(); ++slot) {
        std::atomic_store(&(*slot)->sink, std::shared_ptr<Sink>());
    }
    list.erase(removed, list.end());
    Publish(sinks, std::move(list));
}

} // namespace chrono_compute::profiler
