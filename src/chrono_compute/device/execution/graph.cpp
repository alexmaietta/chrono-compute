// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/graph.h"

#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/kernels.h"
#include "chrono_compute/device/execution/services.h"
#include "chrono_compute/device/execution/sinks.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

std::shared_ptr<CapturedGraph> Duplicate(const CapturedGraph& graph) {
    auto copy = std::make_shared<CapturedGraph>();
    copy->commands = graph.commands;
    copy->accesses = graph.accesses;
    copy->retained = graph.retained;
    copy->barriers = graph.barriers;
    return copy;
}

LaunchCommand& FindLaunch(CapturedGraph& graph, const EntryPointInfo& entry,
                          const backends::BackendKernel& kernel, size_t index) {
    size_t seen = 0;
    for (Command& command : graph.commands) {
        auto* launch = std::get_if<LaunchCommand>(&command);
        const bool matches = launch && &launch->kernel.get() == &kernel;
        if (!matches) {
            continue;
        }
        if (seen == index) {
            return *launch;
        }
        ++seen;
    }
    throw util::Error(fmt::format("the graph launches kernel {} {} times, so it has no launch {}",
                                  entry.Name(), seen, index));
}

void RequireSamePointers(const EntryPointInfo& entry, const std::vector<PointerUse>& before,
                         const std::vector<PointerUse>& after) {
    bool same = before.size() == after.size();
    for (size_t use = 0; same && use < before.size(); ++use) {
        same = before[use].paramOffset == after[use].paramOffset &&
               before[use].allocation == after[use].allocation;
    }
    if (!same) {
        throw util::Error(fmt::format("an update of kernel {} points it at other buffers than the "
                                      "graph captured, which needs a new capture",
                                      entry.Name()));
    }
}

} // namespace

Graph::Graph(Ref<Device> device, QueueKind kind, const DeviceServices& services,
             std::shared_ptr<CapturedGraph> captured)
    : m_device(std::move(device)), m_kind(kind), m_services(services),
      m_captured(std::move(captured)) {}

Graph::~Graph() = default;

Device& Graph::GetDevice() const {
    return *m_device;
}

void Graph::Update(const EntryPointInfo& entry, util::Span<const std::byte> params, size_t index) {
    RequireParamBytes(entry, params);
    const backends::BackendKernel& kernel = m_services.kernels.Load(entry);
    const std::vector<PointerUse> uses = FindPointerUses(entry, params, m_services.allocator);

    const std::lock_guard<std::mutex> lock(m_mutex);
    if (!IsSoleOwner(m_captured)) {
        m_captured = Duplicate(*m_captured);
    }
    LaunchCommand& launch = FindLaunch(*m_captured, entry, kernel, index);
    RequireSamePointers(entry, FindPointerUses(entry, launch.params, m_services.allocator), uses);
    launch.params.assign(params.begin(), params.end());
}

std::shared_ptr<const CapturedGraph> Graph::Share() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_captured;
}

} // namespace chrono_compute::device
