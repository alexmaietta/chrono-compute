// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/graph.h"

#include <algorithm>
#include <cstring>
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
    copy->updatedParams = graph.updatedParams;
    copy->stages = graph.stages;
    copy->barriers = graph.barriers;
    copy->copiedBytes = graph.copiedBytes;
    return copy;
}

size_t FindLaunch(const CapturedGraph& graph, const EntryPointInfo& entry,
                  const backends::BackendKernel& kernel, size_t index) {
    size_t seen = 0;
    for (size_t position = 0; position < graph.commands.size(); ++position) {
        const auto* launch = std::get_if<LaunchCommand>(&graph.commands[position]);
        const bool matches = launch && &launch->kernel.get() == &kernel;
        if (!matches) {
            continue;
        }
        if (seen == index) {
            return position;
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

util::Span<const std::byte> ReadParams(const EntryPointInfo& entry, const LaunchCommand& launch,
                                       const Allocator& allocator) {
    if (entry.Passing() == ParamsPassing::ByValue) {
        return launch.params;
    }

    uint64_t address = 0;
    std::memcpy(&address, launch.params.data(), sizeof(address));
    const std::shared_ptr<const Allocation> spilled = allocator.Find(address);
    return spilled->host.subspan(address - spilled->address, entry.ParamBytes());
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
    const size_t position = FindLaunch(*m_captured, entry, kernel, index);
    LaunchCommand& launch = std::get<LaunchCommand>(m_captured->commands[position]);
    const util::Span<const std::byte> before = ReadParams(entry, launch, m_services.allocator);
    RequireSamePointers(entry, FindPointerUses(entry, before, m_services.allocator), uses);
    if (entry.Passing() == ParamsPassing::ByValue) {
        launch.params.assign(params.begin(), params.end());
        return;
    }

    std::shared_ptr<const Allocation> spilled =
        m_services.allocator.Allocate(params.size(), MemoryType::Upload);
    std::copy(params.begin(), params.end(), spilled->host.begin());
    launch.params = EncodeAddress(spilled->address);
    m_captured->updatedParams[position] = std::move(spilled);
}

std::shared_ptr<const CapturedGraph> Graph::Share() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_captured;
}

} // namespace chrono_compute::device
