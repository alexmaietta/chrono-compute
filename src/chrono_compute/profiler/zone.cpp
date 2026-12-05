// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/zone.h"

#include "chrono_compute/profiler/state.h"

namespace chrono_compute::profiler {

ZoneId ZoneId::Named(std::string_view name) {
    detail::Names& names = detail::GetNames();
    const std::lock_guard<std::mutex> lock(names.mutex);
    if (const auto found = names.indices.find(name); found != names.indices.end()) {
        return ZoneId(found->second);
    }
    const auto index = uint32_t(names.names.size());
    names.indices.emplace(names.names.emplace_back(name), index);
    names.count.store(index + 1, std::memory_order_release);
    return ZoneId(index);
}

std::optional<ZoneId> ZoneId::FromIndex(uint32_t index) {
    if (index >= detail::GetNames().count.load(std::memory_order_acquire)) {
        return std::nullopt;
    }
    return ZoneId(index);
}

std::string_view ZoneId::Name() const {
    detail::Names& names = detail::GetNames();
    const std::lock_guard<std::mutex> lock(names.mutex);
    return names.names.at(m_index);
}

Domain Domain::Main() {
    return Domain(0);
}

Domain Domain::Named(std::string_view name) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    for (uint32_t index = 0; index < state.domains.size(); ++index) {
        if (state.domains[index].name == name) {
            return Domain(index);
        }
    }
    state.domains.emplace_back().name = name;
    return Domain(uint32_t(state.domains.size() - 1));
}

std::optional<Domain> Domain::FromIndex(uint32_t index) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (index >= state.domains.size()) {
        return std::nullopt;
    }
    return Domain(index);
}

Domain Domain::Current() {
    return Domain(detail::ThreadDomainIndex());
}

std::string_view Domain::Name() const {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    return state.domains.at(m_index).name;
}

std::vector<Domain> GetDomains() {
    size_t count = 0;
    {
        detail::State& state = detail::GetState();
        const std::lock_guard<std::mutex> lock(state.mutex);
        count = state.domains.size();
    }
    std::vector<Domain> domains;
    domains.reserve(count);
    for (uint32_t index = 0; index < count; ++index) {
        if (const std::optional<Domain> domain = Domain::FromIndex(index)) {
            domains.push_back(*domain);
        }
    }
    return domains;
}

void SetThreadDomain(Domain domain) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    detail::ThreadDomainIndex() = domain.Index();
    detail::SetThreadDomainState(&state.domains.at(domain.Index()));
}

} // namespace chrono_compute::profiler
