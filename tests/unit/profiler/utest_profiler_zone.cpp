// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/profiler/zone.h"

namespace chrono_compute::profiler {
namespace {

constexpr uint32_t kUnusedIndex = 1u << 30;

TEST(ZoneIdTest, NamesEachZoneOnce) {
    const ZoneId zone = ZoneId::Named("zone test");

    EXPECT_EQ(ZoneId::Named("zone test"), zone);
    EXPECT_NE(ZoneId::Named("zone test other"), zone);
    EXPECT_EQ(zone.Name(), "zone test");
    EXPECT_EQ(ZoneId::FromIndex(zone.Index()), zone);
    EXPECT_EQ(ZoneId::FromIndex(kUnusedIndex), std::nullopt);
}

TEST(DomainTest, NamesEachDomainOnceAfterMain) {
    const Domain domain = Domain::Named("domain test");
    const std::vector<Domain> domains = GetDomains();

    EXPECT_EQ(Domain::Named("domain test"), domain);
    EXPECT_EQ(domain.Name(), "domain test");
    EXPECT_EQ(Domain::Main().Name(), "main");
    EXPECT_EQ(domains.front(), Domain::Main());
    EXPECT_NE(std::find(domains.begin(), domains.end(), domain), domains.end());
    EXPECT_EQ(Domain::FromIndex(domain.Index()), domain);
    EXPECT_EQ(Domain::FromIndex(kUnusedIndex), std::nullopt);
}

TEST(DomainTest, SetsTheDomainForTheCallingThreadOnly) {
    const Domain worker = Domain::Named("domain test worker");
    Domain seen = Domain::Main();

    std::thread([&] {
        SetThreadDomain(worker);
        seen = Domain::Current();
    }).join();

    EXPECT_EQ(seen, worker);
    EXPECT_EQ(Domain::Current(), Domain::Main());
}

} // namespace
} // namespace chrono_compute::profiler
