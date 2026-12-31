// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

struct GraphState;

class Graph {
  public:
    const Device& GetDevice() const;

  private:
    friend Graph CaptureEnd(const Stream& stream);
    friend void CaptureLaunch(const Graph& graph, const Stream& stream);

    explicit Graph(std::shared_ptr<const GraphState> state);

    std::shared_ptr<const GraphState> m_state;
};

struct CaptureCondition {
    Buffer buffer;
    size_t offset = 0;
};

class ScopedCapture {
  public:
    explicit ScopedCapture(const Stream& stream);
    ~ScopedCapture();

    ScopedCapture(const ScopedCapture&) = delete;
    ScopedCapture& operator=(const ScopedCapture&) = delete;

    Graph End();

  private:
    Stream m_stream;
    bool m_is_open = true;
};

class ScopedReplayPolicy {
  public:
    explicit ScopedReplayPolicy(std::optional<std::string> refusal);
    ~ScopedReplayPolicy();

    ScopedReplayPolicy(const ScopedReplayPolicy&) = delete;
    ScopedReplayPolicy& operator=(const ScopedReplayPolicy&) = delete;

  private:
    std::optional<std::string> m_previous;
};

void CaptureBegin(const Stream& stream);
Graph CaptureEnd(const Stream& stream);
void CaptureLaunch(const Graph& graph, const Stream& stream);
void CaptureIf(
    const CaptureCondition& condition,
    const std::function<void()>& on_true,
    const std::function<void()>& on_false,
    const Stream& stream
);
void CaptureWhile(
    const CaptureCondition& condition,
    const std::function<void()>& while_body,
    int32_t max_iterations,
    const Stream& stream
);

}  // namespace chrono_compute
