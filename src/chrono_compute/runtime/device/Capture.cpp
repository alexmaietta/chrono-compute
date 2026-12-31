// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/Capture.h"

#include <memory>
#include <utility>

#include "Conditional_kernels.h"
#include "StridedCopy_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/DeviceState.h"
#include "chrono_compute/runtime/device/StreamState.h"

namespace chrono_compute {

namespace {

thread_local std::optional<std::string> t_replay_refusal;

void RequireAllowedReplay()
{
    if (t_replay_refusal)
        throw ArgumentError("{}", *t_replay_refusal);
}

constexpr size_t predicate_size = sizeof(uint32_t);
constexpr size_t predicate_pair_size = 2 * predicate_size;

class ConditionalScope {
  public:
    ConditionalScope(
        StreamState& state,
        const ConditionalPredicate& predicate,
        const CopyKernels& copies
    )
        : m_state(state)
    {
        m_state.BeginConditional(predicate, copies);
    }

    ~ConditionalScope()
    {
        m_state.EndConditional();
    }

    ConditionalScope(const ConditionalScope&) = delete;
    ConditionalScope& operator=(const ConditionalScope&) = delete;

  private:
    StreamState& m_state;
};

void RequireValidCondition(const CaptureCondition& condition, const Device& device)
{
    RequireSameDevice(device, condition.buffer.GetDevice());

    const size_t size = condition.buffer.GetSize();
    const bool fits_in_buffer =
        condition.offset <= size && sizeof(int32_t) <= size - condition.offset;
    if (!fits_in_buffer || condition.offset % sizeof(int32_t) != 0)
        throw ArgumentError(
            "A condition is an aligned int32 inside its buffer, not at byte {} of {}",
            condition.offset,
            size
        );
}

bool ReadCondition(const CaptureCondition& condition, const Stream& stream)
{
    int32_t value = 0;
    condition.buffer.Read(condition.offset, &value, sizeof(value), stream);
    return value != 0;
}

class ConditionalRecorder {
  public:
    ConditionalRecorder(StreamState& state, const Device& device)
        : m_state(state),
          m_device(device),
          m_copies{
              device.LoadKernel(CopyElementWords.code),
              device.LoadKernel(CopyElementBytes.code)
          }
    {
    }

    Buffer CreatePredicates(size_t pair_count) const
    {
        const Buffer predicates(m_device, pair_count * predicate_pair_size);
        m_state.Retire(std::make_shared<Buffer>(predicates));
        return predicates;
    }

    void WritePredicatePair(const CaptureCondition& condition, uint64_t predicates) const
    {
        const ConditionalPredicates parameters = {
            condition.buffer.GetAddress() + condition.offset,
            m_state.FindEnclosingPredicate(),
            predicates
        };
        const IKernel& kernel = m_device.LoadKernel(WritePredicates.code);
        m_state.DispatchUngated({kernel, &parameters, sizeof(parameters), {1, 1, 1}});
    }

    void RecordGated(const ConditionalPredicate& predicate, const std::function<void()>& body) const
    {
        if (!body)
            return;

        const ConditionalScope scope(m_state, predicate, m_copies);
        body();
    }

  private:
    StreamState& m_state;
    const Device& m_device;
    CopyKernels m_copies;
};

}  // namespace

Graph::Graph(std::shared_ptr<const GraphState> state)
    : m_state(std::move(state))
{
}

const Device& Graph::GetDevice() const
{
    return m_state->device;
}

ScopedCapture::ScopedCapture(const Stream& stream)
    : m_stream(stream)
{
    CaptureBegin(m_stream);
}

ScopedCapture::~ScopedCapture()
{
    if (m_is_open && m_stream.IsCapturing())
        CaptureEnd(m_stream);
}

Graph ScopedCapture::End()
{
    if (!m_is_open)
        throw ArgumentError("The capture has already ended");

    m_is_open = false;
    return CaptureEnd(m_stream);
}

ScopedReplayPolicy::ScopedReplayPolicy(std::optional<std::string> refusal)
    : m_previous(std::exchange(t_replay_refusal, std::move(refusal)))
{
}

ScopedReplayPolicy::~ScopedReplayPolicy()
{
    t_replay_refusal = std::move(m_previous);
}

void CaptureBegin(const Stream& stream)
{
    stream.m_state->BeginCapture();
}

Graph CaptureEnd(const Stream& stream)
{
    GraphState state = {stream.GetDevice(), stream.m_state->EndCapture()};
    return Graph(std::make_shared<const GraphState>(std::move(state)));
}

void CaptureLaunch(const Graph& graph, const Stream& stream)
{
    RequireAllowedReplay();
    RequireSameDevice(stream.GetDevice(), graph.GetDevice());
    stream.m_state->Replay(graph.m_state, graph.m_state->commands);
}

void CaptureIf(
    const CaptureCondition& condition,
    const std::function<void()>& on_true,
    const std::function<void()>& on_false,
    const Stream& stream
)
{
    const Device& device = stream.GetDevice();
    RequireValidCondition(condition, device);

    if (!stream.IsCapturing())
    {
        const std::function<void()>& branch = ReadCondition(condition, stream) ? on_true : on_false;
        if (branch)
            branch();
        return;
    }

    RequireAllowedReplay();
    const ConditionalRecorder recorder(*stream.m_state, device);
    const Buffer predicates = recorder.CreatePredicates(1);
    recorder.WritePredicatePair(condition, predicates.GetAddress());

    recorder.RecordGated({predicates.GetBackend(), 0}, on_true);
    recorder.RecordGated({predicates.GetBackend(), predicate_size}, on_false);
}

void CaptureWhile(
    const CaptureCondition& condition,
    const std::function<void()>& while_body,
    int32_t max_iterations,
    const Stream& stream
)
{
    const Device& device = stream.GetDevice();
    RequireValidCondition(condition, device);
    if (max_iterations < 1)
        throw ArgumentError("A loop needs at least one iteration, not {}", max_iterations);

    if (!stream.IsCapturing())
    {
        for (int32_t iteration = 0; iteration < max_iterations; ++iteration)
        {
            if (!ReadCondition(condition, stream))
                return;
            while_body();
        }
        return;
    }

    RequireAllowedReplay();
    const ConditionalRecorder recorder(*stream.m_state, device);
    const Buffer predicates = recorder.CreatePredicates(static_cast<size_t>(max_iterations));

    for (int32_t iteration = 0; iteration < max_iterations; ++iteration)
    {
        const size_t offset = static_cast<size_t>(iteration) * predicate_pair_size;
        recorder.WritePredicatePair(condition, predicates.GetAddress() + offset);
        recorder.RecordGated({predicates.GetBackend(), offset}, while_body);
    }
}

}  // namespace chrono_compute
