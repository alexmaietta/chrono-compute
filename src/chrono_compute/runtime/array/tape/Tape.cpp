// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/tape/Tape.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

struct DeviceChecks {
    Stream stream;
    std::vector<OverwriteCheck> checks;
};

namespace {

thread_local Tape* t_active_tape = nullptr;

void RequireEndedRecording()
{
    if (IsTapeActive())
        throw ArgumentError("End the recording of the active tape before playing one backwards");
}

const char* Activate(Tape& tape)
{
    if (IsTapeActive())
        throw ArgumentError("Another tape is already recording on this thread");

    t_active_tape = &tape;
    return "A tape cannot record what a graph runs, launch its kernels directly instead";
}

void RequireLoss(const AnyArray& loss)
{
    const DataType& dtype = loss.GetDtype();
    const bool is_one_number =
        dtype.kind == ElementKind::Scalar && dtype.IsDifferentiable() && loss.GetSize() == 1;
    if (!is_one_number)
        throw ArgumentError(
            "A loss is one float32 or float64, not {} elements of {}",
            loss.GetSize(),
            dtype.GetName()
        );

    if (!loss.RequiresGrad())
        throw ArgumentError("The loss has no gradient, create it with one");
}

void RequireSeed(const TapeSeed& seed)
{
    if (!seed.array.RequiresGrad())
        throw ArgumentError("A seeded array has no gradient, create it with one");

    const bool matches = seed.grad.GetDtype() == seed.array.GetDtype() &&
                         seed.grad.GetShape() == seed.array.GetShape();
    if (!matches)
        throw ArgumentError("A seed needs the dtype and shape of its array");
}

void RequireReadableChecks(const std::vector<Stream>& streams)
{
    if (std::any_of(streams.begin(), streams.end(), std::mem_fn(&Stream::IsCapturing)))
        throw ArgumentError(
            "A tape that checks for overwritten arrays cannot play backwards in a capture, turn "
            "check_overwrites off first"
        );
}

class StreamRelay {
  public:
    explicit StreamRelay(std::vector<Stream> streams)
        : m_streams(std::move(streams))
    {
    }

    const Stream& Enter(const Stream& next)
    {
        if (m_current)
            Wait(next, *m_current);
        else
            WaitForAll(next);

        m_current = next;
        return *m_current;
    }

    void Finish() const
    {
        if (!m_current)
            return;

        for (const Stream& stream : m_streams)
            Wait(stream, *m_current);
    }

  private:
    static void Wait(const Stream& stream, const Stream& other)
    {
        if (stream == other)
            return;

        if (stream.GetDevice() == other.GetDevice())
            stream.WaitStream(other);
        else
            other.Synchronize();
    }

    void WaitForAll(const Stream& next) const
    {
        for (const Stream& stream : m_streams)
            Wait(next, stream);
    }

    std::vector<Stream> m_streams;
    std::optional<Stream> m_current;
};

}  // namespace

bool IsTapeActive()
{
    return t_active_tape != nullptr;
}

bool ChecksOverwrites()
{
    return t_active_tape != nullptr && t_active_tape->m_options.check_overwrites;
}

void RecordStep(TapeStep step)
{
    t_active_tape->m_steps.push_back(std::move(step));
}

std::vector<AnyArray> ListRecordedGrads(const Tape& tape)
{
    GradSet grads;
    for (const TapeStep& step : tape.m_steps)
        grads.Insert(step.grads);
    return grads.List();
}

const std::vector<TapeStep>& ListSteps(const Tape& tape)
{
    return tape.m_steps;
}

PausedTape::PausedTape()
    : m_tape(*std::exchange(t_active_tape, nullptr))
{
}

PausedTape::~PausedTape()
{
    t_active_tape = &m_tape;
}

Tape::Tape(const TapeOptions& options)
    : m_options(options)
{
}

Tape::~Tape() = default;

void Tape::RecordFunc(
    std::function<void()> backward,
    std::vector<AnyArray> arrays,
    const Stream& stream
)
{
    std::vector<AnyArray> grads;
    for (const AnyArray& array : arrays)
    {
        if (const std::optional<AnyArray> grad = array.GetGrad())
            grads.push_back(*grad);
    }

    const auto play_backward = [backward = std::move(backward),
                                arrays = std::move(arrays)](const Stream&) { backward(); };
    m_steps.push_back({stream, std::move(grads), play_backward});
}

void Tape::Backward(const AnyArray& loss) const
{
    RequireLoss(loss);
    Backward({{loss, OnesLike(loss, FindStream(loss.GetDevice()))}});
}

void Tape::Backward(const std::vector<TapeSeed>& seeds) const
{
    RequireEndedRecording();
    std::for_each(seeds.begin(), seeds.end(), RequireSeed);

    const std::vector<Stream> streams = ListStreams();
    if (m_options.check_overwrites)
        RequireReadableChecks(streams);

    const std::vector<DeviceChecks> groups = GroupChecks();
    StreamRelay relay(streams);
    for (const DeviceChecks& group : groups)
        ResetChecks(group.checks, relay.Enter(group.stream));

    for (const TapeSeed& seed : seeds)
    {
        const Stream& stream = relay.Enter(FindStream(seed.array.GetDevice()));
        Copy(*seed.array.GetGrad(), seed.grad, stream);
    }

    for (auto step = m_steps.rbegin(); step != m_steps.rend(); ++step)
    {
        const Stream& stream = relay.Enter(step->stream);
        step->backward(stream);
    }
    relay.Finish();

    for (const DeviceChecks& group : groups)
        RequireUnchanged(group.checks, group.stream);
}

void Tape::Zero() const
{
    RequireEndedRecording();

    StreamRelay relay(ListStreams());
    for (const AnyArray& grad : ListRecordedGrads(*this))
        grad.Zero(relay.Enter(FindStream(grad.GetDevice())));
    relay.Finish();
}

void Tape::Reset()
{
    m_steps.clear();
}

std::vector<Stream> Tape::ListStreams() const
{
    std::vector<Stream> streams;
    for (const TapeStep& step : m_steps)
    {
        if (std::find(streams.begin(), streams.end(), step.stream) == streams.end())
            streams.push_back(step.stream);
    }
    return streams;
}

std::vector<DeviceChecks> Tape::GroupChecks() const
{
    std::vector<DeviceChecks> groups;
    for (const TapeStep& step : m_steps)
    {
        if (step.checks.empty())
            continue;

        auto group = std::find_if(groups.begin(), groups.end(), [&](const DeviceChecks& found) {
            return found.stream.GetDevice() == step.stream.GetDevice();
        });
        if (group == groups.end())
            group = groups.insert(groups.end(), {step.stream, {}});

        group->checks.insert(group->checks.end(), step.checks.begin(), step.checks.end());
    }
    return groups;
}

Stream Tape::FindStream(const Device& device) const
{
    const auto step =
        std::find_if(m_steps.rbegin(), m_steps.rend(), [&](const TapeStep& candidate) {
            return candidate.stream.GetDevice() == device;
        });
    return step == m_steps.rend() ? device.GetStream() : step->stream;
}

ScopedTape::ScopedTape(Tape& tape)
    : m_replay_policy(Activate(tape))
{
}

ScopedTape::~ScopedTape()
{
    t_active_tape = nullptr;
}

}  // namespace chrono_compute
