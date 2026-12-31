// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/autodiff/Checkpoint.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory>
#include <utility>

#include "chrono_compute/runtime/array/tape/GradientSums.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute::autodiff {

namespace {

using States = std::vector<AnyArray>;

States CreateStates(const States& like)
{
    States created;
    for (const AnyArray& state : like)
        created.push_back(EmptyLike(state.Detach()));
    return created;
}

States TrackStates(States states, const Stream& stream)
{
    for (AnyArray& state : states)
    {
        if (state.GetDtype().IsDifferentiable())
            state = state.WithGrad(stream);
    }
    return states;
}

States ListTracked(const States& states)
{
    States tracked;
    std::copy_if(
        states.begin(),
        states.end(),
        std::back_inserter(tracked),
        std::mem_fn(&AnyArray::RequiresGrad)
    );
    return tracked;
}

void CopyStates(const States& targets, const States& sources, const Stream& stream)
{
    for (size_t index = 0; index < targets.size(); ++index)
        Copy(targets[index].Detach(), sources[index].Detach(), stream);
}

States CloneStates(const States& states, const Stream& stream)
{
    States clones = CreateStates(states);
    CopyStates(clones, states, stream);
    return clones;
}

void ZeroGrads(const States& states, const Stream& stream)
{
    for (const AnyArray& state : ListTracked(states))
        state.GetGrad()->Zero(stream);
}

int32_t ChooseInterval(int32_t step_count, const CheckpointOptions& options)
{
    const int32_t balanced = static_cast<int32_t>(std::ceil(std::sqrt(step_count)));
    return std::min(options.interval.value_or(balanced), step_count);
}

void RequireValidRun(
    const States& states,
    int32_t step_count,
    const Stream& stream,
    const CheckpointOptions& options
)
{
    if (states.empty())
        throw ArgumentError("A checkpointed run needs at least one state array");
    if (step_count < 1)
        throw ArgumentError("A checkpointed run needs at least one step, not {}", step_count);
    if (options.interval && *options.interval < 1)
        throw ArgumentError(
            "Checkpoints need at least one step between them, not {}", *options.interval
        );

    for (const AnyArray& state : states)
        RequireSameDevice(stream.GetDevice(), state.GetDevice());
}

States RunSteps(
    const StepFunction& step,
    const States& initial,
    int32_t step_count,
    const Stream& stream
)
{
    States current = CloneStates(initial, stream);
    States next = CreateStates(initial);

    for (int32_t index = 0; index < step_count; ++index)
    {
        step(index, current, next);
        std::swap(current, next);
    }

    return TrackStates(current, stream);
}

class CheckpointedRun {
  public:
    CheckpointedRun(
        const StepFunction& step,
        const States& initial,
        int32_t step_count,
        int32_t interval,
        const Stream& stream
    )
        : m_step(step),
          m_step_count(step_count),
          m_interval(interval),
          m_tape_options{ChecksOverwrites()},
          m_initial(initial),
          m_final(TrackStates(CreateStates(initial), stream))
    {
        for (int32_t index = 0; index <= interval; ++index)
            m_working.push_back(TrackStates(CreateStates(initial), stream));
    }

    std::vector<AnyArray> RunForward(const Stream& stream)
    {
        const PausedTape paused;
        CopyStates(m_working[0], m_initial, stream);

        GradSet grads;
        for (int32_t index = 0; index < m_step_count; ++index)
        {
            const States& current = m_working[index % 2];
            if (index % m_interval == 0)
                m_checkpoints.push_back(CloneStates(current, stream));

            Tape tape;
            RecordSteps(tape, index, {current, m_working[(index + 1) % 2]});
            grads.Insert(ListRecordedGrads(tape));
        }

        CopyStates(m_final, m_working[m_step_count % 2], stream);

        for (const States& states : {ListTracked(m_initial), ListTracked(m_final)})
        {
            for (const AnyArray& state : states)
                grads.Insert({*state.GetGrad()});
        }
        return grads.List();
    }

    void PlayBackward(const Stream& stream) const
    {
        std::vector<AnyArray> slopes;
        for (const AnyArray& state : ListTracked(m_final))
            slopes.push_back(Clone(*state.GetGrad(), stream));
        ZeroGrads(m_final, stream);

        for (size_t segment = m_checkpoints.size(); segment-- > 0;)
            PlaySegmentBackward(segment, slopes, stream);

        AddInitialGradients(slopes, stream);
    }

    const States& GetFinalStates() const
    {
        return m_final;
    }

  private:
    void RecordSteps(Tape& tape, int32_t first_index, const std::vector<States>& states) const
    {
        const ScopedTape recording(tape);
        for (size_t offset = 0; offset + 1 < states.size(); ++offset)
            m_step(first_index + static_cast<int32_t>(offset), states[offset], states[offset + 1]);
    }

    void PlaySegmentBackward(
        size_t segment,
        const std::vector<AnyArray>& slopes,
        const Stream& stream
    ) const
    {
        const int32_t first_index = static_cast<int32_t>(segment) * m_interval;
        const int32_t step_count = std::min(m_interval, m_step_count - first_index);
        const std::vector<States> states(m_working.begin(), m_working.begin() + step_count + 1);

        CopyStates(states.front(), m_checkpoints[segment], stream);
        for (const States& step_states : states)
            ZeroGrads(step_states, stream);

        Tape tape(m_tape_options);
        RecordSteps(tape, first_index, states);

        const States last = ListTracked(states.back());
        std::vector<TapeSeed> seeds;
        for (size_t index = 0; index < slopes.size(); ++index)
            seeds.push_back({last[index], slopes[index]});
        tape.Backward(seeds);

        const States first = ListTracked(states.front());
        for (size_t index = 0; index < slopes.size(); ++index)
            Copy(slopes[index], *first[index].GetGrad(), stream);
    }

    void AddInitialGradients(const std::vector<AnyArray>& slopes, const Stream& stream) const
    {
        auto slope = slopes.begin();
        for (const AnyArray& state : m_initial)
        {
            if (!state.GetDtype().IsDifferentiable())
                continue;

            const AnyArray& grad = *slope++;
            if (state.RequiresGrad())
                AddGradient({*state.GetGrad(), grad, static_cast<int32_t>(grad.GetSize())}, stream);
        }
    }

    StepFunction m_step;
    int32_t m_step_count;
    int32_t m_interval;
    TapeOptions m_tape_options;
    States m_initial;
    States m_final;
    std::vector<States> m_working;
    std::vector<States> m_checkpoints;
};

}  // namespace

std::vector<AnyArray> RunCheckpointed(
    const StepFunction& step,
    const std::vector<AnyArray>& states,
    int32_t step_count,
    const Stream& stream,
    const CheckpointOptions& options
)
{
    RequireValidRun(states, step_count, stream, options);
    if (!IsTapeActive())
        return RunSteps(step, states, step_count, stream);

    const auto run = std::make_shared<CheckpointedRun>(
        step, states, step_count, ChooseInterval(step_count, options), stream
    );
    const auto play_backward = [run](const Stream& backward_stream) {
        run->PlayBackward(backward_stream);
    };
    RecordStep({stream, run->RunForward(stream), play_backward});
    return run->GetFinalStates();
}

}  // namespace chrono_compute::autodiff
