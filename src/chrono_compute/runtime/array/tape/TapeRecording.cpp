// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/tape/TapeRecording.h"

#include <cstdint>

#include "chrono_compute/runtime/array/tape/GradientSums.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

bool CoversArray(const ElementRange& range)
{
    return range.offset == 0 && range.count == range.array.GetSize();
}

AnyArray SelectGrad(const ElementRange& range)
{
    const ArraySlice elements = {
        static_cast<int32_t>(range.offset), static_cast<int32_t>(range.offset + range.count)
    };
    return range.array.GetGrad()->Flatten()[{elements}];
}

}  // namespace

void GradSet::Insert(const std::vector<AnyArray>& grads)
{
    for (const AnyArray& grad : grads)
    {
        const Key key = {
            grad.GetDevice().GetAlias(), grad.GetPtr(), grad.GetShape(), grad.GetStrides()
        };
        if (m_keys.insert(key).second)
            m_grads.push_back(grad);
    }
}

const std::vector<AnyArray>& GradSet::List() const
{
    return m_grads;
}

OverwrittenGradient ChooseTreatment(const AnyArray& target)
{
    return target.RetainsGrad() ? OverwrittenGradient::Retain : OverwrittenGradient::Clear;
}

void RecordOverwrite(const ElementRange& target, const Stream& stream)
{
    if (!IsTapeActive() || target.count == 0 || !target.array.RequiresGrad())
        return;

    const AnyArray grad = CoversArray(target) ? *target.array.GetGrad() : SelectGrad(target);
    RecordGradientCopy(grad, std::nullopt, stream, ChooseTreatment(target.array));
}

void RecordGradientCopy(
    const std::optional<AnyArray>& target_grad,
    const std::optional<AnyArray>& source_grad,
    const Stream& stream,
    OverwrittenGradient treatment
)
{
    if (!IsTapeActive() || !target_grad)
        return;

    const AnyArray overwritten = *target_grad;
    const auto clear_overwritten = [overwritten, treatment](const Stream& backward_stream) {
        if (treatment == OverwrittenGradient::Clear)
            overwritten.Zero(backward_stream);
    };
    RecordStep({stream, {overwritten}, clear_overwritten});

    if (!source_grad)
        return;

    const Device& source_device = source_grad->GetDevice();
    const Stream source_stream =
        source_device == stream.GetDevice() ? stream : source_device.GetStream();

    const GradientFlow flow = {
        *source_grad, overwritten, static_cast<int32_t>(overwritten.GetSize())
    };
    const auto pass_gradient = [flow](const Stream& backward_stream) {
        AddGradient(
            {flow.target, flow.source.To(backward_stream), flow.element_count}, backward_stream
        );
    };
    RecordStep({source_stream, {*source_grad}, pass_gradient});
}

void RecordCopy(const ElementRange& target, const ElementRange& source, const Stream& stream)
{
    const bool passes_gradient = IsTapeActive() && target.array.RequiresGrad() &&
                                 source.array.RequiresGrad() && target.count != 0;
    if (!passes_gradient)
    {
        RecordOverwrite(target, stream);
        return;
    }

    const bool copies_alike = CoversArray(target) && CoversArray(source) &&
                              target.array.GetShape() == source.array.GetShape();
    RecordGradientCopy(
        copies_alike ? *target.array.GetGrad() : SelectGrad(target),
        copies_alike ? *source.array.GetGrad() : SelectGrad(source),
        stream,
        ChooseTreatment(target.array)
    );
}

void RefuseGradients(
    const char* operation,
    std::initializer_list<std::reference_wrapper<const AnyArray>> arrays
)
{
    if (!IsTapeActive())
        return;

    for (const AnyArray& array : arrays)
    {
        if (array.RequiresGrad())
            throw ArgumentError(
                "A tape cannot record {}, pass arrays without their gradient by detaching them",
                operation
            );
    }
}

}  // namespace chrono_compute
