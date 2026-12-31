// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/tape/OverwriteCheck.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

struct RecordedLaunch {
    std::string kernel;
    std::vector<AnyArray> arrays;
    std::function<void(const std::vector<AnyArray>&, const Stream&)> relaunch;
};

struct TapeStep {
    Stream stream;
    std::vector<AnyArray> grads;
    std::function<void(const Stream&)> backward;
    std::vector<OverwriteCheck> checks = {};
    std::optional<RecordedLaunch> launch = std::nullopt;
};

class GradSet {
  public:
    void Insert(const std::vector<AnyArray>& grads);

    const std::vector<AnyArray>& List() const;

  private:
    using Key = std::tuple<std::string, uint64_t, std::vector<int32_t>, std::vector<int32_t>>;

    std::set<Key> m_keys;
    std::vector<AnyArray> m_grads;
};

class PausedTape {
  public:
    PausedTape();
    ~PausedTape();

    PausedTape(const PausedTape&) = delete;
    PausedTape& operator=(const PausedTape&) = delete;

  private:
    Tape& m_tape;
};

struct ElementRange {
    const AnyArray& array;
    size_t offset;
    size_t count;
};

bool IsTapeActive();
bool ChecksOverwrites();

void RecordStep(TapeStep step);
std::vector<AnyArray> ListRecordedGrads(const Tape& tape);
const std::vector<TapeStep>& ListSteps(const Tape& tape);

enum class OverwrittenGradient { Clear, Retain };

void RecordOverwrite(const ElementRange& target, const Stream& stream);
void RecordGradientCopy(
    const std::optional<AnyArray>& target_grad,
    const std::optional<AnyArray>& source_grad,
    const Stream& stream,
    OverwrittenGradient treatment = OverwrittenGradient::Clear
);
OverwrittenGradient ChooseTreatment(const AnyArray& target);
void RecordCopy(const ElementRange& target, const ElementRange& source, const Stream& stream);

void RefuseGradients(
    const char* operation,
    std::initializer_list<std::reference_wrapper<const AnyArray>> arrays
);

}  // namespace chrono_compute
