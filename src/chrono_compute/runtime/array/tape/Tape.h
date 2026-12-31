// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <functional>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

struct DeviceChecks;
struct TapeStep;

struct TapeOptions {
    bool check_overwrites = false;
};

class CHRONO_COMPUTE_EXCEPTION OverwriteError : public Error {
  public:
    using Error::Error;
};

struct TapeSeed {
    AnyArray array;
    AnyArray grad;
};

class Tape {
  public:
    explicit Tape(const TapeOptions& options = {});
    ~Tape();

    Tape(const Tape&) = delete;
    Tape& operator=(const Tape&) = delete;

    void RecordFunc(
        std::function<void()> backward,
        std::vector<AnyArray> arrays,
        const Stream& stream
    );

    void Backward(const AnyArray& loss) const;
    void Backward(const std::vector<TapeSeed>& seeds) const;
    void Zero() const;
    void Reset();

  private:
    friend void RecordStep(TapeStep step);
    friend bool ChecksOverwrites();
    friend std::vector<AnyArray> ListRecordedGrads(const Tape& tape);
    friend const std::vector<TapeStep>& ListSteps(const Tape& tape);

    std::vector<Stream> ListStreams() const;
    std::vector<DeviceChecks> GroupChecks() const;
    Stream FindStream(const Device& device) const;

    TapeOptions m_options;
    std::vector<TapeStep> m_steps;
};

class ScopedTape {
  public:
    explicit ScopedTape(Tape& tape);
    ~ScopedTape();

    ScopedTape(const ScopedTape&) = delete;
    ScopedTape& operator=(const ScopedTape&) = delete;

  private:
    ScopedReplayPolicy m_replay_policy;
};

}  // namespace chrono_compute
