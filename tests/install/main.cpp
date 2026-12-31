// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include "Double_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/module/Launch.h"

int main()
{
    using namespace chrono_compute;

    const Stream stream = GetDevice("cpu").GetStream();
    const Array<int32_t> values({1, 2, 3}, stream);
    Launch(install_test::Double, 3, {values}, stream);

    const bool doubled = values.List(stream) == std::vector<int32_t>{2, 4, 6};
    return doubled ? 0 : 1;
}
