// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/core/TemporaryFolder.h"

#include <random>
#include <string>
#include <system_error>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

std::filesystem::path CreateOwnFolder()
{
    std::random_device random;
    const std::string name =
        "chrono_compute_" + std::to_string(random()) + "_" + std::to_string(random());
    const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
    if (!std::filesystem::create_directory(path))
        throw DriverError("The temporary folder {} already exists", path.u8string());

    std::filesystem::permissions(path, std::filesystem::perms::owner_all);
    return path;
}

}  // namespace

TemporaryFolder::TemporaryFolder()
    : m_path(CreateOwnFolder())
{
}

TemporaryFolder::~TemporaryFolder()
{
    std::error_code ignored;
    std::filesystem::remove_all(m_path, ignored);
}

const std::filesystem::path& TemporaryFolder::GetPath() const
{
    return m_path;
}

}  // namespace chrono_compute
