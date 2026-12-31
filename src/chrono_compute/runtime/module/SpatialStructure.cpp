// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/SpatialStructure.h"

namespace chrono_compute {

uint64_t SpatialStructure::GetId() const
{
    return m_structure->GetId();
}

const Device& SpatialStructure::GetDevice() const
{
    return m_structure->GetDevice();
}

StructureContents SpatialStructure::ListContents() const
{
    return m_structure->ListContents();
}

bool StructureVersion::operator==(const StructureVersion& other) const
{
    return revisions == other.revisions && array_addresses == other.array_addresses;
}

StructureVersion GetVersion(const SpatialStructure& structure)
{
    const StructureContents contents = structure.ListContents();
    StructureVersion version = {contents.revisions, {}};
    for (const AnyArray& array : contents.arrays)
        version.array_addresses.push_back(array.GetPtr());
    return version;
}

std::vector<AnyArray> ListGradArrays(const SpatialStructure& structure)
{
    std::vector<AnyArray> tracked;
    for (const AnyArray& array : structure.ListContents().arrays)
    {
        if (array.RequiresGrad())
            tracked.push_back(array);
    }
    return tracked;
}

}  // namespace chrono_compute
