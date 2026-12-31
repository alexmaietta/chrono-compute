// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#define PNANOVDB_HLSL
#define PNANOVDB_ADDRESS_64
#define PNANOVDB_BUF_CUSTOM

struct pnanovdb_buf_t {
    Ptr<uint> data;
};

uint pnanovdb_buf_read_uint32(pnanovdb_buf_t buf, uint64_t byte_offset)
{
    return buf.data[byte_offset >> 2u];
}

uint64_t pnanovdb_buf_read_uint64(pnanovdb_buf_t buf, uint64_t byte_offset)
{
    uint64_t low = pnanovdb_buf_read_uint32(buf, byte_offset);
    uint64_t high = pnanovdb_buf_read_uint32(buf, byte_offset + 4u);
    return low | (high << 32u);
}

void pnanovdb_buf_write_uint32(pnanovdb_buf_t buf, uint64_t byte_offset, uint value)
{
    buf.data[byte_offset >> 2u] = value;
}

void pnanovdb_buf_write_uint64(pnanovdb_buf_t buf, uint64_t byte_offset, uint64_t value)
{
    pnanovdb_buf_write_uint32(buf, byte_offset, uint(value));
    pnanovdb_buf_write_uint32(buf, byte_offset + 4u, uint(value >> 32u));
}

#define pnanovdb_grid_type_t uint
#define PNANOVDB_GRID_TYPE_GET(grid_typeIn, nameIn) pnanovdb_grid_type_constants[grid_typeIn].nameIn

#include "nanovdb/PNanoVDB.h"

namespace chrono_compute {

pnanovdb_buf_t MakeNanoVdbBuffer(uint64_t id)
{
    pnanovdb_buf_t buf;
    buf.data = Ptr<uint>(id);
    return buf;
}

}  // namespace chrono_compute
