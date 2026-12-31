// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/DataType.h"

using namespace chrono_compute;

namespace {

struct Record {
    Vec3 position;
    uint32_t index;
};

constexpr StructField record_fields[] = {
    {"position", dtype_for<Vec3>, offsetof(Record, position)},
    {"index", dtype_for<uint32_t>, offsetof(Record, index)},
};

std::vector<int32_t> ListOffsets(const DataType& dtype)
{
    std::vector<int32_t> offsets;
    for (const StructField& field : dtype.fields)
        offsets.push_back(field.offset);
    return offsets;
}

}  // namespace

TEST(TYPES_data_type, sizes_every_math_type_like_its_cpp_counterpart)
{
    EXPECT_EQ(dtype_for<uint16_t>.GetSize(), sizeof(uint16_t));
    EXPECT_EQ(dtype_for<Vec3i>.GetSize(), sizeof(Vec3i));
    EXPECT_EQ(dtype_for<Mat44>.GetSize(), sizeof(Mat44));
    EXPECT_EQ(dtype_for<Quat>.GetSize(), sizeof(Quat));
    EXPECT_EQ(dtype_for<Transform>.GetSize(), sizeof(Transform));
    EXPECT_EQ(dtype_for<Bool>.GetSize(), sizeof(Bool));
    EXPECT_EQ(dtype_for<Vec3h>.GetSize(), sizeof(Vec3h));
    EXPECT_EQ(dtype_for<Vec4ub>.GetSize(), sizeof(Vec4ub));
    EXPECT_EQ(dtype_for<Mat33d>.GetSize(), sizeof(Mat33d));
    EXPECT_EQ(dtype_for<Quatd>.GetSize(), sizeof(Quatd));
    EXPECT_EQ(dtype_for<Transformd>.GetSize(), sizeof(Transformd));
    EXPECT_EQ(dtype_for<SpatialMatrixd>.GetSize(), sizeof(SpatialMatrixd));
}

TEST(TYPES_data_type, names_every_variant_like_warp)
{
    EXPECT_EQ(dtype_for<Vec3f>.GetName(), "vec3");
    EXPECT_EQ(dtype_for<Vec3d>.GetName(), "vec3d");
    EXPECT_EQ(dtype_for<Vec4ub>.GetName(), "vec4ub");
    EXPECT_EQ(dtype_for<Mat22h>.GetName(), "mat22h");
    EXPECT_EQ(dtype_for<Quatd>.GetName(), "quatd");
    EXPECT_EQ(dtype_for<Transformh>.GetName(), "transformh");
    EXPECT_EQ(dtype_for<SpatialVector>.GetName(), "spatial_vector");
    EXPECT_EQ(dtype_for<SpatialMatrixd>.GetName(), "spatial_matrixd");
    EXPECT_EQ(dtype_for<Half>.GetName(), "float16");
}

TEST(TYPES_data_type, finds_layout_names_at_compile_time)
{
    static_assert(FindLayoutName(dtype_for<Vec3f>) == "vec3");
    static_assert(FindLayoutName(dtype_for<Transformd>) == "transformd");
    static_assert(FindLayoutName(dtype_for<Vector<double, 5>>).empty());

    EXPECT_EQ(DescribeVector(5, ScalarType::Float64).GetName(), "vector(float64, 5, 1)");
}

TEST(TYPES_data_type, describes_vectors_and_matrices_of_any_shape)
{
    const DataType five_doubles = DescribeVector(5, ScalarType::Float64);
    const DataType two_by_three = DescribeMatrix(2, 3, ScalarType::Float32);

    EXPECT_EQ(five_doubles, (dtype_for<Vector<double, 5>>));
    EXPECT_EQ(two_by_three, (dtype_for<Matrix<float, 2, 3>>));
    EXPECT_EQ(two_by_three.GetShape(), (std::vector<int32_t>{2, 3}));
    EXPECT_THROW(DescribeVector(0, ScalarType::Float32), ArgumentError);
    EXPECT_THROW(DescribeMatrix(2, 0, ScalarType::Float32), ArgumentError);
}

TEST(TYPES_data_type, shapes_elements_like_warp)
{
    EXPECT_EQ(dtype_for<double>.GetShape(), std::vector<int32_t>{});
    EXPECT_EQ(dtype_for<Vec2>.GetShape(), std::vector<int32_t>{2});
    EXPECT_EQ(dtype_for<Mat33>.GetShape(), (std::vector<int32_t>{3, 3}));
    EXPECT_EQ(dtype_for<Transform>.GetShape(), std::vector<int32_t>{7});
    EXPECT_EQ(dtype_for<Record>.GetShape(), std::vector<int32_t>{});
}

TEST(TYPES_data_type, tells_apart_types_with_the_same_components)
{
    EXPECT_NE(dtype_for<Quat>, dtype_for<Vec4>);
    EXPECT_NE(dtype_for<Mat22>, dtype_for<Vec4>);
}

TEST(TYPES_data_type, describes_other_records_as_bytes)
{
    const DataType expected = {ScalarType::UInt8, ElementKind::Struct, sizeof(Record)};

    EXPECT_EQ(dtype_for<Record>, expected);
}

TEST(TYPES_data_type, names_the_fields_of_described_structs_without_changing_their_bytes)
{
    constexpr DataType described = DescribeStruct<Record>(record_fields);

    std::vector<std::string> names;
    for (const StructField& field : described.fields)
        names.push_back(field.name);

    EXPECT_EQ(names, (std::vector<std::string>{"position", "index"}));
    EXPECT_EQ(described.fields.begin()[1].offset, offsetof(Record, index));
    EXPECT_EQ(described.fields.begin()[1].dtype, dtype_for<uint32_t>);
    EXPECT_EQ(described.GetSize(), dtype_for<Record>.GetSize());
    EXPECT_NE(described, dtype_for<Record>);
}

TEST(TYPES_data_type, lays_out_defined_structs_like_slang)
{
    const DataType inner =
        DefineStruct("Inner", {{"weight", dtype_for<double>}, {"scale", dtype_for<float>}});
    const DataType particle = DefineStruct(
        "Particle", {{"position", dtype_for<Vec3>},
                     {"charge", dtype_for<Half>},
                     {"mass", dtype_for<double>},
                     {"inner", inner},
                     {"flag", dtype_for<uint8_t>}}
    );

    EXPECT_EQ(inner.GetSize(), 16u);
    EXPECT_EQ(ListOffsets(particle), (std::vector<int32_t>{0, 12, 16, 24, 36}));
    EXPECT_EQ(particle.GetSize(), 40u);
    EXPECT_EQ(particle.GetName(), "Particle");
}

TEST(TYPES_data_type, returns_one_dtype_per_struct_definition)
{
    const std::vector<StructMember> members = {{"a", dtype_for<float>}, {"b", dtype_for<int32_t>}};
    const DataType pair = DefineStruct("Pair", members);
    const DataType twin = DefineStruct("Pair", members);

    EXPECT_EQ(twin, pair);
    EXPECT_EQ(twin.fields.begin(), pair.fields.begin());
    EXPECT_NE(DefineStruct("Couple", members), pair);
    EXPECT_NE(DefineStruct("Pair", {{"a", dtype_for<float>}}), pair);
    EXPECT_NE(pair, dtype_for<uint64_t>);
}

TEST(TYPES_data_type, rejects_structs_without_usable_members)
{
    const std::vector<StructMember> no_members;

    EXPECT_THROW(DefineStruct("Empty", no_members), ArgumentError);
    EXPECT_THROW(
        DefineStruct("Twice", {{"a", dtype_for<float>}, {"a", dtype_for<float>}}), ArgumentError
    );
    EXPECT_THROW(DefineStruct("Holder", {{"record", dtype_for<Record>}}), ArgumentError);
}
