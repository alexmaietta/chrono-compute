// SPDX-License-Identifier: BSD-3-Clause

typedef unsigned long long CUtexObject;
typedef unsigned long long CUsurfObject;

#ifdef __HIP__
#define SLANG_CUDA_BOUNDARY_MODE 0
#define TEXTURE_RESULT(...)                                                                        \
    T {}
#define SURFACE_WRITE(...)
#else
#define SLANG_CUDA_BOUNDARY_MODE cudaBoundaryModeZero
#define TEXTURE_RESULT(...) slang_bit_cast<T>(__VA_ARGS__)
#define SURFACE_WRITE(...) __VA_ARGS__

template <typename A, typename B>
struct IsSameType {
    static constexpr bool value = false;
};

template <typename A>
struct IsSameType<A, A> {
    static constexpr bool value = true;
};

template <typename T>
struct NativeTexel {
    typedef T type;
};

template <>
struct NativeTexel<Vector<float, 4>> {
    typedef float4 type;
};

template <>
struct NativeTexel<Vector<int, 4>> {
    typedef int4 type;
};

template <>
struct NativeTexel<Vector<uint, 4>> {
    typedef uint4 type;
};

template <>
struct NativeTexel<Vector<uint, 2>> {
    typedef uint2 type;
};
#endif

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T SampleImage(CUtexObject texture, float x, float y, float level)
{
    return TEXTURE_RESULT(tex2DLod<typename NativeTexel<T>::type>(texture, x, y, level));
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T SampleLine(CUtexObject texture, float x, float level)
{
    constexpr float row_center = 0.5f;
    return SampleImage<T>(texture, x, row_center, level);
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T
SampleVolume(CUtexObject texture, float x, float y, float z, float level)
{
    return TEXTURE_RESULT(tex3DLod<typename NativeTexel<T>::type>(texture, x, y, z, level));
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T
SampleCube(CUtexObject texture, float x, float y, float z, float level)
{
    return TEXTURE_RESULT(texCubemapLod<typename NativeTexel<T>::type>(texture, x, y, z, level));
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T SampleImageGradient(
    CUtexObject texture,
    float x,
    float y,
    Vector<float, 2> across,
    Vector<float, 2> down
)
{
    return TEXTURE_RESULT(
        tex2DGrad<typename NativeTexel<T>::type>(
            texture, x, y, make_float2(across.x, across.y), make_float2(down.x, down.y)
        )
    );
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T
SampleLineGradient(CUtexObject texture, float x, float across, float down)
{
    constexpr float row_center = 0.5f;
    return SampleImageGradient<T>(
        texture, x, row_center, Vector<float, 2>{across, 0.0f}, Vector<float, 2>{down, 0.0f}
    );
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T SampleVolumeGradient(
    CUtexObject texture,
    float x,
    float y,
    float z,
    Vector<float, 4> across,
    Vector<float, 4> down
)
{
    return TEXTURE_RESULT(
        tex3DGrad<typename NativeTexel<T>::type>(
            texture,
            x,
            y,
            z,
            make_float4(across.x, across.y, across.z, across.w),
            make_float4(down.x, down.y, down.z, down.w)
        )
    );
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T SampleCubeGradient(
    CUtexObject texture,
    float x,
    float y,
    float z,
    Vector<float, 4> across,
    Vector<float, 4> down
)
{
    return TEXTURE_RESULT(
        texCubemapGrad<typename NativeTexel<T>::type>(
            texture,
            x,
            y,
            z,
            make_float4(across.x, across.y, across.z, across.w),
            make_float4(down.x, down.y, down.z, down.w)
        )
    );
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T FetchImage(CUtexObject texture, int x, int y, int level)
{
#ifdef __HIP__
    return T{};
#else
    T texel;
    if constexpr (IsSameType<T, Vector<float, 4>>::value)
        asm("tex.level.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;"
            : "=f"(texel.x), "=f"(texel.y), "=f"(texel.z), "=f"(texel.w)
            : "l"(texture), "r"(x), "r"(y), "r"(level));
    else if constexpr (IsSameType<T, Vector<int, 4>>::value)
        asm("tex.level.2d.v4.s32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;"
            : "=r"(texel.x), "=r"(texel.y), "=r"(texel.z), "=r"(texel.w)
            : "l"(texture), "r"(x), "r"(y), "r"(level));
    else
        asm("tex.level.2d.v4.u32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;"
            : "=r"(texel.x), "=r"(texel.y), "=r"(texel.z), "=r"(texel.w)
            : "l"(texture), "r"(x), "r"(y), "r"(level));
    return texel;
#endif
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T FetchLine(CUtexObject texture, int x, int level)
{
    return FetchImage<T>(texture, x, 0, level);
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T
FetchVolume(CUtexObject texture, int x, int y, int z, int level)
{
#ifdef __HIP__
    return T{};
#else
    T texel;
    if constexpr (IsSameType<T, Vector<float, 4>>::value)
        asm("tex.level.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9;"
            : "=f"(texel.x), "=f"(texel.y), "=f"(texel.z), "=f"(texel.w)
            : "l"(texture), "r"(x), "r"(y), "r"(z), "r"(z), "r"(level));
    else if constexpr (IsSameType<T, Vector<int, 4>>::value)
        asm("tex.level.3d.v4.s32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9;"
            : "=r"(texel.x), "=r"(texel.y), "=r"(texel.z), "=r"(texel.w)
            : "l"(texture), "r"(x), "r"(y), "r"(z), "r"(z), "r"(level));
    else
        asm("tex.level.3d.v4.u32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9;"
            : "=r"(texel.x), "=r"(texel.y), "=r"(texel.z), "=r"(texel.w)
            : "l"(texture), "r"(x), "r"(y), "r"(z), "r"(z), "r"(level));
    return texel;
#endif
}

template <typename T, typename Mode>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T ReadImage(CUsurfObject surface, int x, int y, Mode mode)
{
    return TEXTURE_RESULT(surf2Dread<typename NativeTexel<T>::type>(surface, x, y, mode));
}

template <typename T, typename Mode>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T ReadLine(CUsurfObject surface, int x, Mode mode)
{
    return ReadImage<T>(surface, x, 0, mode);
}

template <typename T, typename Mode>
SLANG_FORCE_INLINE SLANG_CUDA_CALL void WriteImage(
    T texel,
    CUsurfObject surface,
    int x,
    int y,
    Mode mode
)
{
    SURFACE_WRITE(
        surf2Dwrite<typename NativeTexel<T>::type>(
            slang_bit_cast<typename NativeTexel<T>::type>(texel), surface, x, y, mode
        )
    );
}

template <typename T, typename Mode>
SLANG_FORCE_INLINE SLANG_CUDA_CALL void WriteLine(T texel, CUsurfObject surface, int x, Mode mode)
{
    WriteImage<T>(texel, surface, x, 0, mode);
}

template <typename T, typename Mode>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T
ReadLayer(CUsurfObject surface, int x, int y, int layer, Mode mode)
{
    return TEXTURE_RESULT(
        surf2DLayeredread<typename NativeTexel<T>::type>(surface, x, y, layer, mode)
    );
}

template <typename T, typename Mode>
SLANG_FORCE_INLINE SLANG_CUDA_CALL void WriteLayer(
    T texel,
    CUsurfObject surface,
    int x,
    int y,
    int layer,
    Mode mode
)
{
    SURFACE_WRITE(
        surf2DLayeredwrite<typename NativeTexel<T>::type>(
            slang_bit_cast<typename NativeTexel<T>::type>(texel), surface, x, y, layer, mode
        )
    );
}

template <typename T, typename Mode>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T
ReadVolume(CUsurfObject surface, int x, int y, int z, Mode mode)
{
    return TEXTURE_RESULT(surf3Dread<typename NativeTexel<T>::type>(surface, x, y, z, mode));
}

template <typename T, typename Mode>
SLANG_FORCE_INLINE SLANG_CUDA_CALL void WriteVolume(
    T texel,
    CUsurfObject surface,
    int x,
    int y,
    int z,
    Mode mode
)
{
    SURFACE_WRITE(
        surf3Dwrite<typename NativeTexel<T>::type>(
            slang_bit_cast<typename NativeTexel<T>::type>(texel), surface, x, y, z, mode
        )
    );
}

#undef SURFACE_WRITE
#undef TEXTURE_RESULT

#define tex1DLod SampleLine
#define tex2DLod SampleImage
#define tex3DLod SampleVolume
#define texCubemapLod SampleCube
#define tex1DGrad SampleLineGradient
#define tex2DGrad SampleImageGradient
#define tex3DGrad SampleVolumeGradient
#define texCubemapGrad SampleCubeGradient
#define tex1Dfetch_int FetchLine
#define tex2Dfetch_int FetchImage
#define tex3Dfetch_int FetchVolume
#define surf1Dread ReadLine
#define surf2Dread ReadImage
#define surf2DLayeredread ReadLayer
#define surf3Dread ReadVolume
#define surf1Dwrite WriteLine
#define surf2Dwrite WriteImage
#define surf2DLayeredwrite WriteLayer
#define surf3Dwrite WriteVolume
