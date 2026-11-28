//
//  FIRFilterCpuNTT_AVX2.cpp
//  TrueOversample
//
//  Compiled with /arch:AVX2. Only invoked when cpu_ntt::supportsAvx2() returns true.
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#include "FIRFilterCpuNTT.h"
#include <immintrin.h>
#include <algorithm>
#include <cstdint>

namespace cpu_ntt {

namespace {

constexpr size_t kL1SubLen = 2048;

// Exact modular addition mod p (inputs in [0, p), 2p < 2^32, output in [0, p))
inline __m256i addModAvx2(__m256i a, __m256i b, __m256i vp) {
    __m256i s = _mm256_add_epi32(a, b);
    return _mm256_min_epu32(s, _mm256_sub_epi32(s, vp));
}

// Exact modular subtraction mod p (inputs in [0, p), 2p < 2^32, output in [0, p))
inline __m256i subModAvx2(__m256i a, __m256i b, __m256i vp) {
    __m256i d = _mm256_sub_epi32(a, b);
    return _mm256_min_epu32(d, _mm256_add_epi32(d, vp));
}

// Exact Shoup modular multiplication: (a * w) mod p where ws = floor((uint64_t)w * 2^32 / p)
// Inputs a, w in [0, p) with p < 2^31; output strictly in [0, p).
inline __m256i shoupMulAvx2(__m256i va, __m256i vw, __m256i vws, __m256i vp) {
    __m256i qEven = _mm256_srli_epi64(_mm256_mul_epu32(va, vws), 32);
    __m256i vaOdd = _mm256_srli_epi64(va, 32);
    __m256i vwsOdd = _mm256_srli_epi64(vws, 32);
    __m256i qOdd = _mm256_mul_epu32(vaOdd, vwsOdd);
    __m256i q = _mm256_blend_epi32(qEven, qOdd, 0xAA);
    __m256i r = _mm256_sub_epi32(_mm256_mullo_epi32(va, vw), _mm256_mullo_epi32(q, vp));
    return _mm256_min_epu32(r, _mm256_sub_epi32(r, vp));
}

// Stage half == 1 (identical for DIF and DIT since tw[1] == 1)
inline void butterflyHalf1Avx2(uint32_t* ptr, size_t count, __m256i vp) {
    for (size_t i = 0; i < count; i += 16) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 8));

        __m256 f0 = _mm256_castsi256_ps(v0);
        __m256 f1 = _mm256_castsi256_ps(v1);
        __m256i u = _mm256_castps_si256(_mm256_shuffle_ps(f0, f1, 0x88));
        __m256i v = _mm256_castps_si256(_mm256_shuffle_ps(f0, f1, 0xDD));

        __m256i s = addModAvx2(u, v, vp);
        __m256i d = subModAvx2(u, v, vp);

        __m256i out0 = _mm256_unpacklo_epi32(s, d);
        __m256i out1 = _mm256_unpackhi_epi32(s, d);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i), out0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i + 8), out1);
    }
}

// DIF stage half == 2
inline void difHalf2Avx2(uint32_t* ptr, size_t count, const uint32_t* twStd, const uint32_t* twShoup, __m256i vp) {
    const int64_t wPair = static_cast<int64_t>(static_cast<uint64_t>(twStd[2]) | (static_cast<uint64_t>(twStd[3]) << 32));
    const int64_t wsPair = static_cast<int64_t>(static_cast<uint64_t>(twShoup[2]) | (static_cast<uint64_t>(twShoup[3]) << 32));
    const __m256i vw = _mm256_set1_epi64x(wPair);
    const __m256i vws = _mm256_set1_epi64x(wsPair);

    for (size_t i = 0; i < count; i += 16) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 8));

        __m256i u = _mm256_unpacklo_epi64(v0, v1);
        __m256i v = _mm256_unpackhi_epi64(v0, v1);

        __m256i outU = addModAvx2(u, v, vp);
        __m256i outV = shoupMulAvx2(subModAvx2(u, v, vp), vw, vws, vp);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i), _mm256_unpacklo_epi64(outU, outV));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i + 8), _mm256_unpackhi_epi64(outU, outV));
    }
}

// DIF stage half == 4
inline void difHalf4Avx2(uint32_t* ptr, size_t count, const uint32_t* twStd, const uint32_t* twShoup, __m256i vp) {
    const __m256i vw = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(twStd + 4)));
    const __m256i vws = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(twShoup + 4)));

    for (size_t i = 0; i < count; i += 16) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 8));

        __m256i u = _mm256_permute2x128_si256(v0, v1, 0x20);
        __m256i v = _mm256_permute2x128_si256(v0, v1, 0x31);

        __m256i outU = addModAvx2(u, v, vp);
        __m256i outV = shoupMulAvx2(subModAvx2(u, v, vp), vw, vws, vp);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i), _mm256_permute2x128_si256(outU, outV, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i + 8), _mm256_permute2x128_si256(outU, outV, 0x31));
    }
}

// DIF stage half >= 8
inline void difStageGe8Avx2(
    uint32_t* ptr,
    size_t count,
    size_t half,
    const uint32_t* twStd,
    const uint32_t* twShoup,
    __m256i vp)
{
    const size_t step = half << 1;
    const uint32_t* wBase = twStd + half;
    const uint32_t* wsBase = twShoup + half;

    for (size_t i = 0; i < count; i += step) {
        uint32_t* p0 = ptr + i;
        uint32_t* p1 = p0 + half;
        for (size_t j = 0; j < half; j += 8) {
            __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j));
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j));
            __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wBase + j));
            __m256i vws = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsBase + j));

            __m256i outU = addModAvx2(u, v, vp);
            __m256i outV = shoupMulAvx2(subModAvx2(u, v, vp), vw, vws, vp);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j), outU);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j), outV);
        }
    }
}

// DIT stage half == 2
inline void ditHalf2Avx2(uint32_t* ptr, size_t count, const uint32_t* twStd, const uint32_t* twShoup, __m256i vp) {
    const int64_t wPair = static_cast<int64_t>(static_cast<uint64_t>(twStd[2]) | (static_cast<uint64_t>(twStd[3]) << 32));
    const int64_t wsPair = static_cast<int64_t>(static_cast<uint64_t>(twShoup[2]) | (static_cast<uint64_t>(twShoup[3]) << 32));
    const __m256i vw = _mm256_set1_epi64x(wPair);
    const __m256i vws = _mm256_set1_epi64x(wsPair);

    for (size_t i = 0; i < count; i += 16) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 8));

        __m256i u = _mm256_unpacklo_epi64(v0, v1);
        __m256i v = shoupMulAvx2(_mm256_unpackhi_epi64(v0, v1), vw, vws, vp);

        __m256i outU = addModAvx2(u, v, vp);
        __m256i outV = subModAvx2(u, v, vp);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i), _mm256_unpacklo_epi64(outU, outV));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i + 8), _mm256_unpackhi_epi64(outU, outV));
    }
}

// DIT stage half == 4
inline void ditHalf4Avx2(uint32_t* ptr, size_t count, const uint32_t* twStd, const uint32_t* twShoup, __m256i vp) {
    const __m256i vw = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(twStd + 4)));
    const __m256i vws = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(twShoup + 4)));

    for (size_t i = 0; i < count; i += 16) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 8));

        __m256i u = _mm256_permute2x128_si256(v0, v1, 0x20);
        __m256i v = shoupMulAvx2(_mm256_permute2x128_si256(v0, v1, 0x31), vw, vws, vp);

        __m256i outU = addModAvx2(u, v, vp);
        __m256i outV = subModAvx2(u, v, vp);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i), _mm256_permute2x128_si256(outU, outV, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + i + 8), _mm256_permute2x128_si256(outU, outV, 0x31));
    }
}

// DIT stage half >= 8
inline void ditStageGe8Avx2(
    uint32_t* ptr,
    size_t count,
    size_t half,
    const uint32_t* twStd,
    const uint32_t* twShoup,
    __m256i vp)
{
    const size_t step = half << 1;
    const uint32_t* wBase = twStd + half;
    const uint32_t* wsBase = twShoup + half;

    for (size_t i = 0; i < count; i += step) {
        uint32_t* p0 = ptr + i;
        uint32_t* p1 = p0 + half;
        for (size_t j = 0; j < half; j += 8) {
            __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j));
            __m256i vRaw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j));
            __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wBase + j));
            __m256i vws = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsBase + j));

            __m256i v = shoupMulAvx2(vRaw, vw, vws, vp);
            __m256i outU = addModAvx2(u, v, vp);
            __m256i outV = subModAvx2(u, v, vp);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j), outU);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j), outV);
        }
    }
}

} // namespace

void forwardNttAvx2(
    uint32_t* data,
    const uint32_t* twStd,
    const uint32_t* twShoup,
    size_t len,
    uint32_t prime)
{
    const __m256i vp = _mm256_set1_epi32(static_cast<int>(prime));
    const size_t subLen = std::min<size_t>(len, kL1SubLen);

    // Outer stages above L1 cache tile size
    for (size_t half = len >> 1; half >= subLen; half >>= 1) {
        difStageGe8Avx2(data, len, half, twStd, twShoup, vp);
    }

    // L1-cache-resident inner stages per tile
    for (size_t base = 0; base < len; base += subLen) {
        uint32_t* tile = data + base;
        for (size_t half = subLen >> 1; half >= 8; half >>= 1) {
            difStageGe8Avx2(tile, subLen, half, twStd, twShoup, vp);
        }
        if (subLen >= 8) difHalf4Avx2(tile, subLen, twStd, twShoup, vp);
        if (subLen >= 4) difHalf2Avx2(tile, subLen, twStd, twShoup, vp);
        if (subLen >= 2) butterflyHalf1Avx2(tile, subLen, vp);
    }
}

void inverseNttAvx2(
    uint32_t* data,
    const uint32_t* twStd,
    const uint32_t* twShoup,
    size_t len,
    uint32_t prime)
{
    const __m256i vp = _mm256_set1_epi32(static_cast<int>(prime));
    const size_t subLen = std::min<size_t>(len, kL1SubLen);

    // L1-cache-resident inner stages per tile
    for (size_t base = 0; base < len; base += subLen) {
        uint32_t* tile = data + base;
        if (subLen >= 2) butterflyHalf1Avx2(tile, subLen, vp);
        if (subLen >= 4) ditHalf2Avx2(tile, subLen, twStd, twShoup, vp);
        if (subLen >= 8) ditHalf4Avx2(tile, subLen, twStd, twShoup, vp);
        for (size_t half = 8; half < subLen; half <<= 1) {
            ditStageGe8Avx2(tile, subLen, half, twStd, twShoup, vp);
        }
    }

    // Outer stages above L1 cache tile size
    for (size_t half = subLen; half < len; half <<= 1) {
        ditStageGe8Avx2(data, len, half, twStd, twShoup, vp);
    }
}

void pointwiseMulAvx2(
    const uint32_t* inNTT,
    const uint32_t* filterStd,
    const uint32_t* filterShoup,
    uint32_t* outWork,
    size_t len,
    uint32_t prime)
{
    const __m256i vp = _mm256_set1_epi32(static_cast<int>(prime));
    for (size_t i = 0; i < len; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inNTT + i));
        __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(filterStd + i));
        __m256i vws = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(filterShoup + i));
        __m256i res = shoupMulAvx2(va, vw, vws, vp);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(outWork + i), res);
    }
}

} // namespace cpu_ntt
