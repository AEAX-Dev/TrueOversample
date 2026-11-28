//
//  FIRFilterCpuNTT.cpp
//  TrueOversample
//
//  Compiled WITHOUT /arch:AVX2 so runtime CPUID detection is safe on all x64 CPUs.
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#include "FIRFilterCpuNTT.h"
#include "FIRFilterEngine.h"
#include "FilterCoeffs.h"
#include "Localization.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <intrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kNttPrimes[4]   = { 2130706433u, 2113929217u, 2088763393u, 2013265921u };
constexpr uint32_t kNttPNegInv[4]  = { 2130706431u, 2113929215u, 2088763391u, 2013265919u };
constexpr size_t   kL1SubLen       = 2048;

inline bool isCancelled(volatile int32_t* cancelFlag) {
    return cancelFlag != nullptr && (*cancelFlag != 0);
}

inline uint32_t addModScalar(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

inline uint32_t subModScalar(uint32_t a, uint32_t b, uint32_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

inline uint32_t montMulScalar(uint32_t a, uint32_t b, uint32_t p, uint32_t pNegInv) {
    uint64_t t = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    uint32_t m = static_cast<uint32_t>(t) * pNegInv;
    uint32_t res = static_cast<uint32_t>((t + static_cast<uint64_t>(m) * static_cast<uint64_t>(p)) >> 32);
    return (res >= p) ? (res - p) : res;
}

inline uint32_t shoupPrecomp(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / static_cast<uint64_t>(p));
}

inline uint32_t shoupMulScalar(uint32_t a, uint32_t w, uint32_t ws, uint32_t p) {
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(ws)) >> 32);
    uint32_t r = a * w - q * p;
    return (r >= p) ? (r - p) : r;
}

inline int32_t clampInt32(int64_t v) {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483647LL - 1LL) return (-2147483647 - 1);
    return static_cast<int32_t>(v);
}

inline int32_t floatAsInt32(float f) {
    int32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

// Scalar DIF forward NTT (cache-blocked, identical output to AVX2 and CUDA)
void forwardNttScalar(
    uint32_t* data,
    const uint32_t* twStd,
    const uint32_t* twShoup,
    size_t len,
    uint32_t p)
{
    const size_t subLen = std::min<size_t>(len, kL1SubLen);

    auto runStage = [&](uint32_t* ptr, size_t count, size_t half) {
        const size_t step = half << 1;
        const uint32_t* wBase = twStd + half;
        const uint32_t* wsBase = twShoup + half;
        if (half == 1) {
            for (size_t i = 0; i < count; i += 2) {
                uint32_t u = ptr[i];
                uint32_t v = ptr[i + 1];
                ptr[i] = addModScalar(u, v, p);
                ptr[i + 1] = subModScalar(u, v, p);
            }
            return;
        }
        for (size_t i = 0; i < count; i += step) {
            uint32_t* p0 = ptr + i;
            uint32_t* p1 = p0 + half;
            for (size_t j = 0; j < half; ++j) {
                uint32_t u = p0[j];
                uint32_t v = p1[j];
                p0[j] = addModScalar(u, v, p);
                p1[j] = shoupMulScalar(subModScalar(u, v, p), wBase[j], wsBase[j], p);
            }
        }
    };

    for (size_t half = len >> 1; half >= subLen; half >>= 1) {
        runStage(data, len, half);
    }
    for (size_t base = 0; base < len; base += subLen) {
        uint32_t* tile = data + base;
        for (size_t half = subLen >> 1; half >= 1; half >>= 1) {
            runStage(tile, subLen, half);
        }
    }
}

// Scalar DIT inverse NTT (cache-blocked, identical output to AVX2 and CUDA)
void inverseNttScalar(
    uint32_t* data,
    const uint32_t* twStd,
    const uint32_t* twShoup,
    size_t len,
    uint32_t p)
{
    const size_t subLen = std::min<size_t>(len, kL1SubLen);

    auto runStage = [&](uint32_t* ptr, size_t count, size_t half) {
        const size_t step = half << 1;
        const uint32_t* wBase = twStd + half;
        const uint32_t* wsBase = twShoup + half;
        if (half == 1) {
            for (size_t i = 0; i < count; i += 2) {
                uint32_t u = ptr[i];
                uint32_t v = ptr[i + 1];
                ptr[i] = addModScalar(u, v, p);
                ptr[i + 1] = subModScalar(u, v, p);
            }
            return;
        }
        for (size_t i = 0; i < count; i += step) {
            uint32_t* p0 = ptr + i;
            uint32_t* p1 = p0 + half;
            for (size_t j = 0; j < half; ++j) {
                uint32_t u = p0[j];
                uint32_t v = shoupMulScalar(p1[j], wBase[j], wsBase[j], p);
                p0[j] = addModScalar(u, v, p);
                p1[j] = subModScalar(u, v, p);
            }
        }
    };

    for (size_t base = 0; base < len; base += subLen) {
        uint32_t* tile = data + base;
        for (size_t half = 1; half < subLen; half <<= 1) {
            runStage(tile, subLen, half);
        }
    }
    for (size_t half = subLen; half < len; half <<= 1) {
        runStage(data, len, half);
    }
}

void pointwiseMulScalar(
    const uint32_t* inNTT,
    const uint32_t* filterStd,
    const uint32_t* filterShoup,
    uint32_t* outWork,
    size_t len,
    uint32_t p)
{
    for (size_t i = 0; i < len; ++i) {
        outWork[i] = shoupMulScalar(inNTT[i], filterStd[i], filterShoup[i], p);
    }
}

// Final rounding & format conversion for 128-bit signed integer (bit-identical to CUDA finalize_output_u128)
inline int32_t finalizeOutputU128(bool neg, uint64_t absHi, uint64_t absLo, bool isFloatOutput) {
    constexpr int kFullScaleExp = 118; // 90 (coefficient scale) + 31 (32-bit Int) - 3 (1/8)

    if (isFloatOutput) {
        if (absHi == 0ULL && absLo == 0ULL) {
            return 0;
        }
        unsigned long bitIdx = 0;
        int msbBit = 0;
        if (absHi != 0ULL) {
            _BitScanReverse64(&bitIdx, absHi);
            msbBit = 64 + static_cast<int>(bitIdx);
        } else {
            _BitScanReverse64(&bitIdx, absLo);
            msbBit = static_cast<int>(bitIdx);
        }

        if (msbBit <= 23) {
            float valFloat = std::ldexp(static_cast<float>(absLo), -kFullScaleExp);
            if (neg) valFloat = -valFloat;
            return floatAsInt32(valFloat);
        }

        int shift = msbBit - 23; // 1 .. 99
        uint32_t mant = 0;
        if (shift >= 64) {
            mant = static_cast<uint32_t>(absHi >> (shift - 64));
        } else {
            mant = static_cast<uint32_t>((absLo >> shift) | (absHi << (64 - shift)));
        }

        int rbitPos = shift - 1; // 0 .. 98
        bool roundBit = (rbitPos >= 64)
            ? (((absHi >> (rbitPos - 64)) & 1ULL) != 0ULL)
            : (((absLo >> rbitPos) & 1ULL) != 0ULL);

        bool sticky = false;
        if (rbitPos > 0) {
            if (rbitPos < 64) {
                sticky = (absLo & ((1ULL << rbitPos) - 1ULL)) != 0ULL;
            } else if (rbitPos == 64) {
                sticky = (absLo != 0ULL);
            } else {
                sticky = (absLo != 0ULL) || ((absHi & ((1ULL << (rbitPos - 64)) - 1ULL)) != 0ULL);
            }
        }

        // IEEE 754 Round-to-Nearest-Even
        if (roundBit && (sticky || ((mant & 1u) != 0u))) {
            mant += 1u;
        }

        float valFloat = std::ldexp(static_cast<float>(mant), shift - kFullScaleExp);
        if (neg) valFloat = -valFloat;
        return floatAsInt32(valFloat);
    } else {
        // Int32 output: floor((signed_val + 2^86) / 2^87) = (s_hi + 2^22) >> 23
        uint64_t sLo, sHi;
        if (!neg) {
            sLo = absLo;
            sHi = absHi;
        } else {
            sLo = ~absLo + 1ULL;
            sHi = ~absHi + (sLo == 0ULL ? 1ULL : 0ULL);
        }
        int64_t rounded = (static_cast<int64_t>(sHi) + (1LL << 22)) >> 23;
        return clampInt32(rounded);
    }
}

// 4-prime Garner CRT reconstruction + finalization for one phase (bit-identical to CUDA ntt_crt_finalize_kernel)
void crtFinalizePhase(
    const uint32_t* w0,
    const uint32_t* w1,
    const uint32_t* w2,
    const uint32_t* w3,
    int32_t* outBase,
    uint32_t phase, // 1 .. 7
    size_t validCount,
    bool isFloatOutput)
{
    constexpr uint32_t p0 = 2130706433u;
    constexpr uint32_t p1 = 2113929217u, p1ni = 2113929215u;
    constexpr uint32_t p2 = 2088763393u, p2ni = 2088763391u;
    constexpr uint32_t p3 = 2013265921u, p3ni = 2013265919u;

    constexpr uint64_t P0P1      = 4504162581568552961ULL;
    constexpr uint64_t P0P1P2_HI = 0x000000001e663900ULL;
    constexpr uint64_t P0P1P2_LO = 0xb98c800179800001ULL;
    constexpr uint64_t P_HI      = 0x0e3feab875601501ULL;
    constexpr uint64_t P_LO      = 0x6a808001f1800001ULL;
    constexpr uint64_t P_HALF_HI = 0x071ff55c3ab00a80ULL;
    constexpr uint64_t P_HALF_LO = 0xb5404000f8c00000ULL;

    for (size_t t = 0; t < validCount; ++t) {
        const uint32_t r0 = w0[t];
        const uint32_t r1 = w1[t];
        const uint32_t r2 = w2[t];
        const uint32_t r3 = w3[t];

        const uint32_t v0 = r0;

        const uint32_t v0_m1 = (v0 >= p1) ? (v0 - p1) : v0;
        const uint32_t v1 = montMulScalar(subModScalar(r1, v0_m1, p1), 256u, p1, p1ni);

        const uint32_t v0_m2 = (v0 >= p2) ? (v0 - p2) : v0;
        const uint32_t v1_m2 = (v1 >= p2) ? (v1 - p2) : v1;
        const uint32_t x01_m2 = addModScalar(v0_m2, montMulScalar(v1_m2, 358351901u, p2, p2ni), p2);
        const uint32_t v2 = montMulScalar(subModScalar(r2, x01_m2, p2), 835496858u, p2, p2ni);

        const uint32_t v0_m3 = (v0 >= p3) ? (v0 - p3) : v0;
        const uint32_t v1_m3 = (v1 >= p3) ? (v1 - p3) : v1;
        const uint32_t v2_m3 = (v2 >= p3) ? (v2 - p3) : v2;
        const uint32_t t3 = addModScalar(v0_m3, montMulScalar(v1_m3, 1628508434u, p3, p3ni), p3);
        const uint32_t x012_m3 = addModScalar(t3, montMulScalar(v2_m3, 1327860723u, p3, p3ni), p3);
        const uint32_t v3 = montMulScalar(subModScalar(r3, x012_m3, p3), 1917415620u, p3, p3ni);

        uint64_t xLo = static_cast<uint64_t>(v0) + static_cast<uint64_t>(v1) * static_cast<uint64_t>(p0);
        uint64_t xHi = 0ULL;

        // += v2 * (p0 * p1)
        uint64_t hi2 = 0ULL;
        uint64_t lo2 = _umul128(static_cast<uint64_t>(v2), P0P1, &hi2);
        uint64_t sumLo = xLo + lo2;
        xHi += hi2 + (sumLo < xLo ? 1ULL : 0ULL);
        xLo = sumLo;

        // += v3 * (p0 * p1 * p2)
        uint64_t hi3Part = 0ULL;
        uint64_t lo3 = _umul128(static_cast<uint64_t>(v3), P0P1P2_LO, &hi3Part);
        uint64_t hi3 = hi3Part + static_cast<uint64_t>(v3) * P0P1P2_HI;
        sumLo = xLo + lo3;
        xHi += hi3 + (sumLo < xLo ? 1ULL : 0ULL);
        xLo = sumLo;

        // Signed range [-P/2, P/2]
        const bool neg = (xHi > P_HALF_HI) || (xHi == P_HALF_HI && xLo > P_HALF_LO);
        uint64_t absHi, absLo;
        if (neg) {
            uint64_t borrow = (P_LO < xLo) ? 1ULL : 0ULL;
            absLo = P_LO - xLo;
            absHi = P_HI - xHi - borrow;
        } else {
            absLo = xLo;
            absHi = xHi;
        }

        outBase[t * 8 + phase] = finalizeOutputU128(neg, absHi, absLo, isFloatOutput);
    }
}

// Load Overlap-Save input block across all 4 primes (bit-identical to CUDA ntt_load_input_kernel)
void loadInputBlock(
    const int32_t* input,
    size_t origFrames,
    size_t startFrame,
    uint32_t strideJ,
    uint32_t dDiv8,
    size_t nttLen,
    uint32_t* inBuf0,
    uint32_t* inBuf1,
    uint32_t* inBuf2,
    uint32_t* inBuf3)
{
    uint32_t* dst[4] = { inBuf0, inBuf1, inBuf2, inBuf3 };
    const int64_t srcBase = static_cast<int64_t>(startFrame)
                          + static_cast<int64_t>(dDiv8)
                          - static_cast<int64_t>(strideJ);
    const int64_t origN = static_cast<int64_t>(origFrames);

    for (size_t i = 0; i < nttLen; ++i) {
        const int64_t srcIdx = srcBase + static_cast<int64_t>(i);
        const int32_t x = (srcIdx >= 0 && srcIdx < origN) ? input[static_cast<size_t>(srcIdx)] : 0;
        if (x >= 0) {
            const uint32_t ux = static_cast<uint32_t>(x);
            for (int m = 0; m < 4; ++m) {
                const uint32_t p = kNttPrimes[m];
                dst[m][i] = (ux >= p) ? (ux - p) : ux;
            }
        } else {
            const uint32_t mag = 0u - static_cast<uint32_t>(x); // Exact |x| including INT32_MIN
            for (int m = 0; m < 4; ++m) {
                const uint32_t p = kNttPrimes[m];
                const uint32_t r = (mag >= p) ? (mag - p) : mag;
                dst[m][i] = (r == 0u) ? 0u : (p - r);
            }
        }
    }
}

void writePhase0(
    const int32_t* input,
    size_t startFrame,
    size_t validCount,
    int32_t* outBase,
    bool isFloatOutput)
{
    const int32_t* src = input + startFrame;
    if (isFloatOutput) {
        for (size_t t = 0; t < validCount; ++t) {
            outBase[t * 8] = floatAsInt32(std::ldexp(static_cast<float>(src[t]), -31));
        }
    } else {
        for (size_t t = 0; t < validCount; ++t) {
            outBase[t * 8] = src[t];
        }
    }
}

std::wstring queryCpuBrandString() {
    int info[4]{};
    __cpuid(info, static_cast<int>(0x80000000u));
    const uint32_t maxExt = static_cast<uint32_t>(info[0]);
    if (maxExt < 0x80000004u) return L"x64 CPU";

    char brand[49]{};
    for (uint32_t i = 0; i < 3; ++i) {
        __cpuid(info, static_cast<int>(0x80000002u + i));
        std::memcpy(brand + i * 16, info, 16);
    }
    brand[48] = '\0';

    // Trim & collapse repeated spaces for compact UI display
    std::string cleaned;
    bool prevSpace = true;
    for (size_t i = 0; brand[i] != '\0'; ++i) {
        char c = brand[i];
        if (c == ' ' || c == '\t') {
            if (!prevSpace) {
                cleaned.push_back(' ');
                prevSpace = true;
            }
        } else {
            cleaned.push_back(c);
            prevSpace = false;
        }
    }
    while (!cleaned.empty() && cleaned.back() == ' ') cleaned.pop_back();
    if (cleaned.empty()) return L"x64 CPU";

    int needed = MultiByteToWideChar(CP_UTF8, 0, cleaned.c_str(), -1, nullptr, 0);
    if (needed <= 1) return L"x64 CPU";
    std::wstring res(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, cleaned.c_str(), -1, &res[0], needed);
    return res;
}

} // namespace

namespace cpu_ntt {

bool supportsAvx2() {
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) return false;

    __cpuid(info, 1);
    const bool hasOsXsave = (info[2] & (1 << 27)) != 0;
    const bool hasAvx = (info[2] & (1 << 28)) != 0;
    if (!hasOsXsave || !hasAvx) return false;

    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false; // XMM + YMM state enabled by OS

    __cpuidex(info, 7, 0);
    const bool hasAvx2 = (info[1] & (1 << 5)) != 0;
    return hasAvx2;
}

uint32_t defaultThreadCount() {
    unsigned int hw = std::thread::hardware_concurrency();
    return (hw > 0) ? static_cast<uint32_t>(hw) : 1u;
}

std::wstring queryCpuInfoText() {
    std::wostringstream oss;
    oss << queryCpuBrandString()
        << L" (" << defaultThreadCount() << L"T, "
        << (supportsAvx2() ? L"AVX2" : L"Scalar") << L")";
    return oss.str();
}

} // namespace cpu_ntt

// ============================================================================
// FIRFilterCpuNTT
// ============================================================================

FIRFilterCpuNTT::FIRFilterCpuNTT()
    : useAvx2_(cpu_ntt::supportsAvx2())
    , threadCount_(cpu_ntt::defaultThreadCount())
{
}

bool FIRFilterCpuNTT::prepareNTTFilter(
    int tapNum,
    int32_t windowType,
    size_t origFrames,
    NTTFilterDataCpu& outData,
    volatile int32_t* cancelFlag,
    std::wstring& errorMsg)
{
    if (isCancelled(cancelFlag)) {
        errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
        return false;
    }

    const uint32_t nttLenU32 = FIRFilterEngine::recommendedNTTLength(tapNum, origFrames);
    if (nttLenU32 == 0) {
        errorMsg = toe_l10n::tr(L"Failed to calculate NTT filter length", L"NTTフィルタ長の計算に失敗しました");
        return false;
    }

    const int d = (tapNum - 1) / 2;
    const uint32_t dDiv8 = static_cast<uint32_t>(d / 8);
    const uint32_t strideJ = static_cast<uint32_t>((tapNum - 2) / 8 + 1);
    const size_t nttLen = static_cast<size_t>(nttLenU32);

    std::vector<uint32_t> twFwdMont(4 * nttLen, 0);
    std::vector<uint32_t> twInvMont(4 * nttLen, 0);
    if (!fillNTTTwiddles(nttLenU32, twFwdMont.data(), twInvMont.data(), cancelFlag)) {
        errorMsg = isCancelled(cancelFlag)
            ? toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました")
            : toe_l10n::tr(L"Failed to generate NTT twiddle factors", L"NTT回転因子の生成に失敗しました");
        return false;
    }

    // Convert Montgomery-form twiddles to standard form + Shoup precomputed quotients
    outData.twFwdStd.resize(4 * nttLen);
    outData.twFwdShoup.resize(4 * nttLen);
    outData.twInvStd.resize(4 * nttLen);
    outData.twInvShoup.resize(4 * nttLen);
    {
        std::vector<std::thread> threads;
        threads.reserve(4);
        for (int m = 0; m < 4; ++m) {
            threads.emplace_back([&, m]() {
                const uint32_t p = kNttPrimes[m];
                const uint32_t pni = kNttPNegInv[m];
                const size_t off = static_cast<size_t>(m) * nttLen;
                for (size_t i = 0; i < nttLen; ++i) {
                    const uint32_t wf = montMulScalar(twFwdMont[off + i], 1u, p, pni);
                    const uint32_t wi = montMulScalar(twInvMont[off + i], 1u, p, pni);
                    outData.twFwdStd[off + i] = wf;
                    outData.twFwdShoup[off + i] = shoupPrecomp(wf, p);
                    outData.twInvStd[off + i] = wi;
                    outData.twInvShoup[off + i] = shoupPrecomp(wi, p);
                }
            });
        }
        for (auto& th : threads) th.join();
    }

    if (isCancelled(cancelFlag)) {
        errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
        return false;
    }

    // Generate 4-prime time-domain filter residues (pre-scaled by L^{-1} * 2^32 mod p)
    outData.filterStd.assign(7 * 4 * nttLen, 0);
    if (!createFilterCoeffNTT(tapNum, windowType, nttLenU32, outData.filterStd.data(), cancelFlag)) {
        errorMsg = isCancelled(cancelFlag)
            ? toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました")
            : toe_l10n::tr(L"Failed to generate NTT filter coefficients", L"NTTフィルタ係数の生成に失敗しました");
        return false;
    }

    if (isCancelled(cancelFlag)) {
        errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
        return false;
    }

    // Run forward NTT on all 28 rows and remove the 2^32 Montgomery factor, then precompute Shoup table
    outData.filterShoup.resize(7 * 4 * nttLen);
    std::atomic<size_t> nextRow{ 0 };
    const uint32_t workers = std::min<uint32_t>(threadCount_, 28u);
    auto runRowTask = [&]() {
        while (true) {
            if (isCancelled(cancelFlag)) return;
            size_t row = nextRow.fetch_add(1, std::memory_order_relaxed);
            if (row >= 28) break;

            const size_t m = row & 3u;
            const uint32_t p = kNttPrimes[m];
            const uint32_t pni = kNttPNegInv[m];
            uint32_t* rowPtr = outData.filterStd.data() + row * nttLen;
            uint32_t* shoupPtr = outData.filterShoup.data() + row * nttLen;
            const uint32_t* twStd = outData.twFwdStd.data() + m * nttLen;
            const uint32_t* twShoup = outData.twFwdShoup.data() + m * nttLen;

            if (useAvx2_) {
                cpu_ntt::forwardNttAvx2(rowPtr, twStd, twShoup, nttLen, p);
            } else {
                forwardNttScalar(rowPtr, twStd, twShoup, nttLen, p);
            }

            // Convert from (H * L^{-1} * 2^32) mod p to (H * L^{-1}) mod p and fill Shoup quotients
            for (size_t i = 0; i < nttLen; ++i) {
                const uint32_t h = montMulScalar(rowPtr[i], 1u, p, pni);
                rowPtr[i] = h;
                shoupPtr[i] = shoupPrecomp(h, p);
            }
        }
    };

    if (workers <= 1) {
        runRowTask();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (uint32_t t = 0; t < workers; ++t) {
            threads.emplace_back(runRowTask);
        }
        for (auto& th : threads) th.join();
    }

    if (isCancelled(cancelFlag)) {
        errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
        return false;
    }

    outData.nttLen = nttLenU32;
    outData.strideJ = strideJ;
    outData.dDiv8 = dDiv8;
    outData.windowType = windowType;
    return true;
}

bool FIRFilterCpuNTT::applyFilterNTT(
    const std::vector<int32_t>& input,
    const NTTFilterDataCpu& nttData,
    bool isFloatOutput,
    std::vector<int32_t>& out,
    const std::function<void(double)>& onProgress,
    volatile int32_t* cancelFlag,
    std::wstring& errorMsg)
{
    const size_t origFrames = input.size();
    if (origFrames == 0) {
        errorMsg = toe_l10n::tr(L"Input audio data is empty", L"入力データが空です");
        return false;
    }

    const size_t L = static_cast<size_t>(nttData.nttLen);
    const size_t M = static_cast<size_t>(nttData.strideJ);
    const size_t B = L - M;
    const size_t outputSize = origFrames * 8;
    const size_t totalBlocks = (origFrames + B - 1) / B;

    out.resize(outputSize);

    auto doForwardNtt = [&](uint32_t* buf, size_t m) {
        const uint32_t p = kNttPrimes[m];
        const uint32_t* twStd = nttData.twFwdStd.data() + m * L;
        const uint32_t* twShoup = nttData.twFwdShoup.data() + m * L;
        if (useAvx2_) {
            cpu_ntt::forwardNttAvx2(buf, twStd, twShoup, L, p);
        } else {
            forwardNttScalar(buf, twStd, twShoup, L, p);
        }
    };

    auto doInverseNtt = [&](uint32_t* buf, size_t m) {
        const uint32_t p = kNttPrimes[m];
        const uint32_t* twStd = nttData.twInvStd.data() + m * L;
        const uint32_t* twShoup = nttData.twInvShoup.data() + m * L;
        if (useAvx2_) {
            cpu_ntt::inverseNttAvx2(buf, twStd, twShoup, L, p);
        } else {
            inverseNttScalar(buf, twStd, twShoup, L, p);
        }
    };

    auto doPointwiseMul = [&](const uint32_t* inRow, size_t ph, size_t m, uint32_t* outRow) {
        const uint32_t p = kNttPrimes[m];
        const size_t fOff = (ph * 4 + m) * L;
        const uint32_t* fStd = nttData.filterStd.data() + fOff;
        const uint32_t* fShoup = nttData.filterShoup.data() + fOff;
        if (useAvx2_) {
            cpu_ntt::pointwiseMulAvx2(inRow, fStd, fShoup, outRow, L, p);
        } else {
            pointwiseMulScalar(inRow, fStd, fShoup, outRow, L, p);
        }
    };

    // Cap scratch memory at ~2 GB total even on very high core-count CPUs with 2^20 NTT
    const size_t scratchBytesPerWorker = 8 * L * sizeof(uint32_t);
    const uint32_t memCapThreads = static_cast<uint32_t>(std::max<size_t>(1, (2ULL << 30) / std::max<size_t>(1, scratchBytesPerWorker)));
    const uint32_t maxWorkers = std::min<uint32_t>(threadCount_, memCapThreads);

    std::mutex progressMutex;

    if (totalBlocks >= maxWorkers || maxWorkers <= 1) {
        // Block-parallel path: each worker thread owns a compact L2-friendly scratch buffer (inBuf[4*L] + workBuf[4*L])
        const uint32_t workers = static_cast<uint32_t>(std::min<size_t>(maxWorkers, totalBlocks));
        std::atomic<size_t> nextBlock{ 0 };
        std::atomic<size_t> completedBlocks{ 0 };

        auto workerFn = [&]() {
            std::vector<uint32_t> inBuf(4 * L);
            std::vector<uint32_t> workBuf(4 * L);

            while (true) {
                if (isCancelled(cancelFlag)) return;
                const size_t blk = nextBlock.fetch_add(1, std::memory_order_relaxed);
                if (blk >= totalBlocks) break;

                const size_t startFrame = blk * B;
                const size_t validCount = std::min<size_t>(B, origFrames - startFrame);
                int32_t* outBase = out.data() + startFrame * 8;

                // 1. Load Overlap-Save input across 4 primes
                loadInputBlock(
                    input.data(), origFrames, startFrame, nttData.strideJ, nttData.dDiv8, L,
                    inBuf.data(), inBuf.data() + L, inBuf.data() + 2 * L, inBuf.data() + 3 * L);

                // 2. Forward NTT of input (4 primes)
                for (size_t m = 0; m < 4; ++m) {
                    if (isCancelled(cancelFlag)) return;
                    doForwardNtt(inBuf.data() + m * L, m);
                }

                // 3. Phase 0 direct pass-through
                writePhase0(input.data(), startFrame, validCount, outBase, isFloatOutput);

                // 4. Phases 1..7: pointwise mul + inverse NTT (4 primes) + Garner CRT finalize
                for (size_t ph = 0; ph < 7; ++ph) {
                    if (isCancelled(cancelFlag)) return;
                    for (size_t m = 0; m < 4; ++m) {
                        uint32_t* wRow = workBuf.data() + m * L;
                        doPointwiseMul(inBuf.data() + m * L, ph, m, wRow);
                        doInverseNtt(wRow, m);
                    }
                    crtFinalizePhase(
                        workBuf.data() + M,
                        workBuf.data() + L + M,
                        workBuf.data() + 2 * L + M,
                        workBuf.data() + 3 * L + M,
                        outBase,
                        static_cast<uint32_t>(ph + 1),
                        validCount,
                        isFloatOutput);
                }

                const size_t done = completedBlocks.fetch_add(1, std::memory_order_relaxed) + 1;
                if (onProgress) {
                    std::lock_guard<std::mutex> lock(progressMutex);
                    const double prog = std::min(1.0, static_cast<double>(done * B) / static_cast<double>(origFrames));
                    onProgress(prog);
                }
            }
        };

        if (workers <= 1) {
            workerFn();
        } else {
            std::vector<std::thread> threads;
            threads.reserve(workers);
            for (uint32_t t = 0; t < workers; ++t) {
                threads.emplace_back(workerFn);
            }
            for (auto& th : threads) th.join();
        }
    } else {
        // Intra-block parallel path for short inputs or huge tap counts where totalBlocks < maxWorkers
        std::vector<uint32_t> inBuf(4 * L);
        const uint32_t phaseWorkers = std::min<uint32_t>(maxWorkers, 7u);
        std::atomic<size_t> completedPhases{ 0 };
        const size_t totalPhases = totalBlocks * 7;

        for (size_t blk = 0; blk < totalBlocks; ++blk) {
            if (isCancelled(cancelFlag)) break;

            const size_t startFrame = blk * B;
            const size_t validCount = std::min<size_t>(B, origFrames - startFrame);
            int32_t* outBase = out.data() + startFrame * 8;

            loadInputBlock(
                input.data(), origFrames, startFrame, nttData.strideJ, nttData.dDiv8, L,
                inBuf.data(), inBuf.data() + L, inBuf.data() + 2 * L, inBuf.data() + 3 * L);

            // Parallelize 4 forward NTTs
            {
                std::vector<std::thread> fwdThreads;
                fwdThreads.reserve(4);
                for (size_t m = 0; m < 4; ++m) {
                    fwdThreads.emplace_back([&, m]() {
                        if (!isCancelled(cancelFlag)) {
                            doForwardNtt(inBuf.data() + m * L, m);
                        }
                    });
                }
                for (auto& th : fwdThreads) th.join();
            }
            if (isCancelled(cancelFlag)) break;

            writePhase0(input.data(), startFrame, validCount, outBase, isFloatOutput);

            // Parallelize 7 phases
            std::atomic<size_t> nextPhase{ 0 };
            std::vector<std::thread> phThreads;
            phThreads.reserve(phaseWorkers);
            for (uint32_t w = 0; w < phaseWorkers; ++w) {
                phThreads.emplace_back([&]() {
                    std::vector<uint32_t> workBuf(4 * L);
                    while (true) {
                        if (isCancelled(cancelFlag)) return;
                        const size_t ph = nextPhase.fetch_add(1, std::memory_order_relaxed);
                        if (ph >= 7) break;

                        for (size_t m = 0; m < 4; ++m) {
                            if (isCancelled(cancelFlag)) return;
                            uint32_t* wRow = workBuf.data() + m * L;
                            doPointwiseMul(inBuf.data() + m * L, ph, m, wRow);
                            doInverseNtt(wRow, m);
                        }
                        crtFinalizePhase(
                            workBuf.data() + M,
                            workBuf.data() + L + M,
                            workBuf.data() + 2 * L + M,
                            workBuf.data() + 3 * L + M,
                            outBase,
                            static_cast<uint32_t>(ph + 1),
                            validCount,
                            isFloatOutput);

                        const size_t doneP = completedPhases.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (onProgress) {
                            std::lock_guard<std::mutex> lock(progressMutex);
                            onProgress(static_cast<double>(doneP) / static_cast<double>(totalPhases));
                        }
                    }
                });
            }
            for (auto& th : phThreads) th.join();
        }
    }

    if (isCancelled(cancelFlag)) {
        errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
        return false;
    }

    if (onProgress) {
        onProgress(1.0);
    }
    return true;
}
