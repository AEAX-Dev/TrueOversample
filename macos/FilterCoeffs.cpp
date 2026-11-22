//
//  FilterCoeffs.cpp
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#include "FilterCoeffs.h"
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
#define TTMATH_NOASM
#include <ttmath/ttmath.h>

void cancelFlagSet(uint8_t* flag, bool value)
{
    if (flag != nullptr)
    {
        __atomic_store_n(flag, value ? 1 : 0, __ATOMIC_RELEASE);
    }
}

bool cancelFlagLoad(const uint8_t* flag)
{
    return (flag != nullptr) && (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != 0);
}

static inline bool isCancelledRelaxed(const uint8_t* flag)
{
    return (flag != nullptr) && (__atomic_load_n(flag, __ATOMIC_RELAXED) != 0);
}

// Helper to execute a range [start, end) in parallel across threads (returns false if cancelled)
template <typename Fn>
static bool parallelFor(int start, int end, const uint8_t* cancelFlag, Fn fn)
{
    int count = end - start;
    if (count <= 0) return !cancelFlagLoad(cancelFlag);

    unsigned int hw = std::thread::hardware_concurrency();
    int numThreads = (count < 4096 || hw <= 1) ? 1 : static_cast<int>(std::min<unsigned int>(hw, static_cast<unsigned int>(count / 2048)));
    if (numThreads <= 1)
    {
        for (int i = start; i < end; ++i)
        {
            if (isCancelledRelaxed(cancelFlag)) return false;
            fn(i);
        }
        return !cancelFlagLoad(cancelFlag);
    }

    std::vector<std::thread> threads;
    threads.reserve(numThreads);
    for (int tid = 0; tid < numThreads; ++tid)
    {
        int tStart = start + static_cast<int>((static_cast<long long>(count) * tid) / numThreads);
        int tEnd   = start + static_cast<int>((static_cast<long long>(count) * (tid + 1)) / numThreads);
        threads.emplace_back([&, tStart, tEnd]() {
            for (int i = tStart; i < tEnd; ++i)
            {
                if (isCancelledRelaxed(cancelFlag)) return;
                fn(i);
            }
        });
    }
    for (auto& th : threads) th.join();
    return !cancelFlagLoad(cancelFlag);
}

namespace {

typedef ttmath::Big<1, 5> MyBig;

constexpr int kMaxBesselTerms = 128;

// Immutable context for evaluating window functions (Hann / Kaiser beta=15.0, beta=22.0) at 320-bit precision
struct WindowContext {
    int32_t type = FilterWindowHann;
    int center = 0;

    // For Hann window
    MyBig half;
    MyBig theta;

    // For Kaiser window: I0(beta * sqrt(1 - (i/center)^2)) / I0(beta)
    // Uses z = (beta^2 / 4) * (center^2 - i^2) / center^2 to expand I0 as a power series without square roots
    MyBig zScale;
    MyBig invI0Beta;
    MyBig invKSq[kMaxBesselTerms];

    WindowContext(int tapNum, int32_t windowType, const MyBig& piq)
        : type(windowType), center((tapNum - 1) / 2), half("0.5")
    {
        if (center <= 0) return;

        if (windowType == FilterWindowKaiser15 || windowType == FilterWindowKaiser22)
        {
            const int betaInt = (windowType == FilterWindowKaiser22) ? 22 : 15;
            invKSq[0] = MyBig(1);
            for (int k = 1; k < kMaxBesselTerms; ++k)
            {
                invKSq[k] = MyBig(1) / MyBig(static_cast<int64_t>(k) * static_cast<int64_t>(k));
            }
            const MyBig betaSqOver4 = MyBig(betaInt * betaInt) / MyBig(4);
            const int64_t centerSq = static_cast<int64_t>(center) * static_cast<int64_t>(center);
            zScale = betaSqOver4 / MyBig(centerSq);
            invI0Beta = MyBig(1) / besselI0FromZ(betaSqOver4);
        }
        else
        {
            type = FilterWindowHann;
            theta = MyBig(2) * piq / MyBig(tapNum - 1);
        }
    }

    MyBig besselI0FromZ(const MyBig& z) const
    {
        MyBig sum(1);
        if (z.IsZero()) return sum;
        MyBig term(1);
        for (int k = 1; k < kMaxBesselTerms; ++k)
        {
            term *= z;
            term *= invKSq[k];
            if (term.IsZero()) break;
            MyBig prev = sum;
            sum += term;
            if (sum == prev) break;
        }
        return sum;
    }

    MyBig eval(int i) const
    {
        if (type == FilterWindowHann)
        {
            return half + half * Cos(theta * MyBig(i));
        }
        const int64_t diff = static_cast<int64_t>(center - i) * static_cast<int64_t>(center + i);
        const MyBig z = zScale * MyBig(diff);
        return besselI0FromZ(z) * invI0Beta;
    }
};

} // namespace

// Common implementation that directly computes windowed-sinc coefficients at 320-bit precision and stores them in dest
template <typename CoeffT, typename HiT>
static bool buildFilterCoeffs(int tapNum, int32_t windowType, long long scale, CoeffT* dest, const uint8_t* cancelFlag)
{
    if (tapNum <= 0) return true;
    if (cancelFlagLoad(cancelFlag)) return false;
    const int center = (tapNum - 1) / 2;

    MyBig piq;
    piq.SetPi();
    const MyBig scaleBig(scale);

    auto makeCoeff = [&](const MyBig& valBig) -> CoeffT {
        HiT hi = static_cast<HiT>(std::round(valBig.ToDouble()));
        float lo = static_cast<float>((valBig - MyBig(static_cast<int64_t>(hi))).ToDouble());
        CoeffT c{};
        c.hi = hi;
        c.lo = lo;
        return c;
    };

    // Center tap (i = 0): sinc(0) = 2 * (fs/2) / (8*fs) = 2 * 22050 / 352800 = 2 * 24000 / 384000 = 1/8, w(0) = 1
    dest[center] = makeCoeff((MyBig(1) / MyBig(8)) * scaleBig);
    if (center < 1) return true;

    const WindowContext winCtx(tapNum, windowType, piq);

    MyBig sinTable[16];
    for (int i = 0; i < 16; ++i)
    {
        sinTable[i] = Sin(piq * MyBig(i) / MyBig(8));
    }

    // 1 <= i < center: compute sinc * window * scale per tap and mirror symmetrically
    bool completed = parallelFor(1, center, cancelFlag, [&](int i) {
        if ((i & 7) == 0)
        {
            CoeffT zero = makeCoeff(MyBig(0));
            dest[center + i] = zero;
            dest[center - i] = zero;
            return;
        }
        MyBig sinc = sinTable[i & 15] / (piq * MyBig(i));
        MyBig w = winCtx.eval(i);
        CoeffT c = makeCoeff(sinc * w * scaleBig);
        dest[center + i] = c;
        dest[center - i] = c;
    });
    if (!completed) return false;

    // Edge taps (i = center): w(center) = 0 for Hann window, and sin(pi*center/8) = 0 when center is a multiple of 8
    CoeffT edge{};
    if (winCtx.type == FilterWindowHann || (center & 7) == 0)
    {
        edge = makeCoeff(MyBig(0));
    }
    else
    {
        MyBig sinc = sinTable[center & 15] / (piq * MyBig(center));
        edge = makeCoeff(sinc * winCtx.eval(center) * scaleBig);
    }
    dest[center + center] = edge;
    dest[0] = edge;
    return true;
}

bool createFilterCoeff(int tapNum, int32_t windowType, FilterCoeff* dest, const uint8_t* cancelFlag)
{
    return buildFilterCoeffs<FilterCoeff, int64_t>(tapNum, windowType, (1LL << 50), dest, cancelFlag);
}

bool createFilterCoeff(int tapNum, int32_t windowType, BalancedCoeff* dest, const uint8_t* cancelFlag)
{
    return buildFilterCoeffs<BalancedCoeff, int32_t>(tapNum, windowType, (1LL << 33), dest, cancelFlag);
}

namespace {

constexpr uint32_t kNTTPrimes[4] = {
    2130706433u, // 127 * 2^24 + 1
    2113929217u, //  63 * 2^25 + 1
    2088763393u, // 249 * 2^23 + 1
    2013265921u  //  15 * 2^27 + 1
};

constexpr uint32_t kNTTRoots[4] = { 3u, 5u, 5u, 31u };

inline uint64_t powMod64(uint64_t base, uint64_t exp, uint64_t mod)
{
    uint64_t res = 1;
    base %= mod;
    while (exp > 0)
    {
        if (exp & 1ULL) res = (res * base) % mod;
        base = (base * base) % mod;
        exp >>= 1;
    }
    return res;
}

} // namespace

bool createFilterCoeffNTT(int tapNum, int32_t windowType, uint32_t nttLen, uint32_t* destPacked, const uint8_t* cancelFlag)
{
    if (tapNum < 17 || ((tapNum - 1) % 16) != 0 || nttLen < 2048 || destPacked == nullptr) return false;
    if (cancelFlagLoad(cancelFlag)) return false;

    const int center = (tapNum - 1) / 2;
    const size_t len = static_cast<size_t>(nttLen);

    // 2^90 = 1237940039285380274899124224 (max signed convolution sum for 32-bit input < 2^121.05 < P/2 = 2^122.83)
    const MyBig scale90("1237940039285380274899124224");
    const MyBig two48("281474976710656");
    const MyBig half("0.5");

    MyBig piq;
    piq.SetPi();
    const WindowContext winCtx(tapNum, windowType, piq);

    MyBig sinTable[16];
    for (int i = 0; i < 16; ++i)
    {
        sinTable[i] = Sin(piq * MyBig(i) / MyBig(8));
    }

    // Pre-absorb inverse NTT scaling (L^{-1}) and Montgomery constant (2^32) into the filter coefficients
    uint64_t preScale[4];
    for (int m = 0; m < 4; ++m)
    {
        uint64_t p = kNTTPrimes[m];
        uint64_t invL = powMod64(len, p - 2, p);
        uint64_t rMod = (1ULL << 32) % p;
        preScale[m] = (invL * rMod) % p;
    }

    // 1 <= i < center: compute phases 1..7 at 320-bit precision and store symmetrically as residues mod the 4 primes
    return parallelFor(1, center, cancelFlag, [&](int i) {
        const int pPos = i & 7;
        if (pPos == 0) return; // sin(pi * i / 8) == 0

        const int pNeg = 8 - pPos;
        const size_t jPos = static_cast<size_t>((center + i) >> 3);
        const size_t jNeg = static_cast<size_t>((center - i) >> 3);

        MyBig val = (sinTable[i & 15] / (piq * MyBig(i))) * winCtx.eval(i) * scale90;
        const bool neg = val.IsSign();
        val.Abs();
        val += half;
        val.SkipFraction();

        MyBig q1 = val / two48;
        q1.SkipFraction();
        const uint64_t c0 = static_cast<uint64_t>((val - q1 * two48).ToDouble());

        MyBig c2Big = q1 / two48;
        c2Big.SkipFraction();
        const uint64_t c2 = static_cast<uint64_t>(c2Big.ToDouble());
        const uint64_t c1 = static_cast<uint64_t>((q1 - c2Big * two48).ToDouble());

        const unsigned __int128 mag = (static_cast<unsigned __int128>(c2) << 96)
                                    | (static_cast<unsigned __int128>(c1) << 48)
                                    | static_cast<unsigned __int128>(c0);

        for (int m = 0; m < 4; ++m)
        {
            const uint64_t p = kNTTPrimes[m];
            uint64_t r = static_cast<uint64_t>(mag % p);
            if (neg && r != 0) r = p - r;
            const uint32_t scaled = static_cast<uint32_t>((r * preScale[m]) % p);

            destPacked[(static_cast<size_t>((pPos - 1) * 4 + m) * len) + jPos] = scaled;
            destPacked[(static_cast<size_t>((pNeg - 1) * 4 + m) * len) + jNeg] = scaled;
        }
    });
}

bool fillNTTTwiddles(uint32_t nttLen, uint32_t* twFwd, uint32_t* twInv, const uint8_t* cancelFlag)
{
    if (nttLen < 2 || (nttLen & (nttLen - 1)) != 0 || twFwd == nullptr || twInv == nullptr) return false;
    if (cancelFlagLoad(cancelFlag)) return false;
    const size_t len = static_cast<size_t>(nttLen);

    std::vector<std::thread> threads;
    threads.reserve(4);
    for (int m = 0; m < 4; ++m)
    {
        threads.emplace_back([&, m]() {
            const uint64_t p = kNTTPrimes[m];
            const uint64_t g = kNTTRoots[m];
            const uint64_t wL = powMod64(g, (p - 1) / len, p);
            const uint64_t wLInv = powMod64(wL, p - 2, p);
            const uint64_t rMod = (1ULL << 32) % p;

            uint32_t* fwd = twFwd + static_cast<size_t>(m) * len;
            uint32_t* inv = twInv + static_cast<size_t>(m) * len;
            fwd[0] = 0;
            inv[0] = 0;

            for (size_t half = 1; half < len; half <<= 1)
            {
                if (isCancelledRelaxed(cancelFlag)) return;
                const uint64_t step = len / (2 * half);
                const uint64_t w = powMod64(wL, step, p);
                const uint64_t wi = powMod64(wLInv, step, p);
                uint64_t cur = rMod;
                uint64_t curi = rMod;
                for (size_t j = 0; j < half; ++j)
                {
                    if ((j & 4095) == 0 && isCancelledRelaxed(cancelFlag)) return;
                    fwd[half + j] = static_cast<uint32_t>(cur);
                    inv[half + j] = static_cast<uint32_t>(curi);
                    cur = (cur * w) % p;
                    curi = (curi * wi) % p;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    return !cancelFlagLoad(cancelFlag);
}
