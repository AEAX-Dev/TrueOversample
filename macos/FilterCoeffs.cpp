//
//  FilterCoeffs.cpp
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

// Quad-Double arithmetic relies on IEEE 754 exact rounding (Knuth's 2Sum and FMA).
// Reject fast-math flags at compile time so error terms cannot be optimized away.
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "FilterCoeffs.cpp requires strict IEEE 754 floating-point semantics (disable -ffast-math / /fp:fast)."
#endif

#pragma STDC FP_CONTRACT OFF
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#elif defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

#include "FilterCoeffs.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

// =============================================================================
// Cancellation Flag & Parallel Execution Helpers
// =============================================================================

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

// Execute a range [start, end) in parallel across worker threads (returns false if cancelled)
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

// =============================================================================
// Self-Contained Quad-Double Arithmetic (~212-bit / ~63-digit precision)
//
// A QD value represents the unevaluated sum (x[0] + x[1] + x[2] + x[3]) of four
// non-overlapping IEEE 754 binary64 numbers ordered by decreasing magnitude:
//   |x[0]| >= |x[1]| >= |x[2]| >= |x[3]|,  with |x[k+1]| <= 0.5 * ulp(x[k]).
//
// Even the highest-precision output (NTT mode: 2^90 fixed-point integer
// rounding, max magnitude ~2^87) leaves > 120 guard bits of headroom.
// =============================================================================

struct DoublePair {
    double hi; // rounded result
    double lo; // exact rounding error (hi + lo == exact mathematical result)
};

struct DoubleTriple {
    double hi;  // dominant component
    double mid; // first-order rounding error
    double lo;  // second-order rounding error (hi + mid + lo == exact sum)
};

// Knuth's 2Sum: computes (a + b) as an exact sum (hi + lo) with no ordering requirement on |a|, |b|.
static inline DoublePair twoSum(double a, double b)
{
    const double sum = a + b;
    const double bApprox = sum - a;
    const double err = (a - (sum - bApprox)) + (b - bApprox);
    return { sum, err };
}

// Exact product via hardware FMA: computes (a * b) as an exact sum (hi + lo).
static inline DoublePair twoProd(double a, double b)
{
    const double prod = a * b;
    const double err = std::fma(a, b, -prod);
    return { prod, err };
}

// Exact sum of three doubles: returns (hi, mid, lo) such that hi + mid + lo == a + b + c.
static inline DoubleTriple threeSum(double a, double b, double c)
{
    const DoublePair ab  = twoSum(a, b);
    const DoublePair top = twoSum(c, ab.hi);
    const DoublePair rem = twoSum(ab.lo, top.lo);
    return { top.hi, rem.hi, rem.lo };
}

struct QD {
    double x[4];

    constexpr QD() : x{ 0.0, 0.0, 0.0, 0.0 } {}
    constexpr explicit QD(double a) : x{ a, 0.0, 0.0, 0.0 } {}
    constexpr QD(double a0, double a1, double a2, double a3) : x{ a0, a1, a2, a3 } {}

    // Convert any 64-bit signed integer exactly (splitting into two 32-bit parts, each exact in double).
    static inline QD fromInt64(int64_t v)
    {
        const uint32_t lo = static_cast<uint32_t>(v);
        const int64_t  hi = (v - static_cast<int64_t>(lo)) >> 32;
        const double   hiDouble = std::ldexp(static_cast<double>(hi), 32);
        const double   loDouble = static_cast<double>(lo);
        const DoublePair sum = twoSum(hiDouble, loDouble);
        return QD(sum.hi, sum.lo, 0.0, 0.0);
    }

    inline double toDouble() const { return x[0]; }
    inline bool isNegative() const { return x[0] < 0.0; }

    inline QD operator-() const { return QD(-x[0], -x[1], -x[2], -x[3]); }
    inline QD abs() const { return isNegative() ? -(*this) : *this; }
};

// Re-normalize up to 5 roughly ordered double components into a canonical 4-component QD.
// Pass 1 (bottom-up): sweeps carries upward so work[0] holds the dominant value.
// Pass 2 (top-down):  condenses non-zero remainders into 4 non-overlapping limbs.
static inline QD renormalize(const double terms[], int count)
{
    double work[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    for (int i = 0; i < count; ++i)
    {
        work[i] = terms[i];
    }

    // Pass 1: bottom-up carry propagation
    double carry = work[count - 1];
    for (int i = count - 2; i >= 0; --i)
    {
        const DoublePair s = twoSum(work[i], carry);
        carry = s.hi;
        work[i + 1] = s.lo;
    }
    work[0] = carry;

    // Pass 2: top-down condensation into 4 non-overlapping limbs
    double out[4] = { 0.0, 0.0, 0.0, 0.0 };
    double acc = work[0];
    int outIdx = 0;
    for (int i = 1; i < count; ++i)
    {
        const DoublePair s = twoSum(acc, work[i]);
        if (s.lo != 0.0)
        {
            out[outIdx++] = s.hi;
            if (outIdx == 4)
            {
                return QD(out[0], out[1], out[2], out[3]);
            }
            acc = s.lo;
        }
        else
        {
            acc = s.hi;
        }
    }
    out[outIdx] = acc;
    return QD(out[0], out[1], out[2], out[3]);
}

// Exact multiplication by 2^exp (shifts the binary exponent of every limb without rounding).
static inline QD scalePow2(const QD& a, int exp)
{
    return QD(std::ldexp(a.x[0], exp),
              std::ldexp(a.x[1], exp),
              std::ldexp(a.x[2], exp),
              std::ldexp(a.x[3], exp));
}

// Hida-Li-Bailey Quad-Double addition (~209-bit accuracy):
// Adds corresponding limbs (orders 0..3) and cascades rounding errors downward by limb order.
static inline QD operator+(const QD& a, const QD& b)
{
    const DoublePair sum0 = twoSum(a.x[0], b.x[0]); // order 0 + carry to order 1
    const DoublePair sum1 = twoSum(a.x[1], b.x[1]); // order 1 + carry to order 2
    const DoublePair sum2 = twoSum(a.x[2], b.x[2]); // order 2 + carry to order 3
    const DoublePair sum3 = twoSum(a.x[3], b.x[3]); // order 3 + carry to order 4

    const DoublePair   ord1 = twoSum(sum1.hi, sum0.lo);
    const DoubleTriple ord2 = threeSum(sum2.hi, ord1.lo, sum1.lo);
    const DoubleTriple ord3 = threeSum(sum3.hi, ord2.mid, sum2.lo);
    const double       ord4 = ord3.mid + ord2.lo + sum3.lo;

    const double limbs[5] = { sum0.hi, ord1.hi, ord2.hi, ord3.hi, ord4 };
    return renormalize(limbs, 5);
}

static inline QD operator-(const QD& a, const QD& b)
{
    return a + (-b);
}

// Hida-Li-Bailey Quad-Double multiplication (~209-bit accuracy):
// Computes all cross-products a.x[i] * b.x[j] with (i + j <= 3) grouped by limb order.
static inline QD operator*(const QD& a, const QD& b)
{
    // Order 0 (i + j == 0) + carry to order 1
    const DoublePair p00 = twoProd(a.x[0], b.x[0]);

    // Order 1 (i + j == 1) + carries to order 2
    const DoublePair p01 = twoProd(a.x[0], b.x[1]);
    const DoublePair p10 = twoProd(a.x[1], b.x[0]);

    // Order 2 (i + j == 2) + carries to order 3
    const DoublePair p02 = twoProd(a.x[0], b.x[2]);
    const DoublePair p11 = twoProd(a.x[1], b.x[1]);
    const DoublePair p20 = twoProd(a.x[2], b.x[0]);

    // Order 3 (i + j == 3): their own rounding errors lie at order 4 (~2^-212), below QD precision
    const double pOrder3 = a.x[0] * b.x[3]
                         + a.x[1] * b.x[2]
                         + a.x[2] * b.x[1]
                         + a.x[3] * b.x[0];

    // Accumulate order 1 -> yields order 1 result + carries into orders 2 and 3
    const DoubleTriple ord1 = threeSum(p01.hi, p10.hi, p00.lo);

    // Accumulate order 2 in two groups, then combine -> yields order 2 result + carries into order 3
    const DoubleTriple ord2a = threeSum(ord1.mid, p01.lo, p10.lo);
    const DoubleTriple ord2b = threeSum(p02.hi, p11.hi, p20.hi);
    const DoublePair   ord2  = twoSum(ord2a.hi, ord2b.hi);

    // Collect all order 3 terms
    const double ord3 = ord2.lo
                      + ord1.lo + ord2a.mid + ord2b.mid
                      + p02.lo + p11.lo + p20.lo
                      + pOrder3;

    const double limbs[4] = { p00.hi, ord1.hi, ord2.hi, ord3 };
    return renormalize(limbs, 4);
}

static inline QD operator*(const QD& a, double b)
{
    return a * QD(b);
}

// Quad-Double long division: extracts 5 quotient digits (~53 bits per step -> ~265 bits before renormalization).
static inline QD operator/(const QD& a, const QD& b)
{
    double quotient[5];
    QD remainder = a;
    for (int step = 0; step < 5; ++step)
    {
        quotient[step] = remainder.x[0] / b.x[0];
        if (step < 4)
        {
            remainder = remainder - b * quotient[step];
        }
    }
    return renormalize(quotient, 5);
}

static inline QD operator/(const QD& a, double b)
{
    return a / QD(b);
}

// =============================================================================
// Exact Integer Conversion Helpers (QD -> int64_t / unsigned __int128)
// =============================================================================

// Convert an exact integer double t (|t| < 2^120) to signed __int128 without UB.
// Splits |t| into 48-bit chunks (< 2^53) so every double -> uint64_t conversion is exact.
static inline __int128 doubleExactIntToInt128(double t)
{
    const bool neg = (t < 0.0);
    const double absVal = std::fabs(t);
    constexpr double kTwo48    = 281474976710656.0; // 2^48 (exact power of 2)
    constexpr double kInvTwo48 = 1.0 / kTwo48;      // 2^-48 (exact power of 2)

    const double hiChunk  = std::floor(absVal * kInvTwo48);
    const double chunk0   = absVal - hiChunk * kTwo48; // bits [0..47]
    const double chunk2   = std::floor(hiChunk * kInvTwo48); // bits [96..119]
    const double chunk1   = hiChunk - chunk2 * kTwo48; // bits [48..95]

    const unsigned __int128 mag = (static_cast<unsigned __int128>(static_cast<uint64_t>(chunk2)) << 96)
                                | (static_cast<unsigned __int128>(static_cast<uint64_t>(chunk1)) << 48)
                                | static_cast<unsigned __int128>(static_cast<uint64_t>(chunk0));
    return neg ? -static_cast<__int128>(mag) : static_cast<__int128>(mag);
}

// Compute exact floor(v) as unsigned __int128 for 0 <= v < 2^96.
// Repeatedly peels off the leading integer part, then corrects by +/-1 if lower
// limbs (which may be negative in a QD expansion) cross an integer boundary.
static inline unsigned __int128 floorToUInt128(const QD& v)
{
    __int128 acc = 0;
    QD rem = v;
    for (int step = 0; step < 3; ++step)
    {
        const double intPart = std::trunc(rem.x[0]);
        if (intPart == 0.0) break;
        acc += doubleExactIntToInt128(intPart);
        rem = rem - QD(intPart);
    }

    const QD one(1.0);
    while (!(rem - one).isNegative())
    {
        acc += 1;
        rem = rem - one;
    }
    while (rem.isNegative())
    {
        acc -= 1;
        rem = rem + one;
    }
    return static_cast<unsigned __int128>(acc);
}

// Round QD directly to nearest int64_t (ties away from zero), avoiding double-rounding via toDouble().
static inline int64_t roundToInt64(const QD& v)
{
    const bool neg = v.isNegative();
    const unsigned __int128 mag = floorToUInt128(v.abs() + QD(0.5));
    return neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
}

// =============================================================================
// High-Precision Mathematical Constants (~217-221 bit accuracy)
//
// Each constant is stored as 4 exact C++17 hexadecimal binary64 literals whose
// sum matches the true mathematical value to > 216 bits (> 65 decimal digits).
// =============================================================================

// pi = 3.1415926535897932384626433832795028841971693993751058209749445923...
constexpr QD kPi(
    0x1.921fb54442d18p+1,
    0x1.1a62633145c07p-53,
    -0x1.f1976b7ed8fbcp-109,
    0x1.4cf98e804177dp-163);

// sin(pi/8) = sqrt(2 - sqrt(2)) / 2 = 0.3826834323650897717284599840303988667613445624856270414338006356...
constexpr QD kSinPi8(
    0x1.87de2a6aea963p-2,
    -0x1.72cedd3d5a610p-57,
    -0x1.11e4420e0a4b5p-112,
    -0x1.30876cf170faap-166);

// sin(pi/4) = sqrt(2) / 2 = 0.7071067811865475244008443621048490392848359376884740365883398690...
constexpr QD kSinPi4(
    0x1.6a09e667f3bcdp-1,
    -0x1.bdd3413b26456p-55,
    0x1.57d3e3adec175p-109,
    0x1.2775099da2f59p-165);

// sin(3*pi/8) = sqrt(2 + sqrt(2)) / 2 = 0.9238795325112867561281831893967882868224166258636424861150977313...
constexpr QD kSin3Pi8(
    0x1.d906bcf328d46p-1,
    0x1.457e610231ac2p-56,
    -0x1.4f3f87abe1619p-111,
    -0x1.e4a2c9448ed08p-165);

// Precompute sin(pi * k / 8) / pi for k = 0..15 so each tap computes sinc(i) = table[i & 15] / i.
static inline void buildSinOverPiTable(QD table[16])
{
    const QD sinTable[16] = {
        QD(0.0),    kSinPi8,  kSinPi4,  kSin3Pi8,
        QD(1.0),    kSin3Pi8, kSinPi4,  kSinPi8,
        QD(0.0),   -kSinPi8, -kSinPi4, -kSin3Pi8,
        QD(-1.0),  -kSin3Pi8,-kSinPi4, -kSinPi8
    };
    const QD invPi = QD(1.0) / kPi;
    for (int i = 0; i < 16; ++i)
    {
        table[i] = sinTable[i] * invPi;
    }
}

// =============================================================================
// Window Function Evaluation (Hann / Kaiser beta = 15, 18, 22)
// =============================================================================

constexpr int    kMaxBesselTerms = 128;
constexpr int    kMaxTrigTerms   = 32;
constexpr double kSeriesRelTol   = 1e-66; // < 2^-219 (safely below ~212-bit QD precision)

// Immutable context for evaluating window functions at ~212-bit precision
struct WindowContext {
    int32_t type = FilterWindowHann;
    int center = 0;

    // For Hann window:
    //   0.5 + 0.5 * cos(pi * i / center)
    //     = cos^2(pi * i / (2 * center))                 for i <= center / 2
    //     = sin^2(pi * (center - i) / (2 * center))      for i >  center / 2
    // This avoids catastrophic cancellation near the edges and keeps Taylor inputs in [0, pi/4].
    QD halfTheta;                 // pi / (2 * center) == pi / (tapNum - 1)
    QD invCosDenom[kMaxTrigTerms]; // 1 / ((2k - 1) * (2k))
    QD invSinDenom[kMaxTrigTerms]; // 1 / ((2k) * (2k + 1))

    // For Kaiser window: I0(beta * sqrt(1 - (i/center)^2)) / I0(beta)
    // With z = (beta^2 / 4) * (center^2 - i^2) / center^2, I0(2*sqrt(z)) = sum_{k>=0} z^k / (k!)^2
    // requires no square root and has only positive terms (no cancellation).
    QD zScale;
    QD invI0Beta;
    QD invKSq[kMaxBesselTerms]; // 1 / k^2

    WindowContext(int tapNum, int32_t windowType)
        : type(windowType), center((tapNum - 1) / 2)
    {
        if (center <= 0) return;

        if (windowType == FilterWindowKaiser15 || windowType == FilterWindowKaiser18 || windowType == FilterWindowKaiser22)
        {
            const int betaInt = (windowType == FilterWindowKaiser22) ? 22
                              : (windowType == FilterWindowKaiser18) ? 18 : 15;
            invKSq[0] = QD(1.0);
            for (int k = 1; k < kMaxBesselTerms; ++k)
            {
                const int64_t kSq = static_cast<int64_t>(k) * static_cast<int64_t>(k);
                invKSq[k] = QD(1.0) / static_cast<double>(kSq);
            }
            const QD betaSqOver4(static_cast<double>(betaInt * betaInt) * 0.25);
            const int64_t centerSq = static_cast<int64_t>(center) * static_cast<int64_t>(center);
            zScale = betaSqOver4 / QD::fromInt64(centerSq);
            invI0Beta = QD(1.0) / besselI0FromZ(betaSqOver4);
        }
        else
        {
            type = FilterWindowHann;
            halfTheta = kPi / static_cast<double>(tapNum - 1);
            invCosDenom[0] = QD(1.0);
            invSinDenom[0] = QD(1.0);
            for (int k = 1; k < kMaxTrigTerms; ++k)
            {
                invCosDenom[k] = QD(1.0) / static_cast<double>((2 * k - 1) * (2 * k));
                invSinDenom[k] = QD(1.0) / static_cast<double>((2 * k) * (2 * k + 1));
            }
        }
    }

    // Taylor series for cos(x) on [0, pi/4]: sum_{k>=0} (-1)^k * x^(2k) / (2k)!
    QD cosSmall(const QD& x) const
    {
        QD sum(1.0);
        if (x.x[0] == 0.0) return sum;
        const QD x2 = x * x;
        QD term(1.0);
        for (int k = 1; k < kMaxTrigTerms; ++k)
        {
            term = -(term * x2) * invCosDenom[k];
            if (term.x[0] == 0.0) break;
            sum = sum + term;
            if (std::fabs(term.x[0]) <= std::fabs(sum.x[0]) * kSeriesRelTol) break;
        }
        return sum;
    }

    // Taylor series for sin(x) on [0, pi/4]: sum_{k>=0} (-1)^k * x^(2k+1) / (2k+1)!
    QD sinSmall(const QD& x) const
    {
        QD sum = x;
        if (x.x[0] == 0.0) return sum;
        const QD x2 = x * x;
        QD term = x;
        for (int k = 1; k < kMaxTrigTerms; ++k)
        {
            term = -(term * x2) * invSinDenom[k];
            if (term.x[0] == 0.0) break;
            sum = sum + term;
            if (std::fabs(term.x[0]) <= std::fabs(sum.x[0]) * kSeriesRelTol) break;
        }
        return sum;
    }

    // Power series for modified Bessel function I0(2*sqrt(z)) = sum_{k>=0} z^k / (k!)^2
    QD besselI0FromZ(const QD& z) const
    {
        QD sum(1.0);
        if (z.x[0] == 0.0) return sum;
        QD term(1.0);
        for (int k = 1; k < kMaxBesselTerms; ++k)
        {
            term = (term * z) * invKSq[k];
            if (term.x[0] == 0.0) break;
            sum = sum + term;
            if (std::fabs(term.x[0]) <= std::fabs(sum.x[0]) * kSeriesRelTol) break;
        }
        return sum;
    }

    QD eval(int i) const
    {
        if (type == FilterWindowHann)
        {
            if (2 * i <= center)
            {
                const QD c = cosSmall(halfTheta * static_cast<double>(i));
                return c * c;
            }
            const QD s = sinSmall(halfTheta * static_cast<double>(center - i));
            return s * s;
        }
        const int64_t diff = static_cast<int64_t>(center - i) * static_cast<int64_t>(center + i);
        const QD z = zScale * QD::fromInt64(diff);
        return besselI0FromZ(z) * invI0Beta;
    }
};

} // namespace

// =============================================================================
// Conventional Mode Coefficient Generation
// =============================================================================

// Compute windowed-sinc coefficients scaled by 2^scaleShift and split into (hi, lo)
template <typename CoeffT, typename HiT>
static bool buildFilterCoeffs(int tapNum, int32_t windowType, int scaleShift, CoeffT* dest, const uint8_t* cancelFlag)
{
    if (tapNum <= 0) return true;
    if (cancelFlagLoad(cancelFlag)) return false;
    const int center = (tapNum - 1) / 2;

    auto makeCoeff = [&](const QD& val) -> CoeffT {
        const HiT hi = static_cast<HiT>(roundToInt64(val));
        const float lo = static_cast<float>((val - QD::fromInt64(static_cast<int64_t>(hi))).toDouble());
        CoeffT c{};
        c.hi = hi;
        c.lo = lo;
        return c;
    };

    // Center tap (i = 0): sinc(0) = 2 * (fs/2) / (8*fs) = 1/8, w(0) = 1
    dest[center] = makeCoeff(scalePow2(QD(0.125), scaleShift));
    if (center < 1) return true;

    const WindowContext winCtx(tapNum, windowType);

    QD sinOverPiTable[16];
    buildSinOverPiTable(sinOverPiTable);

    // 1 <= i < center: compute sinc * window * 2^scaleShift per tap and mirror symmetrically
    bool completed = parallelFor(1, center, cancelFlag, [&](int i) {
        if ((i & 7) == 0)
        {
            const CoeffT zero = makeCoeff(QD(0.0));
            dest[center + i] = zero;
            dest[center - i] = zero;
            return;
        }
        const QD sinc = sinOverPiTable[i & 15] / static_cast<double>(i);
        const QD w = winCtx.eval(i);
        const CoeffT c = makeCoeff(scalePow2(sinc * w, scaleShift));
        dest[center + i] = c;
        dest[center - i] = c;
    });
    if (!completed) return false;

    // Edge taps (i = center): w(center) = 0 for Hann window, and sin(pi*center/8) = 0 when center is a multiple of 8
    CoeffT edge{};
    if (winCtx.type == FilterWindowHann || (center & 7) == 0)
    {
        edge = makeCoeff(QD(0.0));
    }
    else
    {
        const QD sinc = sinOverPiTable[center & 15] / static_cast<double>(center);
        edge = makeCoeff(scalePow2(sinc * winCtx.eval(center), scaleShift));
    }
    dest[center + center] = edge;
    dest[0] = edge;
    return true;
}

bool createFilterCoeff(int tapNum, int32_t windowType, FilterCoeff* dest, const uint8_t* cancelFlag)
{
    return buildFilterCoeffs<FilterCoeff, int64_t>(tapNum, windowType, 50, dest, cancelFlag);
}

// =============================================================================
// NTT Mode (4-Prime NTT / CRT) Coefficient & Twiddle Generation
// =============================================================================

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
    const QD half(0.5);

    const WindowContext winCtx(tapNum, windowType);

    QD sinOverPiTable[16];
    buildSinOverPiTable(sinOverPiTable);

    // Pre-absorb inverse NTT scaling (L^{-1}) and Montgomery constant (2^32) into the filter coefficients
    uint64_t preScale[4];
    for (int m = 0; m < 4; ++m)
    {
        uint64_t p = kNTTPrimes[m];
        uint64_t invL = powMod64(len, p - 2, p);
        uint64_t rMod = (1ULL << 32) % p;
        preScale[m] = (invL * rMod) % p;
    }

    // 1 <= i < center: compute phases 1..7 at ~212-bit precision and store symmetrically as residues mod the 4 primes
    // Scale 2^90 (max signed convolution sum for 32-bit input < 2^121.05 < P/2 = 2^122.83)
    return parallelFor(1, center, cancelFlag, [&](int i) {
        const int pPos = i & 7;
        if (pPos == 0) return; // sin(pi * i / 8) == 0

        const int pNeg = 8 - pPos;
        const size_t jPos = static_cast<size_t>((center + i) >> 3);
        const size_t jNeg = static_cast<size_t>((center - i) >> 3);

        const QD sinc = sinOverPiTable[i & 15] / static_cast<double>(i);
        const QD val = scalePow2(sinc * winCtx.eval(i), 90);
        const bool neg = val.isNegative();
        const unsigned __int128 mag = floorToUInt128(val.abs() + half);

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

// =============================================================================
// CPU (ARM Neon / Scalar Fallback) 4-Prime NTT + Garner CRT Engine
// Bit-exact with the Metal GPU NTT kernels in FIRFilterKernel.metal
// =============================================================================

namespace {

constexpr uint32_t kNTTPNegInv[4] = {
    2130706431u,
    2113929215u,
    2088763391u,
    2013265919u
};

static inline uint32_t nttAddMod(uint32_t a, uint32_t b, uint32_t p)
{
    uint32_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

static inline uint32_t nttSubMod(uint32_t a, uint32_t b, uint32_t p)
{
    return (a >= b) ? (a - b) : (a + p - b);
}

static inline uint32_t nttMontMul(uint32_t a, uint32_t b, uint32_t p, uint32_t pni)
{
    uint64_t t = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    uint32_t m = static_cast<uint32_t>(t) * pni;
    uint32_t res = static_cast<uint32_t>((t + static_cast<uint64_t>(m) * static_cast<uint64_t>(p)) >> 32);
    return (res >= p) ? (res - p) : res;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline uint32x4_t nttAddModNeon(uint32x4_t a, uint32x4_t b, uint32x4_t vp)
{
    uint32x4_t s = vaddq_u32(a, b);
    uint32x4_t mask = vcgeq_u32(s, vp);
    return vsubq_u32(s, vandq_u32(mask, vp));
}

static inline uint32x4_t nttSubModNeon(uint32x4_t a, uint32x4_t b, uint32x4_t vp)
{
    uint32x4_t diff = vsubq_u32(a, b);
    uint32x4_t mask = vcltq_u32(a, b);
    return vaddq_u32(diff, vandq_u32(mask, vp));
}

static inline uint32x4_t nttMontMulNeon(uint32x4_t a, uint32x4_t b, uint32x4_t vp, uint32x4_t vpni)
{
    uint64x2_t t_lo = vmull_u32(vget_low_u32(a), vget_low_u32(b));
    uint64x2_t t_hi = vmull_high_u32(a, b);
    uint32x4_t t_low32 = vuzp1q_u32(vreinterpretq_u32_u64(t_lo), vreinterpretq_u32_u64(t_hi));
    uint32x4_t m = vmulq_u32(t_low32, vpni);
    uint64x2_t sum_lo = vmlal_u32(t_lo, vget_low_u32(m), vget_low_u32(vp));
    uint64x2_t sum_hi = vmlal_high_u32(t_hi, m, vp);
    uint32x4_t res = vuzp2q_u32(vreinterpretq_u32_u64(sum_lo), vreinterpretq_u32_u64(sum_hi));
    uint32x4_t mask = vcgeq_u32(res, vp);
    return vsubq_u32(res, vandq_u32(mask, vp));
}
#endif

// Dynamic work-stealing parallel execution for coarse-grained tasks (e.g., 4 or 28 NTT rows)
template <typename Fn>
static bool parallelTasks(int totalTasks, const uint8_t* cancelFlag, Fn fn)
{
    if (totalTasks <= 0) return !cancelFlagLoad(cancelFlag);
    unsigned int hw = std::thread::hardware_concurrency();
    int numThreads = (hw <= 1 || totalTasks == 1) ? 1 : static_cast<int>(std::min<unsigned int>(hw, static_cast<unsigned int>(totalTasks)));
    if (numThreads <= 1)
    {
        for (int t = 0; t < totalTasks; ++t)
        {
            if (isCancelledRelaxed(cancelFlag)) return false;
            fn(t);
        }
        return !cancelFlagLoad(cancelFlag);
    }

    std::atomic<int> nextTask(0);
    std::vector<std::thread> threads;
    threads.reserve(numThreads);
    for (int tid = 0; tid < numThreads; ++tid)
    {
        threads.emplace_back([&]() {
            while (true)
            {
                if (isCancelledRelaxed(cancelFlag)) return;
                int t = nextTask.fetch_add(1, std::memory_order_relaxed);
                if (t >= totalTasks) return;
                fn(t);
            }
        });
    }
    for (auto& th : threads) th.join();
    return !cancelFlagLoad(cancelFlag);
}

static void nttDifStage(uint32_t* data, size_t len, size_t half, const uint32_t* twStage, uint32_t p, uint32_t pni)
{
    const size_t step = half << 1;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (half >= 4)
    {
        const uint32x4_t vp = vdupq_n_u32(p);
        const uint32x4_t vpni = vdupq_n_u32(pni);
        for (size_t base = 0; base < len; base += step)
        {
            uint32_t* lo = data + base;
            uint32_t* hi = lo + half;
            for (size_t j = 0; j < half; j += 4)
            {
                uint32x4_t u = vld1q_u32(lo + j);
                uint32x4_t v = vld1q_u32(hi + j);
                uint32x4_t w = vld1q_u32(twStage + j);
                vst1q_u32(lo + j, nttAddModNeon(u, v, vp));
                vst1q_u32(hi + j, nttMontMulNeon(nttSubModNeon(u, v, vp), w, vp, vpni));
            }
        }
        return;
    }
#endif
    if (half == 1)
    {
        const uint32_t w0 = twStage[0];
        for (size_t base = 0; base < len; base += 2)
        {
            uint32_t u = data[base];
            uint32_t v = data[base + 1];
            data[base] = nttAddMod(u, v, p);
            data[base + 1] = nttMontMul(nttSubMod(u, v, p), w0, p, pni);
        }
    }
    else
    {
        for (size_t base = 0; base < len; base += step)
        {
            uint32_t* lo = data + base;
            uint32_t* hi = lo + half;
            for (size_t j = 0; j < half; ++j)
            {
                uint32_t u = lo[j];
                uint32_t v = hi[j];
                lo[j] = nttAddMod(u, v, p);
                hi[j] = nttMontMul(nttSubMod(u, v, p), twStage[j], p, pni);
            }
        }
    }
}

static void nttDitStage(uint32_t* data, size_t len, size_t half, const uint32_t* twStage, uint32_t p, uint32_t pni)
{
    const size_t step = half << 1;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (half >= 4)
    {
        const uint32x4_t vp = vdupq_n_u32(p);
        const uint32x4_t vpni = vdupq_n_u32(pni);
        for (size_t base = 0; base < len; base += step)
        {
            uint32_t* lo = data + base;
            uint32_t* hi = lo + half;
            for (size_t j = 0; j < half; j += 4)
            {
                uint32x4_t u = vld1q_u32(lo + j);
                uint32x4_t v = nttMontMulNeon(vld1q_u32(hi + j), vld1q_u32(twStage + j), vp, vpni);
                vst1q_u32(lo + j, nttAddModNeon(u, v, vp));
                vst1q_u32(hi + j, nttSubModNeon(u, v, vp));
            }
        }
        return;
    }
#endif
    if (half == 1)
    {
        const uint32_t w0 = twStage[0];
        for (size_t base = 0; base < len; base += 2)
        {
            uint32_t u = data[base];
            uint32_t v = nttMontMul(data[base + 1], w0, p, pni);
            data[base] = nttAddMod(u, v, p);
            data[base + 1] = nttSubMod(u, v, p);
        }
    }
    else
    {
        for (size_t base = 0; base < len; base += step)
        {
            uint32_t* lo = data + base;
            uint32_t* hi = lo + half;
            for (size_t j = 0; j < half; ++j)
            {
                uint32_t u = lo[j];
                uint32_t v = nttMontMul(hi[j], twStage[j], p, pni);
                lo[j] = nttAddMod(u, v, p);
                hi[j] = nttSubMod(u, v, p);
            }
        }
    }
}

static void nttForwardRow(uint32_t* data, size_t len, const uint32_t* tw, uint32_t p, uint32_t pni)
{
    constexpr size_t kCacheBlock = 4096; // 16 KB (fits in L1D cache)
    const size_t block = std::min(len, kCacheBlock);

    for (size_t half = len >> 1; half >= block; half >>= 1)
    {
        nttDifStage(data, len, half, tw + half, p, pni);
    }
    for (size_t offset = 0; offset < len; offset += block)
    {
        uint32_t* sub = data + offset;
        for (size_t half = block >> 1; half >= 1; half >>= 1)
        {
            nttDifStage(sub, block, half, tw + half, p, pni);
        }
    }
}

static void nttInverseRow(uint32_t* data, size_t len, const uint32_t* tw, uint32_t p, uint32_t pni)
{
    constexpr size_t kCacheBlock = 4096; // 16 KB (fits in L1D cache)
    const size_t block = std::min(len, kCacheBlock);

    for (size_t offset = 0; offset < len; offset += block)
    {
        uint32_t* sub = data + offset;
        for (size_t half = 1; half < block; half <<= 1)
        {
            nttDitStage(sub, block, half, tw + half, p, pni);
        }
    }
    for (size_t half = block; half < len; half <<= 1)
    {
        nttDitStage(data, len, half, tw + half, p, pni);
    }
}

static inline int32_t floatToBits(float v)
{
    int32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline int32_t finalizeOutputU128CPU(bool neg, uint64_t abs_hi, uint64_t abs_lo, bool isFloatOutput)
{
    constexpr int full_scale_exp = 118; // 90 (coeff scale) + 31 (32-bit int) - 3 (1/8)

    if (isFloatOutput)
    {
        if (abs_hi == 0ULL && abs_lo == 0ULL) return 0;

        int msb_bit = (abs_hi != 0ULL) ? (127 - __builtin_clzll(abs_hi)) : (63 - __builtin_clzll(abs_lo));
        if (msb_bit <= 23)
        {
            float val_float = std::ldexp(static_cast<float>(abs_lo), -full_scale_exp);
            if (neg) val_float = -val_float;
            return floatToBits(val_float);
        }

        int shift = msb_bit - 23; // 1 .. 99
        uint32_t mant;
        if (shift >= 64)
        {
            mant = static_cast<uint32_t>(abs_hi >> (shift - 64));
        }
        else
        {
            mant = static_cast<uint32_t>((abs_lo >> shift) | (abs_hi << (64 - shift)));
        }

        int rbit_pos = shift - 1; // 0 .. 98
        bool round_bit = (rbit_pos >= 64)
            ? (((abs_hi >> (rbit_pos - 64)) & 1ULL) != 0ULL)
            : (((abs_lo >> rbit_pos) & 1ULL) != 0ULL);

        bool sticky = false;
        if (rbit_pos > 0)
        {
            if (rbit_pos < 64)
            {
                sticky = (abs_lo & ((1ULL << rbit_pos) - 1ULL)) != 0ULL;
            }
            else if (rbit_pos == 64)
            {
                sticky = (abs_lo != 0ULL);
            }
            else
            {
                sticky = (abs_lo != 0ULL) || ((abs_hi & ((1ULL << (rbit_pos - 64)) - 1ULL)) != 0ULL);
            }
        }

        // IEEE 754 Round-to-Nearest-Even
        if (round_bit && (sticky || ((mant & 1u) != 0u)))
        {
            mant += 1u;
        }

        float val_float = std::ldexp(static_cast<float>(mant), shift - full_scale_exp);
        if (neg) val_float = -val_float;
        return floatToBits(val_float);
    }
    else
    {
        uint64_t s_lo, s_hi;
        if (!neg)
        {
            s_lo = abs_lo;
            s_hi = abs_hi;
        }
        else
        {
            s_lo = ~abs_lo + 1ULL;
            s_hi = ~abs_hi + (s_lo == 0ULL ? 1ULL : 0ULL);
        }
        int64_t rounded = (static_cast<int64_t>(s_hi) + (1LL << 22)) >> 23;
        return static_cast<int32_t>(std::clamp<int64_t>(rounded, -2147483648LL, 2147483647LL));
    }
}

} // namespace

bool forwardNTTFilterCPU(uint32_t* filterNTT, const uint32_t* twFwd, uint32_t nttLen, const uint8_t* cancelFlag)
{
    if (filterNTT == nullptr || twFwd == nullptr || nttLen < 2048 || (nttLen & (nttLen - 1)) != 0) return false;
    const size_t len = static_cast<size_t>(nttLen);
    return parallelTasks(28, cancelFlag, [&](int row) {
        const int m = row & 3;
        nttForwardRow(filterNTT + static_cast<size_t>(row) * len, len, twFwd + static_cast<size_t>(m) * len, kNTTPrimes[m], kNTTPNegInv[m]);
    });
}

bool processNTTBlockCPU(
    const int32_t* input,
    uint32_t totalInputFrames,
    uint32_t startFrame,
    uint32_t validFrames,
    uint32_t nttLen,
    uint32_t strideJ,
    uint32_t dDiv8,
    const uint32_t* filterNTT,
    const uint32_t* twFwd,
    const uint32_t* twInv,
    uint32_t* inNTT,
    uint32_t* work,
    int32_t* output,
    bool isFloatOutput,
    const uint8_t* cancelFlag)
{
    if (input == nullptr || filterNTT == nullptr || twFwd == nullptr || twInv == nullptr ||
        inNTT == nullptr || work == nullptr || output == nullptr || nttLen < 2048 || (nttLen & (nttLen - 1)) != 0)
    {
        return false;
    }
    if (cancelFlagLoad(cancelFlag)) return false;

    const size_t len = static_cast<size_t>(nttLen);
    const int64_t baseSrc = static_cast<int64_t>(startFrame) + static_cast<int64_t>(dDiv8) - static_cast<int64_t>(strideJ);
    const int64_t totalFrames64 = static_cast<int64_t>(totalInputFrames);

    // 1. Load input block across 4 primes + Forward NTT (4 rows in parallel)
    if (!parallelTasks(4, cancelFlag, [&](int m) {
        const uint32_t p = kNTTPrimes[m];
        const uint32_t pni = kNTTPNegInv[m];
        uint32_t* dst = inNTT + static_cast<size_t>(m) * len;
        for (size_t i = 0; i < len; ++i)
        {
            int64_t srcIdx = baseSrc + static_cast<int64_t>(i);
            int32_t x = (srcIdx >= 0 && srcIdx < totalFrames64) ? input[srcIdx] : 0;
            if (x >= 0)
            {
                uint32_t ux = static_cast<uint32_t>(x);
                dst[i] = (ux >= p) ? (ux - p) : ux;
            }
            else
            {
                uint32_t mag = 0u - static_cast<uint32_t>(x);
                uint32_t r = (mag >= p) ? (mag - p) : mag;
                dst[i] = (r == 0u) ? 0u : (p - r);
            }
        }
        nttForwardRow(dst, len, twFwd + static_cast<size_t>(m) * len, p, pni);
    }))
    {
        return false;
    }

    // 2. Pointwise multiplication + Inverse NTT (28 rows = 7 phases x 4 primes in parallel)
    if (!parallelTasks(28, cancelFlag, [&](int row) {
        const int m = row & 3;
        const uint32_t p = kNTTPrimes[m];
        const uint32_t pni = kNTTPNegInv[m];
        const uint32_t* a = inNTT + static_cast<size_t>(m) * len;
        const uint32_t* h = filterNTT + static_cast<size_t>(row) * len;
        uint32_t* w = work + static_cast<size_t>(row) * len;

        size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint32x4_t vp = vdupq_n_u32(p);
        const uint32x4_t vpni = vdupq_n_u32(pni);
        for (; i + 4 <= len; i += 4)
        {
            uint32x4_t va = vld1q_u32(a + i);
            uint32x4_t vh = vld1q_u32(h + i);
            vst1q_u32(w + i, nttMontMulNeon(va, vh, vp, vpni));
        }
#endif
        for (; i < len; ++i)
        {
            w[i] = nttMontMul(a[i], h[i], p, pni);
        }

        nttInverseRow(w, len, twInv + static_cast<size_t>(m) * len, p, pni);
    }))
    {
        return false;
    }

    // 3. 4-prime Garner CRT reconstruction + Phase-0 output + final rounding
    constexpr uint32_t p0 = 2130706433u;
    constexpr uint32_t p1 = 2113929217u, p1ni = 2113929215u;
    constexpr uint32_t p2 = 2088763393u, p2ni = 2088763391u;
    constexpr uint32_t p3 = 2013265921u, p3ni = 2013265919u;
    constexpr unsigned __int128 P0P1 = static_cast<unsigned __int128>(4504162581568552961ULL);
    constexpr unsigned __int128 P0P1P2 = (static_cast<unsigned __int128>(0x000000001e663900ULL) << 64) | 0xb98c800179800001ULL;
    constexpr unsigned __int128 P_ALL = (static_cast<unsigned __int128>(0x0e3feab875601501ULL) << 64) | 0x6a808001f1800001ULL;
    constexpr unsigned __int128 P_HALF = (static_cast<unsigned __int128>(0x071ff55c3ab00a80ULL) << 64) | 0xb5404000f8c00000ULL;

    return parallelFor(0, static_cast<int>(validFrames), cancelFlag, [&](int ti) {
        const size_t t = static_cast<size_t>(ti);
        int32_t* outFrame = output + t * 8;

        // Phase 0
        int32_t x0 = input[startFrame + static_cast<uint32_t>(t)];
        if (isFloatOutput)
        {
            outFrame[0] = floatToBits(std::ldexp(static_cast<float>(x0), -31));
        }
        else
        {
            outFrame[0] = x0;
        }

        // Phases 1..7
        const size_t idx = static_cast<size_t>(strideJ) + t;
        for (size_t ph = 0; ph < 7; ++ph)
        {
            const size_t base = (ph * 4) * len + idx;
            const uint32_t r0 = work[base];
            const uint32_t r1 = work[base + len];
            const uint32_t r2 = work[base + 2 * len];
            const uint32_t r3 = work[base + 3 * len];

            const uint32_t v0 = r0;
            const uint32_t v0_m1 = (v0 >= p1) ? (v0 - p1) : v0;
            const uint32_t v1 = nttMontMul(nttSubMod(r1, v0_m1, p1), 256u, p1, p1ni);

            const uint32_t v0_m2 = (v0 >= p2) ? (v0 - p2) : v0;
            const uint32_t v1_m2 = (v1 >= p2) ? (v1 - p2) : v1;
            const uint32_t x01_m2 = nttAddMod(v0_m2, nttMontMul(v1_m2, 358351901u, p2, p2ni), p2);
            const uint32_t v2 = nttMontMul(nttSubMod(r2, x01_m2, p2), 835496858u, p2, p2ni);

            const uint32_t v0_m3 = (v0 >= p3) ? (v0 - p3) : v0;
            const uint32_t v1_m3 = (v1 >= p3) ? (v1 - p3) : v1;
            const uint32_t v2_m3 = (v2 >= p3) ? (v2 - p3) : v2;
            const uint32_t t3 = nttAddMod(v0_m3, nttMontMul(v1_m3, 1628508434u, p3, p3ni), p3);
            const uint32_t x012_m3 = nttAddMod(t3, nttMontMul(v2_m3, 1327860723u, p3, p3ni), p3);
            const uint32_t v3 = nttMontMul(nttSubMod(r3, x012_m3, p3), 1917415620u, p3, p3ni);

            unsigned __int128 X = static_cast<unsigned __int128>(v0)
                                + static_cast<unsigned __int128>(v1) * p0
                                + static_cast<unsigned __int128>(v2) * P0P1
                                + static_cast<unsigned __int128>(v3) * P0P1P2;

            bool neg = (X > P_HALF);
            unsigned __int128 absX = neg ? (P_ALL - X) : X;
            uint64_t abs_lo = static_cast<uint64_t>(absX);
            uint64_t abs_hi = static_cast<uint64_t>(absX >> 64);

            outFrame[ph + 1] = finalizeOutputU128CPU(neg, abs_hi, abs_lo, isFloatOutput);
        }
    });
}
