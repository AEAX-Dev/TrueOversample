//
//  FIRFilterKernel.cu
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#include "FIRFilterKernel.cuh"
#include <algorithm>
#include <cmath>

namespace {

// Online pairwise adder (Levels=24 supports up to 16,777,216 segments; Levels=16 supports up to 65,536 segments)
template <int Levels>
struct PairwiseAdderT {
    float acc[Levels];
    uint32_t mask;

    __device__ __forceinline__ void init() {
        mask = 0;
        #pragma unroll
        for (int i = 0; i < Levels; ++i) {
            acc[i] = 0.0f;
        }
    }

    __device__ __forceinline__ void add(float val) {
        float carry = val;
        for (int i = 0; i < Levels; ++i) {
            if ((mask & (1u << i)) == 0u) {
                acc[i] = carry;
                mask |= (1u << i);
                return;
            } else {
                carry += acc[i];
                mask &= ~(1u << i);
            }
        }
        acc[Levels - 1] += carry;
        mask |= (1u << (Levels - 1));
    }

    __device__ __forceinline__ float get_sum() const {
        float sum = 0.0f;
        for (int i = 0; i < Levels; ++i) {
            if ((mask & (1u << i)) != 0u) {
                sum += acc[i];
            }
        }
        return sum;
    }
};

using PairwiseAdder = PairwiseAdderT<24>;

__device__ __forceinline__ int32_t clamp_int32(int64_t v) {
    if (v < -2147483648LL) return static_cast<int32_t>(-2147483648LL);
    if (v >  2147483647LL) return static_cast<int32_t>( 2147483647LL);
    return static_cast<int32_t>(v);
}

// Shared final rounding & format conversion for Ultra / Balanced modes (ScaleDiff=0: 50-bit scale, ScaleDiff=17: 33-bit scale)
template <int ScaleDiff>
__device__ __forceinline__ int32_t finalize_output(int64_t final_hi, float final_lo, uint32_t is_float_output) {
    constexpr int full_scale_exp = 62 - ScaleDiff;
    constexpr int64_t int_shift  = 31 - ScaleDiff;
    constexpr int64_t int_bias   = 1LL << (int_shift - 1);

    if (is_float_output != 0u) {
        // For |final_hi| <= 2^24, (float)final_hi is exact, so even tiny cancelled values round to 0.5 ULP
        if (final_hi >= -(1LL << 24) && final_hi <= (1LL << 24)) {
            float val_float = ldexpf(static_cast<float>(final_hi) + final_lo, -full_scale_exp);
            return __float_as_int(val_float);
        }

        float lo_floor = floorf(final_lo);
        float frac = final_lo - lo_floor;
        bool has_frac = (frac > 0.0f);

        int64_t combined_int = final_hi + static_cast<int64_t>(lo_floor);
        if (combined_int >= -(1LL << 24) && combined_int <= (1LL << 24)) {
            float val_float = ldexpf(static_cast<float>(combined_int) + frac, -full_scale_exp);
            return __float_as_int(val_float);
        }

        bool neg = (combined_int < 0);
        uint64_t abs_int;
        if (!neg) {
            abs_int = static_cast<uint64_t>(combined_int);
        } else if (!has_frac) {
            abs_int = static_cast<uint64_t>(-(combined_int + 1)) + 1ULL;
        } else {
            // Since combined_int + frac < 0 and 0 < frac < 1, |value| = (-combined_int - 1) + (1 - frac)
            abs_int = static_cast<uint64_t>(-(combined_int + 1));
        }

        // Since abs_int >= 2^24 is guaranteed, msb_bit >= 24 and 1 <= shift <= 40
        int msb_bit = 63 - __clzll(static_cast<long long>(abs_int));
        int shift = msb_bit - 23;

        // Upper 24-bit IEEE 754 Float32 significand (normalized integer including implicit leading 1) and truncated lower bits
        uint64_t mant = abs_int >> shift;
        uint64_t rem_bits = abs_int & ((1ULL << shift) - 1ULL);
        uint64_t half_ulp = 1ULL << (shift - 1);

        // IEEE 754 Round-to-Nearest-Even
        if ((rem_bits > half_ulp) || ((rem_bits == half_ulp) && (has_frac || ((mant & 1ULL) != 0ULL)))) {
            mant += 1ULL;
        }

        float val_float = ldexpf(static_cast<float>(mant), shift - full_scale_exp);
        if (neg) {
            val_float = -val_float;
        }
        return __float_as_int(val_float);
    } else {
        int64_t combined = final_hi + static_cast<int64_t>(floorf(final_lo));
        int64_t rounded_long = (combined + int_bias) >> int_shift;
        return clamp_int32(rounded_long);
    }
}

// Single-tap multiply-accumulate helper for boundary taps
template <typename CoeffT, bool IsStereo>
__device__ __forceinline__ void accum_edge_tap(
    int m0,
    bool hasN1,
    uint32_t input_size,
    CoeffT c,
    const int16_t* __restrict__ inputL,
    const int16_t* __restrict__ inputR,
    float& sL0, int64_t& hiL0,
    float& sL1, int64_t& hiL1,
    float& sR0, int64_t& hiR0,
    float& sR1, int64_t& hiR1)
{
    if (m0 >= 0 && m0 < static_cast<int>(input_size)) {
        int32_t xL = inputL[m0];
        sL0 += static_cast<float>(xL) * c.lo;
        hiL0 += static_cast<int64_t>(xL) * static_cast<int64_t>(c.hi);
        if (IsStereo) {
            int32_t xR = inputR[m0];
            sR0 += static_cast<float>(xR) * c.lo;
            hiR0 += static_cast<int64_t>(xR) * static_cast<int64_t>(c.hi);
        }
    }
    int m1 = m0 + 1;
    if (hasN1 && m1 >= 0 && m1 < static_cast<int>(input_size)) {
        int32_t xL = inputL[m1];
        sL1 += static_cast<float>(xL) * c.lo;
        hiL1 += static_cast<int64_t>(xL) * static_cast<int64_t>(c.hi);
        if (IsStereo) {
            int32_t xR = inputR[m1];
            sR1 += static_cast<float>(xR) * c.lo;
            hiR1 += static_cast<int64_t>(xR) * static_cast<int64_t>(c.hi);
        }
    }
}

// Shared Ultra / Balanced kernel: Phase-0 bypass + phase-packed contiguous coefficients + 2-frame x (Stereo/Mono) coefficient sharing
template <typename CoeffT, bool IsStereo, int ScaleDiff>
__global__ void fir_packed_2x_kernel(
    const int16_t* __restrict__ inputL,
    const int16_t* __restrict__ inputR,
    const CoeffT* __restrict__ coeffsPacked, // [7][strideJ], indexed as (p-1)*strideJ + j
    const CoeffT* __restrict__ centerCoeff,  // coeffs[D]
    int32_t* __restrict__ outLChunk,         // Output chunk [chunk_frames * 8]
    int32_t* __restrict__ outRChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t input_size,
    uint32_t orig_frames,
    uint32_t start_frame,
    uint32_t chunk_frames,
    uint32_t segment_size,
    uint32_t is_float_output)
{
    uint32_t gid_x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t p = blockIdx.y; // 0..7
    uint32_t local_n0 = gid_x * 2u;
    if (local_n0 >= chunk_frames) return;

    uint32_t n0 = local_n0 + start_frame;
    if (n0 >= orig_frames) return;
    bool hasN1 = (local_n0 + 1u < chunk_frames) && (n0 + 1u < orig_frames);

    if (p == 0u) {
        CoeffT c = centerCoeff[0];
        int32_t xL0 = inputL[n0];
        outLChunk[static_cast<size_t>(local_n0) * 8u] = finalize_output<ScaleDiff>(
            static_cast<int64_t>(xL0) * static_cast<int64_t>(c.hi),
            static_cast<float>(xL0) * c.lo,
            is_float_output);
        if (IsStereo) {
            int32_t xR0 = inputR[n0];
            outRChunk[static_cast<size_t>(local_n0) * 8u] = finalize_output<ScaleDiff>(
                static_cast<int64_t>(xR0) * static_cast<int64_t>(c.hi),
                static_cast<float>(xR0) * c.lo,
                is_float_output);
        }
        if (hasN1) {
            uint32_t n1 = n0 + 1u;
            uint32_t local_n1 = local_n0 + 1u;
            int32_t xL1 = inputL[n1];
            outLChunk[static_cast<size_t>(local_n1) * 8u] = finalize_output<ScaleDiff>(
                static_cast<int64_t>(xL1) * static_cast<int64_t>(c.hi),
                static_cast<float>(xL1) * c.lo,
                is_float_output);
            if (IsStereo) {
                int32_t xR1 = inputR[n1];
                outRChunk[static_cast<size_t>(local_n1) * 8u] = finalize_output<ScaleDiff>(
                    static_cast<int64_t>(xR1) * static_cast<int64_t>(c.hi),
                    static_cast<float>(xR1) * c.lo,
                    is_float_output);
            }
        }
        return;
    }

    const CoeffT* __restrict__ pc = coeffsPacked + static_cast<size_t>(p - 1u) * static_cast<size_t>(strideJ);

    int base = static_cast<int>(n0 + dDiv8);
    int j_lo = max(0, base - static_cast<int>(input_size) + 1);
    int j_hi = min(static_cast<int>(strideJ) - 1, base + (hasN1 ? 1 : 0));

    PairwiseAdderT<16> addL0, addL1, addR0, addR1;
    addL0.init();
    addL1.init();
    if (IsStereo) {
        addR0.init();
        addR1.init();
    }
    int64_t hiL0 = 0, hiL1 = 0, hiR0 = 0, hiR1 = 0;

    int fast_lo = max(0, base - static_cast<int>(input_size) + 2);
    int fast_hi = min(static_cast<int>(strideJ) - 1, base);
    int seg_step = max(1, static_cast<int>(segment_size));

    for (int seg = j_lo; seg <= j_hi; seg += seg_step) {
        int seg_end = min(seg + seg_step - 1, j_hi);
        float sL0a = 0.0f, sL0b = 0.0f, sL1a = 0.0f, sL1b = 0.0f;
        float sR0a = 0.0f, sR0b = 0.0f, sR1a = 0.0f, sR1b = 0.0f;
        int j = seg;
        int f_start = min(seg_end + 1, max(seg, fast_lo));
        int f_end = min(seg_end, fast_hi);

        for (; j < f_start; ++j) {
            accum_edge_tap<CoeffT, IsStereo>(base - j, hasN1, input_size, pc[j], inputL, inputR,
                                             sL0a, hiL0, sL1a, hiL1, sR0a, hiR0, sR1a, hiR1);
        }

        if (hasN1) {
            for (; j + 3 <= f_end; j += 4) {
                int m0 = base - j;
                CoeffT c0 = pc[j];
                CoeffT c1 = pc[j + 1];
                CoeffT c2 = pc[j + 2];
                CoeffT c3 = pc[j + 3];

                int32_t L_p1 = inputL[m0 + 1], L_0 = inputL[m0], L_m1 = inputL[m0 - 1], L_m2 = inputL[m0 - 2], L_m3 = inputL[m0 - 3];
                sL0a += static_cast<float>(L_0)  * c0.lo + static_cast<float>(L_m1) * c1.lo;
                sL0b += static_cast<float>(L_m2) * c2.lo + static_cast<float>(L_m3) * c3.lo;
                sL1a += static_cast<float>(L_p1) * c0.lo + static_cast<float>(L_0)  * c1.lo;
                sL1b += static_cast<float>(L_m1) * c2.lo + static_cast<float>(L_m2) * c3.lo;
                hiL0 += static_cast<int64_t>(L_0)  * static_cast<int64_t>(c0.hi)
                      + static_cast<int64_t>(L_m1) * static_cast<int64_t>(c1.hi)
                      + static_cast<int64_t>(L_m2) * static_cast<int64_t>(c2.hi)
                      + static_cast<int64_t>(L_m3) * static_cast<int64_t>(c3.hi);
                hiL1 += static_cast<int64_t>(L_p1) * static_cast<int64_t>(c0.hi)
                      + static_cast<int64_t>(L_0)  * static_cast<int64_t>(c1.hi)
                      + static_cast<int64_t>(L_m1) * static_cast<int64_t>(c2.hi)
                      + static_cast<int64_t>(L_m2) * static_cast<int64_t>(c3.hi);

                if (IsStereo) {
                    int32_t R_p1 = inputR[m0 + 1], R_0 = inputR[m0], R_m1 = inputR[m0 - 1], R_m2 = inputR[m0 - 2], R_m3 = inputR[m0 - 3];
                    sR0a += static_cast<float>(R_0)  * c0.lo + static_cast<float>(R_m1) * c1.lo;
                    sR0b += static_cast<float>(R_m2) * c2.lo + static_cast<float>(R_m3) * c3.lo;
                    sR1a += static_cast<float>(R_p1) * c0.lo + static_cast<float>(R_0)  * c1.lo;
                    sR1b += static_cast<float>(R_m1) * c2.lo + static_cast<float>(R_m2) * c3.lo;
                    hiR0 += static_cast<int64_t>(R_0)  * static_cast<int64_t>(c0.hi)
                          + static_cast<int64_t>(R_m1) * static_cast<int64_t>(c1.hi)
                          + static_cast<int64_t>(R_m2) * static_cast<int64_t>(c2.hi)
                          + static_cast<int64_t>(R_m3) * static_cast<int64_t>(c3.hi);
                    hiR1 += static_cast<int64_t>(R_p1) * static_cast<int64_t>(c0.hi)
                          + static_cast<int64_t>(R_0)  * static_cast<int64_t>(c1.hi)
                          + static_cast<int64_t>(R_m1) * static_cast<int64_t>(c2.hi)
                          + static_cast<int64_t>(R_m2) * static_cast<int64_t>(c3.hi);
                }
            }
        }

        for (; j <= seg_end; ++j) {
            accum_edge_tap<CoeffT, IsStereo>(base - j, hasN1, input_size, pc[j], inputL, inputR,
                                             sL0a, hiL0, sL1a, hiL1, sR0a, hiR0, sR1a, hiR1);
        }

        addL0.add(sL0a + sL0b);
        addL1.add(sL1a + sL1b);
        if (IsStereo) {
            addR0.add(sR0a + sR0b);
            addR1.add(sR1a + sR1b);
        }
    }

    outLChunk[static_cast<size_t>(local_n0) * 8u + p] = finalize_output<ScaleDiff>(hiL0, addL0.get_sum(), is_float_output);
    if (IsStereo) {
        outRChunk[static_cast<size_t>(local_n0) * 8u + p] = finalize_output<ScaleDiff>(hiR0, addR0.get_sum(), is_float_output);
    }
    if (hasN1) {
        uint32_t local_n1 = local_n0 + 1u;
        outLChunk[static_cast<size_t>(local_n1) * 8u + p] = finalize_output<ScaleDiff>(hiL1, addL1.get_sum(), is_float_output);
        if (IsStereo) {
            outRChunk[static_cast<size_t>(local_n1) * 8u + p] = finalize_output<ScaleDiff>(hiR1, addR1.get_sum(), is_float_output);
        }
    }
}

// Fallback direct 8x oversampling FIR filter kernel
__global__ void fir_block_sum_kernel(
    const int16_t* __restrict__ input,
    const FilterCoeff* __restrict__ coeffs,
    int32_t* __restrict__ outChunk,
    uint32_t num_taps,
    uint32_t input_size,
    uint32_t start_output_index,
    uint32_t chunk_outputs,
    uint32_t segment_size,
    uint32_t is_float_output)
{
    uint32_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= chunk_outputs) return;

    uint32_t t = thread_id + start_output_index + (num_taps - 1u) / 2u;
    uint32_t output_size = input_size * 8u;
    if (t >= output_size) return;

    int32_t t_minus_N = static_cast<int32_t>(t) - static_cast<int32_t>(num_taps);
    int32_t div = t_minus_N / 8;
    if (t_minus_N < 0 && (t_minus_N % 8) != 0) {
        div -= 1;
    }
    int32_t m_min_val = div + 1;
    uint32_t m_min = m_min_val < 0 ? 0u : static_cast<uint32_t>(m_min_val);

    uint32_t m_max = t / 8u;
    if (m_max >= input_size) {
        m_max = input_size - 1u;
    }

    uint32_t D = (num_taps - 1u) / 2u;
    int32_t t_center = static_cast<int32_t>(t) - static_cast<int32_t>(D);

    int32_t m_mid_val = t_center / 8;
    if (t_center < 0 && (t_center % 8) != 0) {
        m_mid_val -= 1;
    }

    bool has_center = (t_center >= 0) && (t_center % 8 == 0);
    int32_t m_center_val = has_center ? (t_center / 8) : -1;

    int64_t center_hi = 0;
    float center_lo = 0.0f;

    if (has_center && m_center_val >= static_cast<int32_t>(m_min) && m_center_val <= static_cast<int32_t>(m_max)) {
        int16_t x = input[m_center_val];
        FilterCoeff c = coeffs[D];
        center_hi = static_cast<int64_t>(x) * static_cast<int64_t>(c.hi);
        center_lo = static_cast<float>(x) * c.lo;
    }

    int32_t m_right_end_val = has_center ? (m_center_val - 1) : m_mid_val;
    PairwiseAdder right_adder;
    right_adder.init();
    int64_t sum_hi_right = 0;

    if (m_right_end_val >= static_cast<int32_t>(m_min)) {
        uint32_t m_right_end = static_cast<uint32_t>(m_right_end_val);
        if (m_right_end > m_max) m_right_end = m_max;

        for (uint32_t seg_start = m_min; seg_start <= m_right_end; seg_start += segment_size) {
            uint32_t seg_end = seg_start + (segment_size - 1u);
            if (seg_end > m_right_end) seg_end = m_right_end;

            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;

            uint32_t m = seg_start;
            for (; m + 7u <= seg_end; m += 8u) {
                r0 += static_cast<float>(input[m])      * coeffs[t - 8u * m].lo;
                r1 += static_cast<float>(input[m + 1u]) * coeffs[t - 8u * (m + 1u)].lo;
                r2 += static_cast<float>(input[m + 2u]) * coeffs[t - 8u * (m + 2u)].lo;
                r3 += static_cast<float>(input[m + 3u]) * coeffs[t - 8u * (m + 3u)].lo;
                r4 += static_cast<float>(input[m + 4u]) * coeffs[t - 8u * (m + 4u)].lo;
                r5 += static_cast<float>(input[m + 5u]) * coeffs[t - 8u * (m + 5u)].lo;
                r6 += static_cast<float>(input[m + 6u]) * coeffs[t - 8u * (m + 6u)].lo;
                r7 += static_cast<float>(input[m + 7u]) * coeffs[t - 8u * (m + 7u)].lo;

                sum_hi_right += static_cast<int64_t>(input[m])      * static_cast<int64_t>(coeffs[t - 8u * m].hi);
                sum_hi_right += static_cast<int64_t>(input[m + 1u]) * static_cast<int64_t>(coeffs[t - 8u * (m + 1u)].hi);
                sum_hi_right += static_cast<int64_t>(input[m + 2u]) * static_cast<int64_t>(coeffs[t - 8u * (m + 2u)].hi);
                sum_hi_right += static_cast<int64_t>(input[m + 3u]) * static_cast<int64_t>(coeffs[t - 8u * (m + 3u)].hi);
                sum_hi_right += static_cast<int64_t>(input[m + 4u]) * static_cast<int64_t>(coeffs[t - 8u * (m + 4u)].hi);
                sum_hi_right += static_cast<int64_t>(input[m + 5u]) * static_cast<int64_t>(coeffs[t - 8u * (m + 5u)].hi);
                sum_hi_right += static_cast<int64_t>(input[m + 6u]) * static_cast<int64_t>(coeffs[t - 8u * (m + 6u)].hi);
                sum_hi_right += static_cast<int64_t>(input[m + 7u]) * static_cast<int64_t>(coeffs[t - 8u * (m + 7u)].hi);
            }
            for (; m <= seg_end; ++m) {
                r0 += static_cast<float>(input[m]) * coeffs[t - 8u * m].lo;
                sum_hi_right += static_cast<int64_t>(input[m]) * static_cast<int64_t>(coeffs[t - 8u * m].hi);
            }

            float seg_sum = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
            right_adder.add(seg_sum);
        }
    }
    float sum_lo_right = right_adder.get_sum();

    int32_t m_left_start_val = has_center ? (m_center_val + 1) : (m_mid_val + 1);
    PairwiseAdder left_adder;
    left_adder.init();
    int64_t sum_hi_left = 0;

    if (m_left_start_val <= static_cast<int32_t>(m_max)) {
        uint32_t m_left_start = m_left_start_val < 0 ? 0u : static_cast<uint32_t>(m_left_start_val);
        if (m_left_start < m_min) m_left_start = m_min;

        for (uint32_t seg_start = m_left_start; seg_start <= m_max; seg_start += segment_size) {
            uint32_t seg_end = seg_start + (segment_size - 1u);
            if (seg_end > m_max) seg_end = m_max;

            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            float l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;

            uint32_t ml = seg_start;
            for (; ml + 7u <= seg_end; ml += 8u) {
                l0 += static_cast<float>(input[ml])      * coeffs[t - 8u * ml].lo;
                l1 += static_cast<float>(input[ml + 1u]) * coeffs[t - 8u * (ml + 1u)].lo;
                l2 += static_cast<float>(input[ml + 2u]) * coeffs[t - 8u * (ml + 2u)].lo;
                l3 += static_cast<float>(input[ml + 3u]) * coeffs[t - 8u * (ml + 3u)].lo;
                l4 += static_cast<float>(input[ml + 4u]) * coeffs[t - 8u * (ml + 4u)].lo;
                l5 += static_cast<float>(input[ml + 5u]) * coeffs[t - 8u * (ml + 5u)].lo;
                l6 += static_cast<float>(input[ml + 6u]) * coeffs[t - 8u * (ml + 6u)].lo;
                l7 += static_cast<float>(input[ml + 7u]) * coeffs[t - 8u * (ml + 7u)].lo;

                sum_hi_left += static_cast<int64_t>(input[ml])      * static_cast<int64_t>(coeffs[t - 8u * ml].hi);
                sum_hi_left += static_cast<int64_t>(input[ml + 1u]) * static_cast<int64_t>(coeffs[t - 8u * (ml + 1u)].hi);
                sum_hi_left += static_cast<int64_t>(input[ml + 2u]) * static_cast<int64_t>(coeffs[t - 8u * (ml + 2u)].hi);
                sum_hi_left += static_cast<int64_t>(input[ml + 3u]) * static_cast<int64_t>(coeffs[t - 8u * (ml + 3u)].hi);
                sum_hi_left += static_cast<int64_t>(input[ml + 4u]) * static_cast<int64_t>(coeffs[t - 8u * (ml + 4u)].hi);
                sum_hi_left += static_cast<int64_t>(input[ml + 5u]) * static_cast<int64_t>(coeffs[t - 8u * (ml + 5u)].hi);
                sum_hi_left += static_cast<int64_t>(input[ml + 6u]) * static_cast<int64_t>(coeffs[t - 8u * (ml + 6u)].hi);
                sum_hi_left += static_cast<int64_t>(input[ml + 7u]) * static_cast<int64_t>(coeffs[t - 8u * (ml + 7u)].hi);
            }
            for (; ml <= seg_end; ++ml) {
                l0 += static_cast<float>(input[ml]) * coeffs[t - 8u * ml].lo;
                sum_hi_left += static_cast<int64_t>(input[ml]) * static_cast<int64_t>(coeffs[t - 8u * ml].hi);
            }

            float seg_sum = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
            left_adder.add(seg_sum);
        }
    }
    float sum_lo_left = left_adder.get_sum();

    int64_t final_hi = (sum_hi_left + sum_hi_right) + center_hi;
    float final_lo = (sum_lo_left + sum_lo_right) + center_lo;

    outChunk[thread_id] = finalize_output<0>(final_hi, final_lo, is_float_output);
}

// ============================================================================
// Ultimate mode: 4-prime NTT + Garner CRT (exact fixed-point convolution with 90-bit coefficients and 32-bit input)
// ============================================================================

__constant__ uint32_t NTT_PRIMES[4]    = { 2130706433u, 2113929217u, 2088763393u, 2013265921u };
__constant__ uint32_t NTT_P_NEG_INV[4] = { 2130706431u, 2113929215u, 2088763391u, 2013265919u };

__device__ __forceinline__ uint32_t ntt_add_mod(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

__device__ __forceinline__ uint32_t ntt_sub_mod(uint32_t a, uint32_t b, uint32_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

// Montgomery multiplication: a * b * 2^(-32) mod p (inputs a, b in [0, p), output in [0, p))
__device__ __forceinline__ uint32_t ntt_mont_mul(uint32_t a, uint32_t b, uint32_t p, uint32_t p_neg_inv) {
    uint64_t t = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    uint32_t m = static_cast<uint32_t>(t) * p_neg_inv;
    uint32_t res = static_cast<uint32_t>((t + static_cast<uint64_t>(m) * static_cast<uint64_t>(p)) >> 32);
    return (res >= p) ? (res - p) : res;
}

// 1. Overlap-Save input block loader (expands 32-bit signed integer input across 4 primes; |x| <= 2^31 < 2*p_m)
__global__ void ntt_load_input_kernel(
    const int32_t* __restrict__ input,
    uint32_t* __restrict__ inNTT,
    uint32_t ntt_len,
    uint32_t stride_j,
    uint32_t d_div8,
    uint32_t orig_frames,
    uint32_t start_frame,
    uint32_t valid_per_block)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t blk = blockIdx.y;
    if (i >= ntt_len) return;

    int srcIdx = static_cast<int>(start_frame + blk * valid_per_block)
               + static_cast<int>(d_div8)
               - static_cast<int>(stride_j)
               + static_cast<int>(i);
    int32_t x = (srcIdx >= 0 && srcIdx < static_cast<int>(orig_frames)) ? input[srcIdx] : 0;

    uint64_t base = static_cast<uint64_t>(blk * 4u) * static_cast<uint64_t>(ntt_len) + static_cast<uint64_t>(i);
    if (x >= 0) {
        uint32_t ux = static_cast<uint32_t>(x);
        #pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) {
            uint32_t p = NTT_PRIMES[m];
            inNTT[base + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len)] =
                (ux >= p) ? (ux - p) : ux;
        }
    } else {
        uint32_t mag = 0u - static_cast<uint32_t>(x); // Exact |x| in [1, 2^31], including INT32_MIN
        #pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) {
            uint32_t p = NTT_PRIMES[m];
            uint32_t r = (mag >= p) ? (mag - p) : mag;
            inNTT[base + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len)] =
                (r == 0u) ? 0u : (p - r);
        }
    }
}

// 2a. Forward NTT (DIF) Radix-8 stage (processes 3 stages half = 4q, 2q, q in one pass)
__global__ void ntt_dif_radix8_kernel(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ twFwd,
    uint32_t ntt_len,
    uint32_t log_q)
{
    uint32_t gid_x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t width = ntt_len >> 3u;
    if (gid_x >= width) return;

    uint32_t q = 1u << log_q;
    uint32_t row = blockIdx.y;
    uint32_t m = row & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t blk = gid_x >> log_q;
    uint32_t j = gid_x & (q - 1u);
    uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(ntt_len)
                  + static_cast<uint64_t>(blk << (log_q + 3u))
                  + static_cast<uint64_t>(j);
    const uint32_t* __restrict__ tw = twFwd + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len);

    uint32_t x0 = data[base];
    uint32_t x1 = data[base + q];
    uint32_t x2 = data[base + 2u * q];
    uint32_t x3 = data[base + 3u * q];
    uint32_t x4 = data[base + 4u * q];
    uint32_t x5 = data[base + 5u * q];
    uint32_t x6 = data[base + 6u * q];
    uint32_t x7 = data[base + 7u * q];

    // Stage 1: half = 4q
    uint32_t u0 = ntt_add_mod(x0, x4, p); uint32_t u4 = ntt_mont_mul(ntt_sub_mod(x0, x4, p), tw[4u * q + j], p, pni);
    uint32_t u1 = ntt_add_mod(x1, x5, p); uint32_t u5 = ntt_mont_mul(ntt_sub_mod(x1, x5, p), tw[5u * q + j], p, pni);
    uint32_t u2 = ntt_add_mod(x2, x6, p); uint32_t u6 = ntt_mont_mul(ntt_sub_mod(x2, x6, p), tw[6u * q + j], p, pni);
    uint32_t u3 = ntt_add_mod(x3, x7, p); uint32_t u7 = ntt_mont_mul(ntt_sub_mod(x3, x7, p), tw[7u * q + j], p, pni);

    // Stage 2: half = 2q
    uint32_t w20 = tw[2u * q + j];
    uint32_t w21 = tw[3u * q + j];
    uint32_t v0 = ntt_add_mod(u0, u2, p); uint32_t v2 = ntt_mont_mul(ntt_sub_mod(u0, u2, p), w20, p, pni);
    uint32_t v1 = ntt_add_mod(u1, u3, p); uint32_t v3 = ntt_mont_mul(ntt_sub_mod(u1, u3, p), w21, p, pni);
    uint32_t v4 = ntt_add_mod(u4, u6, p); uint32_t v6 = ntt_mont_mul(ntt_sub_mod(u4, u6, p), w20, p, pni);
    uint32_t v5 = ntt_add_mod(u5, u7, p); uint32_t v7 = ntt_mont_mul(ntt_sub_mod(u5, u7, p), w21, p, pni);

    // Stage 3: half = q
    uint32_t w1 = tw[q + j];
    data[base]          = ntt_add_mod(v0, v1, p); data[base + q]      = ntt_mont_mul(ntt_sub_mod(v0, v1, p), w1, p, pni);
    data[base + 2u * q] = ntt_add_mod(v2, v3, p); data[base + 3u * q] = ntt_mont_mul(ntt_sub_mod(v2, v3, p), w1, p, pni);
    data[base + 4u * q] = ntt_add_mod(v4, v5, p); data[base + 5u * q] = ntt_mont_mul(ntt_sub_mod(v4, v5, p), w1, p, pni);
    data[base + 6u * q] = ntt_add_mod(v6, v7, p); data[base + 7u * q] = ntt_mont_mul(ntt_sub_mod(v6, v7, p), w1, p, pni);
}

// 2b. Forward NTT (DIF) Radix-4 stage (half = 2q, q)
__global__ void ntt_dif_radix4_kernel(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ twFwd,
    uint32_t ntt_len,
    uint32_t log_q)
{
    uint32_t gid_x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t width = ntt_len >> 2u;
    if (gid_x >= width) return;

    uint32_t q = 1u << log_q;
    uint32_t row = blockIdx.y;
    uint32_t m = row & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t blk = gid_x >> log_q;
    uint32_t j = gid_x & (q - 1u);
    uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(ntt_len)
                  + static_cast<uint64_t>(blk << (log_q + 2u))
                  + static_cast<uint64_t>(j);
    const uint32_t* __restrict__ tw = twFwd + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len);

    uint32_t x0 = data[base];
    uint32_t x1 = data[base + q];
    uint32_t x2 = data[base + 2u * q];
    uint32_t x3 = data[base + 3u * q];

    uint32_t t0 = ntt_add_mod(x0, x2, p); uint32_t t2 = ntt_mont_mul(ntt_sub_mod(x0, x2, p), tw[2u * q + j], p, pni);
    uint32_t t1 = ntt_add_mod(x1, x3, p); uint32_t t3 = ntt_mont_mul(ntt_sub_mod(x1, x3, p), tw[3u * q + j], p, pni);

    uint32_t w1 = tw[q + j];
    data[base]          = ntt_add_mod(t0, t1, p); data[base + q]      = ntt_mont_mul(ntt_sub_mod(t0, t1, p), w1, p, pni);
    data[base + 2u * q] = ntt_add_mod(t2, t3, p); data[base + 3u * q] = ntt_mont_mul(ntt_sub_mod(t2, t3, p), w1, p, pni);
}

// 2c. Forward NTT (DIF) Radix-2 stage (half = q)
__global__ void ntt_dif_radix2_kernel(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ twFwd,
    uint32_t ntt_len,
    uint32_t log_q)
{
    uint32_t gid_x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t width = ntt_len >> 1u;
    if (gid_x >= width) return;

    uint32_t q = 1u << log_q;
    uint32_t row = blockIdx.y;
    uint32_t m = row & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t blk = gid_x >> log_q;
    uint32_t j = gid_x & (q - 1u);
    uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(ntt_len)
                  + static_cast<uint64_t>(blk << (log_q + 1u))
                  + static_cast<uint64_t>(j);
    const uint32_t* __restrict__ tw = twFwd + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len);

    uint32_t u = data[base];
    uint32_t v = data[base + q];
    data[base]     = ntt_add_mod(u, v, p);
    data[base + q] = ntt_mont_mul(ntt_sub_mod(u, v, p), tw[q + j], p, pni);
}

// 2d. Forward NTT (DIF) bottom 11 stages (2048-point) fused shared-memory kernel (256 threads/block)
__global__ void ntt_dif_tg2048_kernel(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ twFwd,
    uint32_t ntt_len)
{
    __shared__ uint32_t s[2048];
    uint32_t row = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t m = row & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t* rowData = data + static_cast<uint64_t>(row) * static_cast<uint64_t>(ntt_len)
                      + static_cast<uint64_t>(blockIdx.x) * 2048ULL;
    const uint32_t* __restrict__ tw = twFwd + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len);

    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        s[tid + k * 256u] = rowData[tid + k * 256u];
    }
    __syncthreads();

    for (int st = 10; st >= 0; --st) {
        uint32_t half_len = 1u << static_cast<uint32_t>(st);
        uint32_t mask = half_len - 1u;
        #pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
            uint32_t lane = tid + b * 256u;
            uint32_t blk = lane >> static_cast<uint32_t>(st);
            uint32_t j = lane & mask;
            uint32_t idx = (blk << static_cast<uint32_t>(st + 1)) + j;
            uint32_t u = s[idx];
            uint32_t v = s[idx + half_len];
            s[idx] = ntt_add_mod(u, v, p);
            s[idx + half_len] = ntt_mont_mul(ntt_sub_mod(u, v, p), tw[half_len + j], p, pni);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        rowData[tid + k * 256u] = s[tid + k * 256u];
    }
}

// 3. Frequency-domain pointwise multiplication (loads input NTT once and multiplies with all 7 filter phases)
__global__ void ntt_pointwise_mul_kernel(
    const uint32_t* __restrict__ inNTT,
    const uint32_t* __restrict__ filterNTT,
    uint32_t* __restrict__ work,
    uint32_t ntt_len)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ntt_len) return;

    uint32_t bm = blockIdx.y; // blk * 4 + m
    uint32_t blk = bm >> 2u;
    uint32_t m = bm & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t a = inNTT[static_cast<uint64_t>(bm) * static_cast<uint64_t>(ntt_len) + static_cast<uint64_t>(i)];
    uint64_t filterBase = static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len) + static_cast<uint64_t>(i);
    uint64_t workBase = static_cast<uint64_t>(blk * 28u + m) * static_cast<uint64_t>(ntt_len) + static_cast<uint64_t>(i);
    uint64_t phaseStride = 4ULL * static_cast<uint64_t>(ntt_len);

    #pragma unroll
    for (uint32_t ph = 0; ph < 7u; ++ph) {
        uint32_t h = filterNTT[filterBase + static_cast<uint64_t>(ph) * phaseStride];
        work[workBase + static_cast<uint64_t>(ph) * phaseStride] = ntt_mont_mul(a, h, p, pni);
    }
}

// 4a. Inverse NTT (DIT) bottom 11 stages (2048-point) fused shared-memory kernel (256 threads/block)
__global__ void ntt_dit_tg2048_kernel(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ twInv,
    uint32_t ntt_len)
{
    __shared__ uint32_t s[2048];
    uint32_t row = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t m = row & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t* rowData = data + static_cast<uint64_t>(row) * static_cast<uint64_t>(ntt_len)
                      + static_cast<uint64_t>(blockIdx.x) * 2048ULL;
    const uint32_t* __restrict__ tw = twInv + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len);

    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        s[tid + k * 256u] = rowData[tid + k * 256u];
    }
    __syncthreads();

    for (uint32_t st = 0; st <= 10u; ++st) {
        uint32_t half_len = 1u << st;
        uint32_t mask = half_len - 1u;
        #pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
            uint32_t lane = tid + b * 256u;
            uint32_t blk = lane >> st;
            uint32_t j = lane & mask;
            uint32_t idx = (blk << (st + 1u)) + j;
            uint32_t u = s[idx];
            uint32_t v = ntt_mont_mul(s[idx + half_len], tw[half_len + j], p, pni);
            s[idx] = ntt_add_mod(u, v, p);
            s[idx + half_len] = ntt_sub_mod(u, v, p);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        rowData[tid + k * 256u] = s[tid + k * 256u];
    }
}

// 4b. Inverse NTT (DIT) Radix-2 stage (half = q)
__global__ void ntt_dit_radix2_kernel(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ twInv,
    uint32_t ntt_len,
    uint32_t log_q)
{
    uint32_t gid_x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t width = ntt_len >> 1u;
    if (gid_x >= width) return;

    uint32_t q = 1u << log_q;
    uint32_t row = blockIdx.y;
    uint32_t m = row & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t blk = gid_x >> log_q;
    uint32_t j = gid_x & (q - 1u);
    uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(ntt_len)
                  + static_cast<uint64_t>(blk << (log_q + 1u))
                  + static_cast<uint64_t>(j);
    const uint32_t* __restrict__ tw = twInv + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len);

    uint32_t u = data[base];
    uint32_t v = ntt_mont_mul(data[base + q], tw[q + j], p, pni);
    data[base]     = ntt_add_mod(u, v, p);
    data[base + q] = ntt_sub_mod(u, v, p);
}

// 4c. Inverse NTT (DIT) Radix-4 stage (half = q, 2q)
__global__ void ntt_dit_radix4_kernel(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ twInv,
    uint32_t ntt_len,
    uint32_t log_q)
{
    uint32_t gid_x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t width = ntt_len >> 2u;
    if (gid_x >= width) return;

    uint32_t q = 1u << log_q;
    uint32_t row = blockIdx.y;
    uint32_t m = row & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t blk = gid_x >> log_q;
    uint32_t j = gid_x & (q - 1u);
    uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(ntt_len)
                  + static_cast<uint64_t>(blk << (log_q + 2u))
                  + static_cast<uint64_t>(j);
    const uint32_t* __restrict__ tw = twInv + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len);

    uint32_t x0 = data[base];
    uint32_t x1 = data[base + q];
    uint32_t x2 = data[base + 2u * q];
    uint32_t x3 = data[base + 3u * q];

    uint32_t w1 = tw[q + j];
    uint32_t m1 = ntt_mont_mul(x1, w1, p, pni); uint32_t t0 = ntt_add_mod(x0, m1, p); uint32_t t1 = ntt_sub_mod(x0, m1, p);
    uint32_t m3 = ntt_mont_mul(x3, w1, p, pni); uint32_t t2 = ntt_add_mod(x2, m3, p); uint32_t t3 = ntt_sub_mod(x2, m3, p);

    uint32_t u2 = ntt_mont_mul(t2, tw[2u * q + j], p, pni); data[base]     = ntt_add_mod(t0, u2, p); data[base + 2u * q] = ntt_sub_mod(t0, u2, p);
    uint32_t u3 = ntt_mont_mul(t3, tw[3u * q + j], p, pni); data[base + q] = ntt_add_mod(t1, u3, p); data[base + 3u * q] = ntt_sub_mod(t1, u3, p);
}

// 4d. Inverse NTT (DIT) Radix-8 stage (half = q, 2q, 4q)
__global__ void ntt_dit_radix8_kernel(
    uint32_t* __restrict__ data,
    const uint32_t* __restrict__ twInv,
    uint32_t ntt_len,
    uint32_t log_q)
{
    uint32_t gid_x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t width = ntt_len >> 3u;
    if (gid_x >= width) return;

    uint32_t q = 1u << log_q;
    uint32_t row = blockIdx.y;
    uint32_t m = row & 3u;
    uint32_t p = NTT_PRIMES[m];
    uint32_t pni = NTT_P_NEG_INV[m];

    uint32_t blk = gid_x >> log_q;
    uint32_t j = gid_x & (q - 1u);
    uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(ntt_len)
                  + static_cast<uint64_t>(blk << (log_q + 3u))
                  + static_cast<uint64_t>(j);
    const uint32_t* __restrict__ tw = twInv + static_cast<uint64_t>(m) * static_cast<uint64_t>(ntt_len);

    uint32_t x0 = data[base];
    uint32_t x1 = data[base + q];
    uint32_t x2 = data[base + 2u * q];
    uint32_t x3 = data[base + 3u * q];
    uint32_t x4 = data[base + 4u * q];
    uint32_t x5 = data[base + 5u * q];
    uint32_t x6 = data[base + 6u * q];
    uint32_t x7 = data[base + 7u * q];

    // Stage 1: half = q
    uint32_t w1 = tw[q + j];
    uint32_t m1 = ntt_mont_mul(x1, w1, p, pni); uint32_t v0 = ntt_add_mod(x0, m1, p); uint32_t v1 = ntt_sub_mod(x0, m1, p);
    uint32_t m3 = ntt_mont_mul(x3, w1, p, pni); uint32_t v2 = ntt_add_mod(x2, m3, p); uint32_t v3 = ntt_sub_mod(x2, m3, p);
    uint32_t m5 = ntt_mont_mul(x5, w1, p, pni); uint32_t v4 = ntt_add_mod(x4, m5, p); uint32_t v5 = ntt_sub_mod(x4, m5, p);
    uint32_t m7 = ntt_mont_mul(x7, w1, p, pni); uint32_t v6 = ntt_add_mod(x6, m7, p); uint32_t v7 = ntt_sub_mod(x6, m7, p);

    // Stage 2: half = 2q
    uint32_t w20 = tw[2u * q + j];
    uint32_t w21 = tw[3u * q + j];
    uint32_t n2 = ntt_mont_mul(v2, w20, p, pni); uint32_t u0 = ntt_add_mod(v0, n2, p); uint32_t u2 = ntt_sub_mod(v0, n2, p);
    uint32_t n3 = ntt_mont_mul(v3, w21, p, pni); uint32_t u1 = ntt_add_mod(v1, n3, p); uint32_t u3 = ntt_sub_mod(v1, n3, p);
    uint32_t n6 = ntt_mont_mul(v6, w20, p, pni); uint32_t u4 = ntt_add_mod(v4, n6, p); uint32_t u6 = ntt_sub_mod(v4, n6, p);
    uint32_t n7 = ntt_mont_mul(v7, w21, p, pni); uint32_t u5 = ntt_add_mod(v5, n7, p); uint32_t u7 = ntt_sub_mod(v5, n7, p);

    // Stage 3: half = 4q
    uint32_t z4 = ntt_mont_mul(u4, tw[4u * q + j], p, pni); data[base]          = ntt_add_mod(u0, z4, p); data[base + 4u * q] = ntt_sub_mod(u0, z4, p);
    uint32_t z5 = ntt_mont_mul(u5, tw[5u * q + j], p, pni); data[base + q]      = ntt_add_mod(u1, z5, p); data[base + 5u * q] = ntt_sub_mod(u1, z5, p);
    uint32_t z6 = ntt_mont_mul(u6, tw[6u * q + j], p, pni); data[base + 2u * q] = ntt_add_mod(u2, z6, p); data[base + 6u * q] = ntt_sub_mod(u2, z6, p);
    uint32_t z7 = ntt_mont_mul(u7, tw[7u * q + j], p, pni); data[base + 3u * q] = ntt_add_mod(u3, z7, p); data[base + 7u * q] = ntt_sub_mod(u3, z7, p);
}

// Final rounding & format conversion for 128-bit signed integer (2^90 scale x 32-bit input -> 2^118 full scale)
__device__ __forceinline__ int32_t finalize_output_u128(bool neg, uint64_t abs_hi, uint64_t abs_lo, uint32_t is_float_output) {
    constexpr int full_scale_exp = 118; // 90 (coefficient scale) + 31 (32-bit Int) - 3 (1/8)

    if (is_float_output != 0u) {
        if (abs_hi == 0ULL && abs_lo == 0ULL) {
            return 0;
        }
        int msb_bit = (abs_hi != 0ULL)
            ? (127 - __clzll(static_cast<long long>(abs_hi)))
            : (63 - __clzll(static_cast<long long>(abs_lo)));
        if (msb_bit <= 23) {
            float val_float = ldexpf(static_cast<float>(abs_lo), -full_scale_exp);
            if (neg) val_float = -val_float;
            return __float_as_int(val_float);
        }

        int shift = msb_bit - 23; // 1 .. 99
        uint32_t mant;
        if (shift >= 64) {
            mant = static_cast<uint32_t>(abs_hi >> (shift - 64));
        } else {
            mant = static_cast<uint32_t>((abs_lo >> shift) | (abs_hi << (64 - shift)));
        }

        int rbit_pos = shift - 1; // 0 .. 98
        bool round_bit = (rbit_pos >= 64)
            ? (((abs_hi >> (rbit_pos - 64)) & 1ULL) != 0ULL)
            : (((abs_lo >> rbit_pos) & 1ULL) != 0ULL);

        bool sticky = false;
        if (rbit_pos > 0) {
            if (rbit_pos < 64) {
                sticky = (abs_lo & ((1ULL << rbit_pos) - 1ULL)) != 0ULL;
            } else if (rbit_pos == 64) {
                sticky = (abs_lo != 0ULL);
            } else {
                sticky = (abs_lo != 0ULL) || ((abs_hi & ((1ULL << (rbit_pos - 64)) - 1ULL)) != 0ULL);
            }
        }

        // IEEE 754 Round-to-Nearest-Even
        if (round_bit && (sticky || ((mant & 1u) != 0u))) {
            mant += 1u;
        }

        float val_float = ldexpf(static_cast<float>(mant), shift - full_scale_exp);
        if (neg) val_float = -val_float;
        return __float_as_int(val_float);
    } else {
        // Int32 output: floor((signed_val + 2^86) / 2^87) = (s_hi + 2^22) >> 23
        uint64_t s_lo, s_hi;
        if (!neg) {
            s_lo = abs_lo;
            s_hi = abs_hi;
        } else {
            s_lo = ~abs_lo + 1ULL;
            s_hi = ~abs_hi + (s_lo == 0ULL ? 1ULL : 0ULL);
        }
        int64_t rounded = (static_cast<int64_t>(s_hi) + (1LL << 22)) >> 23;
        return clamp_int32(rounded);
    }
}

// 5. 4-prime Garner CRT reconstruction + Phase 0 output + final rounded writeback
__global__ void ntt_crt_finalize_kernel(
    const int32_t* __restrict__ input,
    const uint32_t* __restrict__ work,
    int32_t* __restrict__ outChunk,
    uint32_t ntt_len,
    uint32_t stride_j,
    uint32_t orig_frames,
    uint32_t start_frame,
    uint32_t valid_per_block,
    uint32_t is_float_output)
{
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= valid_per_block) return;

    uint32_t blk = blockIdx.y >> 3u;
    uint32_t phase = blockIdx.y & 7u;
    uint32_t local_n = blk * valid_per_block + t;
    uint32_t n = start_frame + local_n;
    if (n >= orig_frames) return;

    if (phase == 0u) {
        int32_t x = input[n];
        if (is_float_output != 0u) {
            outChunk[static_cast<uint64_t>(local_n) * 8ULL] = __float_as_int(ldexpf(static_cast<float>(x), -31));
        } else {
            outChunk[static_cast<uint64_t>(local_n) * 8ULL] = x;
        }
        return;
    }

    uint32_t ph = phase - 1u;
    uint64_t base = static_cast<uint64_t>((blk * 7u + ph) * 4u) * static_cast<uint64_t>(ntt_len)
                  + static_cast<uint64_t>(stride_j + t);
    uint32_t r0 = work[base];
    uint32_t r1 = work[base + static_cast<uint64_t>(ntt_len)];
    uint32_t r2 = work[base + 2ULL * static_cast<uint64_t>(ntt_len)];
    uint32_t r3 = work[base + 3ULL * static_cast<uint64_t>(ntt_len)];

    // 4-prime CRT reconstruction via Garner's algorithm (division-free, Montgomery multiplications only)
    constexpr uint32_t p0 = 2130706433u;
    constexpr uint32_t p1 = 2113929217u, p1ni = 2113929215u;
    constexpr uint32_t p2 = 2088763393u, p2ni = 2088763391u;
    constexpr uint32_t p3 = 2013265921u, p3ni = 2013265919u;

    uint32_t v0 = r0;

    uint32_t v0_m1 = (v0 >= p1) ? (v0 - p1) : v0;
    uint32_t v1 = ntt_mont_mul(ntt_sub_mod(r1, v0_m1, p1), 256u, p1, p1ni);

    uint32_t v0_m2 = (v0 >= p2) ? (v0 - p2) : v0;
    uint32_t v1_m2 = (v1 >= p2) ? (v1 - p2) : v1;
    uint32_t x01_m2 = ntt_add_mod(v0_m2, ntt_mont_mul(v1_m2, 358351901u, p2, p2ni), p2);
    uint32_t v2 = ntt_mont_mul(ntt_sub_mod(r2, x01_m2, p2), 835496858u, p2, p2ni);

    uint32_t v0_m3 = (v0 >= p3) ? (v0 - p3) : v0;
    uint32_t v1_m3 = (v1 >= p3) ? (v1 - p3) : v1;
    uint32_t v2_m3 = (v2 >= p3) ? (v2 - p3) : v2;
    uint32_t t3 = ntt_add_mod(v0_m3, ntt_mont_mul(v1_m3, 1628508434u, p3, p3ni), p3);
    uint32_t x012_m3 = ntt_add_mod(t3, ntt_mont_mul(v2_m3, 1327860723u, p3, p3ni), p3);
    uint32_t v3 = ntt_mont_mul(ntt_sub_mod(r3, x012_m3, p3), 1917415620u, p3, p3ni);

    // 128-bit unsigned integer X = v0 + v1*p0 + v2*(p0*p1) + v3*(p0*p1*p2)
    constexpr uint64_t P0P1      = 4504162581568552961ULL;
    constexpr uint64_t P0P1P2_HI = 0x000000001e663900ULL;
    constexpr uint64_t P0P1P2_LO = 0xb98c800179800001ULL;
    constexpr uint64_t P_HI      = 0x0e3feab875601501ULL;
    constexpr uint64_t P_LO      = 0x6a808001f1800001ULL;
    constexpr uint64_t P_HALF_HI = 0x071ff55c3ab00a80ULL;
    constexpr uint64_t P_HALF_LO = 0xb5404000f8c00000ULL;

    uint64_t x_lo = static_cast<uint64_t>(v0) + static_cast<uint64_t>(v1) * static_cast<uint64_t>(p0);
    uint64_t x_hi = 0ULL;

    // += v2 * (p0 * p1)
    uint64_t lo2 = static_cast<uint64_t>(v2) * P0P1;
    uint64_t hi2 = __umul64hi(static_cast<uint64_t>(v2), P0P1);
    uint64_t sum_lo = x_lo + lo2;
    x_hi += hi2 + (sum_lo < x_lo ? 1ULL : 0ULL);
    x_lo = sum_lo;

    // += v3 * (p0 * p1 * p2)
    uint64_t lo3 = static_cast<uint64_t>(v3) * P0P1P2_LO;
    uint64_t hi3 = __umul64hi(static_cast<uint64_t>(v3), P0P1P2_LO) + static_cast<uint64_t>(v3) * P0P1P2_HI;
    sum_lo = x_lo + lo3;
    x_hi += hi3 + (sum_lo < x_lo ? 1ULL : 0ULL);
    x_lo = sum_lo;

    // Convert to signed range [-P/2, P/2]
    bool neg = (x_hi > P_HALF_HI) || (x_hi == P_HALF_HI && x_lo > P_HALF_LO);
    uint64_t abs_hi, abs_lo;
    if (neg) {
        uint64_t borrow = (P_LO < x_lo) ? 1ULL : 0ULL;
        abs_lo = P_LO - x_lo;
        abs_hi = P_HI - x_hi - borrow;
    } else {
        abs_lo = x_lo;
        abs_hi = x_hi;
    }

    outChunk[static_cast<uint64_t>(local_n) * 8ULL + static_cast<uint64_t>(phase)] =
        finalize_output_u128(neg, abs_hi, abs_lo, is_float_output);
}

inline int trailingZeros32(uint32_t v) {
    int c = 0;
    while (v > 1u && (v & 1u) == 0u) {
        v >>= 1u;
        ++c;
    }
    return c;
}

} // namespace

namespace cuda_fir {

cudaError_t launchFirUltraPackedStereo(
    const int16_t* d_inputL,
    const int16_t* d_inputR,
    const FilterCoeff* d_coeffsPacked,
    const FilterCoeff* d_centerCoeff,
    int32_t* d_outLChunk,
    int32_t* d_outRChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t paddedInputSize,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t chunkFrames,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream)
{
    uint32_t threadsX = (chunkFrames + 1u) / 2u;
    uint32_t blockX = 64u;
    dim3 block(blockX, 1, 1);
    dim3 grid((threadsX + blockX - 1u) / blockX, 8, 1);
    fir_packed_2x_kernel<FilterCoeff, true, 0><<<grid, block, 0, stream>>>(
        d_inputL, d_inputR, d_coeffsPacked, d_centerCoeff, d_outLChunk, d_outRChunk,
        strideJ, dDiv8, paddedInputSize, origFrames, startFrame, chunkFrames, segmentSize, isFloatOutput);
    return cudaGetLastError();
}

cudaError_t launchFirUltraPackedMono(
    const int16_t* d_inputL,
    const FilterCoeff* d_coeffsPacked,
    const FilterCoeff* d_centerCoeff,
    int32_t* d_outLChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t paddedInputSize,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t chunkFrames,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream)
{
    uint32_t threadsX = (chunkFrames + 1u) / 2u;
    uint32_t blockX = 64u;
    dim3 block(blockX, 1, 1);
    dim3 grid((threadsX + blockX - 1u) / blockX, 8, 1);
    fir_packed_2x_kernel<FilterCoeff, false, 0><<<grid, block, 0, stream>>>(
        d_inputL, d_inputL, d_coeffsPacked, d_centerCoeff, d_outLChunk, d_outLChunk,
        strideJ, dDiv8, paddedInputSize, origFrames, startFrame, chunkFrames, segmentSize, isFloatOutput);
    return cudaGetLastError();
}

cudaError_t launchFirBalancedPackedStereo(
    const int16_t* d_inputL,
    const int16_t* d_inputR,
    const BalancedCoeff* d_coeffsPacked,
    const BalancedCoeff* d_centerCoeff,
    int32_t* d_outLChunk,
    int32_t* d_outRChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t paddedInputSize,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t chunkFrames,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream)
{
    uint32_t threadsX = (chunkFrames + 1u) / 2u;
    uint32_t blockX = 64u;
    dim3 block(blockX, 1, 1);
    dim3 grid((threadsX + blockX - 1u) / blockX, 8, 1);
    fir_packed_2x_kernel<BalancedCoeff, true, 17><<<grid, block, 0, stream>>>(
        d_inputL, d_inputR, d_coeffsPacked, d_centerCoeff, d_outLChunk, d_outRChunk,
        strideJ, dDiv8, paddedInputSize, origFrames, startFrame, chunkFrames, segmentSize, isFloatOutput);
    return cudaGetLastError();
}

cudaError_t launchFirBalancedPackedMono(
    const int16_t* d_inputL,
    const BalancedCoeff* d_coeffsPacked,
    const BalancedCoeff* d_centerCoeff,
    int32_t* d_outLChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t paddedInputSize,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t chunkFrames,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream)
{
    uint32_t threadsX = (chunkFrames + 1u) / 2u;
    uint32_t blockX = 64u;
    dim3 block(blockX, 1, 1);
    dim3 grid((threadsX + blockX - 1u) / blockX, 8, 1);
    fir_packed_2x_kernel<BalancedCoeff, false, 17><<<grid, block, 0, stream>>>(
        d_inputL, d_inputL, d_coeffsPacked, d_centerCoeff, d_outLChunk, d_outLChunk,
        strideJ, dDiv8, paddedInputSize, origFrames, startFrame, chunkFrames, segmentSize, isFloatOutput);
    return cudaGetLastError();
}

cudaError_t launchFirBlockSum(
    const int16_t* d_input,
    const FilterCoeff* d_coeffs,
    int32_t* d_outChunk,
    uint32_t numTaps,
    uint32_t paddedInputSize,
    uint32_t startOutputIndex,
    uint32_t chunkOutputs,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream)
{
    uint32_t blockX = 64u;
    dim3 block(blockX, 1, 1);
    dim3 grid((chunkOutputs + blockX - 1u) / blockX, 1, 1);
    fir_block_sum_kernel<<<grid, block, 0, stream>>>(
        d_input, d_coeffs, d_outChunk, numTaps, paddedInputSize,
        startOutputIndex, chunkOutputs, segmentSize, isFloatOutput);
    return cudaGetLastError();
}

cudaError_t launchNttLoadInput(
    const int32_t* d_input,
    uint32_t* d_inNTT,
    uint32_t nttLen,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t validPerBlock,
    uint32_t batchBlocks,
    cudaStream_t stream)
{
    uint32_t blockX = 256u;
    dim3 block(blockX, 1, 1);
    dim3 grid((nttLen + blockX - 1u) / blockX, batchBlocks, 1);
    ntt_load_input_kernel<<<grid, block, 0, stream>>>(
        d_input, d_inNTT, nttLen, strideJ, dDiv8, origFrames, startFrame, validPerBlock);
    return cudaGetLastError();
}

cudaError_t launchForwardNTT(
    uint32_t* d_data,
    const uint32_t* d_twFwd,
    uint32_t nttLen,
    uint32_t numRows,
    cudaStream_t stream)
{
    int logL = trailingZeros32(nttLen);
    int topLog = logL;
    const uint32_t blockX = 256u;

    while (topLog - 11 >= 3) {
        uint32_t logQ = static_cast<uint32_t>(topLog - 3);
        uint32_t width = nttLen >> 3u;
        dim3 grid((width + blockX - 1u) / blockX, numRows, 1);
        ntt_dif_radix8_kernel<<<grid, dim3(blockX, 1, 1), 0, stream>>>(d_data, d_twFwd, nttLen, logQ);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        topLog -= 3;
    }
    if (topLog - 11 == 2) {
        uint32_t logQ = static_cast<uint32_t>(topLog - 2);
        uint32_t width = nttLen >> 2u;
        dim3 grid((width + blockX - 1u) / blockX, numRows, 1);
        ntt_dif_radix4_kernel<<<grid, dim3(blockX, 1, 1), 0, stream>>>(d_data, d_twFwd, nttLen, logQ);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        topLog -= 2;
    } else if (topLog - 11 == 1) {
        uint32_t logQ = static_cast<uint32_t>(topLog - 1);
        uint32_t width = nttLen >> 1u;
        dim3 grid((width + blockX - 1u) / blockX, numRows, 1);
        ntt_dif_radix2_kernel<<<grid, dim3(blockX, 1, 1), 0, stream>>>(d_data, d_twFwd, nttLen, logQ);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        topLog -= 1;
    }

    dim3 tgGrid(nttLen >> 11u, numRows, 1);
    ntt_dif_tg2048_kernel<<<tgGrid, dim3(256, 1, 1), 0, stream>>>(d_data, d_twFwd, nttLen);
    return cudaGetLastError();
}

cudaError_t launchNttPointwiseMul(
    const uint32_t* d_inNTT,
    const uint32_t* d_filterNTT,
    uint32_t* d_work,
    uint32_t nttLen,
    uint32_t batchBlocks,
    cudaStream_t stream)
{
    uint32_t blockX = 256u;
    dim3 grid((nttLen + blockX - 1u) / blockX, batchBlocks * 4u, 1);
    ntt_pointwise_mul_kernel<<<grid, dim3(blockX, 1, 1), 0, stream>>>(d_inNTT, d_filterNTT, d_work, nttLen);
    return cudaGetLastError();
}

cudaError_t launchInverseNTT(
    uint32_t* d_data,
    const uint32_t* d_twInv,
    uint32_t nttLen,
    uint32_t numRows,
    cudaStream_t stream)
{
    int logL = trailingZeros32(nttLen);
    const uint32_t blockX = 256u;

    dim3 tgGrid(nttLen >> 11u, numRows, 1);
    ntt_dit_tg2048_kernel<<<tgGrid, dim3(256, 1, 1), 0, stream>>>(d_data, d_twInv, nttLen);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    int curLog = 11;
    while (logL - curLog >= 3) {
        uint32_t logQ = static_cast<uint32_t>(curLog);
        uint32_t width = nttLen >> 3u;
        dim3 grid((width + blockX - 1u) / blockX, numRows, 1);
        ntt_dit_radix8_kernel<<<grid, dim3(blockX, 1, 1), 0, stream>>>(d_data, d_twInv, nttLen, logQ);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        curLog += 3;
    }
    if (logL - curLog == 2) {
        uint32_t logQ = static_cast<uint32_t>(curLog);
        uint32_t width = nttLen >> 2u;
        dim3 grid((width + blockX - 1u) / blockX, numRows, 1);
        ntt_dit_radix4_kernel<<<grid, dim3(blockX, 1, 1), 0, stream>>>(d_data, d_twInv, nttLen, logQ);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        curLog += 2;
    } else if (logL - curLog == 1) {
        uint32_t logQ = static_cast<uint32_t>(curLog);
        uint32_t width = nttLen >> 1u;
        dim3 grid((width + blockX - 1u) / blockX, numRows, 1);
        ntt_dit_radix2_kernel<<<grid, dim3(blockX, 1, 1), 0, stream>>>(d_data, d_twInv, nttLen, logQ);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        curLog += 1;
    }
    return cudaSuccess;
}

cudaError_t launchNttCrtFinalize(
    const int32_t* d_input,
    const uint32_t* d_work,
    int32_t* d_outChunk,
    uint32_t nttLen,
    uint32_t strideJ,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t validPerBlock,
    uint32_t batchBlocks,
    uint32_t isFloatOutput,
    cudaStream_t stream)
{
    uint32_t blockX = 256u;
    dim3 grid((validPerBlock + blockX - 1u) / blockX, batchBlocks * 8u, 1);
    ntt_crt_finalize_kernel<<<grid, dim3(blockX, 1, 1), 0, stream>>>(
        d_input, d_work, d_outChunk, nttLen, strideJ, origFrames, startFrame, validPerBlock, isFloatOutput);
    return cudaGetLastError();
}

} // namespace cuda_fir
