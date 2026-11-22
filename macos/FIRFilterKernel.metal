//
//  FIRFilterKernel.metal
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#include <metal_stdlib>
using namespace metal;

// Coefficient type (must match Swift/C++ layout)
struct FilterCoeff {
    long    hi; // High integer component (scaled integer value)
    float   lo; // Low residual component (fractional remainder, FP32)
    int     padding;
};

// Balanced mode coefficient type (32-bit int + 32-bit float = 8 bytes)
struct BalancedCoeff {
    int     hi;
    float   lo;
};

// Online pairwise adder (Levels=16 supports up to 65,536 segments)
template <int Levels>
struct PairwiseAdderT {
    float acc[Levels];
    uint32_t mask;
    
    void init() {
        mask = 0;
        for (int i = 0; i < Levels; ++i) {
            acc[i] = 0.0f;
        }
    }
    
    void add(float val) {
        float carry = val;
        for (int i = 0; i < Levels; ++i) {
            if ((mask & (1u << i)) == 0) {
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
    
    float get_sum() {
        float sum = 0.0f;
        for (int i = 0; i < Levels; ++i) {
            if ((mask & (1u << i)) != 0) {
                sum += acc[i];
            }
        }
        return sum;
    }
};

// Shared final rounding & format conversion for Ultra / Balanced modes (ScaleDiff=0: 50-bit scale, ScaleDiff=17: 33-bit scale)
template <int ScaleDiff>
inline int32_t finalize_output(long final_hi, float final_lo, uint is_float_output) {
    constexpr int full_scale_exp = 62 - ScaleDiff;
    constexpr long int_shift     = 31 - ScaleDiff;
    constexpr long int_bias      = 1LL << (int_shift - 1);

    if (is_float_output != 0) {
        // For |final_hi| <= 2^24, (float)final_hi is exact, ensuring 0.5 ULP rounding even for small cancelled values
        if (final_hi >= -(1LL << 24) && final_hi <= (1LL << 24)) {
            float val_float = ldexp((float)final_hi + final_lo, -full_scale_exp);
            return as_type<int32_t>(val_float);
        }

        float lo_floor = floor(final_lo);
        float frac = final_lo - lo_floor;
        bool has_frac = (frac > 0.0f);

        long combined_int = final_hi + (long)lo_floor;
        if (combined_int >= -(1LL << 24) && combined_int <= (1LL << 24)) {
            float val_float = ldexp((float)combined_int + frac, -full_scale_exp);
            return as_type<int32_t>(val_float);
        }

        bool neg = (combined_int < 0);
        ulong abs_int;
        if (!neg) {
            abs_int = (ulong)combined_int;
        } else if (!has_frac) {
            abs_int = (ulong)(-(combined_int + 1)) + 1ULL;
        } else {
            // Since combined_int + frac < 0 and 0 < frac < 1, |val| = (-combined_int - 1) + (1 - frac)
            abs_int = (ulong)(-(combined_int + 1));
        }

        // abs_int >= 2^24 guarantees msb_bit >= 24, 1 <= shift <= 40
        int msb_bit = 63 - (int)clz(abs_int);
        int shift = msb_bit - 23;

        // Top 24-bit IEEE 754 Float32 significand (normalized integer including implicit leading 1) and truncated lower bits
        ulong mant = abs_int >> shift;
        ulong rem_bits = abs_int & ((1ULL << shift) - 1ULL);
        ulong half_ulp = 1ULL << (shift - 1);

        // IEEE 754 Round-to-Nearest-Even:
        // Round up if the truncated remainder exceeds 0.5 ULP (rem_bits > half_ulp, or rem_bits == half_ulp with has_frac),
        // or if it is an exact tie at 0.5 ULP and the LSB of mant is odd
        if ((rem_bits > half_ulp) || ((rem_bits == half_ulp) && (has_frac || ((mant & 1ULL) != 0ULL)))) {
            mant += 1ULL;
        }

        float val_float = ldexp((float)mant, shift - full_scale_exp);
        if (neg) {
            val_float = -val_float;
        }
        return as_type<int32_t>(val_float);
    } else {
        long combined = final_hi + (long)floor(final_lo);
        long rounded_long = (combined + int_bias) >> int_shift;
        return (int32_t)clamp(rounded_long, -2147483648LL, 2147483647LL);
    }
}

// Single-tap multiply-accumulate helper for boundary taps
template <typename CoeffT, bool IsStereo>
inline void accum_edge_tap(
    int m0,
    bool hasN1,
    uint input_size,
    CoeffT c,
    device const int16_t* inputL,
    device const int16_t* inputR,
    thread float& sL0, thread long& hiL0,
    thread float& sL1, thread long& hiL1,
    thread float& sR0, thread long& hiR0,
    thread float& sR1, thread long& hiR1)
{
    if (m0 >= 0 && m0 < (int)input_size) {
        int32_t xL = inputL[m0];
        sL0 += (float)xL * c.lo;
        hiL0 += (long)xL * (long)c.hi;
        if (IsStereo) {
            int32_t xR = inputR[m0];
            sR0 += (float)xR * c.lo;
            hiR0 += (long)xR * (long)c.hi;
        }
    }
    int m1 = m0 + 1;
    if (hasN1 && m1 >= 0 && m1 < (int)input_size) {
        int32_t xL = inputL[m1];
        sL1 += (float)xL * c.lo;
        hiL1 += (long)xL * (long)c.hi;
        if (IsStereo) {
            int32_t xR = inputR[m1];
            sR1 += (float)xR * c.lo;
            hiR1 += (long)xR * (long)c.hi;
        }
    }
}

// Shared Ultra / Balanced kernel: Phase-0 fast path + phase-packed contiguous coefficients + 2-frame x (Stereo/Mono) coefficient sharing
template <typename CoeffT, bool IsStereo, int ScaleDiff>
kernel void fir_packed_2x_kernel(
    device const int16_t* inputL [[buffer(0)]],
    device const int16_t* inputR [[buffer(1)]],
    device const CoeffT* coeffsPacked [[buffer(2)]], // [7][strideJ], index (p-1)*strideJ + j
    device const CoeffT* centerCoeff [[buffer(3)]],  // coeffs[D]
    device int32_t* outL [[buffer(4)]],
    device int32_t* outR [[buffer(5)]],
    constant uint& strideJ [[buffer(6)]],
    constant uint& dDiv8 [[buffer(7)]],
    constant uint& input_size [[buffer(8)]],
    constant uint& end_frame [[buffer(9)]],
    constant uint& start_frame [[buffer(10)]],
    constant uint& segment_size [[buffer(11)]],
    constant uint& is_float_output [[buffer(12)]],
    constant uint& out_base_frame [[buffer(13)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n0 = gid.x * 2 + start_frame;
    uint p = gid.y; // 0..7
    if (n0 >= end_frame) return;
    bool hasN1 = (n0 + 1 < end_frame);
    ulong out0 = (ulong)(n0 - out_base_frame) * 8ULL;

    if (p == 0) {
        CoeffT c = centerCoeff[0];
        int32_t xL0 = inputL[n0];
        outL[out0] = finalize_output<ScaleDiff>((long)xL0 * (long)c.hi, (float)xL0 * c.lo, is_float_output);
        if (IsStereo) {
            int32_t xR0 = inputR[n0];
            outR[out0] = finalize_output<ScaleDiff>((long)xR0 * (long)c.hi, (float)xR0 * c.lo, is_float_output);
        }
        if (hasN1) {
            uint n1 = n0 + 1;
            ulong out1 = out0 + 8ULL;
            int32_t xL1 = inputL[n1];
            outL[out1] = finalize_output<ScaleDiff>((long)xL1 * (long)c.hi, (float)xL1 * c.lo, is_float_output);
            if (IsStereo) {
                int32_t xR1 = inputR[n1];
                outR[out1] = finalize_output<ScaleDiff>((long)xR1 * (long)c.hi, (float)xR1 * c.lo, is_float_output);
            }
        }
        return;
    }

    device const CoeffT* pc = coeffsPacked + (p - 1) * strideJ;

    int base = (int)(n0 + dDiv8);
    int j_lo = max(0, base - (int)input_size + 1);
    int j_hi = min((int)strideJ - 1, base + (hasN1 ? 1 : 0));

    PairwiseAdderT<16> addL0, addL1, addR0, addR1;
    addL0.init(); addL1.init();
    if (IsStereo) { addR0.init(); addR1.init(); }
    long hiL0 = 0, hiL1 = 0, hiR0 = 0, hiR1 = 0;

    int fast_lo = max(0, base - (int)input_size + 2);
    int fast_hi = min((int)strideJ - 1, base);
    int seg_step = max(1, (int)segment_size);

    for (int seg = j_lo; seg <= j_hi; seg += seg_step) {
        int seg_end = min(seg + seg_step - 1, j_hi);
        float sL0a = 0, sL0b = 0, sL1a = 0, sL1b = 0;
        float sR0a = 0, sR0b = 0, sR1a = 0, sR1b = 0;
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
                sL0a += (float)L_0  * c0.lo + (float)L_m1 * c1.lo; sL0b += (float)L_m2 * c2.lo + (float)L_m3 * c3.lo;
                sL1a += (float)L_p1 * c0.lo + (float)L_0  * c1.lo; sL1b += (float)L_m1 * c2.lo + (float)L_m2 * c3.lo;
                hiL0 += (long)L_0  * (long)c0.hi + (long)L_m1 * (long)c1.hi + (long)L_m2 * (long)c2.hi + (long)L_m3 * (long)c3.hi;
                hiL1 += (long)L_p1 * (long)c0.hi + (long)L_0  * (long)c1.hi + (long)L_m1 * (long)c2.hi + (long)L_m2 * (long)c3.hi;

                if (IsStereo) {
                    int32_t R_p1 = inputR[m0 + 1], R_0 = inputR[m0], R_m1 = inputR[m0 - 1], R_m2 = inputR[m0 - 2], R_m3 = inputR[m0 - 3];
                    sR0a += (float)R_0  * c0.lo + (float)R_m1 * c1.lo; sR0b += (float)R_m2 * c2.lo + (float)R_m3 * c3.lo;
                    sR1a += (float)R_p1 * c0.lo + (float)R_0  * c1.lo; sR1b += (float)R_m1 * c2.lo + (float)R_m2 * c3.lo;
                    hiR0 += (long)R_0  * (long)c0.hi + (long)R_m1 * (long)c1.hi + (long)R_m2 * (long)c2.hi + (long)R_m3 * (long)c3.hi;
                    hiR1 += (long)R_p1 * (long)c0.hi + (long)R_0  * (long)c1.hi + (long)R_m1 * (long)c2.hi + (long)R_m2 * (long)c3.hi;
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

    outL[out0 + (ulong)p] = finalize_output<ScaleDiff>(hiL0, addL0.get_sum(), is_float_output);
    if (IsStereo) {
        outR[out0 + (ulong)p] = finalize_output<ScaleDiff>(hiR0, addR0.get_sum(), is_float_output);
    }
    if (hasN1) {
        ulong out1 = out0 + 8ULL;
        outL[out1 + (ulong)p] = finalize_output<ScaleDiff>(hiL1, addL1.get_sum(), is_float_output);
        if (IsStereo) {
            outR[out1 + (ulong)p] = finalize_output<ScaleDiff>(hiR1, addR1.get_sum(), is_float_output);
        }
    }
}

template [[host_name("fir_ultra_packed_stereo_2x2")]]
kernel void fir_packed_2x_kernel<FilterCoeff, true, 0>(
    device const int16_t*, device const int16_t*, device const FilterCoeff*, device const FilterCoeff*,
    device int32_t*, device int32_t*, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, constant uint&, constant uint&, constant uint&, uint2);

template [[host_name("fir_ultra_packed_mono_2x1")]]
kernel void fir_packed_2x_kernel<FilterCoeff, false, 0>(
    device const int16_t*, device const int16_t*, device const FilterCoeff*, device const FilterCoeff*,
    device int32_t*, device int32_t*, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, constant uint&, constant uint&, constant uint&, uint2);

template [[host_name("fir_balanced_packed_stereo_2x2")]]
kernel void fir_packed_2x_kernel<BalancedCoeff, true, 17>(
    device const int16_t*, device const int16_t*, device const BalancedCoeff*, device const BalancedCoeff*,
    device int32_t*, device int32_t*, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, constant uint&, constant uint&, constant uint&, uint2);

template [[host_name("fir_balanced_packed_mono_2x1")]]
kernel void fir_packed_2x_kernel<BalancedCoeff, false, 17>(
    device const int16_t*, device const int16_t*, device const BalancedCoeff*, device const BalancedCoeff*,
    device int32_t*, device int32_t*, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, constant uint&, constant uint&, constant uint&, uint2);

// ============================================================================
// Ultimate mode: 4-prime NTT + Garner CRT (exact fixed-point convolution: 90-bit coeffs, 32-bit input)
// ============================================================================

constant uint NTT_PRIMES[4]    = { 2130706433u, 2113929217u, 2088763393u, 2013265921u };
constant uint NTT_P_NEG_INV[4] = { 2130706431u, 2113929215u, 2088763391u, 2013265919u };

inline uint ntt_add_mod(uint a, uint b, uint p) {
    uint s = a + b;
    return (s >= p) ? (s - p) : s;
}

inline uint ntt_sub_mod(uint a, uint b, uint p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

// Montgomery multiplication: a * b * 2^(-32) mod p (inputs a, b in [0, p), output in [0, p))
inline uint ntt_mont_mul(uint a, uint b, uint p, uint p_neg_inv) {
    ulong t = (ulong)a * (ulong)b;
    uint m = (uint)t * p_neg_inv;
    uint res = (uint)((t + (ulong)m * (ulong)p) >> 32);
    return (res >= p) ? (res - p) : res;
}

// 1. Overlap-Save input block loader (expands 32-bit signed integer input across 4 primes; |x| <= 2^31 < 2*p_m)
kernel void ntt_load_input_kernel(
    device const int32_t* input [[buffer(0)]],
    device uint* inNTT [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    constant uint& stride_j [[buffer(3)]],
    constant uint& d_div8 [[buffer(4)]],
    constant uint& orig_frames [[buffer(5)]],
    constant uint& start_frame [[buffer(6)]],
    constant uint& valid_per_block [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint blk = gid.y;
    if (i >= ntt_len) return;

    int srcIdx = (int)(start_frame + blk * valid_per_block) + (int)d_div8 - (int)stride_j + (int)i;
    int x = (srcIdx >= 0 && srcIdx < (int)orig_frames) ? input[srcIdx] : 0;

    ulong base = (ulong)(blk * 4u) * (ulong)ntt_len + (ulong)i;
    if (x >= 0) {
        uint ux = (uint)x;
        for (uint m = 0; m < 4u; ++m) {
            uint p = NTT_PRIMES[m];
            inNTT[base + (ulong)m * (ulong)ntt_len] = (ux >= p) ? (ux - p) : ux;
        }
    } else {
        uint mag = 0u - (uint)x; // Exact |x| in [1, 2^31], including INT32_MIN
        for (uint m = 0; m < 4u; ++m) {
            uint p = NTT_PRIMES[m];
            uint r = (mag >= p) ? (mag - p) : mag;
            inNTT[base + (ulong)m * (ulong)ntt_len] = (r == 0u) ? 0u : (p - r);
        }
    }
}

// 2a. Forward NTT (DIF) Radix-8 stage (fuses 3 stages: half = 4q, 2q, q)
kernel void ntt_dif_radix8_kernel(
    device uint* data [[buffer(0)]],
    device const uint* twFwd [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    constant uint& log_q [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint q = 1u << log_q;
    uint row = gid.y;
    uint m = row & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    uint blk = gid.x >> log_q;
    uint j = gid.x & (q - 1u);
    ulong base = (ulong)row * (ulong)ntt_len + (ulong)(blk << (log_q + 3u)) + (ulong)j;
    device const uint* tw = twFwd + (ulong)m * (ulong)ntt_len;

    uint x0 = data[base];
    uint x1 = data[base + q];
    uint x2 = data[base + 2u * q];
    uint x3 = data[base + 3u * q];
    uint x4 = data[base + 4u * q];
    uint x5 = data[base + 5u * q];
    uint x6 = data[base + 6u * q];
    uint x7 = data[base + 7u * q];

    // Stage 1: half = 4q
    uint u0 = ntt_add_mod(x0, x4, p); uint u4 = ntt_mont_mul(ntt_sub_mod(x0, x4, p), tw[4u * q + j], p, pni);
    uint u1 = ntt_add_mod(x1, x5, p); uint u5 = ntt_mont_mul(ntt_sub_mod(x1, x5, p), tw[5u * q + j], p, pni);
    uint u2 = ntt_add_mod(x2, x6, p); uint u6 = ntt_mont_mul(ntt_sub_mod(x2, x6, p), tw[6u * q + j], p, pni);
    uint u3 = ntt_add_mod(x3, x7, p); uint u7 = ntt_mont_mul(ntt_sub_mod(x3, x7, p), tw[7u * q + j], p, pni);

    // Stage 2: half = 2q
    uint w20 = tw[2u * q + j];
    uint w21 = tw[3u * q + j];
    uint v0 = ntt_add_mod(u0, u2, p); uint v2 = ntt_mont_mul(ntt_sub_mod(u0, u2, p), w20, p, pni);
    uint v1 = ntt_add_mod(u1, u3, p); uint v3 = ntt_mont_mul(ntt_sub_mod(u1, u3, p), w21, p, pni);
    uint v4 = ntt_add_mod(u4, u6, p); uint v6 = ntt_mont_mul(ntt_sub_mod(u4, u6, p), w20, p, pni);
    uint v5 = ntt_add_mod(u5, u7, p); uint v7 = ntt_mont_mul(ntt_sub_mod(u5, u7, p), w21, p, pni);

    // Stage 3: half = q
    uint w1 = tw[q + j];
    data[base]          = ntt_add_mod(v0, v1, p); data[base + q]      = ntt_mont_mul(ntt_sub_mod(v0, v1, p), w1, p, pni);
    data[base + 2u * q] = ntt_add_mod(v2, v3, p); data[base + 3u * q] = ntt_mont_mul(ntt_sub_mod(v2, v3, p), w1, p, pni);
    data[base + 4u * q] = ntt_add_mod(v4, v5, p); data[base + 5u * q] = ntt_mont_mul(ntt_sub_mod(v4, v5, p), w1, p, pni);
    data[base + 6u * q] = ntt_add_mod(v6, v7, p); data[base + 7u * q] = ntt_mont_mul(ntt_sub_mod(v6, v7, p), w1, p, pni);
}

// 2b. Forward NTT (DIF) Radix-4 stage (half = 2q, q)
kernel void ntt_dif_radix4_kernel(
    device uint* data [[buffer(0)]],
    device const uint* twFwd [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    constant uint& log_q [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint q = 1u << log_q;
    uint row = gid.y;
    uint m = row & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    uint blk = gid.x >> log_q;
    uint j = gid.x & (q - 1u);
    ulong base = (ulong)row * (ulong)ntt_len + (ulong)(blk << (log_q + 2u)) + (ulong)j;
    device const uint* tw = twFwd + (ulong)m * (ulong)ntt_len;

    uint x0 = data[base];
    uint x1 = data[base + q];
    uint x2 = data[base + 2u * q];
    uint x3 = data[base + 3u * q];

    uint t0 = ntt_add_mod(x0, x2, p); uint t2 = ntt_mont_mul(ntt_sub_mod(x0, x2, p), tw[2u * q + j], p, pni);
    uint t1 = ntt_add_mod(x1, x3, p); uint t3 = ntt_mont_mul(ntt_sub_mod(x1, x3, p), tw[3u * q + j], p, pni);

    uint w1 = tw[q + j];
    data[base]          = ntt_add_mod(t0, t1, p); data[base + q]      = ntt_mont_mul(ntt_sub_mod(t0, t1, p), w1, p, pni);
    data[base + 2u * q] = ntt_add_mod(t2, t3, p); data[base + 3u * q] = ntt_mont_mul(ntt_sub_mod(t2, t3, p), w1, p, pni);
}

// 2c. Forward NTT (DIF) Radix-2 stage (half = q)
kernel void ntt_dif_radix2_kernel(
    device uint* data [[buffer(0)]],
    device const uint* twFwd [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    constant uint& log_q [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint q = 1u << log_q;
    uint row = gid.y;
    uint m = row & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    uint blk = gid.x >> log_q;
    uint j = gid.x & (q - 1u);
    ulong base = (ulong)row * (ulong)ntt_len + (ulong)(blk << (log_q + 1u)) + (ulong)j;
    device const uint* tw = twFwd + (ulong)m * (ulong)ntt_len;

    uint u = data[base];
    uint v = data[base + q];
    data[base]     = ntt_add_mod(u, v, p);
    data[base + q] = ntt_mont_mul(ntt_sub_mod(u, v, p), tw[q + j], p, pni);
}

// 2d. Forward NTT (DIF) bottom 11 stages (2048-point) fused in threadgroup shared memory (256 threads/TG)
kernel void ntt_dif_tg2048_kernel(
    device uint* data [[buffer(0)]],
    device const uint* twFwd [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint s[2048];
    uint row = tg_id.y;
    uint m = row & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    device uint* rowData = data + (ulong)row * (ulong)ntt_len + (ulong)tg_id.x * 2048ULL;
    device const uint* tw = twFwd + (ulong)m * (ulong)ntt_len;

    for (uint k = 0; k < 8u; ++k) {
        s[tid + k * 256u] = rowData[tid + k * 256u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int st = 10; st >= 0; --st) {
        uint half_len = 1u << (uint)st;
        uint mask = half_len - 1u;
        for (uint b = 0; b < 4u; ++b) {
            uint lane = tid + b * 256u;
            uint blk = lane >> (uint)st;
            uint j = lane & mask;
            uint idx = (blk << (uint)(st + 1)) + j;
            uint u = s[idx];
            uint v = s[idx + half_len];
            s[idx] = ntt_add_mod(u, v, p);
            s[idx + half_len] = ntt_mont_mul(ntt_sub_mod(u, v, p), tw[half_len + j], p, pni);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = 0; k < 8u; ++k) {
        rowData[tid + k * 256u] = s[tid + k * 256u];
    }
}

// 3. Frequency-domain pointwise multiplication (loads input NTT once and multiplies across all 7 filter phases)
kernel void ntt_pointwise_mul_kernel(
    device const uint* inNTT [[buffer(0)]],
    device const uint* filterNTT [[buffer(1)]],
    device uint* work [[buffer(2)]],
    constant uint& ntt_len [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    if (i >= ntt_len) return;
    uint bm = gid.y; // blk * 4 + m
    uint blk = bm >> 2u;
    uint m = bm & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    uint a = inNTT[(ulong)bm * (ulong)ntt_len + (ulong)i];
    ulong filterBase = (ulong)m * (ulong)ntt_len + (ulong)i;
    ulong workBase = (ulong)(blk * 28u + m) * (ulong)ntt_len + (ulong)i;
    ulong phaseStride = 4ULL * (ulong)ntt_len;

    for (uint ph = 0; ph < 7u; ++ph) {
        uint h = filterNTT[filterBase + (ulong)ph * phaseStride];
        work[workBase + (ulong)ph * phaseStride] = ntt_mont_mul(a, h, p, pni);
    }
}

// 4a. Inverse NTT (DIT) bottom 11 stages (2048-point) fused in threadgroup shared memory (256 threads/TG)
kernel void ntt_dit_tg2048_kernel(
    device uint* data [[buffer(0)]],
    device const uint* twInv [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint s[2048];
    uint row = tg_id.y;
    uint m = row & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    device uint* rowData = data + (ulong)row * (ulong)ntt_len + (ulong)tg_id.x * 2048ULL;
    device const uint* tw = twInv + (ulong)m * (ulong)ntt_len;

    for (uint k = 0; k < 8u; ++k) {
        s[tid + k * 256u] = rowData[tid + k * 256u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0; st <= 10u; ++st) {
        uint half_len = 1u << st;
        uint mask = half_len - 1u;
        for (uint b = 0; b < 4u; ++b) {
            uint lane = tid + b * 256u;
            uint blk = lane >> st;
            uint j = lane & mask;
            uint idx = (blk << (st + 1u)) + j;
            uint u = s[idx];
            uint v = ntt_mont_mul(s[idx + half_len], tw[half_len + j], p, pni);
            s[idx] = ntt_add_mod(u, v, p);
            s[idx + half_len] = ntt_sub_mod(u, v, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = 0; k < 8u; ++k) {
        rowData[tid + k * 256u] = s[tid + k * 256u];
    }
}

// 4b. Inverse NTT (DIT) Radix-2 stage (half = q)
kernel void ntt_dit_radix2_kernel(
    device uint* data [[buffer(0)]],
    device const uint* twInv [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    constant uint& log_q [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint q = 1u << log_q;
    uint row = gid.y;
    uint m = row & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    uint blk = gid.x >> log_q;
    uint j = gid.x & (q - 1u);
    ulong base = (ulong)row * (ulong)ntt_len + (ulong)(blk << (log_q + 1u)) + (ulong)j;
    device const uint* tw = twInv + (ulong)m * (ulong)ntt_len;

    uint u = data[base];
    uint v = ntt_mont_mul(data[base + q], tw[q + j], p, pni);
    data[base]     = ntt_add_mod(u, v, p);
    data[base + q] = ntt_sub_mod(u, v, p);
}

// 4c. Inverse NTT (DIT) Radix-4 stage (half = q, 2q)
kernel void ntt_dit_radix4_kernel(
    device uint* data [[buffer(0)]],
    device const uint* twInv [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    constant uint& log_q [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint q = 1u << log_q;
    uint row = gid.y;
    uint m = row & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    uint blk = gid.x >> log_q;
    uint j = gid.x & (q - 1u);
    ulong base = (ulong)row * (ulong)ntt_len + (ulong)(blk << (log_q + 2u)) + (ulong)j;
    device const uint* tw = twInv + (ulong)m * (ulong)ntt_len;

    uint x0 = data[base];
    uint x1 = data[base + q];
    uint x2 = data[base + 2u * q];
    uint x3 = data[base + 3u * q];

    uint w1 = tw[q + j];
    uint m1 = ntt_mont_mul(x1, w1, p, pni); uint t0 = ntt_add_mod(x0, m1, p); uint t1 = ntt_sub_mod(x0, m1, p);
    uint m3 = ntt_mont_mul(x3, w1, p, pni); uint t2 = ntt_add_mod(x2, m3, p); uint t3 = ntt_sub_mod(x2, m3, p);

    uint u2 = ntt_mont_mul(t2, tw[2u * q + j], p, pni); data[base]     = ntt_add_mod(t0, u2, p); data[base + 2u * q] = ntt_sub_mod(t0, u2, p);
    uint u3 = ntt_mont_mul(t3, tw[3u * q + j], p, pni); data[base + q] = ntt_add_mod(t1, u3, p); data[base + 3u * q] = ntt_sub_mod(t1, u3, p);
}

// 4d. Inverse NTT (DIT) Radix-8 stage (half = q, 2q, 4q)
kernel void ntt_dit_radix8_kernel(
    device uint* data [[buffer(0)]],
    device const uint* twInv [[buffer(1)]],
    constant uint& ntt_len [[buffer(2)]],
    constant uint& log_q [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint q = 1u << log_q;
    uint row = gid.y;
    uint m = row & 3u;
    uint p = NTT_PRIMES[m];
    uint pni = NTT_P_NEG_INV[m];

    uint blk = gid.x >> log_q;
    uint j = gid.x & (q - 1u);
    ulong base = (ulong)row * (ulong)ntt_len + (ulong)(blk << (log_q + 3u)) + (ulong)j;
    device const uint* tw = twInv + (ulong)m * (ulong)ntt_len;

    uint x0 = data[base];
    uint x1 = data[base + q];
    uint x2 = data[base + 2u * q];
    uint x3 = data[base + 3u * q];
    uint x4 = data[base + 4u * q];
    uint x5 = data[base + 5u * q];
    uint x6 = data[base + 6u * q];
    uint x7 = data[base + 7u * q];

    // Stage 1: half = q
    uint w1 = tw[q + j];
    uint m1 = ntt_mont_mul(x1, w1, p, pni); uint v0 = ntt_add_mod(x0, m1, p); uint v1 = ntt_sub_mod(x0, m1, p);
    uint m3 = ntt_mont_mul(x3, w1, p, pni); uint v2 = ntt_add_mod(x2, m3, p); uint v3 = ntt_sub_mod(x2, m3, p);
    uint m5 = ntt_mont_mul(x5, w1, p, pni); uint v4 = ntt_add_mod(x4, m5, p); uint v5 = ntt_sub_mod(x4, m5, p);
    uint m7 = ntt_mont_mul(x7, w1, p, pni); uint v6 = ntt_add_mod(x6, m7, p); uint v7 = ntt_sub_mod(x6, m7, p);

    // Stage 2: half = 2q
    uint w20 = tw[2u * q + j];
    uint w21 = tw[3u * q + j];
    uint n2 = ntt_mont_mul(v2, w20, p, pni); uint u0 = ntt_add_mod(v0, n2, p); uint u2 = ntt_sub_mod(v0, n2, p);
    uint n3 = ntt_mont_mul(v3, w21, p, pni); uint u1 = ntt_add_mod(v1, n3, p); uint u3 = ntt_sub_mod(v1, n3, p);
    uint n6 = ntt_mont_mul(v6, w20, p, pni); uint u4 = ntt_add_mod(v4, n6, p); uint u6 = ntt_sub_mod(v4, n6, p);
    uint n7 = ntt_mont_mul(v7, w21, p, pni); uint u5 = ntt_add_mod(v5, n7, p); uint u7 = ntt_sub_mod(v5, n7, p);

    // Stage 3: half = 4q
    uint z4 = ntt_mont_mul(u4, tw[4u * q + j], p, pni); data[base]          = ntt_add_mod(u0, z4, p); data[base + 4u * q] = ntt_sub_mod(u0, z4, p);
    uint z5 = ntt_mont_mul(u5, tw[5u * q + j], p, pni); data[base + q]      = ntt_add_mod(u1, z5, p); data[base + 5u * q] = ntt_sub_mod(u1, z5, p);
    uint z6 = ntt_mont_mul(u6, tw[6u * q + j], p, pni); data[base + 2u * q] = ntt_add_mod(u2, z6, p); data[base + 6u * q] = ntt_sub_mod(u2, z6, p);
    uint z7 = ntt_mont_mul(u7, tw[7u * q + j], p, pni); data[base + 3u * q] = ntt_add_mod(u3, z7, p); data[base + 7u * q] = ntt_sub_mod(u3, z7, p);
}

// Final rounding and format conversion for 128-bit signed integer (scale 2^90 x 32-bit input -> full scale 2^118)
inline int32_t finalize_output_u128(bool neg, ulong abs_hi, ulong abs_lo, uint is_float_output) {
    constexpr int full_scale_exp = 118; // 90 (coeff scale) + 31 (32-bit int) - 3 (1/8)

    if (is_float_output != 0u) {
        if (abs_hi == 0ULL && abs_lo == 0ULL) {
            return 0;
        }
        int msb_bit = (abs_hi != 0ULL) ? (127 - (int)clz(abs_hi)) : (63 - (int)clz(abs_lo));
        if (msb_bit <= 23) {
            float val_float = ldexp((float)abs_lo, -full_scale_exp);
            if (neg) val_float = -val_float;
            return as_type<int32_t>(val_float);
        }

        int shift = msb_bit - 23; // 1 .. 99
        uint mant;
        if (shift >= 64) {
            mant = (uint)(abs_hi >> (shift - 64));
        } else {
            mant = (uint)((abs_lo >> shift) | (abs_hi << (64 - shift)));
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

        float val_float = ldexp((float)mant, shift - full_scale_exp);
        if (neg) val_float = -val_float;
        return as_type<int32_t>(val_float);
    } else {
        // Int32 output: floor((signed_val + 2^86) / 2^87) = (s_hi + 2^22) >> 23
        ulong s_lo, s_hi;
        if (!neg) {
            s_lo = abs_lo;
            s_hi = abs_hi;
        } else {
            s_lo = ~abs_lo + 1ULL;
            s_hi = ~abs_hi + (s_lo == 0ULL ? 1ULL : 0ULL);
        }
        long rounded = ((long)s_hi + (1LL << 22)) >> 23;
        return (int32_t)clamp(rounded, -2147483648LL, 2147483647LL);
    }
}

// 5. 4-prime Garner CRT reconstruction + Phase-0 output + final rounding and store
kernel void ntt_crt_finalize_kernel(
    device const int32_t* input [[buffer(0)]],
    device const uint* work [[buffer(1)]],
    device int32_t* output [[buffer(2)]],
    constant uint& ntt_len [[buffer(3)]],
    constant uint& stride_j [[buffer(4)]],
    constant uint& end_frame [[buffer(5)]],
    constant uint& start_frame [[buffer(6)]],
    constant uint& valid_per_block [[buffer(7)]],
    constant uint& is_float_output [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint t = gid.x;
    if (t >= valid_per_block) return;

    uint blk = gid.y >> 3u;
    uint phase = gid.y & 7u;
    uint local_n = blk * valid_per_block + t;
    uint n = start_frame + local_n;
    if (n >= end_frame) return;

    if (phase == 0u) {
        int32_t x = input[n];
        if (is_float_output != 0u) {
            output[(ulong)local_n * 8ULL] = as_type<int32_t>(ldexp((float)x, -31));
        } else {
            output[(ulong)local_n * 8ULL] = x;
        }
        return;
    }

    uint ph = phase - 1u;
    ulong base = (ulong)((blk * 7u + ph) * 4u) * (ulong)ntt_len + (ulong)(stride_j + t);
    uint r0 = work[base];
    uint r1 = work[base + (ulong)ntt_len];
    uint r2 = work[base + 2ULL * (ulong)ntt_len];
    uint r3 = work[base + 3ULL * (ulong)ntt_len];

    // 4-prime CRT reconstruction via Garner's algorithm (division-free, Montgomery multiplication only)
    constexpr uint p0 = 2130706433u;
    constexpr uint p1 = 2113929217u, p1ni = 2113929215u;
    constexpr uint p2 = 2088763393u, p2ni = 2088763391u;
    constexpr uint p3 = 2013265921u, p3ni = 2013265919u;

    uint v0 = r0;

    uint v0_m1 = (v0 >= p1) ? (v0 - p1) : v0;
    uint v1 = ntt_mont_mul(ntt_sub_mod(r1, v0_m1, p1), 256u, p1, p1ni);

    uint v0_m2 = (v0 >= p2) ? (v0 - p2) : v0;
    uint v1_m2 = (v1 >= p2) ? (v1 - p2) : v1;
    uint x01_m2 = ntt_add_mod(v0_m2, ntt_mont_mul(v1_m2, 358351901u, p2, p2ni), p2);
    uint v2 = ntt_mont_mul(ntt_sub_mod(r2, x01_m2, p2), 835496858u, p2, p2ni);

    uint v0_m3 = (v0 >= p3) ? (v0 - p3) : v0;
    uint v1_m3 = (v1 >= p3) ? (v1 - p3) : v1;
    uint v2_m3 = (v2 >= p3) ? (v2 - p3) : v2;
    uint t3 = ntt_add_mod(v0_m3, ntt_mont_mul(v1_m3, 1628508434u, p3, p3ni), p3);
    uint x012_m3 = ntt_add_mod(t3, ntt_mont_mul(v2_m3, 1327860723u, p3, p3ni), p3);
    uint v3 = ntt_mont_mul(ntt_sub_mod(r3, x012_m3, p3), 1917415620u, p3, p3ni);

    // 128-bit unsigned integer X = v0 + v1*p0 + v2*(p0*p1) + v3*(p0*p1*p2)
    constexpr ulong P0P1      = 4504162581568552961ULL;
    constexpr ulong P0P1P2_HI = 0x000000001e663900ULL;
    constexpr ulong P0P1P2_LO = 0xb98c800179800001ULL;
    constexpr ulong P_HI      = 0x0e3feab875601501ULL;
    constexpr ulong P_LO      = 0x6a808001f1800001ULL;
    constexpr ulong P_HALF_HI = 0x071ff55c3ab00a80ULL;
    constexpr ulong P_HALF_LO = 0xb5404000f8c00000ULL;

    ulong x_lo = (ulong)v0 + (ulong)v1 * (ulong)p0;
    ulong x_hi = 0ULL;

    // += v2 * (p0 * p1)
    ulong lo2 = (ulong)v2 * P0P1;
    ulong hi2 = mulhi((ulong)v2, P0P1);
    ulong sum_lo = x_lo + lo2;
    x_hi += hi2 + (sum_lo < x_lo ? 1ULL : 0ULL);
    x_lo = sum_lo;

    // += v3 * (p0 * p1 * p2)
    ulong lo3 = (ulong)v3 * P0P1P2_LO;
    ulong hi3 = mulhi((ulong)v3, P0P1P2_LO) + (ulong)v3 * P0P1P2_HI;
    sum_lo = x_lo + lo3;
    x_hi += hi3 + (sum_lo < x_lo ? 1ULL : 0ULL);
    x_lo = sum_lo;

    // Convert to signed range [-P/2, P/2]
    bool neg = (x_hi > P_HALF_HI) || (x_hi == P_HALF_HI && x_lo > P_HALF_LO);
    ulong abs_hi, abs_lo;
    if (neg) {
        ulong borrow = (P_LO < x_lo) ? 1ULL : 0ULL;
        abs_lo = P_LO - x_lo;
        abs_hi = P_HI - x_hi - borrow;
    } else {
        abs_lo = x_lo;
        abs_hi = x_hi;
    }

    output[(ulong)local_n * 8ULL + (ulong)phase] = finalize_output_u128(neg, abs_hi, abs_lo, is_float_output);
}


