//
//  FilterCoeffs.h
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#ifndef FILTER_COEFFS_H
#define FILTER_COEFFS_H

#include <stdint.h>

// Conventional mode coefficient type (int64_t hi + float lo + padding)
struct FilterCoeff {
    int64_t hi;
    float   lo;
    int32_t padding;
};

// Thread-safe cancellation flag operations (shared between Swift and C++)
void cancelFlagSet(uint8_t* flag, bool value);
bool cancelFlagLoad(const uint8_t* flag);

// FIR filter window function types
enum FilterWindowType : int32_t {
    FilterWindowHann     = 0, // Hann window (default)
    FilterWindowKaiser15 = 1, // Kaiser window (beta = 15.0)
    FilterWindowKaiser18 = 2, // Kaiser window (beta = 18.0)
    FilterWindowKaiser22 = 3  // Kaiser window (beta = 22.0)
};

// Windowed 8x oversampling FIR filter coefficient generation for Conventional mode
// Returns false if aborted by cancellation, or true upon completion
bool createFilterCoeff(int tapNum, int32_t windowType, FilterCoeff* dest, const uint8_t* cancelFlag);

// Filter coefficient and twiddle factor generation for NTT mode (4-prime NTT + CRT, 90-bit fixed-point coeffs, 16/24/32-bit input)
// destPacked layout: [7 phases (p=1..7)][4 primes][nttLen] (populates j < strideJ in a zero-padded buffer)
bool createFilterCoeffNTT(int tapNum, int32_t windowType, uint32_t nttLen, uint32_t* destPacked, const uint8_t* cancelFlag);
// twFwd / twInv layout: [4 primes][nttLen] (Montgomery form)
bool fillNTTTwiddles(uint32_t nttLen, uint32_t* twFwd, uint32_t* twInv, const uint8_t* cancelFlag);

// CPU (ARM Neon / scalar fallback) 4-prime NTT + Garner CRT engine (bit-exact with Metal GPU NTT)
// Transforms filterNTT [28 * nttLen] in-place via Forward NTT (DIF)
bool forwardNTTFilterCPU(uint32_t* filterNTT, const uint32_t* twFwd, uint32_t nttLen, const uint8_t* cancelFlag);
// Processes one Overlap-Save block for a single channel on CPU:
//   inNTT: scratch buffer of [4 * nttLen], work: scratch buffer of [28 * nttLen], output: [validFrames * 8]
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
    const uint8_t* cancelFlag
);

#endif // FILTER_COEFFS_H
