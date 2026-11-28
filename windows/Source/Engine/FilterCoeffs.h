//
//  FilterCoeffs.h
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#pragma once
#include <cstdint>

// Conventional mode coefficient type (int64_t hi + float lo + padding = 16 bytes)
struct alignas(8) FilterCoeff {
    int64_t hi;
    float   lo;
    int32_t padding;
};
static_assert(sizeof(FilterCoeff) == 16, "FilterCoeff must be 16 bytes");

// FIR filter window function types
enum FilterWindowType : int32_t {
    FilterWindowHann     = 0, // Hann window (default)
    FilterWindowKaiser15 = 1, // Kaiser window (beta = 15.0)
    FilterWindowKaiser18 = 2, // Kaiser window (beta = 18.0)
    FilterWindowKaiser22 = 3  // Kaiser window (beta = 22.0)
};

// Windowed 8x oversampling FIR filter coefficient generation for Conventional mode
// Returns false if aborted by cancellation, or true upon completion
bool createFilterCoeff(int tapNum, int32_t windowType, FilterCoeff* dest, volatile int32_t* cancelFlag = nullptr);

// Filter coefficient and twiddle factor generation for NTT mode (4-prime NTT + CRT, 90-bit fixed-point coeffs, 16/24/32-bit input)
// destPacked layout: [7 phases (p=1..7)][4 primes][nttLen] (populates j < strideJ in a zero-padded buffer)
bool createFilterCoeffNTT(int tapNum, int32_t windowType, uint32_t nttLen, uint32_t* destPacked, volatile int32_t* cancelFlag = nullptr);

// twFwd / twInv layout: [4 primes][nttLen] (Montgomery form)
bool fillNTTTwiddles(uint32_t nttLen, uint32_t* twFwd, uint32_t* twInv, volatile int32_t* cancelFlag = nullptr);
