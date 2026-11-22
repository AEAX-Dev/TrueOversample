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

// Ultra mode coefficient type (int64_t hi + float lo + padding)
struct FilterCoeff {
    int64_t hi;
    float   lo;
    int32_t padding;
};

// Balanced mode coefficient type (32-bit int + 32-bit float = 8 bytes)
struct BalancedCoeff {
    int32_t hi;
    float   lo;
};

// Thread-safe cancellation flag operations (shared between Swift and C++)
void cancelFlagSet(uint8_t* flag, bool value);
bool cancelFlagLoad(const uint8_t* flag);

// FIR filter window function types
enum FilterWindowType : int32_t {
    FilterWindowHann     = 0, // Hann window (default)
    FilterWindowKaiser15 = 1, // Kaiser window (beta = 15.0)
    FilterWindowKaiser22 = 2  // Kaiser window (beta = 22.0)
};

// Windowed 8x oversampling FIR filter coefficient generation (overloaded by coefficient type)
// Returns false if aborted by cancellation, or true upon completion
bool createFilterCoeff(int tapNum, int32_t windowType, FilterCoeff* dest, const uint8_t* cancelFlag);
bool createFilterCoeff(int tapNum, int32_t windowType, BalancedCoeff* dest, const uint8_t* cancelFlag);

// Filter coefficient and twiddle factor generation for Ultimate mode (NTT + 4-prime CRT, 90-bit fixed-point coeffs, 16/24/32-bit input)
// destPacked layout: [7 phases (p=1..7)][4 primes][nttLen] (populates j < strideJ in a zero-padded buffer)
bool createFilterCoeffNTT(int tapNum, int32_t windowType, uint32_t nttLen, uint32_t* destPacked, const uint8_t* cancelFlag);
// twFwd / twInv layout: [4 primes][nttLen] (Montgomery form)
bool fillNTTTwiddles(uint32_t nttLen, uint32_t* twFwd, uint32_t* twInv, const uint8_t* cancelFlag);

#endif // FILTER_COEFFS_H
