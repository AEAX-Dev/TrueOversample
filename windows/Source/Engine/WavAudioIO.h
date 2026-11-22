//
//  WavAudioIO.h
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct WavHeaderInfo {
    uint16_t formatTag = 0;      // 1 = PCM, 3 = IEEE Float
    uint16_t channels = 0;
    uint32_t sampleRate = 0;
    uint16_t bitsPerSample = 0;
    uint16_t validBitsPerSample = 0;
    uint16_t blockAlign = 0;
    uint64_t dataOffset = 0;
    uint64_t dataSize = 0;
    uint64_t totalFrames = 0;
};

struct WavAudioData {
    uint16_t formatTag = 0;      // 1 = PCM, 3 = IEEE Float
    uint32_t sampleRate = 0;
    uint16_t channels = 0;
    uint16_t bitsPerSample = 0;
    uint16_t validBitsPerSample = 0;
    uint64_t frameCount = 0;
    std::vector<std::vector<int32_t>> channelSamples; // Left-justified full-scale 32-bit signed integers
};

// Parses WAV (RIFF / RF64) header
bool readWavHeader(const std::wstring& path, WavHeaderInfo& outInfo, std::wstring& errorMsg);

// Reads an entire WAV file and returns per-channel left-justified full-scale Int32 sample arrays
bool readWavFileAsInt32(const std::wstring& path, WavAudioData& outAudio, std::wstring& errorMsg);

// Reads up to maxFrames from the start or end of a WAV file (for adjacent-track gapless padding)
bool readWavEdgeFrames(
    const std::wstring& path,
    bool fromEnd,
    size_t maxFrames,
    uint32_t expectedSampleRate,
    uint16_t expectedChannels,
    std::vector<std::vector<int32_t>>& outChannels);

// Writes 8x oversampled output as 32-bit Int or 32-bit Float WAV (automatically switches to RF64 over 4 GB)
bool writeOversampledWav(
    const std::wstring& outputPath,
    const std::vector<std::vector<int32_t>>& outputChannels,
    size_t outputStartFrame,
    size_t numFrames,
    uint32_t targetSampleRate,
    bool isFloatOutput,
    std::wstring& errorMsg);
