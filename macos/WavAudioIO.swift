//
//  WavAudioIO.swift
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

import Foundation
import AVFoundation
import Metal

extension Data {
    mutating func appendValue<T>(_ value: T) {
        var val = value
        Swift.withUnsafeBytes(of: &val) { ptr in
            self.append(contentsOf: ptr)
        }
    }
}

struct LoadedWavAudio {
    let inputBuffers: [MTLBuffer]
    let cpuInputChannels: [[Int32]]
    let channels: Int
    let sampleRate: Double
    let frameCount: Int
    let leftPadCount: Int
    let totalInputFrames: Int
}

enum WavAudioIO {
    static func detectWavFormat(url: URL) -> (sampleRate: Int?, bitDepth: Int?, isFloatPCM: Bool) {
        guard let audioFile = try? AVAudioFile(forReading: url) else { return (nil, nil, false) }
        let asbd = audioFile.fileFormat.streamDescription.pointee
        guard asbd.mFormatID == kAudioFormatLinearPCM, asbd.mBitsPerChannel > 0 else {
            return (nil, nil, false)
        }
        let sampleRate = asbd.mSampleRate > 0 ? Int(asbd.mSampleRate.rounded()) : nil
        let isFloat = (asbd.mFormatFlags & kLinearPCMFormatFlagIsFloat) != 0
        return (sampleRate, Int(asbd.mBitsPerChannel), isFloat)
    }

    /// Reads up to maxFrames from the start or end of the specified WAV file as 32-bit signed integers (left-justified full-scale Int32).
    /// Returns nil if the sample rate or channel count does not match, or if reading fails.
    private static func readAudioEdgeFrames(
        from url: URL,
        fromEnd: Bool,
        maxFrames: Int,
        expectedSampleRate: Double,
        expectedChannels: Int,
        cancellationToken: CancellationToken
    ) -> [[Int32]]? {
        guard maxFrames > 0, !cancellationToken.isCancelled else { return nil }
        guard let audioFile = try? AVAudioFile(forReading: url, commonFormat: .pcmFormatInt32, interleaved: false) else { return nil }
        let format = audioFile.processingFormat
        let channels = Int(format.channelCount)
        let totalFrames = Int(audioFile.length)
        guard channels == expectedChannels,
              abs(format.sampleRate - expectedSampleRate) < 0.5,
              totalFrames > 0 else {
            return nil
        }

        let framesToRead = min(maxFrames, totalFrames)
        audioFile.framePosition = fromEnd ? AVAudioFramePosition(totalFrames - framesToRead) : 0

        let chunkCapacity = min(framesToRead, 65536)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(chunkCapacity)) else {
            return nil
        }

        var result = Array(repeating: [Int32](), count: channels)
        for c in 0..<channels {
            result[c].reserveCapacity(framesToRead)
        }

        var remaining = framesToRead
        while remaining > 0 {
            if cancellationToken.isCancelled { return nil }
            let toRead = AVAudioFrameCount(min(remaining, chunkCapacity))
            buffer.frameLength = 0
            do {
                try audioFile.read(into: buffer, frameCount: toRead)
            } catch {
                return nil
            }
            let actual = Int(buffer.frameLength)
            if actual == 0 { break }
            guard let int32Data = buffer.int32ChannelData else { return nil }
            for c in 0..<channels {
                let ptr = int32Data[c]
                for i in 0..<actual {
                    result[c].append(ptr[i])
                }
            }
            remaining -= actual
        }

        return result[0].isEmpty ? nil : result
    }

    /// Collects up to padFrames of audio data (32-bit signed integers, left-justified full-scale Int32) from adjacent tracks.
    /// If an adjacent track is shorter than padFrames, continues scanning further tracks as long as the format matches.
    static func collectAdjacentPadding(
        allUrls: [URL],
        currentIndex: Int,
        fromPrevious: Bool,
        padFrames: Int,
        sampleRate: Double,
        channels: Int,
        cancellationToken: CancellationToken
    ) -> [[Int32]] {
        guard padFrames > 0, channels > 0, !cancellationToken.isCancelled else {
            return Array(repeating: [], count: channels)
        }

        var segments: [[[Int32]]] = []
        var needed = padFrames
        var idx = fromPrevious ? (currentIndex - 1) : (currentIndex + 1)

        while needed > 0 && idx >= 0 && idx < allUrls.count {
            if cancellationToken.isCancelled {
                return Array(repeating: [], count: channels)
            }
            guard let slice = readAudioEdgeFrames(
                from: allUrls[idx],
                fromEnd: fromPrevious,
                maxFrames: needed,
                expectedSampleRate: sampleRate,
                expectedChannels: channels,
                cancellationToken: cancellationToken
            ) else {
                // Stop here on format mismatch or read failure to avoid breaking continuity
                break
            }
            let readCount = slice[0].count
            guard readCount > 0 else { break }
            segments.append(slice)
            needed -= readCount
            idx += fromPrevious ? -1 : 1
        }

        if segments.isEmpty || cancellationToken.isCancelled {
            return Array(repeating: [], count: channels)
        }

        if fromPrevious {
            segments.reverse()
        }

        let totalCollected = segments.reduce(0) { $0 + $1[0].count }
        var combined = Array(repeating: [Int32](), count: channels)
        for c in 0..<channels {
            combined[c].reserveCapacity(totalCollected)
            for seg in segments {
                combined[c].append(contentsOf: seg[c])
            }
        }
        return combined
    }

    /// Reads a WAV file directly into GPU-shared MTLBuffers (or CPU Int32 arrays for CPU NTT mode),
    /// with optional adjacent-track gapless padding and tail zero padding
    static func loadInputBuffers(
        inputUrl: URL,
        fileIndex: Int,
        allInputUrls: [URL],
        useAdjacentTrackPadding: Bool,
        tapCount: Int,
        precisionMode: PrecisionMode,
        tailZeroPad: Int,
        engine: FIRFilterEngine?,
        cancellationToken: CancellationToken
    ) throws -> LoadedWavAudio {
        let useNTTInput32 = precisionMode.usesNTT
        let useCPUInput = (engine == nil)
        let audioFile = try AVAudioFile(forReading: inputUrl, commonFormat: .pcmFormatInt32, interleaved: false)
        let fileAsbd = audioFile.fileFormat.streamDescription.pointee
        let fileRequiresNTT = ((fileAsbd.mFormatFlags & kLinearPCMFormatFlagIsFloat) != 0)
            || (fileAsbd.mBitsPerChannel > 16)
        if fileRequiresNTT && !precisionMode.usesNTT {
            throw NSError(domain: "TrueOversample", code: 2, userInfo: [NSLocalizedDescriptionKey: localized("24-bit / 32-bit WAV files can only be processed in NTT mode (Default / Compatible)")])
        }

        let format = audioFile.processingFormat
        let channels = Int(format.channelCount)
        let sampleRate = format.sampleRate
        let expectedFrames = Int(audioFile.length)

        guard sampleRate > 0 else {
            throw NSError(domain: "TrueOversample", code: 1, userInfo: [NSLocalizedDescriptionKey: localized("Invalid WAV file sample rate")])
        }
        guard expectedFrames > 0 else {
            throw NSError(domain: "TrueOversample", code: 1, userInfo: [NSLocalizedDescriptionKey: localized("WAV file is empty")])
        }

        // When gapless adjacent-track referencing is enabled, collect audio from neighboring tracks instead of zero-padding the edges
        var leftPadChannels: [[Int32]] = []
        var rightPadChannels: [[Int32]] = []
        if useAdjacentTrackPadding && allInputUrls.count > 1 {
            let padFrames = (tapCount - 1) / 16
            leftPadChannels = collectAdjacentPadding(
                allUrls: allInputUrls,
                currentIndex: fileIndex,
                fromPrevious: true,
                padFrames: padFrames,
                sampleRate: sampleRate,
                channels: channels,
                cancellationToken: cancellationToken
            )
            if cancellationToken.isCancelled { throw ProcessingCancelledError() }
            rightPadChannels = collectAdjacentPadding(
                allUrls: allInputUrls,
                currentIndex: fileIndex,
                fromPrevious: false,
                padFrames: padFrames,
                sampleRate: sampleRate,
                channels: channels,
                cancellationToken: cancellationToken
            )
            if cancellationToken.isCancelled { throw ProcessingCancelledError() }
        }

        let leftPadCount = leftPadChannels.first?.count ?? 0
        let rightPadCount = rightPadChannels.first?.count ?? 0
        let bufferCapacityFrames = leftPadCount + expectedFrames + rightPadCount + tailZeroPad
        let sampleStride = useNTTInput32 ? MemoryLayout<Int32>.stride : MemoryLayout<Int16>.stride

        var inputBuffers: [MTLBuffer] = []
        var cpuInputChannels: [[Int32]] = []
        if useCPUInput {
            cpuInputChannels = (0..<channels).map { _ in [Int32](repeating: 0, count: bufferCapacityFrames) }
        } else {
            inputBuffers.reserveCapacity(channels)
            for _ in 0..<channels {
                guard let buf = engine?.makeSharedBuffer(byteLength: bufferCapacityFrames * sampleStride) else {
                    throw NSError(domain: "TrueOversample", code: 2, userInfo: [NSLocalizedDescriptionKey: localized("Failed to allocate GPU input buffer")])
                }
                inputBuffers.append(buf)
            }
        }

        // Write leading padding
        if leftPadCount > 0 {
            if useCPUInput {
                for c in 0..<channels {
                    cpuInputChannels[c].replaceSubrange(0..<leftPadCount, with: leftPadChannels[c])
                }
            } else if useNTTInput32 {
                for c in 0..<channels {
                    let dst = inputBuffers[c].contents().bindMemory(to: Int32.self, capacity: bufferCapacityFrames)
                    leftPadChannels[c].withUnsafeBufferPointer { src in
                        if let base = src.baseAddress {
                            dst.initialize(from: base, count: leftPadCount)
                        }
                    }
                }
            } else {
                for c in 0..<channels {
                    let dst = inputBuffers[c].contents().bindMemory(to: Int16.self, capacity: bufferCapacityFrames)
                    let pad = leftPadChannels[c]
                    for i in 0..<leftPadCount {
                        dst[i] = Int16(pad[i] >> 16)
                    }
                }
            }
        }

        // Read main WAV audio data
        let readChunkCapacity = min(expectedFrames, 65536)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(readChunkCapacity)) else {
            throw NSError(domain: "TrueOversample", code: 2, userInfo: [NSLocalizedDescriptionKey: localized("Failed to allocate audio buffer")])
        }

        var actualFrames = 0
        var remainingFrames = expectedFrames
        while remainingFrames > 0 {
            if cancellationToken.isCancelled { throw ProcessingCancelledError() }
            let toRead = AVAudioFrameCount(min(remainingFrames, readChunkCapacity))
            buffer.frameLength = 0
            try audioFile.read(into: buffer, frameCount: toRead)
            let actual = Int(buffer.frameLength)
            if actual == 0 { break }
            guard let int32Data = buffer.int32ChannelData else {
                throw NSError(domain: "TrueOversample", code: 2, userInfo: [NSLocalizedDescriptionKey: localized("Failed to decode WAV file")])
            }
            let writeOffset = leftPadCount + actualFrames
            if useCPUInput {
                for c in 0..<channels {
                    cpuInputChannels[c].withUnsafeMutableBufferPointer { dst in
                        if let base = dst.baseAddress {
                            (base + writeOffset).update(from: int32Data[c], count: actual)
                        }
                    }
                }
            } else if useNTTInput32 {
                for c in 0..<channels {
                    let dst = inputBuffers[c].contents().bindMemory(to: Int32.self, capacity: bufferCapacityFrames)
                    (dst + writeOffset).initialize(from: int32Data[c], count: actual)
                }
            } else {
                for c in 0..<channels {
                    let dst = inputBuffers[c].contents().bindMemory(to: Int16.self, capacity: bufferCapacityFrames)
                    let src = int32Data[c]
                    for i in 0..<actual {
                        dst[writeOffset + i] = Int16(src[i] >> 16)
                    }
                }
            }
            actualFrames += actual
            remainingFrames -= actual
        }

        if cancellationToken.isCancelled { throw ProcessingCancelledError() }
        guard actualFrames > 0 else {
            throw NSError(domain: "TrueOversample", code: 1, userInfo: [NSLocalizedDescriptionKey: localized("WAV file is empty")])
        }

        // Write trailing padding and extra zero padding for Packed mode
        let rightPadOffset = leftPadCount + actualFrames
        if rightPadCount > 0 {
            if useCPUInput {
                for c in 0..<channels {
                    cpuInputChannels[c].replaceSubrange(rightPadOffset..<(rightPadOffset + rightPadCount), with: rightPadChannels[c])
                }
            } else if useNTTInput32 {
                for c in 0..<channels {
                    let dst = inputBuffers[c].contents().bindMemory(to: Int32.self, capacity: bufferCapacityFrames)
                    rightPadChannels[c].withUnsafeBufferPointer { src in
                        if let base = src.baseAddress {
                            (dst + rightPadOffset).initialize(from: base, count: rightPadCount)
                        }
                    }
                }
            } else {
                for c in 0..<channels {
                    let dst = inputBuffers[c].contents().bindMemory(to: Int16.self, capacity: bufferCapacityFrames)
                    let pad = rightPadChannels[c]
                    for i in 0..<rightPadCount {
                        dst[rightPadOffset + i] = Int16(pad[i] >> 16)
                    }
                }
            }
        }
        if tailZeroPad > 0 && !useCPUInput {
            let zeroOffset = rightPadOffset + rightPadCount
            for c in 0..<channels {
                let dst = inputBuffers[c].contents().bindMemory(to: Int16.self, capacity: bufferCapacityFrames)
                (dst + zeroOffset).initialize(repeating: 0, count: tailZeroPad)
            }
        }

        return LoadedWavAudio(
            inputBuffers: inputBuffers,
            cpuInputChannels: cpuInputChannels,
            channels: channels,
            sampleRate: sampleRate,
            frameCount: actualFrames,
            leftPadCount: leftPadCount,
            totalInputFrames: leftPadCount + actualFrames + rightPadCount
        )
    }
}

/// Streams interleaved 32-bit Int / Float WAV (RIFF or RF64) output via a temporary file,
/// atomically moving it to the final path on completion and cleaning up on failure or cancellation.
final class StreamingWavWriter {
    let targetSampleRate: UInt32
    private let outputUrl: URL
    private let tempUrl: URL
    private let channels: Int
    private let expectedOutFrames: Int
    private let isFloat: Bool
    private let bytesPerSample = 4 // 32bit
    private let writeChunkFrames = 524_288 // ~4 MB (for 32-bit stereo)
    private let fileHandle: FileHandle
    private var chunkData: Data
    private var totalWrittenOutFrames = 0
    private var isFileClosed = false
    private var movedToFinal = false
    private var isCleanedUp = false

    init(
        outputUrl: URL,
        sourceSampleRate: Double,
        channels: Int,
        sourceFrameCount: Int,
        isFloat: Bool,
        cancellationToken: CancellationToken
    ) throws {
        // Create output WAV header (UInt32 WAV for >2GB, RF64 for >4GB)
        let targetSampleRate64 = UInt64((sourceSampleRate * 8.0).rounded())
        let numFrames = sourceFrameCount * 8
        let byteRate64 = targetSampleRate64 * UInt64(channels) * UInt64(bytesPerSample)
        guard targetSampleRate64 > 0,
              targetSampleRate64 <= UInt64(UInt32.max),
              byteRate64 <= UInt64(UInt32.max) else {
            throw NSError(domain: "TrueOversample", code: 1, userInfo: [NSLocalizedDescriptionKey: localized("Output sample rate exceeds the WAV format limit")])
        }
        let targetSampleRate = UInt32(targetSampleRate64)
        let dataSize = UInt64(numFrames) * UInt64(channels) * UInt64(bytesPerSample)
        let useRF64 = (36 + dataSize) > UInt64(UInt32.max)

        var headerData = Data()
        headerData.reserveCapacity(useRF64 ? 80 : 44)

        let formatCode: UInt16 = isFloat ? 3 : 1 // 3 = IEEE Float, 1 = PCM (Int)
        let byteRate = UInt32(byteRate64)
        let blockAlign = UInt16(channels * bytesPerSample)

        if useRF64 {
            // RF64 (EBU Tech 3306) header (80 bytes)
            headerData.append("RF64".data(using: .utf8)!)
            headerData.appendValue(UInt32.max.littleEndian)
            headerData.append("WAVE".data(using: .utf8)!)

            headerData.append("ds64".data(using: .utf8)!)
            headerData.appendValue(UInt32(28).littleEndian) // ds64 chunk size
            headerData.appendValue(UInt64(72 + dataSize).littleEndian) // RF64 total size - 8
            headerData.appendValue(dataSize.littleEndian)              // data chunk size
            headerData.appendValue(UInt64(numFrames).littleEndian)     // sample frame count
            headerData.appendValue(UInt32(0).littleEndian)             // table length
        } else {
            // Standard RIFF/WAVE header (44 bytes)
            headerData.append("RIFF".data(using: .utf8)!)
            headerData.appendValue(UInt32(36 + dataSize).littleEndian)
            headerData.append("WAVE".data(using: .utf8)!)
        }

        headerData.append("fmt ".data(using: .utf8)!)
        headerData.appendValue(UInt32(16).littleEndian) // fmt chunk size (16)
        headerData.appendValue(formatCode.littleEndian)
        headerData.appendValue(UInt16(channels).littleEndian)
        headerData.appendValue(targetSampleRate.littleEndian)
        headerData.appendValue(byteRate.littleEndian)
        headerData.appendValue(blockAlign.littleEndian)
        headerData.appendValue(UInt16(32).littleEndian) // 32bit

        headerData.append("data".data(using: .utf8)!)
        headerData.appendValue((useRF64 ? UInt32.max : UInt32(dataSize)).littleEndian)

        if cancellationToken.isCancelled { throw ProcessingCancelledError() }

        // Write to a hidden temporary file during conversion, then move to the final path on completion
        let tempUrl = outputUrl.deletingLastPathComponent()
            .appendingPathComponent(".\(outputUrl.lastPathComponent).\(UUID().uuidString).tmp")

        ProcessingCoordinator.shared.registerIncompleteFile(tempUrl)

        guard FileManager.default.createFile(atPath: tempUrl.path, contents: nil) else {
            try? FileManager.default.removeItem(at: tempUrl)
            ProcessingCoordinator.shared.unregisterIncompleteFile(tempUrl)
            throw NSError(domain: "TrueOversample", code: 4, userInfo: [NSLocalizedDescriptionKey: localized("Failed to create output file: %@", outputUrl.lastPathComponent)])
        }

        let handle: FileHandle
        do {
            handle = try FileHandle(forWritingTo: tempUrl)
        } catch {
            try? FileManager.default.removeItem(at: tempUrl)
            ProcessingCoordinator.shared.unregisterIncompleteFile(tempUrl)
            throw error
        }

        do {
            try handle.write(contentsOf: headerData)
        } catch {
            try? handle.close()
            try? FileManager.default.removeItem(at: tempUrl)
            ProcessingCoordinator.shared.unregisterIncompleteFile(tempUrl)
            throw error
        }

        self.targetSampleRate = targetSampleRate
        self.outputUrl = outputUrl
        self.tempUrl = tempUrl
        self.channels = channels
        self.expectedOutFrames = numFrames
        self.isFloat = isFloat
        self.fileHandle = handle
        self.chunkData = Data(count: min(writeChunkFrames, max(1, numFrames)) * channels * bytesPerSample)
    }

    deinit {
        cleanupIfNeeded()
    }

    func writeInterleavedChunk(
        channelPtrs: [UnsafePointer<Int32>],
        outFrames: Int,
        cancellationToken: CancellationToken
    ) throws {
        var localOffset = 0
        while localOffset < outFrames {
            if cancellationToken.isCancelled { throw ProcessingCancelledError() }
            let framesThisWrite = min(writeChunkFrames, outFrames - localOffset)
            let bytesThisWrite = framesThisWrite * channels * bytesPerSample
            if chunkData.count != bytesThisWrite {
                chunkData.count = bytesThisWrite
            }

            chunkData.withUnsafeMutableBytes { (rawBuffer: UnsafeMutableRawBufferPointer) in
                if isFloat {
                    let destPtr = rawBuffer.bindMemory(to: Float.self)
                    var offset = 0
                    for i in localOffset..<(localOffset + framesThisWrite) {
                        for c in 0..<channels {
                            let rawInt = channelPtrs[c][i]
                            let sampleFloat = Float(bitPattern: UInt32(bitPattern: rawInt))
                            destPtr[offset] = max(-1.0, min(1.0, sampleFloat))
                            offset += 1
                        }
                    }
                } else {
                    let destPtr = rawBuffer.bindMemory(to: Int32.self)
                    var offset = 0
                    for i in localOffset..<(localOffset + framesThisWrite) {
                        for c in 0..<channels {
                            destPtr[offset] = channelPtrs[c][i]
                            offset += 1
                        }
                    }
                }
            }

            try fileHandle.write(contentsOf: chunkData)
            localOffset += framesThisWrite
        }
        totalWrittenOutFrames += outFrames
    }

    func finish(cancellationToken: CancellationToken) throws {
        if cancellationToken.isCancelled {
            throw ProcessingCancelledError()
        }
        guard totalWrittenOutFrames == expectedOutFrames else {
            throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Insufficient output frame count")])
        }

        try fileHandle.close()
        isFileClosed = true

        if cancellationToken.isCancelled {
            throw ProcessingCancelledError()
        }
        if FileManager.default.fileExists(atPath: outputUrl.path) {
            try FileManager.default.removeItem(at: outputUrl)
        }
        try FileManager.default.moveItem(at: tempUrl, to: outputUrl)
        movedToFinal = true
    }

    func cleanupIfNeeded() {
        guard !isCleanedUp else { return }
        isCleanedUp = true
        if !isFileClosed {
            try? fileHandle.close()
            isFileClosed = true
        }
        if !movedToFinal {
            try? FileManager.default.removeItem(at: tempUrl)
        }
        ProcessingCoordinator.shared.unregisterIncompleteFile(tempUrl)
    }
}
