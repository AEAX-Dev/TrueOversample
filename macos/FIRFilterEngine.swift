//
//  FIRFilterEngine.swift
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

import Foundation
import Metal

enum PrecisionMode {
    case defaultGPU
    case compatible
    case conventional

    var usesNTT: Bool {
        self == .defaultGPU || self == .compatible
    }
}

enum FilterWindowOption: Int32, CaseIterable, Equatable {
    case hann = 0
    case kaiser15 = 1
    case kaiser18 = 2
    case kaiser22 = 3

    var shortName: String {
        switch self {
        case .hann:
            return localized("Hann")
        case .kaiser15:
            return localized("Kaiser β=15.0")
        case .kaiser18:
            return localized("Kaiser β=18.0")
        case .kaiser22:
            return localized("Kaiser β=22.0")
        }
    }
}

struct PackedCoeffs {
    let packedBuf: MTLBuffer
    let centerBuf: MTLBuffer
    let strideJ: UInt32
    let dDiv8: UInt32
    let mode: PrecisionMode
}

struct NTTFilterData {
    let filterNTTBuf: MTLBuffer
    let twFwdBuf: MTLBuffer
    let twInvBuf: MTLBuffer
    let nttLen: UInt32
    let strideJ: UInt32
    let dDiv8: UInt32
    let windowOption: FilterWindowOption
}

class FIRFilterEngine {
    private let device: MTLDevice
    private let pipelineStateConventionalPackedStereo: MTLComputePipelineState
    private let pipelineStateConventionalPackedMono: MTLComputePipelineState
    private let pipelineNttLoadInput: MTLComputePipelineState
    private let pipelineNttDifRadix8: MTLComputePipelineState
    private let pipelineNttDifRadix4: MTLComputePipelineState
    private let pipelineNttDifRadix2: MTLComputePipelineState
    private let pipelineNttDifTg2048: MTLComputePipelineState
    private let pipelineNttPointwiseMul: MTLComputePipelineState
    private let pipelineNttDitTg2048: MTLComputePipelineState
    private let pipelineNttDitRadix2: MTLComputePipelineState
    private let pipelineNttDitRadix4: MTLComputePipelineState
    private let pipelineNttDitRadix8: MTLComputePipelineState
    private let pipelineNttCrtFinalize: MTLComputePipelineState

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw NSError(domain: "FIRFilterEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: localized("Metal is not supported on this device")])
        }
        self.device = device

        // 1. Search the main bundle first (for .app bundle builds via Xcode)
        var sourceString: String? = nil
        if let metalURL = Bundle.main.url(forResource: "FIRFilterKernel", withExtension: "metal") {
            sourceString = try? String(contentsOf: metalURL, encoding: .utf8)
        }

        // 2. Fall back to the directory containing the executable (for CLI / swiftc execution)
        if sourceString == nil {
            let exeURL = URL(fileURLWithPath: CommandLine.arguments[0])
            let metalURL = exeURL.deletingLastPathComponent().appendingPathComponent("FIRFilterKernel.metal")
            sourceString = try? String(contentsOf: metalURL, encoding: .utf8)
        }

        // 3. Finally, fall back to the current working directory
        if sourceString == nil {
            let metalURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("FIRFilterKernel.metal")
            sourceString = try? String(contentsOf: metalURL, encoding: .utf8)
        }

        guard let finalSource = sourceString else {
            throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("FIRFilterKernel.metal was not found. Please place it in the same directory as the binary.")])
        }

        // Dynamically compile the Metal library from the loaded shader source
        let library = try device.makeLibrary(source: finalSource, options: nil)
        func makePipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw NSError(domain: "FIRFilterEngine", code: 2, userInfo: [NSLocalizedDescriptionKey: "Kernel function \(name) not found in FIRFilterKernel.metal"])
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.pipelineStateConventionalPackedStereo = try makePipeline("fir_conventional_packed_stereo_2x2")
        self.pipelineStateConventionalPackedMono = try makePipeline("fir_conventional_packed_mono_2x1")
        self.pipelineNttLoadInput = try makePipeline("ntt_load_input_kernel")
        self.pipelineNttDifRadix8 = try makePipeline("ntt_dif_radix8_kernel")
        self.pipelineNttDifRadix4 = try makePipeline("ntt_dif_radix4_kernel")
        self.pipelineNttDifRadix2 = try makePipeline("ntt_dif_radix2_kernel")
        self.pipelineNttDifTg2048 = try makePipeline("ntt_dif_tg2048_kernel")
        self.pipelineNttPointwiseMul = try makePipeline("ntt_pointwise_mul_kernel")
        self.pipelineNttDitTg2048 = try makePipeline("ntt_dit_tg2048_kernel")
        self.pipelineNttDitRadix2 = try makePipeline("ntt_dit_radix2_kernel")
        self.pipelineNttDitRadix4 = try makePipeline("ntt_dit_radix4_kernel")
        self.pipelineNttDitRadix8 = try makePipeline("ntt_dit_radix8_kernel")
        self.pipelineNttCrtFinalize = try makePipeline("ntt_crt_finalize_kernel")
    }

    private func packPhaseBuffer<T>(tapNum: Int, zero: T, mode: PrecisionMode, readAt: (Int) -> T) -> PackedCoeffs? {
        guard tapNum >= 17, (tapNum - 1) % 16 == 0 else { return nil }
        let d = (tapNum - 1) / 2
        let strideJ = (tapNum - 2) / 8 + 1
        let byteLen = 7 * strideJ * MemoryLayout<T>.stride

        guard let packedBuf = device.makeBuffer(length: byteLen, options: .storageModeShared),
              let centerBuf = device.makeBuffer(length: MemoryLayout<T>.stride, options: .storageModeShared) else {
            return nil
        }
        centerBuf.contents().bindMemory(to: T.self, capacity: 1).pointee = readAt(d)

        let dst = packedBuf.contents().bindMemory(to: T.self, capacity: 7 * strideJ)
        for p in 1...7 {
            let phaseOffset = (p - 1) * strideJ
            for j in 0..<strideJ {
                let idx = 8 * j + p
                dst[phaseOffset + j] = (idx < tapNum) ? readAt(idx) : zero
            }
        }
        return PackedCoeffs(packedBuf: packedBuf, centerBuf: centerBuf, strideJ: UInt32(strideJ), dDiv8: UInt32(d / 8), mode: mode)
    }

    /// Repacks Conventional mode filter coefficients into contiguous per-phase (1..7) arrays in GPU buffers
    func preparePackedCoeffs<T>(coeffs: [T], zero: T, mode: PrecisionMode) -> PackedCoeffs? {
        return coeffs.withUnsafeBufferPointer { src in
            packPhaseBuffer(tapNum: coeffs.count, zero: zero, mode: mode) { src[$0] }
        }
    }

    func makeSharedBuffer(byteLength: Int) -> MTLBuffer? {
        guard byteLength > 0 else { return nil }
        return device.makeBuffer(length: byteLength, options: .storageModeShared)
    }

    /// Chunked streaming FIR processing using phase-packed contiguous coefficients and 2-frame L/R coefficient sharing (Stereo/Mono)
    /// Reuses chunk-sized shared MTLBuffers and delivers each chunk via onChunk, keeping output memory usage constant regardless of file length
    func processFilterPacked(
        inputBuffers: [MTLBuffer],
        paddedInputSize: UInt32,
        validStartFrame: Int,
        frameCount: Int,
        packed: PackedCoeffs,
        segmentSize: UInt32,
        isFloatOutput: Bool,
        cancellationToken: CancellationToken? = nil,
        onProgress: @escaping (Double) -> Void,
        onChunk: ([UnsafePointer<Int32>], Int) throws -> Void
    ) throws {
        if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
        let channels = inputBuffers.count
        guard channels > 0, frameCount > 0 else { return }

        let stereoPipeline: MTLComputePipelineState
        let monoPipeline: MTLComputePipelineState
        switch packed.mode {
        case .conventional:
            stereoPipeline = pipelineStateConventionalPackedStereo
            monoPipeline = pipelineStateConventionalPackedMono
        case .defaultGPU, .compatible:
            throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Invalid filter mode")])
        }

        let ioChunkFrames = min(frameCount, 262_144) // 8 MB output per channel (262,144 * 8 * 4B)
        let outChunkBytes = ioChunkFrames * 8 * MemoryLayout<Int32>.stride
        var outChunkBuffers: [MTLBuffer] = []
        outChunkBuffers.reserveCapacity(channels)
        var outPointers: [UnsafePointer<Int32>] = []
        outPointers.reserveCapacity(channels)
        for _ in 0..<channels {
            guard let buf = device.makeBuffer(length: outChunkBytes, options: .storageModeShared) else {
                throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to allocate GPU output chunk buffer")])
            }
            outChunkBuffers.append(buf)
            outPointers.append(UnsafePointer(buf.contents().bindMemory(to: Int32.self, capacity: ioChunkFrames * 8)))
        }

        guard let commandQueue = device.makeCommandQueue() else {
            throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to create GPU command queue")])
        }

        let gpuSubChunkFrames: UInt32 = 32768
        let pairCount = (channels + 1) / 2
        let totalWorkFrames = Double(frameCount * pairCount)
        let progressLock = NSLock()
        var completedWorkFrames = 0

        var strideJ = packed.strideJ
        var dDiv8 = packed.dDiv8
        var iSize = paddedInputSize
        var segSize = segmentSize
        var isFloatOut: UInt32 = isFloatOutput ? 1 : 0

        var processedInputFrames = 0
        while processedInputFrames < frameCount {
            if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
            let currentIoFrames = min(ioChunkFrames, frameCount - processedInputFrames)
            let chunkStart = UInt32(validStartFrame + processedInputFrames)
            let chunkEnd = chunkStart + UInt32(currentIoFrames)

            var ch = 0
            while ch < channels {
                if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
                let cL = ch
                let cR: Int? = (ch + 1 < channels) ? (ch + 1) : nil
                let isStereo = (cR != nil)
                let pipeline = isStereo ? stereoPipeline : monoPipeline
                let inBufL = inputBuffers[cL]
                let inBufR = cR.map { inputBuffers[$0] } ?? inBufL
                let outBufL = outChunkBuffers[cL]
                let outBufR = cR.map { outChunkBuffers[$0] } ?? outBufL

                let inFlightSemaphore = DispatchSemaphore(value: 2)
                let completionGroup = DispatchGroup()
                var hasGPUError = false
                var endFrame = chunkEnd
                var outBaseFrame = chunkStart

                var subStart = chunkStart
                while subStart < chunkEnd {
                    if cancellationToken?.isCancelled == true { break }
                    let currentSubFrames = min(gpuSubChunkFrames, chunkEnd - subStart)
                    let threadsX = Int((currentSubFrames + 1) / 2)
                    var sFrame = subStart

                    inFlightSemaphore.wait()
                    if cancellationToken?.isCancelled == true {
                        inFlightSemaphore.signal()
                        break
                    }
                    guard let commandBuffer = commandQueue.makeCommandBuffer(),
                          let encoder = commandBuffer.makeComputeCommandEncoder() else {
                        inFlightSemaphore.signal()
                        completionGroup.wait()
                        throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to create GPU command buffer")])
                    }

                    encoder.setComputePipelineState(pipeline)
                    encoder.setBuffer(inBufL, offset: 0, index: 0)
                    encoder.setBuffer(inBufR, offset: 0, index: 1)
                    encoder.setBuffer(packed.packedBuf, offset: 0, index: 2)
                    encoder.setBuffer(packed.centerBuf, offset: 0, index: 3)
                    encoder.setBuffer(outBufL, offset: 0, index: 4)
                    encoder.setBuffer(outBufR, offset: 0, index: 5)
                    encoder.setBytes(&strideJ, length: MemoryLayout<UInt32>.stride, index: 6)
                    encoder.setBytes(&dDiv8, length: MemoryLayout<UInt32>.stride, index: 7)
                    encoder.setBytes(&iSize, length: MemoryLayout<UInt32>.stride, index: 8)
                    encoder.setBytes(&endFrame, length: MemoryLayout<UInt32>.stride, index: 9)
                    encoder.setBytes(&sFrame, length: MemoryLayout<UInt32>.stride, index: 10)
                    encoder.setBytes(&segSize, length: MemoryLayout<UInt32>.stride, index: 11)
                    encoder.setBytes(&isFloatOut, length: MemoryLayout<UInt32>.stride, index: 12)
                    encoder.setBytes(&outBaseFrame, length: MemoryLayout<UInt32>.stride, index: 13)

                    let tgWidth = min(64, threadsX)
                    encoder.dispatchThreads(
                        MTLSize(width: threadsX, height: 8, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
                    )
                    encoder.endEncoding()

                    completionGroup.enter()
                    commandBuffer.addCompletedHandler { cb in
                        progressLock.lock()
                        if cb.status == .error {
                            hasGPUError = true
                        }
                        completedWorkFrames += Int(currentSubFrames)
                        let prog = Double(completedWorkFrames) / totalWorkFrames
                        progressLock.unlock()
                        if cancellationToken?.isCancelled != true {
                            onProgress(prog)
                        }
                        inFlightSemaphore.signal()
                        completionGroup.leave()
                    }
                    commandBuffer.commit()
                    subStart += currentSubFrames
                }

                completionGroup.wait()
                if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
                if hasGPUError {
                    throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("GPU filter processing failed (channel %ld)", cL + 1)])
                }
                ch += isStereo ? 2 : 1
            }

            try onChunk(outPointers, currentIoFrames * 8)
            processedInputFrames += currentIoFrames
        }
    }

    private func encodeForwardNTT(
        encoder: MTLComputeCommandEncoder,
        dataBuf: MTLBuffer,
        twFwdBuf: MTLBuffer,
        nttLen: UInt32,
        numRows: Int
    ) {
        let logL = nttLen.trailingZeroBitCount
        var len = nttLen
        var topLog = logL

        while topLog - 11 >= 3 {
            var logQ = UInt32(topLog - 3)
            let width = Int(nttLen >> 3)
            encoder.setComputePipelineState(pipelineNttDifRadix8)
            encoder.setBuffer(dataBuf, offset: 0, index: 0)
            encoder.setBuffer(twFwdBuf, offset: 0, index: 1)
            encoder.setBytes(&len, length: MemoryLayout<UInt32>.stride, index: 2)
            encoder.setBytes(&logQ, length: MemoryLayout<UInt32>.stride, index: 3)
            encoder.dispatchThreads(
                MTLSize(width: width, height: numRows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, width), height: 1, depth: 1)
            )
            topLog -= 3
        }
        if topLog - 11 == 2 {
            var logQ = UInt32(topLog - 2)
            let width = Int(nttLen >> 2)
            encoder.setComputePipelineState(pipelineNttDifRadix4)
            encoder.setBuffer(dataBuf, offset: 0, index: 0)
            encoder.setBuffer(twFwdBuf, offset: 0, index: 1)
            encoder.setBytes(&len, length: MemoryLayout<UInt32>.stride, index: 2)
            encoder.setBytes(&logQ, length: MemoryLayout<UInt32>.stride, index: 3)
            encoder.dispatchThreads(
                MTLSize(width: width, height: numRows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, width), height: 1, depth: 1)
            )
            topLog -= 2
        } else if topLog - 11 == 1 {
            var logQ = UInt32(topLog - 1)
            let width = Int(nttLen >> 1)
            encoder.setComputePipelineState(pipelineNttDifRadix2)
            encoder.setBuffer(dataBuf, offset: 0, index: 0)
            encoder.setBuffer(twFwdBuf, offset: 0, index: 1)
            encoder.setBytes(&len, length: MemoryLayout<UInt32>.stride, index: 2)
            encoder.setBytes(&logQ, length: MemoryLayout<UInt32>.stride, index: 3)
            encoder.dispatchThreads(
                MTLSize(width: width, height: numRows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, width), height: 1, depth: 1)
            )
            topLog -= 1
        }

        encoder.setComputePipelineState(pipelineNttDifTg2048)
        encoder.setBuffer(dataBuf, offset: 0, index: 0)
        encoder.setBuffer(twFwdBuf, offset: 0, index: 1)
        encoder.setBytes(&len, length: MemoryLayout<UInt32>.stride, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: Int(nttLen >> 11), height: numRows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    private func encodeInverseNTT(
        encoder: MTLComputeCommandEncoder,
        dataBuf: MTLBuffer,
        twInvBuf: MTLBuffer,
        nttLen: UInt32,
        numRows: Int
    ) {
        let logL = nttLen.trailingZeroBitCount
        var len = nttLen

        encoder.setComputePipelineState(pipelineNttDitTg2048)
        encoder.setBuffer(dataBuf, offset: 0, index: 0)
        encoder.setBuffer(twInvBuf, offset: 0, index: 1)
        encoder.setBytes(&len, length: MemoryLayout<UInt32>.stride, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: Int(nttLen >> 11), height: numRows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )

        var curLog = 11
        while logL - curLog >= 3 {
            var logQ = UInt32(curLog)
            let width = Int(nttLen >> 3)
            encoder.setComputePipelineState(pipelineNttDitRadix8)
            encoder.setBuffer(dataBuf, offset: 0, index: 0)
            encoder.setBuffer(twInvBuf, offset: 0, index: 1)
            encoder.setBytes(&len, length: MemoryLayout<UInt32>.stride, index: 2)
            encoder.setBytes(&logQ, length: MemoryLayout<UInt32>.stride, index: 3)
            encoder.dispatchThreads(
                MTLSize(width: width, height: numRows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, width), height: 1, depth: 1)
            )
            curLog += 3
        }
        if logL - curLog == 2 {
            var logQ = UInt32(curLog)
            let width = Int(nttLen >> 2)
            encoder.setComputePipelineState(pipelineNttDitRadix4)
            encoder.setBuffer(dataBuf, offset: 0, index: 0)
            encoder.setBuffer(twInvBuf, offset: 0, index: 1)
            encoder.setBytes(&len, length: MemoryLayout<UInt32>.stride, index: 2)
            encoder.setBytes(&logQ, length: MemoryLayout<UInt32>.stride, index: 3)
            encoder.dispatchThreads(
                MTLSize(width: width, height: numRows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, width), height: 1, depth: 1)
            )
            curLog += 2
        } else if logL - curLog == 1 {
            var logQ = UInt32(curLog)
            let width = Int(nttLen >> 1)
            encoder.setComputePipelineState(pipelineNttDitRadix2)
            encoder.setBuffer(dataBuf, offset: 0, index: 0)
            encoder.setBuffer(twInvBuf, offset: 0, index: 1)
            encoder.setBytes(&len, length: MemoryLayout<UInt32>.stride, index: 2)
            encoder.setBytes(&logQ, length: MemoryLayout<UInt32>.stride, index: 3)
            encoder.dispatchThreads(
                MTLSize(width: width, height: numRows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, width), height: 1, depth: 1)
            )
            curLog += 1
        }
    }

    func recommendedNTTLength(tapNum: Int, origFrames: Int) -> UInt32? {
        guard tapNum >= 17, (tapNum - 1) % 16 == 0 else { return nil }
        let strideJ = (tapNum - 2) / 8 + 1
        let minL = max(2048, strideJ * 2)
        let preferredMaxL = min(1 << 20, max(8192, strideJ * 4))
        var nttLen = minL
        while nttLen < preferredMaxL && (nttLen - strideJ) < origFrames {
            nttLen <<= 1
        }
        return UInt32(nttLen)
    }

    /// Generates filter coefficients and transforms them to the frequency domain for Default (GPU NTT) mode (4-prime NTT + CRT)
    func prepareNTTFilter(
        tapNum: Int,
        origFrames: Int,
        windowOption: FilterWindowOption,
        cancellationToken: CancellationToken? = nil
    ) -> NTTFilterData? {
        if cancellationToken?.isCancelled == true { return nil }
        guard let nttLenU32 = recommendedNTTLength(tapNum: tapNum, origFrames: origFrames) else { return nil }
        let d = (tapNum - 1) / 2
        let dDiv8 = d / 8
        let strideJ = (tapNum - 2) / 8 + 1
        let nttLen = Int(nttLenU32)

        let twBytes = 4 * nttLen * MemoryLayout<UInt32>.stride
        let filterBytes = 7 * 4 * nttLen * MemoryLayout<UInt32>.stride
        guard let twFwdBuf = device.makeBuffer(length: twBytes, options: .storageModeShared),
              let twInvBuf = device.makeBuffer(length: twBytes, options: .storageModeShared),
              let filterNTTBuf = device.makeBuffer(length: filterBytes, options: .storageModeShared),
              let commandQueue = device.makeCommandQueue() else {
            return nil
        }

        let twFwdPtr = twFwdBuf.contents().bindMemory(to: UInt32.self, capacity: 4 * nttLen)
        let twInvPtr = twInvBuf.contents().bindMemory(to: UInt32.self, capacity: 4 * nttLen)
        guard fillNTTTwiddles(UInt32(nttLen), twFwdPtr, twInvPtr, cancellationToken?.rawPointer),
              cancellationToken?.isCancelled != true else {
            return nil
        }

        memset(filterNTTBuf.contents(), 0, filterBytes)
        let filterPtr = filterNTTBuf.contents().bindMemory(to: UInt32.self, capacity: 7 * 4 * nttLen)
        guard createFilterCoeffNTT(Int32(tapNum), windowOption.rawValue, UInt32(nttLen), filterPtr, cancellationToken?.rawPointer),
              cancellationToken?.isCancelled != true else {
            return nil
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }
        encodeForwardNTT(
            encoder: encoder,
            dataBuf: filterNTTBuf,
            twFwdBuf: twFwdBuf,
            nttLen: UInt32(nttLen),
            numRows: 28
        )
        encoder.endEncoding()
        if cancellationToken?.isCancelled == true { return nil }
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if commandBuffer.status == .error || cancellationToken?.isCancelled == true { return nil }

        return NTTFilterData(
            filterNTTBuf: filterNTTBuf,
            twFwdBuf: twFwdBuf,
            twInvBuf: twInvBuf,
            nttLen: UInt32(nttLen),
            strideJ: UInt32(strideJ),
            dDiv8: UInt32(dDiv8),
            windowOption: windowOption
        )
    }

    /// Chunked streaming 8x oversampling in Default (GPU NTT) mode (4-prime NTT + CRT, exact fixed-point with 90-bit coeffs and 32-bit input)
    /// Allocates work buffers (inNTTBuf / workBuf) for only a single channel and reuses them across all channels,
    /// while allocating output buffers for only one batch at a time and streaming via onChunk
    func processFilterNTT(
        inputBuffers: [MTLBuffer],
        totalInputFrames: Int,
        validStartFrame: Int,
        frameCount: Int,
        nttData: NTTFilterData,
        isFloatOutput: Bool,
        cancellationToken: CancellationToken? = nil,
        onProgress: @escaping (Double) -> Void,
        onChunk: ([UnsafePointer<Int32>], Int) throws -> Void
    ) throws {
        if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
        let channels = inputBuffers.count
        guard channels > 0, frameCount > 0 else { return }

        let L = Int(nttData.nttLen)
        let M = Int(nttData.strideJ)
        let B = L - M
        let totalBlocks = (frameCount + B - 1) / B
        let maxBatchBlocks = max(1, min(totalBlocks, (1 << 19) / L))
        let maxBatchInputFrames = min(frameCount, maxBatchBlocks * B)
        let outChunkBytes = maxBatchInputFrames * 8 * MemoryLayout<Int32>.stride

        guard let inNTTBuf = device.makeBuffer(length: maxBatchBlocks * 4 * L * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
              let workBuf = device.makeBuffer(length: maxBatchBlocks * 28 * L * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
              let commandQueue = device.makeCommandQueue() else {
            throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to allocate GPU NTT work buffer")])
        }

        var outChunkBuffers: [MTLBuffer] = []
        outChunkBuffers.reserveCapacity(channels)
        var outPointers: [UnsafePointer<Int32>] = []
        outPointers.reserveCapacity(channels)
        for _ in 0..<channels {
            guard let buf = device.makeBuffer(length: outChunkBytes, options: .storageModeShared) else {
                throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to allocate GPU output chunk buffer")])
            }
            outChunkBuffers.append(buf)
            outPointers.append(UnsafePointer(buf.contents().bindMemory(to: Int32.self, capacity: maxBatchInputFrames * 8)))
        }

        var nttLenU = nttData.nttLen
        var strideJU = nttData.strideJ
        var dDiv8U = nttData.dDiv8
        var totalInputFramesU = UInt32(totalInputFrames)
        var validEndFrameU = UInt32(validStartFrame + frameCount)
        var validPerBlockU = UInt32(B)
        var isFloatOutU: UInt32 = isFloatOutput ? 1 : 0

        let totalChannelFrames = Double(frameCount * channels)
        var completedChannelFrames = 0

        var blockStart = 0
        while blockStart < totalBlocks {
            if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
            let batchBlocks = min(maxBatchBlocks, totalBlocks - blockStart)
            let batchOffset = blockStart * B
            let batchValidInputFrames = min(batchBlocks * B, frameCount - batchOffset)
            var startFrameU = UInt32(validStartFrame + batchOffset)

            for c in 0..<channels {
                if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
                guard let commandBuffer = commandQueue.makeCommandBuffer(),
                      let encoder = commandBuffer.makeComputeCommandEncoder() else {
                    throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to create GPU command buffer")])
                }

                // 1. Load input blocks (Overlap-Save, expanded across 4 primes)
                encoder.setComputePipelineState(pipelineNttLoadInput)
                encoder.setBuffer(inputBuffers[c], offset: 0, index: 0)
                encoder.setBuffer(inNTTBuf, offset: 0, index: 1)
                encoder.setBytes(&nttLenU, length: MemoryLayout<UInt32>.stride, index: 2)
                encoder.setBytes(&strideJU, length: MemoryLayout<UInt32>.stride, index: 3)
                encoder.setBytes(&dDiv8U, length: MemoryLayout<UInt32>.stride, index: 4)
                encoder.setBytes(&totalInputFramesU, length: MemoryLayout<UInt32>.stride, index: 5)
                encoder.setBytes(&startFrameU, length: MemoryLayout<UInt32>.stride, index: 6)
                encoder.setBytes(&validPerBlockU, length: MemoryLayout<UInt32>.stride, index: 7)
                encoder.dispatchThreads(
                    MTLSize(width: L, height: batchBlocks, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: min(256, L), height: 1, depth: 1)
                )

                // 2. Forward NTT of input (batched across batchBlocks * 4 rows)
                encodeForwardNTT(
                    encoder: encoder,
                    dataBuf: inNTTBuf,
                    twFwdBuf: nttData.twFwdBuf,
                    nttLen: nttData.nttLen,
                    numRows: batchBlocks * 4
                )

                // 3. Frequency-domain pointwise multiplication (reuses input NTT across all 7 phases)
                encoder.setComputePipelineState(pipelineNttPointwiseMul)
                encoder.setBuffer(inNTTBuf, offset: 0, index: 0)
                encoder.setBuffer(nttData.filterNTTBuf, offset: 0, index: 1)
                encoder.setBuffer(workBuf, offset: 0, index: 2)
                encoder.setBytes(&nttLenU, length: MemoryLayout<UInt32>.stride, index: 3)
                encoder.dispatchThreads(
                    MTLSize(width: L, height: batchBlocks * 4, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: min(256, L), height: 1, depth: 1)
                )

                // 4. Inverse NTT (batched across batchBlocks * 7 * 4 rows)
                encodeInverseNTT(
                    encoder: encoder,
                    dataBuf: workBuf,
                    twInvBuf: nttData.twInvBuf,
                    nttLen: nttData.nttLen,
                    numRows: batchBlocks * 28
                )

                // 5. 4-prime Garner CRT reconstruction + Phase-0 + final rounding (written relative to chunk start)
                encoder.setComputePipelineState(pipelineNttCrtFinalize)
                encoder.setBuffer(inputBuffers[c], offset: 0, index: 0)
                encoder.setBuffer(workBuf, offset: 0, index: 1)
                encoder.setBuffer(outChunkBuffers[c], offset: 0, index: 2)
                encoder.setBytes(&nttLenU, length: MemoryLayout<UInt32>.stride, index: 3)
                encoder.setBytes(&strideJU, length: MemoryLayout<UInt32>.stride, index: 4)
                encoder.setBytes(&validEndFrameU, length: MemoryLayout<UInt32>.stride, index: 5)
                encoder.setBytes(&startFrameU, length: MemoryLayout<UInt32>.stride, index: 6)
                encoder.setBytes(&validPerBlockU, length: MemoryLayout<UInt32>.stride, index: 7)
                encoder.setBytes(&isFloatOutU, length: MemoryLayout<UInt32>.stride, index: 8)
                encoder.dispatchThreads(
                    MTLSize(width: B, height: batchBlocks * 8, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: min(256, B), height: 1, depth: 1)
                )

                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
                if commandBuffer.status == .error {
                    throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("GPU NTT filter processing failed (channel %ld)", c + 1)])
                }

                completedChannelFrames += batchValidInputFrames
                onProgress(Double(completedChannelFrames) / totalChannelFrames)
            }

            try onChunk(outPointers, batchValidInputFrames * 8)
            blockStart += batchBlocks
        }
    }
}

struct CPUNTTFilterData {
    let filterNTT: [UInt32]
    let twFwd: [UInt32]
    let twInv: [UInt32]
    let nttLen: UInt32
    let strideJ: UInt32
    let dDiv8: UInt32
    let windowOption: FilterWindowOption
}

/// Metal-independent CPU (ARM Neon) 4-prime NTT + Garner CRT filter engine
final class CPUNTTFilterEngine {
    static func recommendedNTTLength(tapNum: Int, origFrames: Int) -> UInt32? {
        guard tapNum >= 17, (tapNum - 1) % 16 == 0 else { return nil }
        let strideJ = (tapNum - 2) / 8 + 1
        let minL = max(2048, strideJ * 2)
        let preferredMaxL = min(1 << 20, max(8192, strideJ * 4))
        var nttLen = minL
        while nttLen < preferredMaxL && (nttLen - strideJ) < origFrames {
            nttLen <<= 1
        }
        return UInt32(nttLen)
    }

    static func prepareNTTFilter(
        tapNum: Int,
        origFrames: Int,
        windowOption: FilterWindowOption,
        cancellationToken: CancellationToken? = nil
    ) -> CPUNTTFilterData? {
        if cancellationToken?.isCancelled == true { return nil }
        guard let nttLenU32 = recommendedNTTLength(tapNum: tapNum, origFrames: origFrames) else { return nil }
        let d = (tapNum - 1) / 2
        let dDiv8 = d / 8
        let strideJ = (tapNum - 2) / 8 + 1
        let nttLen = Int(nttLenU32)

        var twFwd = [UInt32](repeating: 0, count: 4 * nttLen)
        var twInv = [UInt32](repeating: 0, count: 4 * nttLen)
        let twOk = twFwd.withUnsafeMutableBufferPointer { fwdPtr in
            twInv.withUnsafeMutableBufferPointer { invPtr in
                fillNTTTwiddles(nttLenU32, fwdPtr.baseAddress, invPtr.baseAddress, cancellationToken?.rawPointer)
            }
        }
        guard twOk, cancellationToken?.isCancelled != true else { return nil }

        var filterNTT = [UInt32](repeating: 0, count: 28 * nttLen)
        let coeffOk = filterNTT.withUnsafeMutableBufferPointer { fPtr in
            createFilterCoeffNTT(Int32(tapNum), windowOption.rawValue, nttLenU32, fPtr.baseAddress, cancellationToken?.rawPointer)
        }
        guard coeffOk, cancellationToken?.isCancelled != true else { return nil }

        let fwdOk = filterNTT.withUnsafeMutableBufferPointer { fPtr in
            twFwd.withUnsafeBufferPointer { twPtr in
                forwardNTTFilterCPU(fPtr.baseAddress, twPtr.baseAddress, nttLenU32, cancellationToken?.rawPointer)
            }
        }
        guard fwdOk, cancellationToken?.isCancelled != true else { return nil }

        return CPUNTTFilterData(
            filterNTT: filterNTT,
            twFwd: twFwd,
            twInv: twInv,
            nttLen: nttLenU32,
            strideJ: UInt32(strideJ),
            dDiv8: UInt32(dDiv8),
            windowOption: windowOption
        )
    }

    static func processFilterNTT(
        inputChannels: [[Int32]],
        totalInputFrames: Int,
        validStartFrame: Int,
        frameCount: Int,
        nttData: CPUNTTFilterData,
        isFloatOutput: Bool,
        cancellationToken: CancellationToken? = nil,
        onProgress: @escaping (Double) -> Void,
        onChunk: ([UnsafePointer<Int32>], Int) throws -> Void
    ) throws {
        if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
        let channels = inputChannels.count
        guard channels > 0, frameCount > 0 else { return }

        let L = Int(nttData.nttLen)
        let M = Int(nttData.strideJ)
        let B = L - M
        let totalBlocks = (frameCount + B - 1) / B

        var inNTT = [UInt32](repeating: 0, count: 4 * L)
        var work = [UInt32](repeating: 0, count: 28 * L)

        let maxBlockValidFrames = min(frameCount, B)
        var outChunkChannels = (0..<channels).map { _ in
            [Int32](repeating: 0, count: maxBlockValidFrames * 8)
        }

        let totalChannelFrames = Double(frameCount * channels)
        var completedChannelFrames = 0

        for blk in 0..<totalBlocks {
            if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
            let blockOffset = blk * B
            let blockValidFrames = min(B, frameCount - blockOffset)
            let startFrameU = UInt32(validStartFrame + blockOffset)

            for c in 0..<channels {
                if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
                let ok: Bool = inputChannels[c].withUnsafeBufferPointer { inPtr in
                    nttData.filterNTT.withUnsafeBufferPointer { fPtr in
                        nttData.twFwd.withUnsafeBufferPointer { twFwdPtr in
                            nttData.twInv.withUnsafeBufferPointer { twInvPtr in
                                inNTT.withUnsafeMutableBufferPointer { inNttPtr in
                                    work.withUnsafeMutableBufferPointer { workPtr in
                                        outChunkChannels[c].withUnsafeMutableBufferPointer { outPtr in
                                            processNTTBlockCPU(
                                                inPtr.baseAddress,
                                                UInt32(totalInputFrames),
                                                startFrameU,
                                                UInt32(blockValidFrames),
                                                nttData.nttLen,
                                                nttData.strideJ,
                                                nttData.dDiv8,
                                                fPtr.baseAddress,
                                                twFwdPtr.baseAddress,
                                                twInvPtr.baseAddress,
                                                inNttPtr.baseAddress,
                                                workPtr.baseAddress,
                                                outPtr.baseAddress,
                                                isFloatOutput,
                                                cancellationToken?.rawPointer
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if cancellationToken?.isCancelled == true { throw ProcessingCancelledError() }
                if !ok {
                    throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("CPU NTT filter processing failed (channel %ld)", c + 1)])
                }

                completedChannelFrames += blockValidFrames
                onProgress(Double(completedChannelFrames) / totalChannelFrames)
            }

            try withChannelPointers(outChunkChannels) { ptrs in
                try onChunk(ptrs, blockValidFrames * 8)
            }
        }
    }

    private static func withChannelPointers(
        _ buffers: [[Int32]],
        _ body: ([UnsafePointer<Int32>]) throws -> Void
    ) throws {
        var ptrs: [UnsafePointer<Int32>] = []
        ptrs.reserveCapacity(buffers.count)
        func recurse(_ index: Int) throws {
            if index == buffers.count {
                try body(ptrs)
                return
            }
            try buffers[index].withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else {
                    throw NSError(domain: "FIRFilterEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to allocate audio buffer")])
                }
                ptrs.append(base)
                try recurse(index + 1)
            }
        }
        try recurse(0)
    }
}
