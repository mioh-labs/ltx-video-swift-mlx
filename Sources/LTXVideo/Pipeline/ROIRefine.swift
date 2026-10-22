// ROIRefine.swift - mioh: redraw only the mosaic-ROI tokens of restored clips with a reference IC-LoRA
// Copyright 2025

import Foundation
@preconcurrency import MLX

/// One window to refine: the restored crop, its latent-grid token mask (F * H * W, 1 = draw, (frame, row, col)
/// order), where to write it, the sigma schedule and the noise seed.
public struct ROIRefineJob: Sendable {
    public let sourceVideoPath: String
    public let tokenMask: [Float]
    public let outputPath: String
    public let sigmas: [Float]
    public let seed: UInt64

    public init(sourceVideoPath: String, tokenMask: [Float], outputPath: String, sigmas: [Float], seed: UInt64) {
        self.sourceVideoPath = sourceVideoPath
        self.tokenMask = tokenMask
        self.outputPath = outputPath
        self.sigmas = sigmas
        self.seed = seed
    }
}

/// Wall time of each phase of one window, in seconds.
public struct ROIRefineTiming: Sendable {
    public let encode: Double
    public let denoise: Double
    public let decode: Double
    public let export: Double
    public var total: Double { encode + denoise + decode + export }
}

extension LTXPipeline {

    /// The prompt's final text embedding and mask. Read from `path` when that file exists (so Gemma is never
    /// needed), otherwise encoded with Gemma and, when `path` is given, saved there for the next run.
    func promptEmbedding(_ prompt: String, cachedAt path: String?) async throws -> (MLXArray, MLXArray) {
        if let path, FileManager.default.fileExists(atPath: path) {
            let (arrays, metadata) = try loadArraysAndMetadata(url: URL(fileURLWithPath: path))
            guard metadata["prompt"] == prompt, let embeddings = arrays["embeddings"], let mask = arrays["mask"] else {
                throw LTXError.invalidConfiguration("\(path) holds the embedding of a different prompt")
            }
            return (embeddings, mask)
        }
        let encoded = try await encodeText(prompt)
        MLX.eval(encoded.embeddings, encoded.mask)
        unloadGemmaIfConfigured()
        if let path {
            try save(arrays: ["embeddings": encoded.embeddings, "mask": encoded.mask], metadata: ["prompt": prompt],
                     url: URL(fileURLWithPath: path))
        }
        return (encoded.embeddings, encoded.mask)
    }

    /// Re-render the ROI tokens of restored clips with an IC-LoRA trained by ltx-trainer's flexible strategy
    /// with a `reference` + `mask` condition.
    ///
    /// Mirrors that training: the source clip is both the appended reference and the clean context; tokens whose
    /// mask is 1 start from the source re-noised to `sigmas[0]` and are denoised, the rest stay the clean source
    /// latent at timestep 0. The prompt is encoded and the adapter fused once for the whole batch.
    public func generateROIRefine(
        prompt: String,
        jobs: [ROIRefineJob],
        loraPath: String?,
        width: Int,
        height: Int,
        numFrames: Int,
        fps: Double,
        loraScale: Float = 1.0,
        promptEmbeddingPath: String? = nil,
        onWindowDone: (@Sendable (Int, ROIRefineTiming) -> Void)? = nil
    ) async throws {
        if !isLoaded { try await loadModels(progressCallback: nil) }
        let shape = VideoLatentShape.fromPixelDimensions(
            batch: 1, channels: 128, frames: numFrames, height: height, width: width)
        for job in jobs {
            guard FileManager.default.fileExists(atPath: job.sourceVideoPath) else {
                throw LTXError.fileNotFound("Source video not found: \(job.sourceVideoPath)")
            }
            guard job.sigmas.count >= 2, job.sigmas.last == 0 else {
                throw LTXError.invalidConfiguration("sigmas must be descending and end at 0")
            }
            guard job.tokenMask.count == shape.frames * shape.height * shape.width else {
                throw LTXError.invalidConfiguration(
                    "token mask has \(job.tokenMask.count) values, the latent grid "
                    + "\(shape.frames)x\(shape.height)x\(shape.width)")
            }
        }

        let (embeddings, textMask) = try await promptEmbedding(prompt, cachedAt: promptEmbeddingPath)

        var fused = 0
        if let loraPath { fused = try fuseLoRA(from: loraPath, scale: loraScale) }
        defer { if fused > 0 { unfuseLoRA() } }
        LTXDebug.log("[roi-refine] fused \(fused) layer-pairs")

        guard let transformerConfig = (transformer?.config ?? ltx2Transformer?.config) else {
            throw LTXError.modelNotLoaded("Transformer not loaded")
        }
        // MLX keeps freed buffers for reuse; uncapped, the VAE's transients alone left ~20 GB cached next to
        // the ~14 GB actually in use. mioh runs this beside its own Core ML models.
        Memory.cacheLimit = 2 << 30

        for (index, job) in jobs.enumerated() {
            var mark = Date()
            func lap() -> Double { let now = Date(); defer { mark = now }; return now.timeIntervalSince(mark) }

            let source = try await encodeVideo(
                path: job.sourceVideoPath, width: width, height: height, numFrames: numFrames)
            let reference = buildVideoReference(
                referenceLatent: source, targetShape: shape, downscaleFactor: 1, hasAudio: false,
                refConfig: transformerConfig)
            let tokens = MLXArray(job.tokenMask, [job.tokenMask.count])
            let draw5d = tokens.reshaped([1, 1, shape.frames, shape.height, shape.width]) .> 0.5
            let sigmas = job.sigmas
            var latent = MLX.where(
                draw5d,
                MLXArray(sigmas[0]) * generateNoise(shape: shape, seed: job.seed) + MLXArray(1 - sigmas[0]) * source,
                source)
            MLX.eval(latent)
            let encodeTime = lap()
            Memory.clearCache()
            LTXMemoryManager.logMemoryState("roi-refine after encode")

            for step in 0 ..< (sigmas.count - 1) {
                let velocity = runDenoiseStep(
                    sigma: sigmas[step], videoLatent: latent, audioLatentPacked: nil,
                    shape: shape, videoAppendCtx: reference, audioRefCtx: nil, audioNumFrames: 0,
                    videoTextEmbeddings: embeddings, audioTextEmbeddings: embeddings,
                    textMask: textMask, videoTokenMask: tokens)
                latent = MLX.where(draw5d, latent + MLXArray(sigmas[step + 1] - sigmas[step]) * velocity.video, source)
                MLX.eval(latent)
            }
            let denoiseTime = lap()
            LTXMemoryManager.logMemoryState("roi-refine after denoise")

            let frames = decodeFrames(latent: latent)
            MLX.eval(frames)
            let decodeTime = lap()
            Memory.clearCache()
            LTXMemoryManager.logMemoryState("roi-refine after decode")

            _ = try await VideoExporter.exportVideo(
                frames: frames, width: width, height: height, fps: fps, to: URL(fileURLWithPath: job.outputPath))
            onWindowDone?(index, ROIRefineTiming(
                encode: encodeTime, denoise: denoiseTime, decode: decodeTime, export: lap()))
        }
    }
}
