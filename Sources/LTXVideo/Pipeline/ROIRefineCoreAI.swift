// ROIRefineCoreAI.swift - mioh: ROI refine with the 48 DiT blocks as Core AI assets and the video VAE in MLX
// Copyright 2025

import CoreAI
import Foundation
@preconcurrency import MLX
import MLXNN

/// The 12 four-block Core AI groups written by scripts/apple/export_ltx23_dit_block_coreai.py (LoRA baked in,
/// int8 weights). Each group maps the hidden states x (T x 4096) to the next group's x; the other inputs are the
/// same for every group within a denoising step.
@available(macOS 27.0, *)
final class CoreAIDiTGroups: @unchecked Sendable {
    private struct Group {
        let function: InferenceFunction
        let saltName: String
        let saltWidth: Int
    }

    private let groups: [Group]
    /// Inputs that never change within a run (prompt context, RoPE), converted once.
    private var constant: [String: NDArray] = [:]

    func setConstants(context: MLXArray, cosine: MLXArray, sine: MLXArray) {
        constant = [
            "context": NDArray(scalars: context.asArray(Float.self), shape: context.shape),
            "rope_cosine": NDArray(scalars: cosine.asArray(Float.self), shape: cosine.shape),
            "rope_sine": NDArray(scalars: sine.asArray(Float.self), shape: sine.shape),
        ]
    }

    init(directory: URL) async throws {
        let assets = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "aimodel" && $0.lastPathComponent.hasPrefix("group") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard assets.count == 12 else {
            throw LTXError.invalidConfiguration("expected 12 Core AI DiT groups in \(directory.path), found \(assets.count)")
        }
        var groups: [Group] = []
        for asset in assets {
            let report = try JSONSerialization.jsonObject(
                with: Data(contentsOf: URL(fileURLWithPath: asset.path + ".json"))) as? [String: Any] ?? [:]
            guard let saltName = report["saltInput"] as? String, let saltWidth = report["saltWidth"] as? Int else {
                throw LTXError.invalidConfiguration("\(asset.lastPathComponent).json lacks saltInput / saltWidth")
            }
            let model = try await AIModel.specialize(
                contentsOf: asset, options: SpecializationOptions(preferredComputeUnitKind: .gpu),
                cache: .default, cachePolicy: .default)
            guard let function = try model.loadFunction(named: "main") else {
                throw LTXError.invalidConfiguration("\(asset.lastPathComponent) has no main function")
            }
            groups.append(Group(function: function, saltName: saltName, saltWidth: saltWidth))
        }
        self.groups = groups
    }

    /// All 48 blocks. Inputs are float32 MLX arrays: x (T, 4096), modulation (2, 9, 4096), rowSelect (T, 2),
    /// promptModulation (2, 4096), context (S, 4096), cosine / sine (32, T, 64).
    func callAsFunction(
        x: MLXArray, modulation: MLXArray, rowSelect: MLXArray, promptModulation: MLXArray
    ) async throws -> MLXArray {
        guard !constant.isEmpty else { throw LTXError.invalidConfiguration("setConstants was not called") }
        // The step's shared inputs are built once and reused by all 12 groups, and each group's output NDArray is
        // fed straight to the next group: only x enters from MLX and leaves to MLX once per step.
        let start = Date()
        var shared = constant
        shared["modulation"] = NDArray(scalars: modulation.asArray(Float.self), shape: modulation.shape)
        shared["row_select"] = NDArray(scalars: rowSelect.asArray(Float.self), shape: rowSelect.shape)
        shared["prompt_modulation"] = NDArray(scalars: promptModulation.asArray(Float.self),
                                              shape: promptModulation.shape)
        var hidden = NDArray(scalars: x.asArray(Float.self), shape: x.shape)
        let prepared = Date()
        for group in groups {
            var inputs = shared
            inputs["x"] = hidden
            inputs[group.saltName] = NDArray(scalars: [Float](repeating: 0, count: group.saltWidth),
                                             shape: [group.saltWidth])
            var result = try await group.function.run(inputs: inputs)
            guard let output = result.remove("x_out")?.ndArray else {
                throw LTXError.invalidConfiguration("Core AI DiT group returned no x_out")
            }
            hidden = output
        }
        shared.removeAll()
        let ran = Date()
        let values = try hidden.view(as: Float.self).withUnsafePointer { pointer, outShape, _ in
            var count = 1
            for index in 0 ..< outShape.count { count *= outShape[index] }
            return Array(UnsafeBufferPointer(start: pointer, count: count))
        }
        LTXDebug.log(String(format: "[roi-refine-coreai] inputs %.2fs, 12 groups %.2fs, output %.2fs",
                            prepared.timeIntervalSince(start), ran.timeIntervalSince(prepared),
                            Date().timeIntervalSince(ran)))
        return MLXArray(values, x.shape)
    }
}

/// Everything outside the DiT blocks, precomputed for one window geometry and sigma schedule by
/// scripts/apple/export_ltx23_roi_refine_constants.py.
struct ROIRefineConstants: @unchecked Sendable {  // read-only after init
    let sigmas: [Float]
    let arrays: [String: MLXArray]

    init(path: String) throws {
        arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let sigmas = arrays["sigmas"] else { throw LTXError.invalidConfiguration("\(path) has no sigmas") }
        self.sigmas = sigmas.asArray(Float.self)
    }

    subscript(_ name: String) -> MLXArray {
        guard let value = arrays[name] else { fatalError("ROI refine constants lack \(name)") }
        return value
    }
}

extension LTXPipeline {

    /// Load only the video VAE (encoder + decoder) from a file holding the checkpoint's `vae.*` tensors.
    public func loadVideoVAEOnly(path: String) throws {
        let weights = try loadArrays(url: URL(fileURLWithPath: path))
        let vae = LTXWeightLoader.splitUnifiedWeightsDict(weights).vae
        let decoder = VideoDecoder()
        try LTXWeightLoader.applyVAEWeights(vae, to: decoder)
        eval(decoder.parameters())
        vaeDecoder = decoder
        let encoder = VideoEncoder()
        try LTXWeightLoader.applyVAEEncoderWeights(
            try LTXWeightLoader.loadVAEEncoderWeightsFromUnified(from: path), to: encoder)
        eval(encoder.parameters())
        vaeEncoder = encoder
        Memory.clearCache()
    }

    /// Denoise the ROI tokens of one window with the Core AI DiT. `source` is the window's normalized latent
    /// (1, 128, F, H, W); returns the refined latent of the same shape. The source is both the appended
    /// reference and the clean context; draw tokens start from it re-noised to sigmas[0].
    @available(macOS 27.0, *)
    func denoiseROI(
        source: MLXArray, tokenMask: [Float], shape: VideoLatentShape, constants: ROIRefineConstants,
        dit: CoreAIDiTGroups, seed: UInt64
    ) async throws -> MLXArray {
        let target = shape.frames * shape.height * shape.width
        guard tokenMask.count == target, constants["rope_cosine"].dim(1) == 2 * target else {
            throw LTXError.invalidConfiguration("token mask / constants do not match a \(target)-token window")
        }
        let sigmas = constants.sigmas
        let patchWeight = constants["patchify_weight"], patchBias = constants["patchify_bias"]
        let outWeight = constants["proj_out_weight"], outBias = constants["proj_out_bias"]
        let table = constants["scale_shift_table"]
        let sourceTokens = patchify(source).asType(.float32)[0]                   // (target, 128)
        let clean = MLX.concatenated([sourceTokens, sourceTokens], axis: 0)      // + appended reference
        let draw = MLX.concatenated([MLXArray(tokenMask, [target]) .> 0.5, MLXArray.zeros([target], type: Bool.self)])
        let draw2d = draw.reshaped([2 * target, 1])
        let rowSelect = MLX.stacked([draw, .!draw], axis: 1).asType(.float32)    // row 0 = sigma, row 1 = 0
        MLXRandom.seed(seed)
        let noise = MLXRandom.normal(clean.shape)
        var latent = MLX.where(draw2d, MLXArray(sigmas[0]) * noise + MLXArray(1 - sigmas[0]) * clean, clean)
        MLX.eval(latent, rowSelect)
        for step in 0 ..< (sigmas.count - 1) {
            let x = MLX.matmul(latent, patchWeight.transposed()) + patchBias
            let hidden = try await dit(
                x: x, modulation: constants["modulation_\(step)"], rowSelect: rowSelect,
                promptModulation: constants["prompt_modulation_\(step)"])
            let embedding = MLX.matmul(rowSelect, constants["embedding_\(step)"])  // (T, 4096)
            let shift = table[0] + embedding, scale = table[1] + embedding
            let mean = hidden.mean(axis: -1, keepDims: true)
            let variance = ((hidden - mean) * (hidden - mean)).mean(axis: -1, keepDims: true)
            let normalized = (hidden - mean) * MLX.rsqrt(variance + 1e-6)
            let velocity = MLX.matmul(normalized * (1 + scale) + shift, outWeight.transposed()) + outBias
            latent = MLX.where(draw2d, latent + MLXArray(sigmas[step + 1] - sigmas[step]) * velocity, clean)
            MLX.eval(latent)
        }
        return unpatchify(latent[0 ..< target][.newAxis], shape: shape)
    }

    /// ROI refine of each job (an mp4 window) with the Core AI DiT.
    @available(macOS 27.0, *)
    public func generateROIRefineCoreAI(
        jobs: [ROIRefineJob],
        groupsDirectory: String,
        constantsPath: String,
        width: Int,
        height: Int,
        numFrames: Int,
        fps: Double,
        onWindowDone: (@Sendable (Int, ROIRefineTiming) -> Void)? = nil
    ) async throws {
        Memory.cacheLimit = 2 << 30
        let constants = try ROIRefineConstants(path: constantsPath)
        let dit = try await CoreAIDiTGroups(directory: URL(fileURLWithPath: groupsDirectory))
        dit.setConstants(context: constants["context"], cosine: constants["rope_cosine"], sine: constants["rope_sine"])
        let shape = VideoLatentShape.fromPixelDimensions(
            batch: 1, channels: 128, frames: numFrames, height: height, width: width)
        for (index, job) in jobs.enumerated() {
            var mark = Date()
            func lap() -> Double { let now = Date(); defer { mark = now }; return now.timeIntervalSince(mark) }
            let source = try await encodeVideo(
                path: job.sourceVideoPath, width: width, height: height, numFrames: numFrames)
            let encodeTime = lap()
            let latent = try await denoiseROI(
                source: source, tokenMask: job.tokenMask, shape: shape, constants: constants, dit: dit,
                seed: job.seed)
            let denoiseTime = lap()
            let frames = decodeFrames(latent: latent)
            MLX.eval(frames)
            Memory.clearCache()
            let decodeTime = lap()
            _ = try await VideoExporter.exportVideo(
                frames: frames, width: width, height: height, fps: fps, to: URL(fileURLWithPath: job.outputPath))
            onWindowDone?(index, ROIRefineTiming(
                encode: encodeTime, denoise: denoiseTime, decode: decodeTime, export: lap()))
        }
    }
}
