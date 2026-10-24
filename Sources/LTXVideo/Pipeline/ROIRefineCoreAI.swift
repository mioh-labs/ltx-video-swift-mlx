// ROIRefineCoreAI.swift - mioh: ROI refine with the 48 DiT blocks as Core AI assets and the video VAE in MLX
// Copyright 2025

import CoreAI
import Foundation
@preconcurrency import MLX
import MLXNN

func validROIRefineLayerGroups(_ groups: [[Int]]) -> Bool {
    !groups.contains(where: { $0.isEmpty }) && groups.flatMap { $0 } == Array(0..<48)
}

/// The 12 four-block Core AI groups written by scripts/apple/export_ltx23_dit_block_coreai.py (LoRA baked in,
/// int8 weights). Each group maps the hidden states x (T x 4096) to the next group's x; the other inputs are the
/// same for every group within a denoising step.
@available(macOS 27.0, *)
final class CoreAIDiTGroups: @unchecked Sendable {
    private struct Group {
        let function: InferenceFunction
        let saltName: String
        let saltWidth: Int
        /// Exported with --context-kv: takes context_key / context_value for its blocks instead of the context
        /// and the prompt modulation.
        let contextKV: Bool
        /// context_key / context_value per denoising step, (blocks, S, 4096) float16; empty without contextKV.
        var keyValues: [(key: NDArray, value: NDArray)] = []
    }

    private var groups: [Group]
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
        guard !assets.isEmpty else {
            throw LTXError.invalidConfiguration("no Core AI DiT groups in \(directory.path)")
        }
        let layerGroups = try assets.map { asset -> [Int] in
            let report = try JSONSerialization.jsonObject(
                with: Data(contentsOf: URL(fileURLWithPath: asset.path + ".json"))) as? [String: Any] ?? [:]
            guard let layers = report["layers"] as? [Int] else {
                throw LTXError.invalidConfiguration("\(asset.lastPathComponent).json lacks layers")
            }
            return layers
        }
        guard validROIRefineLayerGroups(layerGroups) else {
            throw LTXError.invalidConfiguration(
                "Core AI DiT groups must cover layers 0...47 exactly once in order: \(layerGroups)")
        }
        let requestedCompute = ProcessInfo.processInfo.environment["LTX_ROI_COREAI_COMPUTE"]?.lowercased()
        let compute: ComputeUnitKind = requestedCompute == "ane" || requestedCompute == "neuralengine"
            ? .neuralEngine : .gpu
        let specialization = SpecializationOptions(preferredComputeUnitKind: compute)
        var groups: [Group] = []
        for asset in assets {
            let report = try JSONSerialization.jsonObject(
                with: Data(contentsOf: URL(fileURLWithPath: asset.path + ".json"))) as? [String: Any] ?? [:]
            guard let saltName = report["saltInput"] as? String, let saltWidth = report["saltWidth"] as? Int else {
                throw LTXError.invalidConfiguration("\(asset.lastPathComponent).json lacks saltInput / saltWidth")
            }
            let model = try await AIModel.specialize(
                contentsOf: asset, options: specialization,
                cache: .default, cachePolicy: .default)
            guard let function = try model.loadFunction(named: "main") else {
                throw LTXError.invalidConfiguration("\(asset.lastPathComponent) has no main function")
            }
            groups.append(Group(function: function, saltName: saltName, saltWidth: saltWidth,
                                contextKV: report["contextKV"] as? Bool ?? false))
        }
        // The prompt and the sigma schedule are fixed, so each block's text cross-attention keys/values per step
        // come precomputed (scripts/apple/export_ltx23_roi_refine_context_kv.py) and are converted once here.
        if groups.contains(where: \.contextKV) {
            // Read each group's slice straight from the file into its NDArray: loading the whole 2.4 GB file as
            // MLX arrays first kept it two to three times in memory at the peak.
            let file = directory.deletingLastPathComponent().appendingPathComponent("context-kv.safetensors")
            let reader = try SafetensorsFloat16Reader(url: file)
            var step = 0
            while reader.has("key_\(step)"), reader.has("value_\(step)") {
                for index in groups.indices where groups[index].contextKV {
                    let layers = layerGroups[index]
                    groups[index].keyValues.append((
                        try reader.rows("key_\(step)", from: layers[0], count: layers.count),
                        try reader.rows("value_\(step)", from: layers[0], count: layers.count)))
                }
                step += 1
            }
            guard step > 0 else { throw LTXError.invalidConfiguration("\(file.path) holds no key_0/value_0") }
        }
        self.groups = groups
        LTXDebug.log(
            "[roi-refine-coreai] preferred=\(compute) allowed=\(specialization.allowedComputeUnitKinds)")
    }

    /// All 48 blocks. Inputs are float32 MLX arrays: x (T, 4096), modulation (2, 9, 4096), rowSelect (T, 2),
    /// promptModulation (2, 4096), context (S, 4096), cosine / sine (32, T, 64).
    func callAsFunction(
        x: MLXArray, modulation: MLXArray, rowSelect: MLXArray, promptModulation: MLXArray, step: Int,
        rope: (cosine: NDArray, sine: NDArray)? = nil
    ) async throws -> MLXArray {
        guard !constant.isEmpty else { throw LTXError.invalidConfiguration("setConstants was not called") }
        // The step's shared inputs are built once and reused by all 12 groups, and each group's output NDArray is
        // fed straight to the next group: only x enters from MLX and leaves to MLX once per step.
        let start = Date()
        var shared = constant
        if let rope {   // a token subset carries its own positions
            shared["rope_cosine"] = rope.cosine
            shared["rope_sine"] = rope.sine
        }
        shared["modulation"] = NDArray(scalars: modulation.asArray(Float.self), shape: modulation.shape)
        shared["row_select"] = NDArray(scalars: rowSelect.asArray(Float.self), shape: rowSelect.shape)
        shared["prompt_modulation"] = NDArray(scalars: promptModulation.asArray(Float.self),
                                              shape: promptModulation.shape)
        var hidden = NDArray(scalars: x.asArray(Float.self), shape: x.shape)
        let prepared = Date()
        for group in groups {
            var inputs = shared
            if group.contextKV {
                guard group.keyValues.indices.contains(step) else {
                    throw LTXError.invalidConfiguration("no precomputed context keys/values for step \(step)")
                }
                inputs["context"] = nil
                inputs["prompt_modulation"] = nil
                inputs["context_key"] = group.keyValues[step].key
                inputs["context_value"] = group.keyValues[step].value
            }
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

/// Float16 tensors of a .safetensors file read slice by slice along their first dimension.
@available(macOS 27.0, *)
struct SafetensorsFloat16Reader {
    private let handle: FileHandle
    private let dataStart: UInt64
    private let entries: [String: (shape: [Int], offset: UInt64)]

    init(url: URL) throws {
        handle = try FileHandle(forReadingFrom: url)
        guard let sizeData = try handle.read(upToCount: 8), sizeData.count == 8 else {
            throw LTXError.invalidConfiguration("\(url.lastPathComponent) is not a safetensors file")
        }
        let headerSize = sizeData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard let headerData = try handle.read(upToCount: Int(headerSize)),
            let header = try JSONSerialization.jsonObject(with: headerData) as? [String: Any]
        else { throw LTXError.invalidConfiguration("\(url.lastPathComponent) has an unreadable header") }
        var entries: [String: (shape: [Int], offset: UInt64)] = [:]
        for (name, value) in header where name != "__metadata__" {
            guard let info = value as? [String: Any], info["dtype"] as? String == "F16",
                let shape = info["shape"] as? [Int], let offsets = info["data_offsets"] as? [Int]
            else { continue }
            entries[name] = (shape, UInt64(offsets[0]))
        }
        self.entries = entries
        dataStart = 8 + headerSize
    }

    func has(_ name: String) -> Bool { entries[name] != nil }

    /// `count` rows of the first dimension, starting at `first`, as a Float16 NDArray.
    func rows(_ name: String, from first: Int, count: Int) throws -> NDArray {
        guard let entry = entries[name], first + count <= entry.shape[0] else {
            throw LTXError.invalidConfiguration("context keys/values lack \(name)[\(first) ..< \(first + count)]")
        }
        let row = entry.shape.dropFirst().reduce(1, *)
        try handle.seek(toOffset: dataStart + entry.offset + UInt64(first * row * 2))
        guard let data = try handle.read(upToCount: count * row * 2), data.count == count * row * 2 else {
            throw LTXError.invalidConfiguration("context keys/values \(name) are truncated")
        }
        let scalars = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
        return NDArray(scalars: scalars, shape: [count] + Array(entry.shape.dropFirst()))
    }
}

/// Everything outside the DiT blocks, precomputed for one window geometry and sigma schedule by
/// scripts/apple/export_ltx23_roi_refine_constants.py.
struct ROIRefineConstants: @unchecked Sendable {  // read-only after init
    let sigmas: [Float]
    let arrays: [String: MLXArray]
    /// Each step's row in the exported file, which indexes its precomputed context keys/values.
    let exportedRows: [Int]

    init(path: String) throws {
        arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let sigmas = arrays["sigmas"] else { throw LTXError.invalidConfiguration("\(path) has no sigmas") }
        self.sigmas = sigmas.asArray(Float.self)
        exportedRows = Array(0 ..< (self.sigmas.count - 1))
    }

    private init(sigmas: [Float], arrays: [String: MLXArray], exportedRows: [Int]) {
        self.sigmas = sigmas
        self.arrays = arrays
        self.exportedRows = exportedRows
    }

    /// Distilled schedules by step count (the terminal 0 left out). 1-3 are the stage-2 refine schedule and
    /// its subsets; 4-8 are the tail of the 8-step distilled schedule, so they start from more noise.
    static let distilledSchedules: [Int: [Float]] = [
        1: [0.909375],
        2: [0.909375, 0.421875],
        3: [0.909375, 0.725, 0.421875],
        4: [0.975, 0.909375, 0.725, 0.421875],
        5: [0.98125, 0.975, 0.909375, 0.725, 0.421875],
        6: [0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875],
        7: [0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875],
        8: [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875],
    ]
    static let defaultSteps = 2

    /// The constants re-indexed for a `steps`-step schedule. Constants exported with every distilled sigma
    /// (--sigmas 1,0.99375,...,0.421875,0) serve any step count; older ones only their own schedule, which a
    /// nil `steps` keeps (a nil on all-sigma constants means `defaultSteps`).
    func scheduled(steps: Int?) throws -> ROIRefineConstants {
        let wanted: [Float]
        if let steps {
            guard let schedule = Self.distilledSchedules[steps] else {
                throw LTXError.invalidConfiguration("ROI refine steps must be 1...8, got \(steps)")
            }
            wanted = schedule
        } else if sigmas.count == 9, let schedule = Self.distilledSchedules[Self.defaultSteps] {
            wanted = schedule
        } else {
            return self
        }
        if Array(sigmas.dropLast()) == wanted { return self }
        let rows = try wanted.map { sigma -> Int in
            guard let row = sigmas.dropLast().firstIndex(of: sigma) else {
                throw LTXError.invalidConfiguration(
                    "these ROI refine constants have no sigma \(sigma); re-export them with every distilled sigma")
            }
            return row
        }
        var remapped = arrays.filter { key, _ in
            !["modulation_", "prompt_modulation_", "embedding_"].contains { key.hasPrefix($0) }
        }
        for (step, row) in rows.enumerated() {
            for name in ["modulation", "prompt_modulation", "embedding"] {
                remapped["\(name)_\(step)"] = arrays["\(name)_\(row)"]
            }
        }
        return ROIRefineConstants(sigmas: wanted + [0], arrays: remapped, exportedRows: rows)
    }

    subscript(_ name: String) -> MLXArray {
        guard let value = arrays[name] else { fatalError("ROI refine constants lack \(name)") }
        return value
    }
}

extension LTXPipeline {
    /// VAE normalization statistics used by the latent spatial upscaler.
    func roiRefineLatentStatistics() throws -> (mean: MLXArray, standardDeviation: MLXArray) {
        guard let decoder = vaeDecoder else {
            throw LTXError.modelNotLoaded("VAE decoder")
        }
        MLX.eval(decoder.meanOfMeans, decoder.stdOfMeans)
        return (decoder.meanOfMeans, decoder.stdOfMeans)
    }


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
        var clean = MLX.concatenated([sourceTokens, sourceTokens], axis: 0)      // + appended reference
        var draw = MLX.concatenated([MLXArray(tokenMask, [target]) .> 0.5, MLXArray.zeros([target], type: Bool.self)])
        MLXRandom.seed(seed)
        var noise = MLXRandom.normal(clean.shape)
        // Opt-in (LTX_ROI_PRUNE_MARGIN=k): only tokens within k latent cells of a drawn token, and the same reference
        // tokens, go through the DiT; the others are kept tokens far from the mosaic and stay clean. DiT ~8% faster,
        // but off by default: Core AI holds ~2.5 GB more for every token count it meets, and a long export with
        // pruning grew the server past 60 GB until the GPU command buffers failed.
        var subset: [Int32]? = nil
        var rope: (cosine: NDArray, sine: NDArray)? = nil
        let margin = ProcessInfo.processInfo.environment["LTX_ROI_PRUNE_MARGIN"].flatMap(Int.init) ?? -1
        if margin >= 0 {
            // One spatial footprint for all latent frames: the union of every frame's drawn tokens, grown by the
            // margin. The kept continuation frames have no drawn tokens of their own, and dropping them would cut
            // the window off from the previous window's detail.
            let plane = shape.height * shape.width
            var footprint = [Bool](repeating: false, count: plane)
            for frame in 0 ..< shape.frames {
                for y in 0 ..< shape.height {
                    for x in 0 ..< shape.width where tokenMask[frame * plane + y * shape.width + x] > 0.5 {
                        for yy in max(0, y - margin) ... min(shape.height - 1, y + margin) {
                            for xx in max(0, x - margin) ... min(shape.width - 1, x + margin) {
                                footprint[yy * shape.width + xx] = true
                            }
                        }
                    }
                }
            }
            // Core AI keeps a specialised graph (and its buffers) for every token count it sees, so a count that
            // changed with every window grew the server past 60 GB over a long export. The footprint is rounded up
            // to a multiple of `bucket` cells by growing it ring by ring: at most plane / bucket distinct counts.
            let bucket = 32
            var count = footprint.filter { $0 }.count
            let wanted = min(plane, (count + bucket - 1) / bucket * bucket)
            while count < wanted {
                var ring: [Int] = []
                for cell in 0 ..< plane where !footprint[cell] {
                    let y = cell / shape.width, x = cell % shape.width
                    let touches = [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)].contains { yy, xx in
                        yy >= 0 && yy < shape.height && xx >= 0 && xx < shape.width && footprint[yy * shape.width + xx]
                    }
                    if touches { ring.append(cell) }
                }
                if ring.isEmpty {   // nothing adjacent (empty footprint): take any free cells
                    ring = (0 ..< plane).filter { !footprint[$0] }
                }
                for cell in ring.prefix(wanted - count) { footprint[cell] = true }
                count = footprint.filter { $0 }.count
            }
            let near = (0 ..< target).map { footprint[$0 % plane] }
            let kept = near.indices.filter { near[$0] }.map(Int32.init)
            if !kept.isEmpty, kept.count < target {
                let indices = kept + kept.map { $0 + Int32(target) }
                subset = indices
                let gather = MLXArray(indices)
                clean = clean[gather]
                draw = draw[gather]
                noise = noise[gather]
                let cosine = constants["rope_cosine"][0..., gather], sine = constants["rope_sine"][0..., gather]
                rope = (NDArray(scalars: cosine.asArray(Float.self), shape: cosine.shape),
                        NDArray(scalars: sine.asArray(Float.self), shape: sine.shape))
            }
        }
        let tokens = clean.dim(0)
        let draw2d = draw.reshaped([tokens, 1])
        let rowSelect = MLX.stacked([draw, .!draw], axis: 1).asType(.float32)    // row 0 = sigma, row 1 = 0
        var latent = MLX.where(draw2d, MLXArray(sigmas[0]) * noise + MLXArray(1 - sigmas[0]) * clean, clean)
        MLX.eval(latent, rowSelect)
        for step in 0 ..< (sigmas.count - 1) {
            let x = MLX.matmul(latent, patchWeight.transposed()) + patchBias
            let hidden = try await dit(
                x: x, modulation: constants["modulation_\(step)"], rowSelect: rowSelect,
                promptModulation: constants["prompt_modulation_\(step)"], step: constants.exportedRows[step], rope: rope)
            let embedding = MLX.matmul(rowSelect, constants["embedding_\(step)"])  // (T, 4096)
            let shift = table[0] + embedding, scale = table[1] + embedding
            let mean = hidden.mean(axis: -1, keepDims: true)
            let variance = ((hidden - mean) * (hidden - mean)).mean(axis: -1, keepDims: true)
            let normalized = (hidden - mean) * MLX.rsqrt(variance + 1e-6)
            let velocity = MLX.matmul(normalized * (1 + scale) + shift, outWeight.transposed()) + outBias
            latent = MLX.where(draw2d, latent + MLXArray(sigmas[step + 1] - sigmas[step]) * velocity, clean)
            MLX.eval(latent)
        }
        if let subset {   // put the refined subset back among the untouched target tokens
            let kept = subset.count / 2
            var full = sourceTokens
            full[MLXArray(Array(subset[0 ..< kept]))] = latent[0 ..< kept]
            return unpatchify(full[.newAxis], shape: shape)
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
        spatialUpscalerPath: String? = nil,
        onWindowDone: (@Sendable (Int, ROIRefineTiming) -> Void)? = nil
    ) async throws {
        Memory.cacheLimit = 2 << 30
        let constants = try ROIRefineConstants(path: constantsPath)
        let dit = try await CoreAIDiTGroups(directory: URL(fileURLWithPath: groupsDirectory))
        dit.setConstants(context: constants["context"], cosine: constants["rope_cosine"], sine: constants["rope_sine"])
        let upscaler = try spatialUpscalerPath.map(loadSpatialUpscaler(from:))
        guard upscaler == nil || (width.isMultiple(of: 2) && height.isMultiple(of: 2)) else {
            throw LTXError.invalidConfiguration("latent spatial upscaling requires even width and height")
        }
        let shape = VideoLatentShape.fromPixelDimensions(
            batch: 1, channels: 128, frames: numFrames, height: height, width: width)
        for (index, job) in jobs.enumerated() {
            var mark = Date()
            func lap() -> Double { let now = Date(); defer { mark = now }; return now.timeIntervalSince(mark) }
            let source: MLXArray
            if let upscaler, let decoder = vaeDecoder {
                let low = try await encodeVideo(
                    path: job.sourceVideoPath, width: width / 2, height: height / 2, numFrames: numFrames)
                source = upsampleLatents(
                    low, upscaler: upscaler, latentMean: decoder.meanOfMeans, latentStd: decoder.stdOfMeans)
                MLX.eval(source)
            } else {
                source = try await encodeVideo(
                    path: job.sourceVideoPath, width: width, height: height, numFrames: numFrames)
            }
            guard source.shape == [shape.batch, shape.channels, shape.frames, shape.height, shape.width] else {
                throw LTXError.invalidConfiguration(
                    "spatial upscaler produced \(source.shape), expected "
                    + "[\(shape.batch), \(shape.channels), \(shape.frames), \(shape.height), \(shape.width)]")
            }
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
