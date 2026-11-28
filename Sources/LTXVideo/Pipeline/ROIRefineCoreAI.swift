// ROIRefineCoreAI.swift - mioh: ROI refine with the 48 DiT blocks as Core AI assets and the video VAE in MLX
// Copyright 2025

import CoreAI
import Foundation
@preconcurrency import MLX
import MLXNN

func validROIRefineLayerGroups(_ groups: [[Int]]) -> Bool {
    !groups.contains(where: { $0.isEmpty }) && groups.flatMap { $0 } == Array(0..<48)
}

/// Correlate the initial diffusion noise along latent time without reducing its
/// spatial variance.  Unlike RGB temporal filtering this happens before the
/// DiT draws texture, so it gives neighbouring latent frames the same texture
/// seed instead of averaging already-rendered detail away.
func roiTemporalNoise(
    _ independent: MLXArray, frames: Int, height: Int, width: Int, correlation: Float
) -> MLXArray {
    let rho = max(0, min(0.99, correlation))
    guard rho > 0, frames > 1 else { return independent }
    let plane = height * width
    let target = frames * plane
    precondition(independent.dim(0) >= target)
    let channels = independent.dim(1)
    let source = independent[0 ..< target].reshaped([frames, plane, channels])
    let innovation = sqrt(max(0, 1 - rho * rho))
    var timeline: [MLXArray] = [source[0 ..< 1]]
    timeline.reserveCapacity(frames)
    for frame in 1 ..< frames {
        timeline.append(timeline[frame - 1] * rho + source[frame ..< frame + 1] * innovation)
    }
    let correlated = MLX.concatenated(timeline, axis: 0).reshaped([target, channels])
    return MLX.concatenated([correlated, independent[target...]], axis: 0)
}

/// The generation noise of latent frames `first ..< first + count` of a whole video, (count * plane, 128).
///
/// Every latent frame has its own random key, made from the seed and the frame's index in the video, so the noise does
/// not depend on which clip or window the frame is drawn in: two clips that share video time start from the same noise
/// there, and their pictures agree more where the clips are cross-faded.
func roiTimelineNoise(seed: UInt64, first: Int, count: Int, plane: Int) -> MLXArray {
    func keyed(_ index: Int) -> MLXArray {
        let key = MLXRandom.key(seed &* 0x9E37_79B9_7F4A_7C15 &+ UInt64(bitPattern: Int64(index)))
        return MLXRandom.normal([plane, 128], key: key)
    }
    // LTX_ROI_TEMPORAL_NOISE_CORRELATION rho > 0: an AR(1) time line, n_t = rho n_(t-1) + sqrt(1 - rho^2) e_t, started
    // `lead` frames early so that it has settled (rho^lead < 1%) and still depends only on video time, not on the clip.
    // A one-step student draws its picture almost straight from the noise; independent noise per latent frame made its
    // restored area sway every 8 frames (dmd-gan).
    let rho = max(0, min(0.99, ProcessInfo.processInfo.environment["LTX_ROI_TEMPORAL_NOISE_CORRELATION"]
        .flatMap(Float.init) ?? 0))
    guard rho > 0 else { return MLX.concatenated((first ..< first + count).map(keyed), axis: 0) }
    let lead = min(64, Int((log(0.01) / log(Double(rho))).rounded(.up)))
    let innovation = sqrt(1 - rho * rho)
    var state = keyed(first - lead)
    var frames: [MLXArray] = []
    frames.reserveCapacity(count)
    for index in (first - lead + 1) ..< (first + count) {
        state = state * rho + keyed(index) * innovation
        if index >= first { frames.append(state) }
    }
    return MLX.concatenated(frames, axis: 0)
}

/// Classifier-free and spatio-temporal guidance for the ROI refine, as the ltx-trainer validation sampler uses them
/// (MultiModalGuider: cfg 3, stg 1 on every block, rescale 0.7 there). Off by default (cfg 1, stg 0, rescale 0):
/// CFG doubles the DiT work per step and needs constants with context_negative, STG adds another pass and needs
/// DiT groups exported with --self-attn-skip-input. LTX_ROI_CFG_SCALE / LTX_ROI_STG_SCALE /
/// LTX_ROI_GUIDANCE_RESCALE set them.
public struct ROIRefineGuidance: Equatable, Sendable {
    public var cfg: Float = 1
    public var stg: Float = 0
    public var rescale: Float = 0

    public var isActive: Bool { cfg != 1 || stg != 0 }

    public static let current: ROIRefineGuidance = {
        let environment = ProcessInfo.processInfo.environment
        var guidance = ROIRefineGuidance()
        if let value = environment["LTX_ROI_CFG_SCALE"].flatMap(Float.init) { guidance.cfg = value }
        if let value = environment["LTX_ROI_STG_SCALE"].flatMap(Float.init) { guidance.stg = value }
        if let value = environment["LTX_ROI_GUIDANCE_RESCALE"].flatMap(Float.init) {
            guidance.rescale = max(0, min(1, value))
        }
        return guidance
    }()
}

/// Debug (LTX_ROI_PARITY_DIR): while the server sets `directory` for a window, the sampler writes its initial noise
/// and every step's DiT outputs there as float32 safetensors (float16 arrays stay float16), for a step-by-step
/// comparison with ltx-trainer.
enum ROIParityTrace {
    nonisolated(unsafe) static var directory: URL?
    /// Set around one step's conditional pass: every DiT group's output (target rows) is written as <label>-groupNN.
    nonisolated(unsafe) static var groupLabel: String?

    static func save(_ name: String, _ arrays: [String: MLXArray]) {
        guard let directory else { return }
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try MLX.save(arrays: arrays.mapValues { $0.dtype == .float16 ? $0 : $0.asType(.float32) },
                         url: directory.appendingPathComponent("\(name).safetensors"))
        } catch {
            FileHandle.standardError.write(Data("roi-refine: parity trace \(name) not written: \(error)\n".utf8))
        }
    }
}

/// Immutable hand-off of one window from a scene-wide noise timeline into the
/// pipeline actor. MLXArray does not declare Sendable; this value is read-only.
struct ROIRefineInitialNoise: @unchecked Sendable {
    let array: MLXArray
}

/// One window's denoising state between steps (`prepareROIDenoise` / `roiDenoiseStep` / `finishROIDenoise`), so
/// windows that share latent slots can be advanced in lockstep and averaged after every step.
@available(macOS 27.0, *)
struct ROIDenoiseWindow: @unchecked Sendable {
    let shape: VideoLatentShape
    let sourceTokens: MLXArray
    let clean: MLXArray
    /// (tokens, 1) Bool: drawn tokens (the appended reference is never drawn)
    let draw2d: MLXArray
    let rowSelect: MLXArray
    let subset: [Int32]?
    let rope: ROIRope?
    /// (tokens, 128): the target tokens followed by the reference tokens
    var latent: MLXArray
    /// (tokens, 128) added to the DiT's input at every step: the control maps on the drawn tokens, zero elsewhere
    /// (`ROIMapInjection`); nil for packs without map injection.
    var injection: MLXArray? = nil
    /// Set by `denoiseROI` (sequential windows only) when LTX_ROI_REFERENCE_CACHE=1 asks for the reference-token cache.
    var referenceCacheKey: Int? = nil
    /// Rows of `subset` that are target tokens; nil: the first half (target and reference pruned alike)
    var targetRows: Int? = nil
}

/// The 12 four-block Core AI groups written by scripts/apple/export_ltx23_dit_block_coreai.py (LoRA baked in,
/// int8 weights). Each group maps the hidden states x (T x 4096) to the next group's x; the other inputs are the
/// same for every group within a denoising step.
@available(macOS 27.0, *)
private final class ROIRefineOutputBuffers {
    private struct Slot {
        let descriptor: NDArrayDescriptor
        var value: NDArray
    }
    private var slots: [Slot?] = [nil, nil, nil, nil]
    private var next = [0, 0]

    // Invocation-scoped: conditional and perturbed branches never write to
    // each other's slots. NDArray's mutable view preserves copy-on-write when
    // a caller still holds a prior output (including the shared STG prefix).
    func run(_ function: InferenceFunction, inputs: [String: NDArray], perturbed: Bool) async throws -> NDArray {
        guard let input = inputs["x"],
              case .ndArray(let raw) = function.descriptor.outputDescriptor(of: "x_out") else {
            throw LTXError.invalidConfiguration("Core AI DiT output descriptor missing")
        }
        let descriptor = raw.hasDynamicShape ? raw.resolvingDynamicDimensions(input.shape) : raw
        let branch = perturbed ? 1 : 0
        let index = branch * 2 + next[branch]
        next[branch] = 1 - next[branch]
        var output = slots[index].flatMap { $0.descriptor == descriptor ? $0.value : nil }
            ?? NDArray(descriptor: descriptor)
        slots[index] = nil
        do {
            var views = InferenceFunction.MutableViews()
            views.insert(&output, for: "x_out")
            _ = try await function.run(inputs: inputs, outputViews: views)
        }
        slots[index] = Slot(descriptor: descriptor, value: output)
        return output
    }
}

/// RoPE rows of a token subset, handed from the window to the DiT (read-only once made).
struct ROIRope: @unchecked Sendable {
    let cosine: MLXArray
    let sine: MLXArray
}

@available(macOS 27.0, *)
final class CoreAIDiTGroups: @unchecked Sendable {
    private let nativeMXFP8: ROIRefineMXFP8?
    private func runNativeMX(x: MLXArray, modulation: MLXArray, rowSelect: MLXArray,
                             promptModulation: MLXArray, rope: ROIRope?,
                             negative: Bool = false, paired: Bool = false, skip: Bool = false,
                             referenceCache: ROIRefineMXFP8.ReferenceCache? = nil) throws -> (MLXArray, MLXArray?)? {
        guard let nativeMXFP8 else { return nil }
        guard let constants = mlxConstants, let context = negative ? constants.negative : constants.context else {
            throw LTXError.invalidConfiguration("MXFP8 constants not set")
        }
        return try nativeMXFP8.run(x: x, modulation: modulation, rowSelect: rowSelect,
            promptModulation: promptModulation, context: context,
            cosine: rope?.cosine ?? constants.cosine, sine: rope?.sine ?? constants.sine,
            stgBlocks: Self.stgBlocks, paired: paired, skip: skip, referenceCache: referenceCache)
    }
    func releaseReferenceCache() { nativeMXFP8?.releaseReferenceCache() }
    /// MXFP8 reads its MLX inputs functionally (never in place), so callers can share them between passes.
    var usesNativeMXFP8: Bool { nativeMXFP8 != nil }
    private static let profileGroups = ProcessInfo.processInfo.environment["LTX_ROI_PROFILE_GROUPS"] == "1"
    private struct Group {
        let function: InferenceFunction?
        let asset: URL
        let saltName: String
        let saltWidth: Int
        /// Exported with --context-kv: takes context_key / context_value for its blocks instead of the context
        /// and the prompt modulation.
        let contextKV: Bool
        /// context_key / context_value per denoising step, (blocks, S, 4096) float16; empty without contextKV.
        var keyValues: [(key: NDArray, value: NDArray)] = []
        /// Exported with --self-attn-skip-input: takes self_attn_skip (shape [1]); 1 is the STG perturbation.
        var selfAttentionSkip = false
        /// The layers that perturbation reaches (--stg-blocks; all of the group's layers if not given).
        var selfAttentionSkipLayers: [Int] = []
    }

    /// Layers the STG pass perturbs, as ltx-trainer's stg_blocks (default [28]); LTX_ROI_STG_BLOCKS overrides.
    static let stgBlocks: Set<Int> = {
        let value = ProcessInfo.processInfo.environment["LTX_ROI_STG_BLOCKS"] ?? "28"
        return Set(value.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })
    }()
    private var layerGroups: [[Int]] = []

    private var groups: [Group]
    private let specialization: SpecializationOptions
    private let streamBatchSize: Int
    private let retainedGroupCount: Int
    private final class RetainedFunctions: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [Int: InferenceFunction] = [:]
        private var cachingAllowed = true
        private var pressureSource: DispatchSourceMemoryPressure?
        func value(_ index: Int) -> InferenceFunction? {
            lock.withLock { cachingAllowed ? values[index] : nil }
        }
        func insert(_ function: InferenceFunction, at index: Int) {
            lock.withLock { if cachingAllowed { values[index] = function } }
        }
        func clear() { lock.withLock { values.removeAll() } }
        func observePressure() {
            let source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical],
                                                                queue: .global(qos: .utility))
            pressureSource = source
            source.setEventHandler { [weak self] in
                guard let self, let flags = self.pressureSource?.data else { return }
                let allowed = !flags.contains(.warning) && !flags.contains(.critical)
                self.lock.withLock {
                    self.cachingAllowed = allowed
                    if !allowed { self.values.removeAll() }
                }
                FileHandle.standardError.write(Data("roi-dit-cache memory-pressure caching=\(allowed ? 1 : 0)\n".utf8))
            }
            source.resume()
        }
        deinit { pressureSource?.cancel() }
    }
    private let retainedFunctions = RetainedFunctions()
    private var retainedShape: [[Int]]?
    private var retainedConstantsShape: [[Int]]?
    private struct LoadedChunk: @unchecked Sendable {
        let functions: [Int: InferenceFunction]
    }
    /// Inputs that never change within a run (prompt context, RoPE), converted once.
    private var constant: [String: NDArray] = [:]
    /// The negative prompt's context for CFG (constants' context_negative), when the constants hold one.
    private var negativeContext: NDArray?
    /// The same constants as MLX arrays. The native MXFP8 DiT reads only these: converting the RoPE tables (up to
    /// 134 MB at 121 frames) to Core AI NDArrays and back cost about a second each time a scene's constants were set.
    private var mlxConstants: (context: MLXArray, cosine: MLXArray, sine: MLXArray, negative: MLXArray?)?

    /// Whether the groups perturb exactly `stgBlocks` in the STG pass: each group holding an STG block takes the
    /// self_attn_skip input and its perturbed layers are precisely its STG blocks.
    var supportsSelfAttentionSkip: Bool {
        if groups.isEmpty, nativeMXFP8 != nil {   // no Core AI blocks: the native layers perturb Self.stgBlocks themselves
            let count = nativeMXFP8?.layerCount ?? 48
            return !Self.stgBlocks.isEmpty && Self.stgBlocks.allSatisfy { (0 ..< count).contains($0) }
        }
        return !Self.stgBlocks.isEmpty && zip(groups, layerGroups).allSatisfy { group, layers in
            let wanted = Set(layers).intersection(Self.stgBlocks)
            return wanted.isEmpty || (group.selfAttentionSkip && Set(group.selfAttentionSkipLayers) == wanted)
        }
    }
    var hasNegativeContext: Bool { mlxConstants?.negative != nil }

    func setConstants(context: MLXArray, cosine: MLXArray, sine: MLXArray, negativeContext: MLXArray? = nil) {
        // A persistent function may internally cache a shape-specific GPU
        // executable. Release it when shapes change rather than accumulating
        // workspaces for every ROI size. Called between serial window runs.
        let signature = [context.shape, cosine.shape, sine.shape]
        if retainedConstantsShape != signature {
            retainedFunctions.clear()
            retainedShape = nil
            retainedConstantsShape = signature
        }
        let float = (context.asType(.float32), cosine.asType(.float32), sine.asType(.float32),
                     negativeContext?.asType(.float32))
        mlxConstants = (float.0, float.1, float.2, float.3)
        guard nativeMXFP8 == nil else {   // the native layers never read the Core AI copies
            constant = [:]
            self.negativeContext = nil
            return
        }
        constant = [
            "context": NDArray(scalars: context.asArray(Float.self), shape: context.shape),
            "rope_cosine": NDArray(scalars: cosine.asArray(Float.self), shape: cosine.shape),
            "rope_sine": NDArray(scalars: sine.asArray(Float.self), shape: sine.shape),
        ]
        self.negativeContext = negativeContext.map {
            NDArray(scalars: $0.asArray(Float.self), shape: $0.shape)
        }
    }

    private func matchRetainedShape(_ x: MLXArray, shared: [String: NDArray]) {
        guard retainedGroupCount > 0 else { return }
        // Selective token packing may override RoPE without changing the
        // constants file. Guard the actual input signature, not only canvas.
        let signature = [x.shape] + shared.keys.sorted().compactMap { shared[$0]?.shape }
        if retainedShape != signature {
            retainedFunctions.clear()
            retainedShape = signature
            if Self.profileGroups {
                FileHandle.standardError.write(Data("roi-dit-cache reset=shape\n".utf8))
            }
        }
    }

    init(directory: URL, mxfp8Directory: URL? = nil) async throws {
        nativeMXFP8 = try mxfp8Directory.map { try ROIRefineMXFP8(directory: $0) }
        let assets = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "aimodel" && $0.lastPathComponent.hasPrefix("group") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if assets.isEmpty, nativeMXFP8 != nil {
            // A native MXFP8 pack needs no Core AI blocks (every layer runs in ROIRefineMXFP8, whose catalog covers
            // all 48): there is nothing to specialise, stream or retain.
            specialization = SpecializationOptions(preferredComputeUnitKind: .gpu)
            retainedGroupCount = 0
            streamBatchSize = 0
            groups = []
            return
        }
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
        self.specialization = specialization
        let environment = ProcessInfo.processInfo.environment
        let streamGroups = mxfp8Directory != nil || (environment["LTX_ROI_STREAM_DIT_GROUPS"].map { $0 == "1" }
            ?? (environment["LTX_ROI_MEMORY_FIRST"] == "1"))
        let retained = streamGroups
            ? min(2, max(0, Int(environment["LTX_ROI_RETAIN_GROUPS"] ?? "0") ?? 0)) : 0
        self.retainedGroupCount = retained
        // With two pinned functions, one current + one prefetched function
        // preserves the old four-function bound. Cache hits are shared refs.
        self.streamBatchSize = streamGroups
            ? (retained > 0 ? 1 : min(3, max(1, Int(environment["LTX_ROI_DIT_STREAM_BATCH"] ?? "2") ?? 2))) : 0
        var groups: [Group] = []
        for asset in assets {
            let report = try JSONSerialization.jsonObject(
                with: Data(contentsOf: URL(fileURLWithPath: asset.path + ".json"))) as? [String: Any] ?? [:]
            guard let saltName = report["saltInput"] as? String, let saltWidth = report["saltWidth"] as? Int else {
                throw LTXError.invalidConfiguration("\(asset.lastPathComponent).json lacks saltInput / saltWidth")
            }
            var function: InferenceFunction?
            if !streamGroups {
                let model = try await AIModel.specialize(
                    contentsOf: asset, options: specialization,
                    cache: .default, cachePolicy: .default)
                guard let loaded = try model.loadFunction(named: "main") else {
                    throw LTXError.invalidConfiguration("\(asset.lastPathComponent) has no main function")
                }
                function = loaded
            }
            let skip = report["selfAttentionSkipInput"] as? Bool ?? false
            groups.append(Group(function: function, asset: asset, saltName: saltName, saltWidth: saltWidth,
                                contextKV: report["contextKV"] as? Bool ?? false,
                                selfAttentionSkip: skip,
                                selfAttentionSkipLayers: skip
                                    ? (report["selfAttentionSkipLayers"] as? [Int] ?? report["layers"] as? [Int] ?? [])
                                    : []))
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
        self.layerGroups = layerGroups
        if retainedGroupCount > 0 { retainedFunctions.observePressure() }
        if streamGroups, nativeMXFP8 == nil {
            FileHandle.standardError.write(Data(
                "ROI Refine: streaming DiT groups; batch \(streamBatchSize), retained \(retainedGroupCount), next batch prefetched, at most \(streamBatchSize * 2 + retainedGroupCount) functions (weights/precision unchanged)\n".utf8))
        }
        LTXDebug.log(
            "[roi-refine-coreai] preferred=\(compute) allowed=\(specialization.allowedComputeUnitKinds)")
    }

    /// All 48 blocks. Inputs are float32 MLX arrays: x (T, 4096), modulation (2, 9, 4096), rowSelect (T, 2),
    /// promptModulation (2, 4096), context (S, 4096), cosine / sine (32, T, 64).
    /// `negative` runs the blocks on the negative prompt's context (CFG); `skipSelfAttention` the STG pass.
    func callAsFunction(
        x: MLXArray, modulation: MLXArray, rowSelect: MLXArray, promptModulation: MLXArray, step: Int,
        rope: ROIRope? = nil, negative: Bool = false, skipSelfAttention: Bool = false,
        referenceCache: ROIRefineMXFP8.ReferenceCache? = nil
    ) async throws -> MLXArray {
        guard mlxConstants != nil else { throw LTXError.invalidConfiguration("setConstants was not called") }
        if negative, mlxConstants?.negative == nil {
            throw LTXError.invalidConfiguration("CFG needs constants exported with --negative-prompt-embedding")
        }
        if negative, groups.contains(where: \.contextKV) {
            throw LTXError.invalidConfiguration("CFG needs DiT groups that take the context (not --context-kv)")
        }
        if skipSelfAttention, !supportsSelfAttentionSkip {
            throw LTXError.invalidConfiguration(
                "STG on blocks \(Self.stgBlocks.sorted()) needs DiT groups exported with --self-attn-skip-input "
                + "--stg-blocks covering exactly those blocks")
        }
        // The step's shared inputs are built once and reused by all 12 groups, and each group's output NDArray is
        // fed straight to the next group: only x enters from MLX and leaves to MLX once per step.
        let start = Date()
        if let result = try runNativeMX(x: x, modulation: modulation, rowSelect: rowSelect, promptModulation: promptModulation, rope: rope, negative: negative, skip: skipSelfAttention, referenceCache: referenceCache) { return result.0 }
        var shared = constant
        if let rope {   // a token subset carries its own positions
            shared["rope_cosine"] = NDArray(scalars: rope.cosine.asArray(Float.self), shape: rope.cosine.shape)
            shared["rope_sine"] = NDArray(scalars: rope.sine.asArray(Float.self), shape: rope.sine.shape)
        }
        shared["modulation"] = NDArray(scalars: modulation.asArray(Float.self), shape: modulation.shape)
        shared["row_select"] = NDArray(scalars: rowSelect.asArray(Float.self), shape: rowSelect.shape)
        shared["prompt_modulation"] = NDArray(scalars: promptModulation.asArray(Float.self),
                                              shape: promptModulation.shape)
        if negative { shared["context"] = negativeContext }
        matchRetainedShape(x, shared: shared)
        let hidden = try await runGroups(groups.indices, hidden: NDArray(scalars: x.asArray(Float.self), shape: x.shape),
                                         shared: shared, step: step, skipSelfAttention: skipSelfAttention)
        shared.removeAll()
        LTXDebug.log(String(format: "[roi-refine-coreai] %d groups %.2fs", groups.count, Date().timeIntervalSince(start)))
        return try Self.mlx(hidden, shape: x.shape)
    }

    /// The conditional pass and the STG pass of one step together. STG perturbs only the STG blocks, so every group
    /// before the first one holding an STG block computes the same hidden states in both passes: those groups run
    /// once and the perturbed pass branches off there (about 5 of 12 groups extra for block 28, not 12).
    func conditionalAndPerturbed(
        x: MLXArray, modulation: MLXArray, rowSelect: MLXArray, promptModulation: MLXArray, step: Int,
        rope: ROIRope? = nil
    ) async throws -> (conditional: MLXArray, perturbed: MLXArray) {
        guard mlxConstants != nil else { throw LTXError.invalidConfiguration("setConstants was not called") }
        guard supportsSelfAttentionSkip else {
            throw LTXError.invalidConfiguration(
                "STG on blocks \(Self.stgBlocks.sorted()) needs DiT groups exported with --self-attn-skip-input "
                + "--stg-blocks covering exactly those blocks")
        }
        if let result = try runNativeMX(x: x, modulation: modulation, rowSelect: rowSelect, promptModulation: promptModulation, rope: rope, paired: true) { return (result.0, result.1!) }
        var shared = constant
        if let rope {
            shared["rope_cosine"] = NDArray(scalars: rope.cosine.asArray(Float.self), shape: rope.cosine.shape)
            shared["rope_sine"] = NDArray(scalars: rope.sine.asArray(Float.self), shape: rope.sine.shape)
        }
        shared["modulation"] = NDArray(scalars: modulation.asArray(Float.self), shape: modulation.shape)
        shared["row_select"] = NDArray(scalars: rowSelect.asArray(Float.self), shape: rowSelect.shape)
        shared["prompt_modulation"] = NDArray(scalars: promptModulation.asArray(Float.self),
                                              shape: promptModulation.shape)
        let start = Date()
        matchRetainedShape(x, shared: shared)
        guard let branch = layerGroups.firstIndex(where: { !Set($0).isDisjoint(with: Self.stgBlocks) }) else {
            throw LTXError.invalidConfiguration(
                "STG on blocks \(Self.stgBlocks.sorted()) needs DiT groups exported with --self-attn-skip-input "
                + "--stg-blocks covering exactly those blocks")
        }
        let common = try await runGroups(0 ..< branch, hidden: NDArray(scalars: x.asArray(Float.self), shape: x.shape),
                                         shared: shared, step: step, skipSelfAttention: false)
        let conditional: NDArray, perturbed: NDArray
        if streamBatchSize > 0, ProcessInfo.processInfo.environment["LTX_ROI_PAIR_STG"] != "0" {
            (conditional, perturbed) = try await runPairedGroups(branch ..< groups.count,
                hidden: common, shared: shared, step: step)
        } else {
            conditional = try await runGroups(branch ..< groups.count, hidden: common, shared: shared, step: step,
                                               skipSelfAttention: false)
            perturbed = try await runGroups(branch ..< groups.count, hidden: common, shared: shared, step: step,
                                             skipSelfAttention: true)
        }
        shared.removeAll()
        LTXDebug.log(String(format: "[roi-refine-coreai] conditional + STG (%d + %d groups) %.2fs",
                            groups.count, groups.count - branch, Date().timeIntervalSince(start)))
        return (try Self.mlx(conditional, shape: x.shape), try Self.mlx(perturbed, shape: x.shape))
    }

    /// Advance both independent branches before releasing each loaded function.
    /// Each branch retains the original layer order; no results are averaged.
    private func runPairedGroups(
        _ range: Range<Int>, hidden start: NDArray, shared: [String: NDArray], step: Int
    ) async throws -> (NDArray, NDArray) {
        let outputBuffers = ProcessInfo.processInfo.environment["LTX_ROI_REUSE_OUTPUTS"] == "1"
            ? ROIRefineOutputBuffers() : nil
        let chunks = stride(from: range.lowerBound, to: range.upperBound, by: streamBatchSize)
            .map { $0 ..< min($0 + streamBatchSize, range.upperBound) }
        guard let first = chunks.first else { return (start, start) }
        return try await withThrowingTaskGroup(of: LoadedChunk.self) { pending in
            var loaded = try await loadChunk(first)
            var conditional = start, perturbed = start
            for offset in chunks.indices {
                try Task.checkCancellation()
                if offset + 1 < chunks.count {
                    let next = chunks[offset + 1]
                    pending.addTask { try await self.loadChunk(next) }
                }
                for index in chunks[offset] {
                    conditional = try await runLoadedGroups(index ..< index + 1,
                        functions: loaded.functions, hidden: conditional, shared: shared,
                        step: step, skipSelfAttention: false, outputBuffers: outputBuffers)
                    perturbed = try await runLoadedGroups(index ..< index + 1,
                        functions: loaded.functions, hidden: perturbed, shared: shared,
                        step: step, skipSelfAttention: true, outputBuffers: outputBuffers)
                }
                loaded = LoadedChunk(functions: [:])
                if offset + 1 < chunks.count, let next = try await pending.next() { loaded = next }
            }
            return (conditional, perturbed)
        }
    }

    /// Runs `range` of the groups in order from `hidden`, each group's output NDArray fed straight to the next.
    private func runGroups(
        _ range: Range<Int>, hidden start: NDArray, shared: [String: NDArray], step: Int, skipSelfAttention: Bool
    ) async throws -> NDArray {
        let outputBuffers = ProcessInfo.processInfo.environment["LTX_ROI_REUSE_OUTPUTS"] == "1"
            ? ROIRefineOutputBuffers() : nil
        guard streamBatchSize > 0, !range.isEmpty else {
            return try await runLoadedGroups(range, functions: [:], hidden: start, shared: shared,
                step: step, skipSelfAttention: skipSelfAttention, outputBuffers: outputBuffers)
        }
        let chunks = stride(from: range.lowerBound, to: range.upperBound, by: streamBatchSize)
            .map { $0 ..< min($0 + streamBatchSize, range.upperBound) }
        // Structured child tasks cannot outlive cancellation or a failed inference.
        return try await withThrowingTaskGroup(of: LoadedChunk.self) { pending in
            var loaded = try await loadChunk(chunks[0])
            var hidden = start
            for offset in chunks.indices {
                try Task.checkCancellation()
                if offset + 1 < chunks.count {
                    let next = chunks[offset + 1]
                    pending.addTask { try await self.loadChunk(next) }
                }
                hidden = try await runLoadedGroups(chunks[offset], functions: loaded.functions,
                    hidden: hidden, shared: shared, step: step, skipSelfAttention: skipSelfAttention,
                    outputBuffers: outputBuffers)
                // Drop the current batch before waiting for or adopting its successor.
                loaded = LoadedChunk(functions: [:])
                if offset + 1 < chunks.count, let next = try await pending.next() { loaded = next }
            }
            return hidden
        }
    }

    private func loadChunk(_ range: Range<Int>) async throws -> LoadedChunk {
        var functions: [Int: InferenceFunction] = [:]
        for index in range {
            try Task.checkCancellation()
            if index < retainedGroupCount, let function = retainedFunctions.value(index) {
                functions[index] = function
                if Self.profileGroups {
                    FileHandle.standardError.write(Data("roi-dit-cache group=\(layerGroups[index][0]) hit=1\n".utf8))
                }
                continue
            }
            let started = Self.profileGroups ? Date() : nil
            let model = try await AIModel.specialize(
                contentsOf: groups[index].asset, options: specialization,
                cache: .default, cachePolicy: .default)
            guard let function = try model.loadFunction(named: "main") else {
                throw LTXError.invalidConfiguration("\(groups[index].asset.lastPathComponent) has no main function")
            }
            functions[index] = function
            if index < retainedGroupCount { retainedFunctions.insert(function, at: index) }
            if let started {
                FileHandle.standardError.write(Data(String(format:
                    "roi-dit-load group=%d seconds=%.6f\n", layerGroups[index][0],
                    Date().timeIntervalSince(started)).utf8))
            }
        }
        try Task.checkCancellation()
        return LoadedChunk(functions: functions)
    }

    private func runLoadedGroups(
        _ range: Range<Int>, functions: [Int: InferenceFunction], hidden start: NDArray,
        shared: [String: NDArray], step: Int, skipSelfAttention: Bool,
        outputBuffers: ROIRefineOutputBuffers? = nil
    ) async throws -> NDArray {
        let skipOn = NDArray(scalars: [Float(1)], shape: [1]), skipOff = NDArray(scalars: [Float(0)], shape: [1])
        var hidden = start
        for index in range {
            try Task.checkCancellation()
            let group = groups[index], layers = layerGroups[index]
            // Streaming holds only the current and next chunks. Core AI's disk
            // specialization cache remains available on revisits.
            let function: InferenceFunction
            if let resident = functions[index] ?? group.function {
                function = resident
            } else {
                throw LTXError.invalidConfiguration("DiT group \(index) was not loaded")
            }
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
            if group.selfAttentionSkip {   // the STG pass perturbs only the groups holding an STG block
                let perturbs = skipSelfAttention && !Set(layers).isDisjoint(with: Self.stgBlocks)
                inputs["self_attn_skip"] = perturbs ? skipOn : skipOff
            }
            inputs[group.saltName] = NDArray(scalars: [Float](repeating: 0, count: group.saltWidth),
                                             shape: [group.saltWidth])
            // Debug: LTX_ROI_PARITY_GROUP_IO=L writes everything the group starting at layer L takes and returns
            let groupIO = ROIParityTrace.groupLabel != nil && !skipSelfAttention
                && ProcessInfo.processInfo.environment["LTX_ROI_PARITY_GROUP_IO"].flatMap(Int.init) == layers[0]
            if groupIO {
                var arrays: [String: MLXArray] = [:]
                for (name, value) in inputs where !name.hasPrefix("salt_") {
                    arrays[name] = try Self.mlx(value, shape: value.shape)
                }
                ROIParityTrace.save(String(format: "%@-group%02d-inputs", ROIParityTrace.groupLabel!, layers[0]), arrays)
            }
            let profileStart = Self.profileGroups ? Date() : nil
            let output: NDArray
            if let outputBuffers {
                output = try await outputBuffers.run(function, inputs: inputs, perturbed: skipSelfAttention)
            } else {
                var result = try await function.run(inputs: inputs)
                guard let value = result.remove("x_out")?.ndArray else {
                    throw LTXError.invalidConfiguration("Core AI DiT group returned no x_out")
                }
                output = value
            }
            if let profileStart {
                let seconds = Date().timeIntervalSince(profileStart)
                FileHandle.standardError.write(Data(String(format:
                    "roi-dit-profile step=%d group=%d layers=%d stg=%d seconds=%.6f\n",
                    step, layers[0], layers.count, skipSelfAttention ? 1 : 0, seconds).utf8))
            }
            hidden = output
            if groupIO {
                ROIParityTrace.save(String(format: "%@-group%02d-output", ROIParityTrace.groupLabel!, layers[0]),
                                    ["x_out": try Self.mlx(output, shape: start.shape)])
            }
            if let label = ROIParityTrace.groupLabel, !skipSelfAttention {   // target rows (the first half), float16
                let x = try Self.mlx(output, shape: start.shape)
                ROIParityTrace.save(String(format: "%@-group%02d", label, layers[0]),
                                    ["x": x[0 ..< x.dim(0) / 2].asType(.float16)])
            }
        }
        return hidden
    }

    private static func mlx(_ array: NDArray, shape: [Int]) throws -> MLXArray {
        let values = try array.view(as: Float.self).withUnsafePointer { pointer, outShape, _ in
            var count = 1
            for index in 0 ..< outShape.count { count *= outShape[index] }
            return Array(UnsafeBufferPointer(start: pointer, count: count))
        }
        return MLXArray(values, shape)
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
    let metadata: [String: String]
    /// Each step's row in the exported file, which indexes its precomputed context keys/values.
    let exportedRows: [Int]
    /// The file the constants came from (identifies which set the DiT groups hold).
    let path: String

    init(path: String, expectedPromptSHA256: String? = nil) throws {
        let (loadedArrays, loadedMetadata) = try loadArraysAndMetadata(url: URL(fileURLWithPath: path))
        arrays = loadedArrays
        metadata = loadedMetadata
        if let expectedPromptSHA256,
           metadata["prompt_embedding_sha256"] != expectedPromptSHA256 {
            throw LTXError.invalidConfiguration(
                "\(path) was not exported from this pack's prompt embedding")
        }
        guard let sigmas = arrays["sigmas"] else { throw LTXError.invalidConfiguration("\(path) has no sigmas") }
        self.sigmas = sigmas.asArray(Float.self)
        exportedRows = Array(0 ..< (self.sigmas.count - 1))
        self.path = path
    }

    private init(
        sigmas: [Float], arrays: [String: MLXArray], metadata: [String: String], exportedRows: [Int], path: String
    ) {
        self.sigmas = sigmas
        self.arrays = arrays
        self.metadata = metadata
        self.exportedRows = exportedRows
        self.path = path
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
        // Constants exported for a range of step counts (--sigmas ltx2:<a>-<b>) carry each count's rows.
        if let raw = metadata["schedules"], !raw.isEmpty,
            let table = try? JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: [Int]]
        {
            let available = table.keys.compactMap(Int.init).sorted()
            let count = steps ?? available.last ?? 0
            guard let rows = table[String(count)], rows.allSatisfy({ sigmas.indices.contains($0) }) else {
                throw LTXError.invalidConfiguration(
                    "these ROI refine constants hold schedules for \(available) steps, not \(count)")
            }
            return remapped(rows: rows, sigmas: rows.map { sigmas[$0] })
        }
        // Constants exported with another schedule (--sigmas ltx2:<n>, the ltx-trainer validation sampler) keep it:
        // they serve exactly their own step count.
        if !Set(Self.distilledSchedules[8]!).isSubset(of: Set(sigmas)) {
            guard steps == nil || steps == sigmas.count - 1 else {
                throw LTXError.invalidConfiguration(
                    "these ROI refine constants hold their own \(sigmas.count - 1)-step schedule, not \(steps!) steps")
            }
            return self
        }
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
        return remapped(rows: rows, sigmas: wanted)
    }

    /// The constants re-indexed so step i reads exported row rows[i] (sigmas: that schedule without the final 0).
    /// Limit editing strength while retaining the exact exported timestep rows.
    func preservingRestoration(maximumSigma: Float) throws -> ROIRefineConstants {
        let rows = try ROIRefinePreservationPolicy.rows(sigmas: sigmas, maximumSigma: maximumSigma)
        return remapped(rows: rows, sigmas: rows.map { sigmas[$0] })
    }

    private func remapped(rows: [Int], sigmas wanted: [Float]) -> ROIRefineConstants {
        var remapped = arrays.filter { key, _ in
            !["modulation_", "prompt_modulation_", "embedding_"].contains { key.hasPrefix($0) }
        }
        for (step, row) in rows.enumerated() {
            for name in ["modulation", "prompt_modulation", "embedding"] {
                remapped["\(name)_\(step)"] = arrays["\(name)_\(row)"]
            }
        }
        return ROIRefineConstants(
            sigmas: wanted + [0], arrays: remapped, metadata: metadata, exportedRows: rows.map { exportedRows[$0] }, path: path)
    }

    /// The constants of a shorter window (8n + 1 frames) cut from these. Only the RoPE depends on the window length,
    /// and a short window's positions are the first latent frames of a long one, for the target rows and the
    /// reference rows alike: the pack's constants-f65 equal constants-f121 cut this way, bit for bit.
    func windowed(frames: Int) throws -> ROIRefineConstants {
        guard let exported = metadata["frames"].flatMap(Int.init), frames < exported else { return self }
        guard frames >= 9, (frames - 1) % 8 == 0, let cosine = arrays["rope_cosine"], let sine = arrays["rope_sine"]
        else { throw LTXError.invalidConfiguration("cannot cut a \(frames)-frame window from \(path)") }
        let half = cosine.dim(1) / 2, exportedLatents = (exported - 1) / 8 + 1
        guard half * 2 == cosine.dim(1), half % exportedLatents == 0 else {
            throw LTXError.invalidConfiguration("\(path) RoPE rows do not split into \(exportedLatents) latent frames")
        }
        let rows = ((frames - 1) / 8 + 1) * (half / exportedLatents)
        func cut(_ table: MLXArray) -> MLXArray {
            MLX.concatenated([table[0..., 0 ..< rows], table[0..., half ..< half + rows]], axis: 1)
        }
        var cutArrays = arrays
        cutArrays["rope_cosine"] = cut(cosine)
        cutArrays["rope_sine"] = cut(sine)
        var cutMetadata = metadata
        cutMetadata["frames"] = String(frames)
        cutMetadata["tokens"] = String(2 * rows)
        return ROIRefineConstants(
            sigmas: sigmas, arrays: cutArrays, metadata: cutMetadata, exportedRows: exportedRows,
            path: "\(path)#frames-\(frames)")
    }

    subscript(_ name: String) -> MLXArray {
        guard let value = arrays[name] else { fatalError("ROI refine constants lack \(name)") }
        return value
    }
}

extension LTXPipeline {
    /// Isolated decoder parity check using the production MLX decode funnel.
    public func benchmarkROIVideoDecoder(latentsPath: String, outputDirectory: String, repeats: Int,
                                         aneModelPath: String? = nil) async throws {
        let latents = try loadArrays(url: URL(fileURLWithPath: latentsPath))
        let directory = URL(fileURLWithPath: outputDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var report: [String: [Double]] = [:]
        let aneDecoder: ROIRefineANEDecoder?
        if let path = aneModelPath {
            aneDecoder = try await ROIRefineANEDecoder(url: URL(fileURLWithPath: path))
        } else {
            aneDecoder = nil
        }
        for name in latents.keys.sorted() {
            let latent = latents[name]!.asType(.bfloat16)
            MLX.eval(latent)
            var frames = MLXArray.zeros([0])
            var times: [Double] = []
            for index in 0..<(max(1, repeats) + 1) {
                let start = Date()
                if let aneDecoder {
                    let stream = ROIRefineANEDecodeStream(decoder: aneDecoder, totalLatents: latent.dim(2))
                    defer { stream.cancel() }
                    try await stream.submitReady(latent: latent, finalized: latent.dim(2))
                    frames = try await stream.finish(latent: latent) { tail in await self.decodeROIRemainingTile(tail) }
                } else {
                    frames = decodeFrames(latent: latent)
                }
                MLX.eval(frames)
                let elapsed = Date().timeIntervalSince(start)
                if index > 0 { times.append(elapsed) }
                print("mlx-decode case=\(name) run=\(index) seconds=\(elapsed)")
                fflush(stdout)
            }
            try MLX.save(arrays: ["frames": frames.asType(.float32)],
                         url: directory.appendingPathComponent(name + ".safetensors"))
            report[name] = times
            Memory.clearCache()
        }
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appendingPathComponent("timing.json"))
    }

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
        decoder.roiAlignedDecode = ROIAlignedVAEDecode.isEnabled(environment: ProcessInfo.processInfo.environment)
        if decoder.roiAlignedDecode {
            FileHandle.standardError.write(Data("roi-refine: aligned bf16 MLX VAE decode enabled (4-frame matrix chunks, native large projections)\n".utf8))
        }
        try LTXWeightLoader.applyVAEWeights(vae, to: decoder)
        eval(decoder.parameters())
        vaeDecoder = decoder
        let encoderWeights = try LTXWeightLoader.loadVAEEncoderWeightsFromUnified(from: path)
        let encoder = VideoEncoder(innerWidths: VideoEncoder.innerWidths(fromWeights: encoderWeights))
        try LTXWeightLoader.applyVAEEncoderWeights(encoderWeights, to: encoder)
        eval(encoder.parameters())
        vaeEncoder = encoder
        Memory.clearCache()
    }

    /// Denoise the ROI tokens of one window with the Core AI DiT. `source` is the window's normalized latent
    /// (1, 128, F, H, W); returns the refined latent of the same shape. The source is the clean context and,
    /// unless `reference` (same shape) is given, also the appended reference; draw tokens start from it re-noised
    /// to sigmas[0].
    @available(macOS 27.0, *)
    func denoiseROI(
        source: MLXArray, reference: MLXArray? = nil, tokenMask: [Float], shape: VideoLatentShape,
        constants: ROIRefineConstants, dit: CoreAIDiTGroups, seed: UInt64,
        initialTargetNoise: ROIRefineInitialNoise? = nil, keep: [Bool]? = nil
    ) async throws -> MLXArray {
        // LTX_ROI_DENOISE_TIMING=1: where a window's denoise time goes (prepare, each DiT step, finish)
        let timed = ProcessInfo.processInfo.environment["LTX_ROI_DENOISE_TIMING"] == "1"
        var mark = Date()
        func lap(_ label: String) {
            guard timed else { return }
            let now = Date()
            FileHandle.standardError.write(Data(String(format: "ROI Refine: denoise-timing %@ %.3f\n", label,
                                                       now.timeIntervalSince(mark)).utf8))
            mark = now
        }
        var window = try prepareROIDenoise(
            source: source, reference: reference, tokenMask: tokenMask, shape: shape, constants: constants,
            seed: seed, initialTargetNoise: initialTargetNoise, keep: keep)
        lap("prepare rows=\(window.latent.dim(0)) target=\(window.targetRows ?? window.latent.dim(0) / 2)")
        if ProcessInfo.processInfo.environment["LTX_ROI_REFERENCE_CACHE"] == "1" {
            window.referenceCacheKey = Int.random(in: 1 ..< Int.max)
        }
        for step in 0 ..< (constants.sigmas.count - 1) {
            window = try await roiDenoiseStep(window, step: step, constants: constants, dit: dit)
            lap("step\(step)")
        }
        let finished = finishROIDenoise(window)
        if timed { MLX.eval(finished) }
        lap("finish")
        return finished
    }

    /// The window's tokens re-noised to sigmas[0] (see `denoiseROI`). `allowPruning: false` keeps every token, as
    /// windows averaged with their neighbours need.
    @available(macOS 27.0, *)
    func prepareROIDenoise(
        source: MLXArray, reference: MLXArray? = nil, tokenMask: [Float], shape: VideoLatentShape,
        constants: ROIRefineConstants, seed: UInt64, initialTargetNoise: ROIRefineInitialNoise? = nil,
        allowPruning: Bool = true, keep: [Bool]? = nil
    ) throws -> ROIDenoiseWindow {
        let target = shape.frames * shape.height * shape.width
        // Opt-in control experiment (LTX_ROI_REFERENCE_DOWNSCALE=2 with LTX_ROI_REFERENCE_ROPE): the reference latent is
        // encoded at half width and height and its positions are scaled into the target's frame, as ltx-core's
        // VideoConditionByReferenceLatent(downscale_factor: 2); the RoPE file holds target then reference positions.
        let downscaledReference = reference.map { $0.shape != source.shape } ?? false
        guard tokenMask.count == target, constants["rope_cosine"].dim(1) == 2 * target,
            reference.map({ $0.shape == source.shape
                || ($0.dim(2) == source.dim(2) && $0.dim(3) * 2 == source.dim(3) && $0.dim(4) * 2 == source.dim(4)) }) ?? true
        else {
            throw LTXError.invalidConfiguration("token mask / constants / reference do not match a \(target)-token window")
        }
        let sigmas = constants.sigmas
        let sourceTokens = patchify(source).asType(.float32)[0]                   // (target, 128)
        let referenceTokens = reference.map { patchify($0).asType(.float32)[0] } ?? sourceTokens
        var clean = MLX.concatenated([sourceTokens, referenceTokens], axis: 0)   // + appended reference
        var draw = MLX.concatenated([MLXArray(tokenMask, [target]) .> 0.5, MLXArray.zeros([referenceTokens.dim(0)], type: Bool.self)])
        MLXRandom.seed(seed)
        let independentNoise = MLXRandom.normal(clean.shape)
        let requestedCorrelation = ProcessInfo.processInfo.environment["LTX_ROI_TEMPORAL_NOISE_CORRELATION"]
            .flatMap(Float.init) ?? 0
        var noise: MLXArray
        if let initialTargetNoise {
            let sceneNoise = initialTargetNoise.array
            guard sceneNoise.shape == [target, sourceTokens.dim(1)] else {
                throw LTXError.invalidConfiguration(
                    "scene noise timeline does not match target tokens: \(sceneNoise.shape)")
            }
            // Reference tokens are always kept clean, but retain independent values
            // for the shared tensor shape used by pruning and row selection.
            noise = MLX.concatenated([
                sceneNoise, independentNoise[target...],
            ], axis: 0)
        } else {
            noise = roiTemporalNoise(
                independentNoise, frames: shape.frames, height: shape.height, width: shape.width,
                correlation: requestedCorrelation)
        }
        // Opt-in (LTX_ROI_PRUNE_MARGIN=k): only tokens within k latent cells of a drawn token, and the same reference
        // tokens, go through the DiT; the others are kept tokens far from the mosaic and stay clean. DiT ~8% faster,
        // but off by default: Core AI holds ~2.5 GB more for every token count it meets, and a long export with
        // pruning grew the server past 60 GB until the GPU command buffers failed.
        var subset: [Int32]? = nil
        var targetRows: Int? = nil   // rows of `subset` that are target tokens (nil: half of it)
        var rope: ROIRope? = nil
        if downscaledReference {
            guard let file = ProcessInfo.processInfo.environment["LTX_ROI_REFERENCE_ROPE"] else {
                throw LTXError.invalidConfiguration("a downscaled reference needs LTX_ROI_REFERENCE_ROPE")
            }
            let arrays = try loadArrays(url: URL(fileURLWithPath: file))
            guard let cosine = arrays["rope_cosine"], let sine = arrays["rope_sine"], cosine.dim(1) == clean.dim(0) else {
                throw LTXError.invalidConfiguration("LTX_ROI_REFERENCE_ROPE does not hold \(clean.dim(0)) positions")
            }
            rope = ROIRope(cosine: cosine.asType(.float32), sine: sine.asType(.float32))
        }
        let margin = allowPruning && !downscaledReference && keep == nil
            ? ProcessInfo.processInfo.environment["LTX_ROI_PRUNE_MARGIN"].flatMap(Int.init) ?? -1 : -1
        if let keep, !downscaledReference {
            // The caller's footprint (the averaged windows near the mosaic): the other target tokens and their
            // reference tokens leave the DiT altogether and the caller keeps the source there.
            guard keep.count == target else {
                throw LTXError.invalidConfiguration("keep footprint has \(keep.count) tokens, not \(target)")
            }
            let kept = keep.indices.filter { keep[$0] }.map(Int32.init)
            if !kept.isEmpty, kept.count < target || ROIFusedReference.active {
                let indices = kept + (ROIFusedReference.active ? [] : kept.map { $0 + Int32(target) })
                subset = indices
                targetRows = kept.count
                let gather = MLXArray(indices)
                clean = clean[gather]
                draw = draw[gather]
                noise = noise[gather]
                let cosine = constants["rope_cosine"][0..., gather], sine = constants["rope_sine"][0..., gather]
                rope = ROIRope(cosine: cosine, sine: sine)
            }
        } else if margin >= 0 || (ROIFusedReference.active && !downscaledReference) {
            let margin = max(margin, 0) + (margin < 0 ? Int.max / 4 : 0)   // fused without pruning: every target token
            // One spatial footprint for all latent frames: the union of every frame's drawn tokens, grown by the
            // margin. The kept continuation frames have no drawn tokens of their own, and dropping them would cut
            // the window off from the previous window's detail.
            let plane = shape.height * shape.width
            func footprintPlane(_ margin: Int) -> [Bool] {
            if margin >= max(shape.height, shape.width) { return [Bool](repeating: true, count: plane) }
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
            return footprint
            }
            let footprint = footprintPlane(margin)
            // Experiment (LTX_ROI_REFERENCE_MARGIN=k): the reference rows keep only the drawn region grown by k cells.
            // Elsewhere the reference repeats the clean source that the kept target rows already carry. Untrained.
            let referenceFootprint = ROIFusedReference.active ? [Bool](repeating: false, count: plane)
                : ProcessInfo.processInfo.environment["LTX_ROI_REFERENCE_MARGIN"]
                .flatMap(Int.init).map { footprintPlane(min($0, margin)) } ?? footprint
            let near = (0 ..< target).map { footprint[$0 % plane] }
            let kept = near.indices.filter { near[$0] }.map(Int32.init)
            let referenceKept = (0 ..< target).filter { referenceFootprint[$0 % plane] }.map(Int32.init)
            if !kept.isEmpty, kept.count < target || referenceKept.count < kept.count {
                let indices = kept + referenceKept.map { $0 + Int32(target) }
                subset = indices
                targetRows = kept.count
                let gather = MLXArray(indices)
                clean = clean[gather]
                draw = draw[gather]
                noise = noise[gather]
                let cosine = constants["rope_cosine"][0..., gather], sine = constants["rope_sine"][0..., gather]
                rope = ROIRope(cosine: cosine, sine: sine)
            }
        }
        let tokens = clean.dim(0)
        let draw2d = draw.reshaped([tokens, 1])
        // Control maps (map-injection packs): added to the tokens being generated only, as the trainer adds them to
        // the tokens with a non-zero timestep; kept and reference tokens get nothing.
        var injection: MLXArray? = nil
        if let pending = ROIMapInjectionHandOff.take() {
            guard pending.shape == source.shape else {
                throw LTXError.invalidConfiguration("map injection does not match the window: \(pending.shape) vs \(source.shape)")
            }
            var full = MLX.concatenated([patchify(pending).asType(.float32)[0], MLXArray.zeros([referenceTokens.dim(0), sourceTokens.dim(1)])], axis: 0)
            if let subset { full = full[MLXArray(subset)] }
            injection = MLX.where(draw2d, full, MLXArray(Float(0)))
            MLX.eval(injection!)
        }
        let rowSelect = MLX.stacked([draw, .!draw], axis: 1).asType(.float32)    // row 0 = sigma, row 1 = 0
        let latent = MLX.where(draw2d, MLXArray(sigmas[0]) * noise + MLXArray(1 - sigmas[0]) * clean, clean)
        MLX.eval(latent, rowSelect)
        ROIParityTrace.save("prepare", [
            "noise": noise, "clean": clean, "draw": draw.asType(.float32), "latent": latent,
            "sigmas": MLXArray(sigmas),
        ])
        return ROIDenoiseWindow(
            shape: shape, sourceTokens: sourceTokens, clean: clean, draw2d: draw2d, rowSelect: rowSelect,
            subset: subset, rope: rope, latent: latent, injection: injection, targetRows: targetRows)
    }

    /// One Euler step (`step` of the constants' schedule) of `window`, with CFG / STG when `ROIRefineGuidance` asks.
    @available(macOS 27.0, *)
    func roiDenoiseStep(
        _ window: ROIDenoiseWindow, step: Int, constants: ROIRefineConstants, dit: CoreAIDiTGroups
    ) async throws -> ROIDenoiseWindow {
        let sigmas = constants.sigmas
        let patchWeight = constants["patchify_weight"], patchBias = constants["patchify_bias"]
        let outWeight = constants["proj_out_weight"], outBias = constants["proj_out_bias"]
        let table = constants["scale_shift_table"]
        let clean = window.clean, draw2d = window.draw2d, rowSelect = window.rowSelect, rope = window.rope
        var latent = window.latent
        let guidance = ROIRefineGuidance.current
        do {
            let injected = window.injection.map { latent + $0 } ?? latent
            // fused reference: the student was trained with x0 = (latent + injection) - sigma v (ltx-core's X0Model reads the
            // injected latent), so the update starts from the injected latent; map-injection packs keep the plain latent
            let base = ROIFusedReference.active ? injected : latent
            let x = MLX.matmul(injected, patchWeight.transposed()) + patchBias
            let embedding = MLX.matmul(rowSelect, constants["embedding_\(step)"])  // (T, 4096)
            let shift = table[0] + embedding, scale = table[1] + embedding
            // the guided passes send the same inputs several times: each pass gets its own copy
            // (the MXFP8 path only reads them, so it shares the arrays instead of a 128 MiB host round trip per step)
            let shareInputs = dit.usesNativeMXFP8
            let xValues = shareInputs ? [] : x.asArray(Float.self), xShape = x.shape
            let rowValues = shareInputs ? [] : rowSelect.asArray(Float.self), rowShape = rowSelect.shape
            if shareInputs { MLX.eval(x) }
            func xInput() -> MLXArray { shareInputs ? x : MLXArray(xValues, xShape) }
            func rowInput() -> MLXArray { shareInputs ? rowSelect : MLXArray(rowValues, rowShape) }
            func head(_ hidden: MLXArray) -> MLXArray {
                let mean = hidden.mean(axis: -1, keepDims: true)
                let variance = ((hidden - mean) * (hidden - mean)).mean(axis: -1, keepDims: true)
                let normalized = (hidden - mean) * MLX.rsqrt(variance + 1e-6)
                return MLX.matmul(normalized * (1 + scale) + shift, outWeight.transposed()) + outBias
            }
            // reference-token cache: only for the single conditional pass of a guidance-distilled model
            let referenceCache: ROIRefineMXFP8.ReferenceCache? = window.referenceCacheKey.flatMap { key in
                let target = window.targetRows ?? window.subset.map { $0.count / 2 } ?? window.sourceTokens.dim(0)
                return guidance.cfg == 1 && guidance.stg == 0
                    ? (step == 0 ? .store(key: key, target: target) : .use(key: key, target: target)) : nil
            }
            func velocity(negative: Bool = false) async throws -> MLXArray {
                head(try await dit(
                    x: xInput(), modulation: constants["modulation_\(step)"],
                    rowSelect: rowInput(),
                    promptModulation: constants["prompt_modulation_\(step)"], step: constants.exportedRows[step],
                    rope: rope, negative: negative, referenceCache: negative ? nil : referenceCache))
            }
            let sigma = sigmas[step], next = sigmas[step + 1]
            // with STG the conditional and perturbed passes share every group before the first STG block
            let conditional: MLXArray, perturbed: MLXArray?
            if ROIParityTrace.directory != nil, step == 0 { ROIParityTrace.groupLabel = "step-00" }
            if guidance.stg != 0 {
                let pair = try await dit.conditionalAndPerturbed(
                    x: xInput(), modulation: constants["modulation_\(step)"],
                    rowSelect: rowInput(),
                    promptModulation: constants["prompt_modulation_\(step)"], step: constants.exportedRows[step],
                    rope: rope)
                conditional = head(pair.conditional)
                perturbed = head(pair.perturbed)
            } else {
                conditional = try await velocity()
                perturbed = nil
            }
            ROIParityTrace.groupLabel = nil
            var trace: [String: MLXArray] = ["latent_in": latent, "conditional": conditional, "x_embed": x]
            if let perturbed { trace["perturbed"] = perturbed }
            if guidance.isActive {
                // As ltx-core's MultiModalGuider on the x0 predictions (x0 = x - sigma * v on drawn tokens; kept and
                // reference tokens are their own x0): cond + (cfg - 1)(cond - neg) + stg (cond - perturbed), then
                // rescaled towards cond's standard deviation, and the kept tokens put back.
                let tokenSigma = MLX.where(draw2d, MLXArray(sigma), MLXArray(Float(0)))
                func x0(_ v: MLXArray) -> MLXArray { base - tokenSigma * v }
                let condX0 = x0(conditional)
                var guided = condX0
                if guidance.cfg != 1 {
                    let negative = try await velocity(negative: true)
                    trace["negative"] = negative
                    guided = guided + MLXArray(guidance.cfg - 1) * (condX0 - x0(negative))
                }
                if let perturbed {
                    guided = guided + MLXArray(guidance.stg) * (condX0 - x0(perturbed))
                }
                if guidance.rescale != 0 {
                    let factor = MLX.std(condX0) / MLX.std(guided)
                    guided = guided * (MLXArray(guidance.rescale) * factor + MLXArray(1 - guidance.rescale))
                }
                guided = MLX.where(draw2d, guided, clean)
                trace["guided_x0"] = guided
                // Euler from the guided x0: x_next = x0 + (next / sigma)(x - x0); at next = 0 it is x0 itself.
                latent = MLX.where(draw2d, guided + MLXArray(next / sigma) * (base - guided), clean)
            } else {
                latent = MLX.where(draw2d, base + MLXArray(next - sigma) * conditional, clean)
            }
            MLX.eval(latent)
            trace["latent_out"] = latent
            ROIParityTrace.save(String(format: "step-%02d", step), trace)
        }
        if window.referenceCacheKey != nil, step == sigmas.count - 2 { dit.releaseReferenceCache() }
        var next = window
        next.latent = latent
        return next
    }

    /// The refined latent (1, 128, F, H, W) of a denoised `window`.
    @available(macOS 27.0, *)
    func finishROIDenoise(_ window: ROIDenoiseWindow) -> MLXArray {
        let target = window.sourceTokens.dim(0)
        if let subset = window.subset {   // put the refined subset back among the untouched target tokens
            let kept = window.targetRows ?? subset.count / 2
            var full = window.sourceTokens
            full[MLXArray(Array(subset[0 ..< kept]))] = window.latent[0 ..< kept]
            return unpatchify(full[.newAxis], shape: window.shape)
        }
        return unpatchify(window.latent[0 ..< target][.newAxis], shape: window.shape)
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
