// ROIRefineDedicatedDiT.swift - mioh: refine ROI scenes with the small dedicated DiT instead of LTX's
// Copyright 2025

import Foundation
@preconcurrency import MLX
import MLXNN
import MLXRandom

/// The dedicated ROI DiT of lada's scripts/training/roi_dedicated_dit.py: trained from scratch in the LTX-2.3 latent
/// space for ROI restoration only. The reference latent is laid over the input channel-wise, with no text and no
/// cross-attention. Parameter names match the training scripts', so their safetensors load as they are.
final class DedicatedDiTAttention: Module {
    let heads: Int
    let headDim: Int
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_gate") var toGate: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear

    init(dim: Int, heads: Int) {
        self.heads = heads
        headDim = dim / heads
        _toQ.wrappedValue = Linear(dim, dim)
        _toK.wrappedValue = Linear(dim, dim)
        _toV.wrappedValue = Linear(dim, dim)
        _toGate.wrappedValue = Linear(dim, heads)
        _toOut.wrappedValue = Linear(dim, dim)
    }

    private var packedQKV: (weight: MLXArray, bias: MLXArray)?

    func callAsFunction(_ x: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
        let batch = x.dim(0), tokens = x.dim(1)
        func splitHeads(_ value: MLXArray) -> MLXArray {
            value.reshaped([batch, tokens, heads, headDim]).transposed(0, 2, 1, 3)
        }
        func rotate(_ value: MLXArray) -> MLXArray {
            let pair = value.split(parts: 2, axis: -1)
            return concatenated([pair[0] * cosine - pair[1] * sine, pair[0] * sine + pair[1] * cosine], axis: -1)
        }
        let projected: [MLXArray]
        if DedicatedDiTGPUProbe.packQKV, let qb=toQ.bias, let kb=toK.bias, let vb=toV.bias {
            let packed: (weight: MLXArray, bias: MLXArray)
            if let cached=packedQKV { packed=cached }
            else {
                packed=(concatenated([toQ.weight,toK.weight,toV.weight],axis:0).contiguous(),
                        concatenated([qb,kb,vb],axis:0).contiguous())
                eval(packed.weight,packed.bias)
                packedQKV=packed
            }
            projected=addMM(packed.bias,x,packed.weight.T).split(parts:3,axis:-1)
        } else { projected=[toQ(x),toK(x),toV(x)] }
        let q = rotate(splitHeads(dedicatedRMS(projected[0])))
        let k = rotate(splitHeads(dedicatedRMS(projected[1])))
        let v = splitHeads(projected[2])
        let attended: MLXArray
        if DedicatedDiTGPUProbe.padAttention && headDim == 48 {
            attended=DedicatedDiTGPUProbe.paddedAttention(q,k,v)
        } else {
            attended = MLXFast.scaledDotProductAttention(
                queries:q,keys:k,values:v,scale:Float(1/Double(headDim).squareRoot()),mask:nil)
        }
        let gate = 2 * sigmoid(toGate(x)).transposed(0, 2, 1).expandedDimensions(axis: -1)
        return toOut((attended * gate).transposed(0, 2, 1, 3).reshaped([batch, tokens, -1]))
    }
}

final class DedicatedDiTBlock: Module {
    @ParameterInfo(key: "table") var table: MLXArray
    @ModuleInfo(key: "attention") var attention: DedicatedDiTAttention
    @ModuleInfo(key: "ff_in") var ffIn: Linear
    @ModuleInfo(key: "ff_out") var ffOut: Linear

    init(dim: Int, heads: Int) {
        _table.wrappedValue = MLXArray.zeros([DedicatedDiT.adalnValues, dim])
        _attention.wrappedValue = DedicatedDiTAttention(dim: dim, heads: heads)
        _ffIn.wrappedValue = Linear(dim, dim * 4)
        _ffOut.wrappedValue = Linear(dim * 4, dim)
    }

    /// `modulation` (batch, 6, dim): shift, scale and residual scale for attention, then for the feed-forward.
    func callAsFunction(_ x: MLXArray, modulation: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
        let p = table + modulation
        func at(_ index: Int) -> MLXArray { p[0..., index ..< index + 1] }
        var x = x
        if DedicatedDiTGPUProbe.fuse {
            let value = attention(DedicatedDiTGPUProbe.modulate(x,at(1),at(0)),cosine:cosine,sine:sine)
            x = DedicatedDiTGPUProbe.residual(x,value,at(2))
            let hidden = geluApproximate(ffIn(DedicatedDiTGPUProbe.modulate(x,at(4),at(3))))
            return DedicatedDiTGPUProbe.residual(x,ffOut(hidden),at(5))
        }
        x = x + attention(dedicatedRMS(x) * (1 + at(1)) + at(0), cosine: cosine, sine: sine) * at(2)
        let hidden = geluApproximate(ffIn(dedicatedRMS(x) * (1 + at(4)) + at(3)))
        return x + ffOut(hidden) * at(5)
    }
}

/// x / sqrt(mean(x^2) + eps) over the last axis, with no learned weight (mlx's fast.rms_norm with weight None).
func dedicatedRMS(_ x: MLXArray) -> MLXArray {
    if DedicatedDiTGPUProbe.fuse { return DedicatedDiTGPUProbe.rms(x) }
    return x * rsqrt((x * x).mean(axis: -1, keepDims: true) + 1e-6)
}

/// With `inputWidth: pixelTubelet` it is lada's PixelDedicatedDiT: the reference's pixels in, through `pixelTokens`,
/// with no VAE encoder, and the restored latent out in one step (`restore(pixels:)`).
final class DedicatedDiT: Module {
    static let latentChannels = 128
    static let adalnValues = 6
    static let spatialCell = 32.0
    static let temporalCell = 8.0
    static let maxSeconds = 20.0
    static let maxPixels = 2048.0
    static let pixelTubelet = 8 * 32 * 32 * 3

    let dim: Int
    let headDim: Int
    @ModuleInfo(key: "patchify") var patchify: Linear
    @ModuleInfo(key: "time_in") var timeIn: Linear
    @ModuleInfo(key: "time_hidden") var timeHidden: Linear
    @ModuleInfo(key: "time_out") var timeOut: Linear
    @ModuleInfo(key: "blocks") var blocks: [DedicatedDiTBlock]
    @ParameterInfo(key: "final_table") var finalTable: MLXArray
    @ModuleInfo(key: "time_final") var timeFinal: Linear
    @ModuleInfo(key: "head") var head: Linear

    init(layers: Int, heads: Int, headDim: Int, inputWidth: Int = latentChannels * 2) {
        dim = heads * headDim
        self.headDim = headDim
        _patchify.wrappedValue = Linear(inputWidth, dim)
        _timeIn.wrappedValue = Linear(256, dim)
        _timeHidden.wrappedValue = Linear(dim, dim)
        _timeOut.wrappedValue = Linear(dim, Self.adalnValues * dim)
        _blocks.wrappedValue = (0 ..< layers).map { _ in DedicatedDiTBlock(dim: heads * headDim, heads: heads) }
        _finalTable.wrappedValue = MLXArray.zeros([2, heads * headDim])
        _timeFinal.wrappedValue = Linear(heads * headDim, 2 * heads * headDim)
        _head.wrappedValue = Linear(heads * headDim, Self.latentChannels)
    }

    /// noisy, reference: (batch, tokens, 128); sigma: (batch,). Returns the velocity, (batch, tokens, 128).
    func callAsFunction(
        _ noisy: MLXArray, reference: MLXArray, sigma: MLXArray, cosine: MLXArray, sine: MLXArray
    ) -> MLXArray {
        transform(patchify(concatenated([noisy, reference], axis: -1)), sigma: sigma, cosine: cosine, sine: sine)
    }

    /// The pixel model's one step: tokens from `pixelTokens` to the restored latent, (batch, tokens, 128).
    func restore(pixels: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
        transform(patchify(pixels), sigma: MLXArray.ones([pixels.dim(0)]), cosine: cosine, sine: sine)
    }

    private func transform(_ x: MLXArray, sigma: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
        let half = MLXArray(0 ..< 128).asType(.float32)
        let phase = sigma.expandedDimensions(axis: -1) * 1000 * exp(-log(10000.0) * half / 128)
        var time = silu(timeIn(concatenated([cos(phase), sin(phase)], axis: -1)))
        time = silu(timeHidden(time))
        let modulation = timeOut(time).reshaped([-1, Self.adalnValues, dim])
        var x = x
        for block in blocks { x = block(x, modulation: modulation, cosine: cosine, sine: sine) }
        let final = finalTable + timeFinal(time).reshaped([-1, 2, dim])
        return head(dedicatedRMS(x) * (1 + final[0..., 1 ..< 2]) + final[0..., 0 ..< 1])
    }

    /// (1 + 8k frames, height, width, 3) in -1...1 to one token per latent cell, (1, tokens, pixelTubelet), in the
    /// latent's token order, as lada's pixel_tokens: LTX's first latent frame holds one frame, so it fills its cell.
    static func pixelTokens(_ frames: MLXArray) -> MLXArray {
        let height = frames.dim(1), width = frames.dim(2), cell = Int(spatialCell), span = Int(temporalCell)
        let padded = concatenated([MLX.repeated(frames[0 ..< 1], count: span - 1, axis: 0), frames], axis: 0)
        let latentFrames = padded.dim(0) / span, rows = height / cell, columns = width / cell
        return padded.reshaped([latentFrames, span, rows, cell, columns, cell, 3]).transposed(0, 2, 4, 1, 3, 5, 6)
            .reshaped([1, latentFrames * rows * columns, pixelTubelet])
    }

    /// The direct chain's one bridge step: the reference latent twice and the mask's cell (batch, tokens, 1) are the
    /// input, and the DiT must have been built with `inputWidth: latentChannels * 2 + 1`.
    func restore(reference: MLXArray, mask: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
        let input = patchify(concatenated([reference, reference, mask], axis: -1))
        return reference - transform(input, sigma: MLXArray.ones([reference.dim(0)]), cosine: cosine, sine: sine)
    }

    /// The one bridge step from a reference latent, as mioh runs it: (batch, tokens, 128) to the restored latent.
    func restore(reference: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
        reference - self(reference, reference: reference, sigma: MLXArray.ones([reference.dim(0)]), cosine: cosine, sine: sine)
    }

    /// Split RoPE over time, height and width as the training scripts compute it: cos and sin, (1, tokens, headDim / 2).
    static func rope(latentFrames: Int, height: Int, width: Int, headDim: Int, fps: Double) -> (MLXArray, MLXArray) {
        let pairs = headDim / 2
        let counts = [pairs / 3, pairs / 3, pairs - 2 * (pairs / 3)]
        var angles: [Float] = []
        angles.reserveCapacity(latentFrames * height * width * pairs)
        func frequencies(_ count: Int) -> [Double] {
            (0 ..< count).map { k in
                pow(10000, count == 1 ? 0 : Double(k) / Double(count - 1)) * Double.pi / 2
            }
        }
        let bands = counts.map(frequencies)
        for t in 0 ..< latentFrames {
            for y in 0 ..< height {
                for x in 0 ..< width {
                    let positions = [
                        Double(t) * temporalCell / fps / maxSeconds * 2 - 1,
                        Double(y) * spatialCell / maxPixels * 2 - 1,
                        Double(x) * spatialCell / maxPixels * 2 - 1,
                    ]
                    for (position, band) in zip(positions, bands) {
                        for frequency in band { angles.append(Float(position * frequency)) }
                    }
                }
            }
        }
        let angle = MLXArray(angles, [1, latentFrames * height * width, pairs])
        return (cos(angle), sin(angle))
    }
}

/// lada's PixelEncoder, a stand-in for LTX's VAE encoder in PixelBridgeDiT: each latent cell's tubelet through one
/// linear layer, then blocks modulated by their own tables alone, and a head to the latent's channels.
final class DedicatedPixelEncoder: Module {
    let dim: Int
    @ModuleInfo(key: "patchify") var patchify: Linear
    @ModuleInfo(key: "blocks") var blocks: [DedicatedDiTBlock]
    @ModuleInfo(key: "head") var head: Linear

    init(layers: Int, heads: Int, headDim: Int) {
        dim = heads * headDim
        _patchify.wrappedValue = Linear(DedicatedDiT.pixelTubelet, heads * headDim)
        _blocks.wrappedValue = (0 ..< layers).map { _ in DedicatedDiTBlock(dim: heads * headDim, heads: heads) }
        _head.wrappedValue = Linear(heads * headDim, DedicatedDiT.latentChannels)
    }

    /// Tokens from `DedicatedDiT.pixelTokens` to the reference latent LTX's encoder would give, (1, tokens, 128).
    func callAsFunction(_ pixels: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
        let unmodulated = MLXArray.zeros([1, DedicatedDiT.adalnValues, dim])
        var x = patchify(pixels)
        for block in blocks { x = block(x, modulation: unmodulated, cosine: cosine, sine: sine) }
        return head(dedicatedRMS(x))
    }
}

/// Restores ROI scenes with a dedicated-DiT pack: mioh's server protocol, mioh's MLX VAE, and the small DiT.
/// Windows of 33 frames as trained. By default they overlap by `windowOverlap` frames, each is decoded, and the
/// overlaps are cross-faded; the last one ends at the scene's end, and a scene shorter than a window repeats its last
/// frame. With "join": "latent" (or LTX_DEDICATED_JOIN=latent) windows start every 32 frames and meet on a latent
/// frame instead: each later window drops its first latent (its single first frame, which the previous window's last
/// latent already holds), and the scene is decoded once. With "join": "blend" (LTX_DEDICATED_JOIN=blend) windows start
/// every 24 frames instead, so neighbours share one latent frame (8 frames), which is their average; the scene is
/// again decoded once. "decoder" picks what decodes the latents (LTX_DEDICATED_DECODER overrides it): "ltx", the
/// pack's VAE; "pruna" or "taeltx2_3_wide", the lighter decoders in ROIRefineDedicatedDecoders.swift, read from
/// "decoderWeights". Those two decode each window alone, so they take the cross-faded windows only. "input": "pixels"
/// is for weights of lada's PixelDedicatedDiT, which reads the reference's pixels, so no window is encoded. With
/// "encoderLayers" they are PixelBridgeDiT's: its small PixelEncoder ("encoder.*") stands in for LTX's encoder and the
/// latent-input DiT ("dit.*") takes the one bridge step from what it gives. With "encoder": "taeltx2_3" the encoder
/// is taeltx2_3's convolutional one (TAELTXEncoder), fine-tuned the same way.
@available(macOS 27.0, *)
public final class ROIRefineDedicatedSession: @unchecked Sendable {
    enum Decoder {
        case ltx
        case pruna(PrunaVideoDecoder)
        case taeWide(TAELTXWideDecoder)
    }

    static let defaultWindowFrames = 33
    /// The pack's "window" length, 1 + 8k frames; 33 unless it says otherwise.
    private let windowFrames: Int
    static let windowOverlap = 8
    static let canvas = 512
    /// The trainer's guide region: the window's mosaic union grown 32 px at the canvas.
    static let guideGrow = 32
    static let defaultSigmas: [Float] = [1, 0.867, 0.632, 0.1, 0]

    private let pipeline: LTXPipeline
    private let model: DedicatedDiT
    /// PixelBridgeDiT's encoder, for "input": "pixels" with "encoderLayers".
    private let pixelEncoder: DedicatedPixelEncoder?
    /// The same with "encoder": "taeltx2_3".
    private let taeEncoder: TAELTXEncoder?
    private let bridge: Bool
    /// "input": "pixels": the DiT reads the reference's pixels, so the VAE only decodes.
    private let pixelInput: Bool
    /// "input": "direct": the mosaic's own pixels and the mask, with no restoration of any kind (see `directMask`).
    private let directInput: Bool
    private let lowPassGuide: Bool
    private let fixedSteps: Int?
    private let latentJoin: Bool
    private let latentBlend: Bool
    private let vaeType: DType?
    private let decoder: Decoder
    /// LTX_DEDICATED_DUMP: a directory to save each cross-faded window's latent and decoded frames in.
    private let dumpDirectory: URL?
    public private(set) var lastSceneTiming = ROIRefineSceneTiming()

    public static func isDedicated(pack: URL) -> Bool {
        let manifest = (try? Data(contentsOf: pack.appendingPathComponent("roi-refine-pack.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        return manifest?["ditBackend"] as? String == "dedicated-dit"
    }

    public init(pack: URL) async throws {
        let manifest = try JSONSerialization.jsonObject(
            with: Data(contentsOf: pack.appendingPathComponent("roi-refine-pack.json"))) as? [String: Any] ?? [:]
        guard let settings = manifest["dedicatedDiT"] as? [String: Any], let weights = settings["weights"] as? String,
              let layers = settings["layers"] as? Int, let heads = settings["heads"] as? Int,
              let headDim = settings["headDim"] as? Int else {
            throw LTXError.invalidConfiguration("dedicated-DiT pack needs dedicatedDiT weights, layers, heads and headDim")
        }
        bridge = settings["bridge"] as? Bool ?? false
        windowFrames = (manifest["window"] as? [Int])?.first ?? Self.defaultWindowFrames
        guard windowFrames % 8 == 1 else {
            throw LTXError.invalidConfiguration("dedicated-DiT window \(windowFrames) is not 1 + 8k frames")
        }
        pixelInput = settings["input"] as? String == "pixels"
        directInput = settings["input"] as? String == "direct"
        lowPassGuide = (settings["guide"] as? String ?? "shape") == "shape"
        fixedSteps = settings["steps"] as? Int
        let environment = ProcessInfo.processInfo.environment
        let join = environment["LTX_DEDICATED_JOIN"] ?? settings["join"] as? String
        latentJoin = join == "latent"
        latentBlend = join == "blend"
        Memory.cacheLimit = max(0, min(2048, environment["LTX_ROI_MLX_CACHE_MIB"].flatMap(Int.init) ?? 1024)) * 1_048_576
        vaeType = environment["LTX_ROI_VAE_DTYPE"] == "fp32" ? nil : .bfloat16
        var memory = MemoryOptimizationConfig.light
        memory.vaeTemporalTileSize = 8
        memory.vaeTemporalTileOverlap = 1
        pipeline = LTXPipeline(model: .distilled, memoryOptimization: memory)
        try await pipeline.loadVideoVAEOnly(path: pack.appendingPathComponent("vae.safetensors").path)
        let encoderLayers = settings["encoderLayers"] as? Int ?? 0
        let referenceTAE = settings["referenceEncoder"] as? String == "taeltx2_3"
        guard !referenceTAE || (!pixelInput && !directInput) else {
            throw LTXError.invalidConfiguration("referenceEncoder is only supported for latent guide packs")
        }
        let tae = settings["encoder"] as? String == "taeltx2_3"
        guard (encoderLayers == 0 && !tae) || pixelInput || directInput else {
            throw LTXError.invalidConfiguration("dedicatedDiT encoderLayers and encoder need \"input\": \"pixels\"")
        }
        // a direct pack encodes with taeltx2_3's encoder, or with the pack's own LTX VAE ("encoder": "ltx")
        let ltxEncoder = directInput && settings["encoder"] as? String == "ltx"
        guard !directInput || tae || ltxEncoder else {
            throw LTXError.invalidConfiguration("\"input\": \"direct\" needs \"encoder\": \"taeltx2_3\" or \"ltx\"")
        }
        let bridged = encoderLayers > 0 || tae
        model = DedicatedDiT(layers: layers, heads: heads, headDim: headDim,
                             inputWidth: directInput ? DedicatedDiT.latentChannels * 2 + 1
                                 : pixelInput && !bridged ? DedicatedDiT.pixelTubelet : DedicatedDiT.latentChannels * 2)
        let arrays = try loadArrays(url: pack.appendingPathComponent(weights)).mapValues { $0.asType(.float32) }
        func part(_ prefix: String) -> [String: MLXArray] {
            Dictionary(uniqueKeysWithValues: arrays.compactMap { key, value in
                key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
            })
        }
        pixelEncoder = encoderLayers > 0 ? DedicatedPixelEncoder(layers: encoderLayers, heads: heads, headDim: headDim) : nil
        taeEncoder = (tae || referenceTAE) ? TAELTXEncoder(prefixPad: directInput) : nil
        if !referenceTAE, let encoder: Module = pixelEncoder ?? taeEncoder {
            try encoder.update(parameters: ModuleParameters.unflattened(part("encoder.")), verify: .all)
            try model.update(parameters: ModuleParameters.unflattened(part("dit.")), verify: .all)
            eval(encoder.parameters())
        } else if ltxEncoder {
            try model.update(parameters: ModuleParameters.unflattened(part("dit.")), verify: .all)
        } else {
            try model.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
        }
        if referenceTAE, let encoder = taeEncoder {
            guard let file = settings["referenceEncoderWeights"] as? String,
                  URL(fileURLWithPath: file).lastPathComponent == file else {
                throw LTXError.invalidConfiguration("referenceEncoderWeights must name a file in the pack")
            }
            let weights = try loadArrays(url: pack.appendingPathComponent(file)).mapValues { $0.asType(.float32) }
            try encoder.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
            eval(encoder.parameters())
        }
        eval(model.parameters())
        let decoderName = environment["LTX_DEDICATED_DECODER"] ?? settings["decoder"] as? String ?? "ltx"
        let decoderType: DType = decoderName == "pruna" && environment["LTX_DEDICATED_PRUNA_FP16"] == "1" ? .float16 : vaeType ?? .float32
        func loaded<M: Module>(_ module: M) throws -> M {
            guard let file = settings["decoderWeights"] as? String else {
                throw LTXError.invalidConfiguration("decoder \(decoderName) needs dedicatedDiT decoderWeights")
            }
            let arrays = try loadArrays(url: pack.appendingPathComponent(file)).mapValues { $0.asType(decoderType) }
            try module.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
            eval(module.parameters())
            return module
        }
        switch decoderName {
        case "ltx": decoder = .ltx
        case "pruna": decoder = .pruna(try loaded(PrunaVideoDecoder()))
        case "taeltx2_3_wide": decoder = .taeWide(try loaded(TAELTXWideDecoder()))
        default: throw LTXError.invalidConfiguration("unknown dedicated-DiT decoder \(decoderName)")
        }
        if decoderName != "ltx", latentJoin || latentBlend {
            throw LTXError.invalidConfiguration("decoder \(decoderName) takes cross-faded windows only, not join \(join ?? "")")
        }
        dumpDirectory = environment["LTX_DEDICATED_DUMP"].map { URL(fileURLWithPath: $0, isDirectory: true) }
        FileHandle.standardError.write(Data(
            "roi-refine: dedicated DiT \(layers) layers x \(heads * headDim), \(directInput ? "direct from the mosaic and its mask through \(ltxEncoder ? "the LTX VAE" : "taeltx2_3")'s encoder, one step" : pixelInput ? taeEncoder != nil ? "reading pixels through taeltx2_3's encoder, one step" : pixelEncoder.map { "reading pixels through a \($0.blocks.count)-layer encoder, one step" } ?? "reading pixels, one step" : bridge ? "from the reference" : "from noise"), guide \(lowPassGuide ? "low-passed" : "as restored"), \(fixedSteps.map { "\($0) step(s)" } ?? "steps as requested"), windows \(latentJoin ? "joined in latent space, one decode" : latentBlend ? "sharing one latent frame, averaged, one decode" : "cross-faded"), decoder \(decoderName)\n".utf8))
    }

    /// Latents (1, 128, latent frames, h, w) to frames (frames, height, width, 3) in 0...1, by the pack's decoder.
    private func decodeFrames(_ latent: MLXArray) async -> MLXArray {
        let input = vaeType.map { latent.asType($0) } ?? latent
        switch decoder {
        case .ltx: return await pipeline.decodeFrames(latent: input)
        case .pruna(let pruna):
            let fp16 = ProcessInfo.processInfo.environment["LTX_DEDICATED_PRUNA_FP16"] == "1"
            return pruna.frames(latent: fp16 ? latent.asType(.float16) : input)
        case .taeWide(let tae): return tae.frames(latent: input)
        }
    }

    public func releaseCache() {
        Memory.clearCache()
    }

    /// The 4-step schedule of mioh's packs cut evenly into `steps` intervals.
    static func sigmas(steps: Int) -> [Float] {
        (0 ... steps).map { k in
            let position = Double(k) / Double(steps) * Double(defaultSigmas.count - 1)
            let low = min(Int(position), defaultSigmas.count - 2), t = Float(position - Double(low))
            return defaultSigmas[low] * (1 - t) + defaultSigmas[low + 1] * t
        }
    }

    /// Latent-joined windows start every 32 frames; the padded scene is 1 + 32n frames, the last frame repeated.
    static func joinedStarts(frames: Int, window windowFrames: Int = defaultWindowFrames) -> [Int] {
        let stride = windowFrames - 1
        let count = max(1, (frames - 1 + stride - 1) / stride)
        return (0 ..< count).map { $0 * stride }
    }

    static func windowStarts(frames: Int, window windowFrames: Int = defaultWindowFrames) -> [Int] {
        guard frames > windowFrames else { return [0] }
        let hop = windowFrames - windowOverlap
        return Array(stride(from: 0, to: frames - windowFrames, by: hop)) + [frames - windowFrames]
    }

    /// A window's per-frame weight: rising and falling over the overlap, except at the scene's own ends.
    static func crossfade(start: Int, frames: Int, window windowFrames: Int = defaultWindowFrames) -> [Float] {
        (0 ..< windowFrames).map { t in
            var weight: Float = 1
            if start > 0, t < windowOverlap { weight = Float(t + 1) / Float(windowOverlap + 1) }
            if start + windowFrames < frames, t >= windowFrames - windowOverlap {
                weight = min(weight, Float(windowFrames - t) / Float(windowOverlap + 1))
            }
            return weight
        }
    }

    /// The union of the window's mosaic (masks at half the canvas) grown `guideGrow` canvas pixels, at the canvas.
    static func guideRegion(masks: [Float], side: Int, indices: [Int]) -> MLXArray {
        let plane = side * side, grow = guideGrow / 2
        var union = [Int32](repeating: 0, count: plane)
        for frame in Set(indices) {
            for p in 0 ..< plane where masks[frame * plane + p] > 0.5 { union[p] = 1 }
        }
        var rows = [Int32](repeating: 0, count: plane), region = [Float](repeating: 0, count: plane)
        for y in 0 ..< side {
            var sum: Int32 = 0
            for x in 0 ..< min(side, grow) { sum += union[y * side + x] }
            for x in 0 ..< side {
                if x + grow < side { sum += union[y * side + x + grow] }
                if x - grow - 1 >= 0 { sum -= union[y * side + x - grow - 1] }
                rows[y * side + x] = sum
            }
        }
        for x in 0 ..< side {
            var sum: Int32 = 0
            for y in 0 ..< min(side, grow) { sum += rows[y * side + x] }
            for y in 0 ..< side {
                if y + grow < side { sum += rows[(y + grow) * side + x] }
                if y - grow - 1 >= 0 { sum -= rows[(y - grow - 1) * side + x] }
                region[y * side + x] = sum > 0 ? 1 : 0
            }
        }
        let half = MLXArray(region, [side, side, 1])
        return MLX.repeated(MLX.repeated(half, count: 2, axis: 0), count: 2, axis: 1)
    }

    /// The direct chain's mask tokens, (1, tokens, 1) in the latent's (frame, row, column) order. Latent frame 0 holds the
    /// window's first frame alone and each later one the next 8, as LTX's VAE groups them; a cell is set when any pixel of
    /// it is masked. The masks are at half the canvas, where a 32 px cell is 16 px, and the mask is cut at 0.5 first.
    static func directMask(masks: [Float], side: Int, indices: [Int]) -> MLXArray {
        let cell = Int(DedicatedDiT.spatialCell) / 2, grid = side / cell, plane = side * side
        let latentFrames = (indices.count - 1) / 8 + 1
        var cells = [Float](repeating: 0, count: latentFrames * grid * grid)
        masks.withUnsafeBufferPointer { values in
            for (t, frame) in indices.enumerated() {
                let base = ((t + 7) / 8) * grid * grid
                for y in 0 ..< side {
                    let row = frame * plane + y * side, cellRow = base + (y / cell) * grid
                    for x in 0 ..< side where values[row + x] > 0.5 { cells[cellRow + x / cell] = 1 }
                }
            }
        }
        return MLXArray(cells, [1, cells.count, 1])
    }

    /// A scene laid on the canvas, as every window of it reads it.
    private struct ScenePlan {
        let frames: Int
        let maskCanvas: [Float]
        let half: Int
        let guide: MLXArray?
        let mosaic: MLXArray
        let sigmas: [Float]
        let cosine: MLXArray
        let sine: MLXArray
        let seed: UInt64
    }

    /// One window from `start`: the restored latent, (1, 128, latent frames, grid, grid).
    private func restoreWindow(start: Int, plan: ScenePlan, timing: inout ROIRefineSceneTiming) async throws -> MLXArray {
        Memory.clearCache()
        let indices = (0 ..< windowFrames).map { min(start + $0, plan.frames - 1) }
        let order = MLXArray(indices.map(Int32.init))
        if directInput {
            return try await directWindow(start: start, plan: plan, order: order, indices: indices, encoder: taeEncoder, timing: &timing)
        }
        guard let guide = plan.guide else {
            throw LTXError.invalidConfiguration("this pack needs the structure guide")
        }
        let region = Self.guideRegion(masks: plan.maskCanvas, side: plan.half, indices: indices)
        let reference = MLX.where(region .> 0.5, guide[order], plan.mosaic[order])
        if let dumpDirectory {
            try FileManager.default.createDirectory(at: dumpDirectory, withIntermediateDirectories: true)
            try MLX.save(arrays: ["reference": reference.asType(.float32)],
                         url: dumpDirectory.appendingPathComponent("reference-\(start).safetensors"))
        }
        if pixelInput {
            let denoiseStart = Date()
            let latentFrames = (windowFrames - 1) / 8 + 1, grid = Self.canvas / 32
            let restored: MLXArray
            if let taeEncoder {
                restored = model.restore(reference: taeEncoder(reference), cosine: plan.cosine, sine: plan.sine)
            } else {
                let pixels = DedicatedDiT.pixelTokens(reference)
                restored = pixelEncoder.map {
                    model.restore(reference: $0(pixels, cosine: plan.cosine, sine: plan.sine), cosine: plan.cosine, sine: plan.sine)
                } ?? model.restore(pixels: pixels, cosine: plan.cosine, sine: plan.sine)
            }
            MLX.eval(restored)
            timing.denoise += Date().timeIntervalSince(denoiseStart)
            timing.refinedWindows += 1
            return restored.reshaped([1, latentFrames, grid, grid, DedicatedDiT.latentChannels]).transposed(0, 4, 1, 2, 3)
        }
        let encodeStart = Date()
        let clip = reference.transposed(3, 0, 1, 2).expandedDimensions(axis: 0)
        let latent: MLXArray
        if let encoder = taeEncoder {
            // Public TAE returns normalized LTX tokens; retain its original end padding.
            latent = encoder(reference).reshaped([1, (windowFrames - 1) / 8 + 1,
                Self.canvas / 32, Self.canvas / 32, DedicatedDiT.latentChannels]).transposed(0, 4, 1, 2, 3)
        } else {
            latent = try await pipeline.encodeVideoLatents(frames: vaeType.map { clip.asType($0) } ?? clip)
                .asType(.float32)
        }
        MLX.eval(latent)
        timing.encode += Date().timeIntervalSince(encodeStart)
        let denoiseStart = Date()
        // (1, 128, F, H, W) -> (1, tokens, 128)
        let tokens = latent.transposed(0, 2, 3, 4, 1).reshaped([1, -1, DedicatedDiT.latentChannels])
        var current = bridge ? tokens : MLXRandom.normal(tokens.shape, key: MLXRandom.key(plan.seed &+ UInt64(start)))
        for (sigma, following) in zip(plan.sigmas, plan.sigmas.dropFirst()) {
            let velocity = model(current, reference: tokens, sigma: MLXArray([sigma]), cosine: plan.cosine, sine: plan.sine)
            current = current + (following - sigma) * velocity
            MLX.eval(current)
        }
        timing.denoise += Date().timeIntervalSince(denoiseStart)
        timing.refinedWindows += 1
        return current.reshaped([1, latent.dim(2), latent.dim(3), latent.dim(4), DedicatedDiT.latentChannels])
            .transposed(0, 4, 1, 2, 3)
    }

    /// One window of the direct chain: the mosaic's own frames through the light encoder, and the DiT's one step from
    /// that latent with the mask. Returns the restored latent, (1, 128, latent frames, grid, grid).
    private func directWindow(start: Int, plan: ScenePlan, order: MLXArray, indices: [Int], encoder: TAELTXEncoder?,
                              timing: inout ROIRefineSceneTiming) async throws -> MLXArray {
        let latentFrames = (windowFrames - 1) / 8 + 1, grid = Self.canvas / 32
        let encodeStart = Date()
        let frames = plan.mosaic[order]
        let reference: MLXArray
        if let encoder {
            reference = encoder(frames)
        } else {
            // the pack's own LTX VAE: the latent the chain's encoder was distilled to match
            let clip = frames.transposed(3, 0, 1, 2).expandedDimensions(axis: 0)
            let latent = try await pipeline.encodeVideoLatents(frames: vaeType.map { clip.asType($0) } ?? clip).asType(.float32)
            reference = latent.transposed(0, 2, 3, 4, 1).reshaped([1, -1, DedicatedDiT.latentChannels])
        }
        let mask = Self.directMask(masks: plan.maskCanvas, side: plan.half, indices: indices)
        MLX.eval(reference, mask)
        timing.encode += Date().timeIntervalSince(encodeStart)
        if let dumpDirectory {
            try FileManager.default.createDirectory(at: dumpDirectory, withIntermediateDirectories: true)
            try MLX.save(arrays: ["reference": frames.asType(.float32), "mask": mask, "encoded": reference],
                         url: dumpDirectory.appendingPathComponent("reference-\(start).safetensors"))
        }
        let denoiseStart = Date()
        let restored = model.restore(reference: reference, mask: mask, cosine: plan.cosine, sine: plan.sine)
        MLX.eval(restored)
        timing.denoise += Date().timeIntervalSince(denoiseStart)
        timing.refinedWindows += 1
        return restored.reshaped([1, latentFrames, grid, grid, DedicatedDiT.latentChannels]).transposed(0, 4, 1, 2, 3)
    }

    /// The same contract as `ROIRefineSession.refineScene` for a structure-guide pack: `restored` is the original
    /// mosaic crop, `structureGuide` the 256 px BasicVSR++ crop, `masks` frames x 256 x 256. Returns frames x 3 x
    /// outputSide x outputSide planar RGB in 0...1.
    public func refineScene(
        restored: [Float16], masks: [Float], frames: Int, fps: Double, aspect: Double = 1, outputSide: Int = 512,
        seed: UInt64 = 42, steps: Int? = nil, structureGuide: [Float16]?, preserveRestoration: Bool = false
    ) async throws -> [Float16] {
        let totalStart = Date()
        guard !preserveRestoration else {
            throw LTXError.invalidConfiguration("the dedicated DiT only redraws; choose 従来の描き直し")
        }
        guard frames > 0, let side = ROIRefineSession.squareSide(restored.count, frames: frames, channels: 3),
              let maskSide = ROIRefineSession.squareSide(masks.count, frames: frames, channels: 1) else {
            throw LTXError.invalidConfiguration("scene input sizes do not match \(frames) square frames")
        }
        var guideSide = 0
        if !directInput {
            guard let structureGuide,
                  let found = ROIRefineSession.squareSide(structureGuide.count, frames: frames, channels: 3) else {
                throw LTXError.invalidConfiguration("scene input sizes do not match \(frames) square frames with a guide")
            }
            guideSide = found
        }
        let count = fixedSteps ?? steps ?? 4
        let sigmas = Self.sigmas(steps: max(1, count))
        let shape = AspectCanvas(aspect: aspect)
        let canvas = Self.canvas, half = canvas / 2
        // (frames, 3, n, n) -> (frames, canvas, canvas, 3) in -1...1, as the server lays crops on its canvas
        let mosaic = shape.toCanvas(MLXArray(restored, [frames, 3, side, side]).asType(.float32),
                                    canvasHeight: canvas, canvasWidth: canvas, edges: true).transposed(0, 2, 3, 1) * 2 - 1
        // a direct pack takes no restoration, so the structure guide a request may carry is not read
        var guide: MLXArray?
        if !directInput, let structureGuide {
            var guideCanvas = shape.toCanvas(MLXArray(structureGuide, [frames, 3, guideSide, guideSide]).asType(.float32),
                                             canvasHeight: canvas, canvasWidth: canvas, edges: true)
            if lowPassGuide { guideCanvas = ROIStructureGuide.apply(guideCanvas) }
            guide = guideCanvas.transposed(0, 2, 3, 1) * 2 - 1
        }
        let maskCanvas = shape.toCanvas(MLXArray(masks, [frames, maskSide, maskSide]),
                                        canvasHeight: half, canvasWidth: half, edges: false).asArray(Float.self)
        let latentFrames = (windowFrames - 1) / 8 + 1, grid = canvas / 32
        let (cosine, sine) = DedicatedDiT.rope(latentFrames: latentFrames, height: grid, width: grid,
                                               headDim: model.headDim, fps: fps)
        MLX.eval(mosaic, cosine, sine)
        if let guide { MLX.eval(guide) }
        var timing = ROIRefineSceneTiming()
        timing.prepare = Date().timeIntervalSince(totalStart)
        let scenePlan = ScenePlan(frames: frames, maskCanvas: maskCanvas, half: half, guide: guide, mosaic: mosaic,
                                  sigmas: sigmas, cosine: cosine, sine: sine, seed: seed)
        func restoreWindow(_ start: Int) async throws -> MLXArray {
            try await self.restoreWindow(start: start, plan: scenePlan, timing: &timing)
        }

        let sceneFrames: MLXArray
        if latentBlend {
            // Window w's latent k (k >= 1) holds frames 24w + 8k - 7 ... 24w + 8k: the scene's latent 3w + k.
            let latentsPerWindow = latentFrames, hop = (latentsPerWindow - 2) * 8
            let needed = max(latentsPerWindow - 1, (frames - 1 + 7) / 8)
            let count = max(1, (needed - (latentsPerWindow - 1) + (hop / 8) - 1) / (hop / 8) + 1)
            let total = 1 + (count - 1) * (hop / 8) + (latentsPerWindow - 1)
            var sum = MLXArray.zeros([1, DedicatedDiT.latentChannels, total, grid, grid])
            var weight = [Float](repeating: 0, count: total)
            timing.windows = count
            for number in 0 ..< count {
                let restoredLatent = try await restoreWindow(number * hop)
                let first = number == 0 ? 0 : 1, offset = number * hop / 8
                let range = (offset + first) ..< (offset + latentsPerWindow)
                sum[0..., 0..., range] = sum[0..., 0..., range] + restoredLatent[0..., 0..., first...]
                for j in range { weight[j] += 1 }
                MLX.eval(sum)
            }
            let decodeStart = Date()
            let averaged = sum / MLXArray(weight.map { max($0, 1) }, [1, 1, total, 1, 1])
            let decoded = await decodeFrames(averaged).asType(.float32)
            sceneFrames = decoded[0 ..< frames]
            MLX.eval(sceneFrames)
            timing.decode += Date().timeIntervalSince(decodeStart)
        } else if latentJoin {
            let starts = Self.joinedStarts(frames: frames, window: windowFrames)
            timing.windows = starts.count
            var pieces: [MLXArray] = []
            for (number, start) in starts.enumerated() {
                let restoredLatent = try await restoreWindow(start)
                pieces.append(number == 0 ? restoredLatent : restoredLatent[0..., 0..., 1...])
            }
            let decodeStart = Date()
            let joined = concatenated(pieces, axis: 2)
            let decoded = await decodeFrames(joined).asType(.float32)
            sceneFrames = decoded[0 ..< frames]
            MLX.eval(sceneFrames)
            timing.decode += Date().timeIntervalSince(decodeStart)
        } else {
            var sum = MLXArray.zeros([frames, canvas, canvas, 3])
            var weight = MLXArray.zeros([frames, 1, 1, 1])
            let starts = Self.windowStarts(frames: frames, window: windowFrames)
            timing.windows = starts.count
            for start in starts {
                let restoredLatent = try await restoreWindow(start)
                let decodeStart = Date()
                let decoded = await decodeFrames(restoredLatent).asType(.float32)
                MLX.eval(decoded)
                timing.decode += Date().timeIntervalSince(decodeStart)
                if let dumpDirectory {
                    try FileManager.default.createDirectory(at: dumpDirectory, withIntermediateDirectories: true)
                    try MLX.save(arrays: ["latent": restoredLatent.asType(.float32), "frames": decoded],
                                 url: dumpDirectory.appendingPathComponent("window-\(start).safetensors"))
                }
                let real = min(windowFrames, frames - start)
                let fade = MLXArray(Array(Self.crossfade(start: start, frames: frames, window: windowFrames)[0 ..< real]), [real, 1, 1, 1])
                sum[start ..< start + real] = sum[start ..< start + real] + decoded[0 ..< real] * fade
                weight[start ..< start + real] = weight[start ..< start + real] + fade
                MLX.eval(sum, weight)
            }
            sceneFrames = sum / MLX.maximum(weight, 1e-6)
        }
        let composeStart = Date()
        let scene = sceneFrames.transposed(0, 3, 1, 2)
        let result = MLX.clip(shape.fromCanvas(scene, canvasHeight: canvas, canvasWidth: canvas, output: outputSide),
                              min: 0, max: 1).asType(.float16)
        MLX.eval(result)
        let output = result.asArray(Float16.self)
        timing.compose = Date().timeIntervalSince(composeStart)
        timing.total = Date().timeIntervalSince(totalStart)
        lastSceneTiming = timing
        return output
    }
}
