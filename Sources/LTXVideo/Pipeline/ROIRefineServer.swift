// ROIRefineServer.swift - mioh: refine whole ROI scenes (256px BasicVSR++ crops) in 33-frame windows
// Copyright 2025

import CoreAI
import Foundation
@preconcurrency import MLX
import MLXNN

/// A refine pack directory:
///   roi-refine-pack.json            marker ({"version": 1})
///   blocks/groupNN.aimodel(.json)   the 12 Core AI DiT groups
///   vae.safetensors                 the checkpoint's vae.* tensors
///   constants/fps-<fps>.safetensors one per frame rate (export_ltx23_roi_refine_constants.py --fps), 512 window
///   constants/size-<n>/fps-<fps>.safetensors  the same for a smaller window (--size n; needs variable DiT groups)
///   constants/size-<w>x<h>/fps-<fps>.safetensors for rectangular windows (--width w --height h)
///   constants-f<frames>/...         the same layout for LTX_ROI_WINDOW_FRAMES windows other than 33 (--frames)
struct ROIRefineCanvas: Equatable {
    let width: Int
    let height: Int

    init(_ side: Int) { width = side; height = side }
    init(width: Int, height: Int) { self.width = width; self.height = height }

    var directoryName: String? {
        if width == 512, height == 512 { return nil }
        if width == height { return "size-\(width)" }
        return "size-\(width)x\(height)"
    }
}

func preferredROIRefineCanvas(
    squareSide: Int, aspect: Double, availableRectangles: [ROIRefineCanvas], forcedSquare: Bool
) -> ROIRefineCanvas {
    guard !forcedSquare, squareSide == 512, aspect.isFinite, aspect > 0 else {
        return ROIRefineCanvas(squareSide)
    }
    guard max(aspect, 1 / aspect) >= 2 else { return ROIRefineCanvas(squareSide) }
    let rectangle = aspect >= 1
        ? ROIRefineCanvas(width: 512, height: 256)
        : ROIRefineCanvas(width: 256, height: 512)
    return availableRectangles.contains(rectangle) ? rectangle : ROIRefineCanvas(squareSide)
}

/// Measured wall-clock cost of one resident-server scene.  The server is serial, so callers may read
/// `ROIRefineSession.lastSceneTiming` immediately after `refineScene` returns.
public struct ROIRefineSceneTiming: Sendable, Equatable {
    public var total: TimeInterval = 0
    public var prepare: TimeInterval = 0
    public var encode: TimeInterval = 0
    public var denoise: TimeInterval = 0
    public var decode: TimeInterval = 0
    public var compose: TimeInterval = 0
    public var windows: Int = 0
    public var refinedWindows: Int = 0

    fileprivate mutating func add(_ window: ROIRefineWindowResult) {
        encode += window.encode
        denoise += window.denoise
        decode += window.decode
        refinedWindows += 1
    }
}

private struct ROIRefineWindowResult {
    let frames: MLXArray
    let encode: TimeInterval
    let denoise: TimeInterval
    let decode: TimeInterval
}

private struct ROIRefineWindowsResult {
    var frames: MLXArray
    var timing: ROIRefineSceneTiming
}

@available(macOS 27.0, *)
public final class ROIRefineSession: @unchecked Sendable {
    /// Frames per LTX window (8n + 1). 33 is what the ROI LoRAs were trained on; LTX_ROI_WINDOW_FRAMES asks for
    /// longer windows (fewer seams, one denoise over more of the scene), drawn with the constants of
    /// `constantsDirectory` and needing DiT groups exported for 2 x that many tokens.
    public static let windowFrames: Int = {
        let value = ProcessInfo.processInfo.environment["LTX_ROI_WINDOW_FRAMES"].flatMap(Int.init) ?? 33
        return min(max(9, (value - 1) / 8 * 8 + 1), 241)
    }()
    /// The pack's constants for `windowFrames`: "constants" for 33 frames, else "constants-f<frames>" (exported with
    /// export_ltx23_roi_refine_constants.py --frames <frames>), with the same fps / size-<n> layout.
    static var constantsDirectory: String { constantsDirectory(frames: windowFrames) }
    static func constantsDirectory(frames: Int) -> String { frames == 33 ? "constants" : "constants-f\(frames)" }
    /// Frames of the short window that finishes a scene of long windows (the pack's 33-frame constants): when the
    /// last few frames fit in it, they are not drawn by another full long window. LTX_ROI_TAIL_WINDOW=0 turns it off.
    static let tailWindowFrames = 33
    static let tailWindowEnabled = ProcessInfo.processInfo.environment["LTX_ROI_TAIL_WINDOW"] != "0"
    /// A scene shorter than `windowFrames` is drawn in the shortest window that holds it (8n + 1 frames, at least 9),
    /// as BasicVSR++ takes clips of any length, instead of a full window padded with its last frame.
    /// LTX_ROI_VARIABLE_WINDOW=0 pads to the full window as before. MXFP8 packs only.
    static let variableWindowEnabled = ProcessInfo.processInfo.environment["LTX_ROI_VARIABLE_WINDOW"] != "0"
    /// The window length the scene being drawn uses (`windowFrames`, or less for a short scene).
    private var sceneWindowFrames = ROIRefineSession.windowFrames
    /// Minimum overlap between neighbouring windows; the windows are then spread evenly over the scene.
    public static let windowOverlap = 4
    /// How far a window's drawn region reaches past its mosaic union, in canvas pixels. Real detections sit inside
    /// the mosaic by up to a block (~30-40 source px), and mioh composites the refined crop a margin past the mask, so
    /// 64 (two tokens) is drawn; the trainer grew 24-48 px. LTX_ROI_MASK_GROW sets it (rounded down to even, >= 2).
    static let maskGrowPixels: Int = {
        let value = ProcessInfo.processInfo.environment["LTX_ROI_MASK_GROW"].flatMap(Int.init) ?? 64
        return max(2, value / 2 * 2)
    }()
    /// Frames a window takes over from the previous one as kept tokens (1 = one latent frame, 9 = two). 0 = the
    /// older independent windows with a cross-fade. LTX_ROI_CONDITION_FRAMES overrides it.
    public static let conditionFrames: Int = {
        let environment = ProcessInfo.processInfo.environment
        // The experiment override is deliberately not exposed by mioh yet.
        let value = (environment["LTX_ROI_EXPERIMENT_CONDITION_FRAMES"]
            ?? environment["LTX_ROI_CONDITION_FRAMES"]).flatMap(Int.init) ?? 9
        return value <= 0 ? 0 : min(max(1, (value - 1) / 8 * 8 + 1), 17)
    }()
    /// Overlapping windows averaged in latent space after every denoising step, from one scene-wide initial noise
    /// (MultiDiffusion-style), instead of chaining each window on the previous one's last frames. LTX_ROI_WINDOW_HOP
    /// gives the step between window starts in frames (a multiple of 8 below the window); 0 or unset = chaining.
    public static let windowHop: Int = {
        let value = ProcessInfo.processInfo.environment["LTX_ROI_WINDOW_HOP"].flatMap(Int.init) ?? 0
        let hop = value / 8 * 8
        return hop > 0 && hop < windowFrames - 1 ? hop : 0
    }()
    public static let outputSide = 512

    private let pack: URL
    private let pipeline: LTXPipeline
    private let dit: CoreAIDiTGroups
    private var constants: [String: ROIRefineConstants] = [:]
    private var activeConstants = ""
    /// Window sides with constants in the pack (512 always).
    private let windowSides: [Int]
    private let rectangularCanvases: [ROIRefineCanvas]
    private let forcedSquareWindow: Bool
    /// New packs bind every geometry's constants to the exact training prompt cache.
    /// Nil keeps legacy packs readable; structure-guide production packs must set it.
    private let promptEmbeddingSHA256: String?
    /// Experimental Draw Things-style consolidation: keep the chained scene in latent space and decode once.
    /// It is opt-in until the visual A/B has cleared the different VAE boundary behaviour.
    private let latentWindowStitching: Bool
    /// Experimental only: build one noise timeline for the whole ROI scene and
    /// slice it for every window, so overlap and fresh tokens never restart the
    /// texture seed at a 33-frame boundary.
    private let sceneNoiseTimeline: Bool
    /// The scene's first latent frame in the whole video's timeline (set by `refineScene` when the request names where
    /// the scene starts); nil draws every scene from its own noise, as before.
    private var sceneNoiseBaseLatent: Int?
    /// LTX_ROI_NOISE_TIMELINE=0 ignores the scene's position in the video.
    private static let noiseTimelineEnabled = ProcessInfo.processInfo.environment["LTX_ROI_NOISE_TIMELINE"] != "0"
    /// VAE compute type (nil: float32).
    private let vaeType: DType?
    /// Opt-in public Core ML ANE decoder; GPU DiT stays unchanged.
    private let aneDecoder: ROIRefineANEDecoder?
    /// PrunaVAED decoder (manifest "decoder": "pruna" with "decoderWeights", or LTX_ROI_DECODER=pruna with
    /// LTX_ROI_DECODER_WEIGHTS); nil decodes with the stock VAE decoder.
    private var prunaDecoder: PrunaVideoDecoder?
    public private(set) var lastSceneTiming = ROIRefineSceneTiming()
    /// Debug: LTX_ROI_DUMP_DIR writes each independent (cross-faded) window's DiT inputs and output and each
    /// scene's stitched canvas as raw RGB bytes, so an external sampler can redraw the same windows.
    private let dumpDirectory = ProcessInfo.processInfo.environment["LTX_ROI_DUMP_DIR"]
        .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
    private var dumpScene = 0
    private let parityDirectory = ProcessInfo.processInfo.environment["LTX_ROI_PARITY_DIR"]
        .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
    private var parityWindowsLeft = ProcessInfo.processInfo.environment["LTX_ROI_PARITY_WINDOWS"]
        .flatMap(Int.init) ?? 1
    private var parityWindowNumber = 0
    /// v5 packs ("reference": "composite"): the appended reference is the mosaic crop outside the guide region and
    /// the structure guide inside it, and every token of a window with mosaic is drawn (no mask condition), as the
    /// unmasked v5 LoRA was trained.
    private let compositeReference: Bool
    /// Packs with "reference": "mosaic": the appended reference is the original mosaic crop itself (no guide, no
    /// BasicVSR++), as the mosaic-only LoRA was trained; every token of a window with mosaic is drawn.
    private let mosaicReference: Bool
    /// Packs with "mapInjection" {"edgeNet": file, "injector": file}: edge and detail maps predicted from the mosaic
    /// and the BasicVSR++ crop are added to the drawn tokens (`ROIMapInjection`). Needs the structure guide input.
    private let mapInjection: ROIMapInjection?
    /// The current scene's map videos [edge, detail], (frames, H, W, 3) in -1...1 at the canvas.
    private var sceneMaps: [MLXArray]?

    /// The injection latent (1, 128, F, H, W) of the clip `clip` cuts from a scene map video, nil without maps.
    /// Measurement only: LTX_ROI_STAGE_LOG=1 prints how long each stage outside the DiT takes.
    private static let stageLog = ProcessInfo.processInfo.environment["LTX_ROI_STAGE_LOG"] == "1"
    private static func logStage(_ name: String, since start: Date) {
        guard stageLog else { return }
        FileHandle.standardError.write(Data(String(format: "ROI Refine stage: %@ %.2fs\n", name, Date().timeIntervalSince(start)).utf8))
    }

    private func injectionLatent(_ clip: (MLXArray) -> MLXArray) async throws -> MLXArray? {
        guard let mapInjection, let sceneMaps else { return nil }
        var latents: [MLXArray] = []
        for map in sceneMaps {
            let frames = clip(map)
            let latent = try await pipeline.encodeVideoLatents(frames: vaeType.map { frames.asType($0) } ?? frames)
                .asType(.float32)
            MLX.eval(latent)
            latents.append(latent)
        }
        let result = mapInjection.injection(edge: latents[0], detail: latents[1])
        MLX.eval(result)
        return result
    }

    /// Gives the next prepared window its injection term (a disconnected copy, like the window reference).
    private static func handOver(_ latent: MLXArray?) {
        ROIMapInjectionHandOff.pending = latent.map { MLXArray($0.asArray(Float.self), $0.shape) }
    }

    public init(pack: URL) async throws {
        self.pack = pack
        let manifestURL = pack.appendingPathComponent("roi-refine-pack.json")
        let manifest = try JSONSerialization.jsonObject(
            with: Data(contentsOf: manifestURL)) as? [String: Any] ?? [:]
        // A pack with layers removed names its STG block (the new index); the environment variable still wins.
        if ProcessInfo.processInfo.environment["LTX_ROI_STG_BLOCKS"] == nil,
           let blocks = manifest["stgBlocks"] as? [Int], !blocks.isEmpty {
            setenv("LTX_ROI_STG_BLOCKS", blocks.map(String.init).joined(separator: ","), 1)
        }
        promptEmbeddingSHA256 = manifest["promptEmbeddingSHA256"] as? String
        compositeReference = manifest["reference"] as? String == "composite"
        mosaicReference = manifest["reference"] as? String == "mosaic"
        if let fused = manifest["fusedReference"] as? [String: Any] {
            guard let file = fused["injector"] as? String, manifest["reference"] as? String == "mosaic" else {
                throw LTXError.invalidConfiguration("fusedReference needs an injector file and a mosaic reference")
            }
            try ROIFusedReference.load(pack.appendingPathComponent(file))
            FileHandle.standardError.write(Data("roi-refine: fused reference (mosaic latent added to the drawn tokens, no reference tokens)\n".utf8))
        }
        if let injection = manifest["mapInjection"] as? [String: Any] {
            guard let edgeNet = injection["edgeNet"] as? String, let injector = injection["injector"] as? String else {
                throw LTXError.invalidConfiguration("mapInjection needs edgeNet and injector file names")
            }
            mapInjection = try ROIMapInjection(
                edgeNet: pack.appendingPathComponent(edgeNet), injector: pack.appendingPathComponent(injector),
                neighbour: injection["neighbour"] as? Int ?? 3)
            FileHandle.standardError.write(Data("roi-refine: map injection enabled (edge + detail maps)\n".utf8))
        } else {
            mapInjection = nil
        }
        if manifest["inputMode"] as? String == "structure-guide",
           promptEmbeddingSHA256?.count != 64 {
            throw LTXError.invalidConfiguration(
                "structure-guide pack must bind constants to promptEmbeddingSHA256")
        }
        let environment = ProcessInfo.processInfo.environment
        let memoryFirst = environment["LTX_ROI_MEMORY_FIRST"] == "1"
        let cacheMiB = max(0, min(2048,
            environment["LTX_ROI_MLX_CACHE_MIB"].flatMap(Int.init) ?? (memoryFirst ? 256 : 2048)))
        Memory.cacheLimit = cacheMiB * 1_048_576
        var memory = MemoryOptimizationConfig.light
        memory.vaeTemporalTileSize = 8
        memory.vaeTemporalTileOverlap = 1
        pipeline = LTXPipeline(model: .distilled, memoryOptimization: memory)
        // Fast defaults (2026-10-24, a 180-frame scene 134 s -> about 85-105 s at 512 with the same look):
        // - windows chained in latent space and the scene decoded once (no VAE round trip of the kept frames);
        // - the VAE in bfloat16 (its weights are bf16; a float32 input made every convolution float32).
        // LTX_ROI_LATENT_WINDOW_STITCH=0 and LTX_ROI_VAE_DTYPE=fp32 restore the former behaviour.
        latentWindowStitching = environment["LTX_ROI_LATENT_WINDOW_STITCH"] != "0"
        sceneNoiseTimeline = environment["LTX_ROI_SCENE_NOISE_TIMELINE"] == "1"
        vaeType = switch environment["LTX_ROI_VAE_DTYPE"] {
        case "fp32": nil
        case "fp16": .float16
        default: .bfloat16
        }
        let anePath = environment["LTX_ROI_ANE_VAE_MODEL"]
            ?? (manifest["aneVAEDecoder"] as? String).map { pack.appendingPathComponent($0).path }
        if memoryFirst, let anePath, !anePath.isEmpty {
            throw LTXError.invalidConfiguration("Memory-first mode does not load a second ANE VAE; disable the experimental ANE pipeline")
        }
        if let path = anePath, !path.isEmpty {
            guard latentWindowStitching, Self.windowHop == 0, Self.conditionFrames > 0,
                  vaeType == .bfloat16 else {
                throw LTXError.invalidConfiguration(
                    "ANE VAE pipeline requires latent chaining, window hop 0 and bf16 VAE input")
            }
            aneDecoder = try await ROIRefineANEDecoder(url: URL(fileURLWithPath: path))
            FileHandle.standardError.write(Data(
                "roi-refine: ANE VAE pipeline enabled (Core ML CPU+NE, \((aneDecoder!.tileLatents - 1) * 8 + 1)-frame tiles, one tile in flight; 512px latent-chained scenes; MLX for remaining tiles)\n".utf8))
        } else {
            aneDecoder = nil
        }
        try await pipeline.loadVideoVAEOnly(path: pack.appendingPathComponent("vae.safetensors").path)
        let decoderName = environment["LTX_ROI_DECODER"] ?? manifest["decoder"] as? String ?? "ltx"
        switch decoderName {
        case "ltx": break
        case "pruna":
            guard aneDecoder == nil else {
                throw LTXError.invalidConfiguration("The Pruna decoder cannot be combined with the ANE VAE pipeline")
            }
            let weightsFile = environment["LTX_ROI_DECODER_WEIGHTS"] ?? manifest["decoderWeights"] as? String
            guard let weightsFile, !weightsFile.isEmpty else {
                throw LTXError.invalidConfiguration("decoder pruna needs decoderWeights (a file in the pack)")
            }
            let weightsURL = weightsFile.hasPrefix("/") ? URL(fileURLWithPath: weightsFile) : pack.appendingPathComponent(weightsFile)
            guard weightsFile.hasPrefix("/") || URL(fileURLWithPath: weightsFile).lastPathComponent == weightsFile else {
                throw LTXError.invalidConfiguration("decoderWeights must name a file in the pack")
            }
            let decoderType: DType = vaeType ?? .float32
            let arrays = try loadArrays(url: weightsURL).mapValues { $0.asType(decoderType) }
            let decoder = PrunaVideoDecoder()
            try decoder.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
            eval(decoder.parameters())
            prunaDecoder = decoder
            FileHandle.standardError.write(Data("roi-refine: PrunaVAED decoder (\(weightsURL.lastPathComponent))\n".utf8))
        default:
            throw LTXError.invalidConfiguration("Unknown ROI decoder: \(decoderName)")
        }
        let requestedBlocks = ProcessInfo.processInfo.environment["LTX_ROI_BLOCKS_DIRECTORY"] ?? "blocks"
        guard requestedBlocks == URL(fileURLWithPath: requestedBlocks).lastPathComponent else {
            throw LTXError.invalidConfiguration("LTX_ROI_BLOCKS_DIRECTORY must be one directory name")
        }
        let backend = environment["LTX_ROI_DIT_BACKEND"] ?? manifest["ditBackend"] as? String ?? "coreai"
        guard ["coreai", "mxfp8"].contains(backend) else {
            throw LTXError.invalidConfiguration("Unknown ROI DiT backend: \(backend)")
        }
        let mxDirectory: URL? = backend == "mxfp8" ? pack.appendingPathComponent("mxfp8") : nil
        if let mxDirectory {
            let catalog = try JSONSerialization.jsonObject(with: Data(contentsOf: mxDirectory.appendingPathComponent("catalog.json"))) as? [String: Any] ?? [:]
            guard let loraSHA = manifest["loraSHA256"] as? String, loraSHA.count == 64,
                  catalog["loraSHA256"] as? String == loraSHA,
                  manifest["mxfp8LoraSHA256"] as? String == loraSHA else {
                throw LTXError.invalidConfiguration("MXFP8 weights and pack LoRA do not match")
            }
        }
        dit = try await CoreAIDiTGroups(directory: pack.appendingPathComponent(requestedBlocks), mxfp8Directory: mxDirectory)
        let forced = ProcessInfo.processInfo.environment["LTX_ROI_WINDOW_SIDE"].flatMap(Int.init)
        forcedSquareWindow = forced != nil
        // No 256 window: Core AI keeps a specialisation per token count and re-specialises (10-15 s per call)
        // once a session cycles through more than about four window shapes, so small crops share the 384 window.
        windowSides = forced.map { [$0] } ?? ([384, 512, 768, 1024].filter {
            $0 == 512 || FileManager.default.fileExists(atPath: pack.appendingPathComponent("\(Self.constantsDirectory)/size-\($0)").path)
        })
        rectangularCanvases = [
            ROIRefineCanvas(width: 512, height: 256),
            ROIRefineCanvas(width: 256, height: 512),
        ].filter { canvas in
            FileManager.default.fileExists(
                atPath: pack.appendingPathComponent("\(Self.constantsDirectory)/\(canvas.directoryName!)").path)
        }
    }

    /// The smallest window that holds the crop at its source resolution: a crop of up to 384 source pixels gains
    /// nothing from being drawn at 512, and a 384 window costs about half. Larger crops get a 768 or 1024 window
    /// when the pack has its constants (and variable DiT groups that take that many tokens).
    func windowSide(cropSide: Int, maximumSide: Int = 512) -> Int {
        // The 1024 canvas is deliberately opt-in: it measured about 6x slower without a visible gain from this
        // 256->512-trained LoRA. An explicit LTX_ROI_WINDOW_SIDE remains a developer override.
        let permitted = windowSides.filter { $0 <= maximumSide }
        let choices = permitted.isEmpty ? [windowSides[0]] : permitted   // a cap below 384 means the smallest
        return choices.first { cropSide <= $0 } ?? choices.last!
    }

    /// Use a half-area rectangle only when the source crop is sufficiently elongated that its short side is no
    /// larger than 256 pixels. This keeps source resolution while halving DiT tokens versus a 512 square.
    private func windowCanvas(cropSide: Int, aspect: Double, maximumSide: Int) -> ROIRefineCanvas {
        let side = windowSide(cropSide: cropSide, maximumSide: maximumSide)
        return preferredROIRefineCanvas(
            squareSide: side, aspect: aspect, availableRectangles: rectangularCanvases,
            forcedSquare: forcedSquareWindow)
    }

    /// RoPE positions depend on the frame rate and the window side, so the constants come per rate and side; the
    /// nearest rate is used. The DiT groups hold one set at a time.
    /// Cached by the file used, so rates written slightly differently (29.97 / 29.97002997) share one copy.
    private func constants(
        fps: Double, canvas: ROIRefineCanvas, frames: Int = ROIRefineSession.windowFrames
    ) throws -> ROIRefineConstants {
        let root = Self.constantsDirectory(frames: frames)
        let directory = canvas.directoryName.map { pack.appendingPathComponent("\(root)/\($0)") }
            ?? pack.appendingPathComponent(root)
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("fps-") && $0.pathExtension == "safetensors" }
        let rated = files.compactMap { url -> (Double, URL)? in
            let name = url.deletingPathExtension().lastPathComponent.dropFirst("fps-".count)
            return Double(name).map { ($0, url) }
        }
        guard let nearest = rated.min(by: { abs($0.0 - fps) < abs($1.0 - fps) }) else {
            throw LTXError.invalidConfiguration("no constants in \(directory.path)")
        }
        if abs(nearest.0 - fps) > 0.05 {
            FileHandle.standardError.write(Data(
                "roi-refine: no constants for \(fps) fps, using \(nearest.0)\n".utf8))
        }
        let key = nearest.1.path
        let value = try constants[key] ?? ROIRefineConstants(
            path: key, expectedPromptSHA256: promptEmbeddingSHA256)
        constants[key] = value
        return value   // the caller activates the set it draws with (a scene asks for up to three sets)
    }

    /// Hands `value`'s prompt context and RoPE to the DiT groups unless they already hold them.
    private func activate(_ value: ROIRefineConstants) {
        guard activeConstants != value.path else { return }
        dit.setConstants(context: value["context"], cosine: value["rope_cosine"], sine: value["rope_sine"],
                         negativeContext: value.arrays["context_negative"])
        activeConstants = value.path
    }

    /// `restored`: frames x 3 x 256 x 256 planar RGB in 0...1. `masks`: frames x 256 x 256 (mosaic area > 0.5).
    /// Returns frames x 3 x outputSide x outputSide planar RGB in 0...1.
    /// `aspect` is the true width / height of what the square crop shows (mioh scales a scene's crop width and
    /// height to 256 separately). The model is given the crop at its true shape, centered in the 512 square with
    /// the edges repeated, and its output is stretched back to the square. `cropSide` is the crop's longer side in
    /// source pixels; it picks the window side (`windowSide`). The result is `outputSide` square (512 or 1024).
    /// `structureGuide`: the structure-only guide input of the v4 LoRA. With it, `restored` is the original mosaic
    /// crop, kept as the clean context (the trainer's mask condition), and the appended reference is this
    /// BasicVSR++ crop low-passed by `ROIStructureGuide`. Without it, `restored` is both.
    /// `restored`, `structureGuide` and `masks` are square crops of the same view; each may have its own side (mioh
    /// sends the structure-guide pack's original crop at the canvas resolution, the guide and masks at 256).
    private var preserveRestorationActive = false

    public func refineScene(
        restored: [Float16], masks: [Float], frames: Int, fps: Double, aspect: Double = 1, cropSide: Int = 512,
        outputSide: Int = 512, maximumWindowSide: Int = 512, seed: UInt64 = 42,
        steps: Int? = nil, structureGuide: [Float16]? = nil,
        preserveRestoration: Bool = false, maximumNoiseSigma: Float = 0.5, noiseOffsetFrames: Int? = nil
    ) async throws -> [Float16] {
        let previousMode = preserveRestorationActive
        preserveRestorationActive = preserveRestoration
        defer { preserveRestorationActive = previousMode }
        sceneNoiseBaseLatent = Self.noiseTimelineEnabled ? noiseOffsetFrames.map { max(0, $0) / 8 } : nil
        defer { sceneNoiseBaseLatent = nil }
        let totalStart = Date()
        let prepareStart = totalStart
        if dumpDirectory != nil { dumpScene += 1 }
        guard frames > 0, let side = Self.squareSide(restored.count, frames: frames, channels: 3),
            let maskSide = Self.squareSide(masks.count, frames: frames, channels: 1)
        else {
            throw LTXError.invalidConfiguration("scene input sizes do not match \(frames) square frames")
        }
        let guideSide = try structureGuide.map { guide -> Int in
            guard let guideSide = Self.squareSide(guide.count, frames: frames, channels: 3) else {
                throw LTXError.invalidConfiguration("structure guide size does not match \(frames) square frames")
            }
            return guideSide
        }
        let canvas = windowCanvas(cropSide: cropSide, aspect: aspect, maximumSide: maximumWindowSide)
        let sceneWindow = Self.variableWindowEnabled && dit.usesNativeMXFP8 && frames < Self.windowFrames
            ? max(9, (frames + 6) / 8 * 8 + 1) : Self.windowFrames
        sceneWindowFrames = sceneWindow
        defer { sceneWindowFrames = Self.windowFrames }
        let scheduled = try constants(fps: fps, canvas: canvas).scheduled(steps: steps)
        let constants = try (preserveRestoration
            ? scheduled.preservingRestoration(maximumSigma: maximumNoiseSigma) : scheduled).windowed(frames: sceneWindow)
        Self.logStage("prepare: constants", since: prepareStart)
        // the short window that may finish a scene of long windows (nil when the pack has no 33-frame constants)
        let tailConstants: ROIRefineConstants? = Self.tailWindowEnabled && Self.windowFrames > Self.tailWindowFrames
            ? try? {
                let tail = try self.constants(fps: fps, canvas: canvas, frames: Self.tailWindowFrames).scheduled(steps: steps)
                return try preserveRestoration ? tail.preservingRestoration(maximumSigma: maximumNoiseSigma) : tail
            }()
            : nil
        Self.logStage("prepare: tail constants", since: prepareStart)
        activate(constants)
        Self.logStage("prepare: activate", since: prepareStart)
        // (frames, 3, side, side) -> (frames, canvas height, canvas width, 3) in -1...1; masks at half
        // the canvas (token = 16 px)
        let small = MLXArray(restored, [frames, 3, side, side]).asType(.float32)
        let shape = AspectCanvas(aspect: aspect)
        var video = shape.toCanvas(
            small, canvasHeight: canvas.height, canvasWidth: canvas.width, edges: true
        ).transposed(0, 2, 3, 1) * 2 - 1
        let maskHeight = canvas.height / 2, maskWidth = canvas.width / 2
        var canvasMasks = shape.toCanvas(
            MLXArray(masks, [frames, maskSide, maskSide]), canvasHeight: maskHeight, canvasWidth: maskWidth,
            edges: false
        ).asArray(Float.self)
        // the guide is low-passed at the canvas, where the trainer made it (512 -> 64 -> 512)
        var reference = structureGuide.map { guide in
            ROIStructureGuide.apply(shape.toCanvas(
                MLXArray(guide, [frames, 3, guideSide!, guideSide!]).asType(.float32),
                canvasHeight: canvas.height, canvasWidth: canvas.width, edges: true
            )).transposed(0, 2, 3, 1) * 2 - 1
        }
        if compositeReference, let guide = reference {
            let region = Self.guideRegion(masks: canvasMasks, height: maskHeight, width: maskWidth, frames: frames)
            let canvasRegion = MLX.repeated(MLX.repeated(
                MLXArray(region, [frames, maskHeight, maskWidth, 1]), count: 2, axis: 1), count: 2, axis: 2)
            reference = MLX.where(canvasRegion .> 0.5, guide, video)
        }
        // the mosaic-only reference is the original crop at the canvas, which `video` still is here
        if mosaicReference { reference = video }
        // Map injection: the maps are predicted from the mosaic canvas (`video` still is it here) and the unfiltered
        // BasicVSR++ crop, as scripts/training/edge_completion_maps.py made them for training.
        sceneMaps = nil
        defer { sceneMaps = nil }
        if let mapInjection {
            guard let guide = structureGuide else {
                throw LTXError.invalidConfiguration("map-injection pack needs the BasicVSR++ crop (structure guide input)")
            }
            let restoration = shape.toCanvas(
                MLXArray(guide, [frames, 3, guideSide!, guideSide!]).asType(.float32),
                canvasHeight: canvas.height, canvasWidth: canvas.width, edges: true
            ).transposed(0, 2, 3, 1) * 2 - 1
            let mapStart = Date()
            let maps = mapInjection.maps(mosaic: video, restoration: restoration)
            MLX.eval(maps)
            sceneMaps = maps
            FileHandle.standardError.write(Data(String(
                format: "ROI Refine: maps %.2fs edge_mean=%.3f detail_mean=%.3f\n", Date().timeIntervalSince(mapStart),
                ((maps[0] + 1) / 2).mean().item(Float.self), ((maps[1] + 1) / 2).mean().item(Float.self)).utf8))
            if let dumpDirectory {
                let scene = dumpDirectory.appendingPathComponent(String(format: "scene-%03d", dumpScene))
                try FileManager.default.createDirectory(at: scene, withIntermediateDirectories: true)
                try Self.dumpFrames((maps[0] + 1) / 2, to: scene.appendingPathComponent("edge-map.rgb"))
                try Self.dumpFrames((maps[1] + 1) / 2, to: scene.appendingPathComponent("detail-map.rgb"))
            }
        }
        // Build the training-compatible reference above from the original mosaic
        // and low-passed shape guide. Only the target initialization changes:
        // use the unfiltered BasicVSR restoration so its detail is not discarded.
        if preserveRestoration, let guide = structureGuide {
            video = shape.toCanvas(
                MLXArray(guide, [frames, 3, guideSide!, guideSide!]).asType(.float32),
                canvasHeight: canvas.height, canvasWidth: canvas.width, edges: true
            ).transposed(0, 2, 3, 1) * 2 - 1
        }
        FileHandle.standardError.write(Data(
            "ROI Refine: mode=\(preserveRestoration ? "preserve-restoration" : "redraw") guide=\(reference == nil ? "off" : "on") window=\(sceneWindow) initial_sigma=\(constants.sigmas[0]) effective_steps=\(constants.sigmas.count - 1) requested_steps=\(steps ?? ROIRefineConstants.defaultSteps)\n".utf8))
        MLX.eval(video)
        if let reference { MLX.eval(reference) }

        let prepareTime = Date().timeIntervalSince(prepareStart)
        Self.logStage("prepare", since: prepareStart)

        // Experiment: LTX_ROI_REVERSE=1 draws the scene back to front, so the first (and most error-prone) window is
        // the one that holds the best-visible frames and the scene's start is drawn last, conditioned on them.
        let reverseScene = ProcessInfo.processInfo.environment["LTX_ROI_REVERSE"] == "1" && frames > Self.windowFrames
        if let log = ProcessInfo.processInfo.environment["LTX_ROI_REVERSE_LOG"] {
            let line = Data("\(Date()) scene \(frames) frames, reverse=\(reverseScene), window \(Self.windowFrames), hop \(Self.windowHop), condition \(Self.conditionFrames)\n".utf8)
            if let handle = FileHandle(forWritingAtPath: log) { handle.seekToEndOfFile(); handle.write(line); try? handle.close() }
            else { FileManager.default.createFile(atPath: log, contents: line) }
        }
        if reverseScene {
            let order = MLXArray(Array((0 ..< frames).reversed()).map { Int32($0) })
            video = MLX.take(video, order, axis: 0)
            if let current = reference { reference = MLX.take(current, order, axis: 0) }
            let planeSize = maskHeight * maskWidth
            var flipped = [Float](repeating: 0, count: canvasMasks.count)
            for frame in 0 ..< frames {
                let source = (frames - 1 - frame) * planeSize
                flipped.replaceSubrange(frame * planeSize ..< (frame + 1) * planeSize,
                                        with: canvasMasks[source ..< source + planeSize])
            }
            canvasMasks = flipped
            FileHandle.standardError.write(Data("ROI Refine: LTX_ROI_REVERSE scene drawn back to front\n".utf8))
            if let log = ProcessInfo.processInfo.environment["LTX_ROI_REVERSE_LOG"] {
                let line = Data("\(Date()) reversed scene of \(frames) frames, window \(Self.windowFrames), hop \(Self.windowHop), condition \(Self.conditionFrames)\n".utf8)
                if let handle = FileHandle(forWritingAtPath: log) { handle.seekToEndOfFile(); handle.write(line); try? handle.close() }
                else { FileManager.default.createFile(atPath: log, contents: line) }
            }
        }
        var windows = Self.windowHop > 0 && frames > Self.windowFrames
            ? try await averagedWindows(video: video, reference: reference, masks: canvasMasks,
                                        maskHeight: maskHeight, maskWidth: maskWidth, frames: frames,
                                        constants: constants, seed: seed)
            : Self.conditionFrames > 0
            ? (latentWindowStitching && frames > Self.windowFrames
                ? try await latentChainedWindows(video: video, reference: reference, masks: canvasMasks,
                                                 maskHeight: maskHeight, maskWidth: maskWidth, frames: frames,
                                                 constants: constants, tailConstants: tailConstants, seed: seed)
                : try await chainedWindows(video: video, reference: reference, masks: canvasMasks,
                                           maskHeight: maskHeight, maskWidth: maskWidth, frames: frames,
                                           constants: constants, seed: seed))
            : try await blendedWindows(video: video, reference: reference, masks: canvasMasks,
                                       maskHeight: maskHeight, maskWidth: maskWidth, frames: frames,
                                       constants: constants, seed: seed)
        if reverseScene {
            let order = MLXArray(Array((0 ..< frames).reversed()).map { Int32($0) })
            windows.frames = MLX.take(windows.frames, order, axis: 0)
        }
        if let dumpDirectory {
            let scene = dumpDirectory.appendingPathComponent(String(format: "scene-%03d", dumpScene))
            try FileManager.default.createDirectory(at: scene, withIntermediateDirectories: true)
            try Self.dumpFrames(windows.frames, to: scene.appendingPathComponent("canvas.rgb"))
            try Self.dumpJSON([
                "frames": frames, "height": canvas.height, "width": canvas.width, "aspect": aspect, "fps": fps,
                "outputSide": outputSide, "window": sceneWindow, "overlap": Self.windowOverlap,
            ], to: scene.appendingPathComponent("scene.json"))
        }
        let composeStart = Date()
        var result = shape.fromCanvas(
            windows.frames.transposed(0, 3, 1, 2), canvasHeight: canvas.height,
            canvasWidth: canvas.width, output: outputSide)
        result = MLX.clip(result, min: 0, max: 1).asType(.float16)
        MLX.eval(result)
        let output = result.asArray(Float16.self)
        Self.logStage("final compose", since: composeStart)
        windows.timing.prepare = prepareTime
        windows.timing.compose += Date().timeIntervalSince(composeStart)
        windows.timing.total = Date().timeIntervalSince(totalStart)
        lastSceneTiming = windows.timing
        return output
    }

    /// (frames, height, width, 3) in 0...1 -> raw RGB bytes.
    private static func dumpFrames(_ frames: MLXArray, to url: URL) throws {
        let bytes = MLX.clip(MLX.round(frames * 255), min: 0, max: 255).asType(.uint8)
        MLX.eval(bytes)
        try Data(bytes.asArray(UInt8.self)).write(to: url)
    }

    private static func dumpJSON(_ object: [String: Any], to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }

    /// The noise of one window drawn at latent frame `slot` of the scene, from the video's noise timeline (nil: the scene
    /// has no position, so the window draws its own noise).
    private func windowNoise(seed: UInt64, slot: Int, count: Int, plane: Int) -> ROIRefineInitialNoise? {
        guard let base = sceneNoiseBaseLatent else { return nil }
        return ROIRefineInitialNoise(array: roiTimelineNoise(seed: seed, first: base + slot, count: count, plane: plane))
    }

    /// The side of `frames` square planes of `channels` channels held in `count` values, or nil.
    static func squareSide(_ count: Int, frames: Int, channels: Int) -> Int? {
        guard frames > 0, count > 0, count % (frames * channels) == 0 else { return nil }
        let plane = count / (frames * channels)
        let side = Int(Double(plane).squareRoot().rounded())
        return side * side == plane ? side : nil
    }

    /// Returns the MLX buffer cache to the system; call between scenes, when no scene array is referenced.
    public func releaseCache() {
        Memory.clearCache()
    }

    /// Windows spread evenly with at least `windowOverlap` frames in common, each drawn on its own (seed varies per
    /// window) and linearly cross-faded. Detail is redrawn every window, which shows as a change about once a second.
    private func blendedWindows(
        video: MLXArray, reference: MLXArray?, masks: [Float], maskHeight: Int, maskWidth: Int, frames: Int,
        constants: ROIRefineConstants, seed: UInt64
    ) async throws -> ROIRefineWindowsResult {
        let operationStart = Date()
        let window = sceneWindowFrames
        let output = ROIRefineCanvas(width: video.dim(2), height: video.dim(1))
        var starts = [0]
        if frames > window {
            let count = (frames - Self.windowOverlap + window - Self.windowOverlap - 1) / (window - Self.windowOverlap)
            starts = (0 ..< count).map { Int((Double($0) * Double(frames - window) / Double(count - 1)).rounded()) }
        }
        var sum = MLXArray.zeros([frames, output.height, output.width, 3])
        var weight = MLXArray.zeros([frames, 1, 1, 1])
        var timing = ROIRefineSceneTiming()
        timing.windows = starts.count
        for (number, start) in starts.enumerated() {
            Memory.clearCache()   // the previous window's arrays are out of scope now
            let real = min(window, frames - start)
            var clip = video[start ..< start + real]
            if real < window {   // short scene: repeat the last frame, keep only the real ones
                clip = MLX.concatenated([clip, MLX.repeated(clip[(real - 1) ..< real], count: window - real, axis: 0)])
            }
            let tokenStart = Date()
            let tokens = drawnTokens(
                masks: masks, height: maskHeight, width: maskWidth, frames: start ..< start + real)
            Self.logStage("token mask", since: tokenStart)
            let result: MLXArray
            if tokens.contains(where: { $0 > 0.5 }) {
                let injectionStart = Date()
                let injected = try await injectionLatent { Self.windowClip($0, start: start, real: real, window: window) }
                Self.logStage("map injection encode", since: injectionStart)
                let refined = try await refineWindow(
                    clip: clip.transposed(3, 0, 1, 2)[.newAxis],
                    reference: reference.map { Self.windowClip($0, start: start, real: real, window: window) },
                    injection: injected,
                    tokenMask: tokens, constants: constants, seed: seed &+ UInt64(start),
                    initialNoise: windowNoise(
                        seed: seed, slot: start / 8, count: (window - 1) / 8 + 1,
                        plane: (video.dim(1) / 32) * (video.dim(2) / 32)),
                    keep: prunedFootprint(
                        masks: masks, maskHeight: maskHeight, maskWidth: maskWidth, frames: start ..< start + real,
                        windowFrames: window, label: "window \(number + 1) of \(starts.count)"))
                timing.add(refined)
                result = refined.frames[0 ..< real]
            } else {
                result = (clip[0 ..< real] + 1) / 2   // no mosaic in this window: pass the input through
            }
            if let dumpDirectory {
                let directory = dumpDirectory.appendingPathComponent(
                    String(format: "scene-%03d/window-%02d", dumpScene, number))
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                try Self.dumpFrames((clip + 1) / 2, to: directory.appendingPathComponent("clip.rgb"))
                if let reference {
                    var guide = reference[start ..< start + real]
                    if real < window {
                        guide = MLX.concatenated([
                            guide, MLX.repeated(guide[(real - 1) ..< real], count: window - real, axis: 0),
                        ])
                    }
                    try Self.dumpFrames((guide + 1) / 2, to: directory.appendingPathComponent("reference.rgb"))
                }
                try Self.dumpFrames(result, to: directory.appendingPathComponent("output.rgb"))
                try Self.dumpJSON([
                    "start": start, "real": real, "frames": window, "seed": Int(seed &+ UInt64(start)),
                    "tokens": tokens.map { Int($0) }, "drawn": tokens.contains(where: { $0 > 0.5 }),
                ], to: directory.appendingPathComponent("window.json"))
            }
            // linear cross-fade over each actual overlap; full weight elsewhere and at the scene's ends
            let before = number == 0 ? 0 : starts[number - 1] + window - start
            let after = number == starts.count - 1 ? 0 : start + window - starts[number + 1]
            let ramp = (0 ..< real).map { t -> Float in
                let rise = before > 0 ? Float(t + 1) / Float(before + 1) : 1
                let fall = after > 0 ? Float(real - t) / Float(after + 1) : 1
                return min(1, rise, fall)
            }
            let w = MLXArray(ramp, [real, 1, 1, 1])
            sum[start ..< start + real] = sum[start ..< start + real] + result * w
            weight[start ..< start + real] = weight[start ..< start + real] + w
            MLX.eval(sum, weight)
        }
        let result = sum / MLX.maximum(weight, 1e-6)
        MLX.eval(result)
        timing.compose = max(0, Date().timeIntervalSince(operationStart)
            - timing.encode - timing.denoise - timing.decode)
        return ROIRefineWindowsResult(frames: result, timing: timing)
    }

    /// Windows step by `windowFrames - conditionFrames`: each later window starts from the frames the previous one
    /// already drew, given as kept (clean) tokens, so it continues that detail instead of drawing new detail. All
    /// windows share one noise seed. The last window is aligned to the scene's end; its extra overlap cross-fades.
    private func chainedWindows(
        video: MLXArray, reference: MLXArray?, masks: [Float], maskHeight: Int, maskWidth: Int, frames: Int,
        constants: ROIRefineConstants, seed: UInt64
    ) async throws -> ROIRefineWindowsResult {
        let operationStart = Date()
        let window = sceneWindowFrames
        let output = ROIRefineCanvas(width: video.dim(2), height: video.dim(1))
        let condition = Self.conditionFrames
        let keptLatents = (condition - 1) / 8 + 1
        let step = window - condition
        var starts = [0]
        while starts.last! + window < frames { starts.append(min(starts.last! + step, frames - window)) }
        var done = MLXArray.zeros([frames, output.height, output.width, 3])
        var covered = 0
        var timing = ROIRefineSceneTiming()
        timing.windows = starts.count
        for (number, start) in starts.enumerated() {
            Memory.clearCache()   // the previous window's arrays are out of scope now
            let real = min(window, frames - start)
            var clip = video[start ..< start + real]
            let fresh = number == 0 ? 0 : condition
            if fresh > 0 {   // the previous window's frames, in the same -1...1 canvas
                clip = MLX.concatenated([done[start ..< start + fresh] * 2 - 1, clip[fresh...]])
            }
            if real < window {   // short scene: repeat the last frame, keep only the real ones
                clip = MLX.concatenated([clip, MLX.repeated(clip[(real - 1) ..< real], count: window - real, axis: 0)])
            }
            var tokens = drawnTokens(
                masks: masks, height: maskHeight, width: maskWidth, frames: start ..< start + real)
            if fresh > 0 {
                let perLatent = tokens.count / ((window - 1) / 8 + 1)
                for index in 0 ..< keptLatents * perLatent { tokens[index] = 0 }
            }
            let result: MLXArray
            if tokens.contains(where: { $0 > 0.5 }) {
                // the reference keeps the guide's own frames; only the clean context continues the previous window
                let refined = try await refineWindow(
                    clip: clip.transposed(3, 0, 1, 2)[.newAxis],
                    reference: reference.map { Self.windowClip($0, start: start, real: real, window: window) },
                    injection: try await injectionLatent { Self.windowClip($0, start: start, real: real, window: window) },
                    tokenMask: tokens, constants: constants, seed: seed,
                    initialNoise: windowNoise(
                        seed: seed, slot: start / 8, count: (window - 1) / 8 + 1,
                        plane: (video.dim(1) / 32) * (video.dim(2) / 32)),
                    keep: prunedFootprint(
                        masks: masks, maskHeight: maskHeight, maskWidth: maskWidth, frames: start ..< start + real,
                        windowFrames: window, label: "window \(number + 1) of \(starts.count)"))
                timing.add(refined)
                result = refined.frames[0 ..< real]
            } else {
                result = (clip[0 ..< real] + 1) / 2   // no mosaic in this window: pass the input through
            }
            // frames the previous window already gave beyond the condition: linear cross-fade into this window
            let blendStart = start + fresh, blend = max(0, covered - blendStart)
            if blend > 0 {
                let w = MLXArray((0 ..< blend).map { Float($0 + 1) / Float(blend + 1) }, [blend, 1, 1, 1])
                let range = blendStart ..< blendStart + blend
                done[range] = done[range] * (1 - w) + result[fresh ..< fresh + blend] * w
            }
            let from = max(covered, blendStart)
            if from < start + real { done[from ..< start + real] = result[(from - start) ..< real] }
            covered = start + real
            MLX.eval(done)
        }
        timing.compose = max(0, Date().timeIntervalSince(operationStart)
            - timing.encode - timing.denoise - timing.decode)
        return ROIRefineWindowsResult(frames: done, timing: timing)
    }

    /// Chained windows without a VAE round trip at every boundary. Starts are aligned to the VAE's 8-frame
    /// temporal stride; the first kept latent slots come directly from the preceding refined window. The complete
    /// scene is decoded once (temporally tiled by `LTXPipeline`) after all windows have been denoised.
    private func latentChainedWindows(
        video: MLXArray, reference: MLXArray?, masks: [Float], maskHeight: Int, maskWidth: Int, frames: Int,
        constants: ROIRefineConstants, tailConstants: ROIRefineConstants? = nil, seed: UInt64
    ) async throws -> ROIRefineWindowsResult {
        let operationStart = Date()
        let window = sceneWindowFrames
        let condition = Self.conditionFrames
        let keptLatents = (condition - 1) / 8 + 1
        let step = window - condition
        precondition(step.isMultiple(of: 8))

        // Both paddedFrames and every start are 8n+1 / 8n respectively, so latent slots have one unambiguous
        // global position. The repeated tail is removed after the single final decode.
        let paddedFrames = ((frames - 1 + 7) / 8) * 8 + 1
        let tail = tailConstants == nil ? nil : Self.tailWindowFrames
        let plan = Self.windowPlan(paddedFrames: paddedFrames, window: window, condition: condition, tail: tail)

        let totalLatents = (paddedFrames - 1) / 8 + 1
        let latentHeight = video.dim(1) / 32, latentWidth = video.dim(2) / 32
        let stitched = MLXArray.zeros([1, 128, totalLatents, latentHeight, latentWidth])
        let aneStream = (latentHeight == 16 && latentWidth == 16)
            ? aneDecoder.map { ROIRefineANEDecodeStream(decoder: $0, totalLatents: totalLatents) } : nil
        defer { aneStream?.cancel() }
        let temporalNoise: MLXArray?
        if let base = sceneNoiseBaseLatent {
            let plane = latentHeight * latentWidth
            temporalNoise = roiTimelineNoise(seed: seed, first: base, count: totalLatents, plane: plane)
                .reshaped([totalLatents, plane, 128])
            MLX.eval(temporalNoise!)
        } else if sceneNoiseTimeline {
            let plane = latentHeight * latentWidth
            let target = totalLatents * plane
            let correlation = ProcessInfo.processInfo.environment["LTX_ROI_TEMPORAL_NOISE_CORRELATION"]
                .flatMap(Float.init) ?? 0.85
            MLXRandom.seed(seed)
            temporalNoise = roiTemporalNoise(
                MLXRandom.normal([2 * target, 128]), frames: totalLatents,
                height: latentHeight, width: latentWidth, correlation: correlation
            )[0 ..< target].reshaped([totalLatents, plane, 128])
            MLX.eval(temporalNoise!)
        } else {
            temporalNoise = nil
        }
        var coveredLatents = 0
        var timing = ROIRefineSceneTiming()
        timing.windows = plan.count

        // Encode the source scene once. Window-by-window encoding repeats most of the causal convolution over the
        // 9-frame overlaps; a single 8n+1 encode also gives every window one consistent latent time line.
        let encodeStart = Date()
        let paddedVideo = paddedFrames == frames ? video : MLX.concatenated([
            video, MLX.repeated(video[(frames - 1) ..< frames], count: paddedFrames - frames, axis: 0),
        ])
        let sceneClip = paddedVideo.transposed(3, 0, 1, 2)[.newAxis]
        let sourceScene = try await pipeline.encodeVideoLatents(frames: vaeType.map { sceneClip.asType($0) } ?? sceneClip)
            .asType(.float32)
        MLX.eval(sourceScene)
        let referenceScene: MLXArray?
        if let reference = reference.map(Self.downscaledReference), sceneReferenceIsVideo(video: video, reference: reference) {
            referenceScene = sourceScene   // identical frames: one encode serves both
        } else if let reference = reference.map(Self.downscaledReference) {
            let padded = paddedFrames == frames ? reference : MLX.concatenated([
                reference, MLX.repeated(reference[(frames - 1) ..< frames], count: paddedFrames - frames, axis: 0),
            ])
            let clip = padded.transposed(3, 0, 1, 2)[.newAxis]
            let encoded = try await pipeline.encodeVideoLatents(frames: vaeType.map { clip.asType($0) } ?? clip)
                .asType(.float32)
            MLX.eval(encoded)
            referenceScene = encoded
        } else {
            referenceScene = nil
        }
        let fusedInjection = ROIFusedReference.injection(referenceScene)
        let injectionScene = fusedInjection != nil ? fusedInjection : try await injectionLatent { map in
            (paddedFrames == frames ? map : MLX.concatenated([
                map, MLX.repeated(map[(frames - 1) ..< frames], count: paddedFrames - frames, axis: 0),
            ])).transposed(3, 0, 1, 2)[.newAxis]
        }
        timing.encode = Date().timeIntervalSince(encodeStart)

        for (number, (start, length)) in plan.enumerated() {
            Memory.clearCache()
            let latentStart = start / 8
            let windowLatents = (length - 1) / 8 + 1
            let windowConstants = length == window ? constants : tailConstants!
            // `+ 0` materialises a writable value; kept-token replacement must not alter `sourceScene` for later
            // source windows.
            let source = sourceScene[0..., 0..., latentStart ..< latentStart + windowLatents, 0..., 0...] + 0
            if number > 0 {
                source[0..., 0..., 0 ..< keptLatents, 0..., 0...] =
                    stitched[0..., 0..., latentStart ..< latentStart + keptLatents, 0..., 0...]
            }
            MLX.eval(source)

            let real = min(length, max(1, frames - start))
            let tokenEnd = min(start + real, frames)
            var tokens = drawnTokens(
                masks: masks, height: maskHeight, width: maskWidth, frames: start ..< tokenEnd, windowFrames: length)
            if number > 0 {
                let perLatent = tokens.count / windowLatents
                for index in 0 ..< keptLatents * perLatent { tokens[index] = 0 }
            }

            let latent: MLXArray
            if tokens.contains(where: { $0 > 0.5 }) {
                let shape = VideoLatentShape.fromPixelDimensions(
                    batch: 1, channels: 128, frames: length,
                    height: video.dim(1), width: video.dim(2))
                activate(windowConstants)   // the tail window draws with its own RoPE
                let denoiseStart = Date()
                let initialNoise = temporalNoise.map {
                    ROIRefineInitialNoise(array:
                        $0[latentStart ..< latentStart + windowLatents].reshaped([
                            windowLatents * latentHeight * latentWidth, 128,
                        ]))
                }
                Self.handOver(injectionScene.map {
                    $0[0..., 0..., latentStart ..< latentStart + windowLatents, 0..., 0...]
                })
                if let referenceScene {
                    // a disconnected copy (one latent window, ~0.6 MB): the scene array stays in use by later
                    // windows, so a slice of it cannot be sent to the pipeline
                    let slice = referenceScene[0..., 0..., latentStart ..< latentStart + windowLatents, 0..., 0...]
                    let windowReference = MLXArray(slice.asArray(Float.self), slice.shape)
                    latent = try await pipeline.denoiseROI(
                        source: source, reference: windowReference,
                        tokenMask: tokens, shape: shape, constants: windowConstants, dit: dit, seed: seed,
                        initialTargetNoise: initialNoise)
                } else {
                    latent = try await pipeline.denoiseROI(
                        source: source, tokenMask: tokens, shape: shape, constants: windowConstants, dit: dit, seed: seed,
                        initialTargetNoise: initialNoise)
                }
                MLX.eval(latent)
                timing.denoise += Date().timeIntervalSince(denoiseStart)
                timing.refinedWindows += 1
            } else {
                latent = source
            }

            let overlap = max(0, min(windowLatents, coveredLatents - latentStart))
            if number == 0 {
                stitched[0..., 0..., 0 ..< windowLatents, 0..., 0...] = latent
            } else {
                let blendStart = min(overlap, keptLatents)
                if blendStart < overlap {
                    let blendCount = overlap - blendStart
                    let ramp = MLXArray((0 ..< blendCount).map {
                        Float($0 + 1) / Float(blendCount + 1)
                    }, [1, 1, blendCount, 1, 1])
                    let global = latentStart + blendStart ..< latentStart + overlap
                    let local = blendStart ..< overlap
                    stitched[0..., 0..., global, 0..., 0...] =
                        stitched[0..., 0..., global, 0..., 0...] * (1 - ramp)
                        + latent[0..., 0..., local, 0..., 0...] * ramp
                }
                if overlap < windowLatents {
                    stitched[0..., 0..., latentStart + overlap ..< latentStart + windowLatents, 0..., 0...] =
                        latent[0..., 0..., overlap ..< windowLatents, 0..., 0...]
                }
            }
            coveredLatents = max(coveredLatents, latentStart + windowLatents)
            MLX.eval(stitched)
            if let aneStream, number + 1 < plan.count {
                // Next window preserves its first keptLatents exactly. Only the
                // remaining overlap is blended/changed. Never read beyond coverage.
                let nextStart = plan[number + 1].0 / 8
                let preserved = min(keptLatents, max(0, coveredLatents - nextStart))
                let finalized = nextStart + preserved
                try await aneStream.submitReady(latent: stitched, finalized: finalized)
            }
        }

        let decodeStart = Date()
        let decoded: MLXArray
        if let aneStream {
            decoded = try await aneStream.finish(latent: stitched) { [pipeline] tail in
                await pipeline.decodeROIRemainingTile(tail)
            }.asType(.float32)[0 ..< frames]
            FileHandle.standardError.write(Data(String(format:
                "roi-refine: ANE VAE work=%.2fs wait=%.2fs (overlaps GPU DiT; work is not additive)\n",
                aneStream.workSeconds, aneStream.waitSeconds).utf8))
        } else {
            decoded = await decodeLatents(stitched)
                .asType(.float32)[0 ..< frames]
        }
        MLX.eval(decoded)
        timing.decode = Date().timeIntervalSince(decodeStart)
        timing.compose = max(0, Date().timeIntervalSince(operationStart)
            - timing.encode - timing.denoise - timing.decode)
        return ROIRefineWindowsResult(frames: decoded, timing: timing)
    }

    /// The mosaic-reference packs use the scene itself as the reference, so one scene encode can serve both. Checked on
    /// the frames (after any reference downscale), never assumed; LTX_ROI_SHARE_ENCODE=0 keeps the two encodes.
    private func sceneReferenceIsVideo(video: MLXArray, reference: MLXArray) -> Bool {
        guard mosaicReference, ProcessInfo.processInfo.environment["LTX_ROI_SHARE_ENCODE"] != "0",
              reference.shape == video.shape else { return false }
        return MLX.all(reference .== video).item(Bool.self)
    }

    /// LTX_ROI_REFERENCE_DOWNSCALE=2 (control experiment): the reference frames (frames, height, width, 3) averaged
    /// over 2x2 pixels before encoding, so the DiT gets a quarter of the reference tokens.
    private static func downscaledReference(_ frames: MLXArray) -> MLXArray {
        guard ProcessInfo.processInfo.environment["LTX_ROI_REFERENCE_DOWNSCALE"] == "2" else { return frames }
        let f = frames.dim(0), h = frames.dim(1), w = frames.dim(2), c = frames.dim(3)
        return frames.reshaped([f, h / 2, 2, w / 2, 2, c]).mean(axes: [2, 4]).asType(frames.dtype)
    }

    /// Scene latents (1, 128, latent frames, h, w) to frames (frames, height, width, 3) in 0...1, by the pack's decoder.
    private func decodeLatents(_ latent: MLXArray) async -> MLXArray {
        let input = vaeType.map { latent.asType($0) } ?? latent
        if let prunaDecoder { return prunaDecoder.frames(latent: input) }
        return await pipeline.decodeFrames(latent: input)
    }

    /// Overlapping windows stepping by `windowHop`, denoised in lockstep: after every step each latent slot that
    /// several windows draw is replaced, in all of them, by their weighted average (a linear ramp over each overlap,
    /// so each window dominates its own side and the mix is even only mid-overlap). All windows slice one scene-wide
    /// initial noise, so they start from the same texture seed where they meet. No window takes kept frames from
    /// another; a token one window draws and another keeps stays clean in the one that keeps it. The scene is
    /// encoded and decoded once.
    private func averagedWindows(
        video: MLXArray, reference: MLXArray?, masks: [Float], maskHeight: Int, maskWidth: Int, frames: Int,
        constants: ROIRefineConstants, seed: UInt64
    ) async throws -> ROIRefineWindowsResult {
        let operationStart = Date()
        let window = sceneWindowFrames
        let windowLatents = (window - 1) / 8 + 1, hopLatents = Self.windowHop / 8
        let paddedFrames = ((frames - 1 + 7) / 8) * 8 + 1
        let totalLatents = (paddedFrames - 1) / 8 + 1
        var starts = [0]   // in latent slots; the last window is aligned to the scene's end
        while starts.last! + windowLatents < totalLatents {
            starts.append(min(starts.last! + hopLatents, totalLatents - windowLatents))
        }
        let latentHeight = video.dim(1) / 32, latentWidth = video.dim(2) / 32
        let plane = latentHeight * latentWidth, target = windowLatents * plane
        var timing = ROIRefineSceneTiming()
        timing.windows = starts.count

        let encodeStart = Date()
        func encodeScene(_ frames8: MLXArray) async throws -> MLXArray {
            let padded = paddedFrames == frames ? frames8 : MLX.concatenated([
                frames8, MLX.repeated(frames8[(frames - 1) ..< frames], count: paddedFrames - frames, axis: 0),
            ])
            let clip = padded.transposed(3, 0, 1, 2)[.newAxis]
            let encoded = try await pipeline.encodeVideoLatents(frames: vaeType.map { clip.asType($0) } ?? clip)
                .asType(.float32)
            MLX.eval(encoded)
            return encoded
        }
        let sourceScene = try await encodeScene(video)
        var referenceScene: MLXArray? = nil
        if let reference {
            let scaled = Self.downscaledReference(reference)
            referenceScene = sceneReferenceIsVideo(video: video, reference: scaled)
                ? sourceScene   // identical frames: one encode serves both
                : try await encodeScene(scaled)
        }
        let fusedInjection = ROIFusedReference.injection(referenceScene)
        let injectionScene = fusedInjection != nil ? fusedInjection : try await injectionLatent { map in
            (paddedFrames == frames ? map : MLX.concatenated([
                map, MLX.repeated(map[(frames - 1) ..< frames], count: paddedFrames - frames, axis: 0),
            ])).transposed(3, 0, 1, 2)[.newAxis]
        }
        timing.encode = Date().timeIntervalSince(encodeStart)
        roiLogMemory("scene encode (averaged windows)")

        let correlation = ProcessInfo.processInfo.environment["LTX_ROI_TEMPORAL_NOISE_CORRELATION"]
            .flatMap(Float.init) ?? 0
        let independentScene: MLXArray
        if let base = sceneNoiseBaseLatent {
            let timeline = roiTimelineNoise(seed: seed, first: base, count: totalLatents, plane: plane)
            independentScene = MLX.concatenated([timeline, timeline])
        } else {
            MLXRandom.seed(seed)
            independentScene = MLXRandom.normal([2 * totalLatents * plane, 128])
        }
        // a time line already carries the correlation (roiTimelineNoise)
        let sceneNoise = roiTemporalNoise(
            independentScene, frames: totalLatents,
            height: latentHeight, width: latentWidth, correlation: sceneNoiseBaseLatent == nil ? correlation : 0
        )[0 ..< totalLatents * plane].reshaped([totalLatents, plane, 128])
        MLX.eval(sceneNoise)

        let denoiseStart = Date()
        let shape = VideoLatentShape.fromPixelDimensions(
            batch: 1, channels: 128, frames: window, height: video.dim(1), width: video.dim(2))
        activate(constants)
        var states: [ROIDenoiseWindow?] = []
        var weights: [MLXArray] = []   // (windowLatents, plane, 1): ramp x drawn (x kept)
        for (number, slot) in starts.enumerated() {
            let start = slot * 8
            let windowRange = start ..< min(start + window, frames)
            let tokens = drawnTokens(
                masks: masks, height: maskHeight, width: maskWidth, frames: windowRange, windowFrames: window)
            guard tokens.contains(where: { $0 > 0.5 }) else {
                states.append(nil)
                weights.append(MLXArray.zeros([windowLatents, plane, 1]))
                continue
            }
            let keep = prunedFootprint(
                masks: masks, maskHeight: maskHeight, maskWidth: maskWidth, frames: windowRange,
                windowFrames: window, label: "window \(number + 1) of \(starts.count)")
            let source = sourceScene[0..., 0..., slot ..< slot + windowLatents, 0..., 0...]
            let windowSource = MLXArray(source.asArray(Float.self), source.shape)
            let noise = ROIRefineInitialNoise(array: sceneNoise[slot ..< slot + windowLatents].reshaped([target, 128]))
            Self.handOver(injectionScene.map { $0[0..., 0..., slot ..< slot + windowLatents, 0..., 0...] })
            if let referenceScene {
                let slice = referenceScene[0..., 0..., slot ..< slot + windowLatents, 0..., 0...]
                let windowReference = MLXArray(slice.asArray(Float.self), slice.shape)
                states.append(try await pipeline.prepareROIDenoise(
                    source: windowSource, reference: windowReference, tokenMask: tokens, shape: shape,
                    constants: constants, seed: seed, initialTargetNoise: noise, allowPruning: false, keep: keep))
            } else {
                states.append(try await pipeline.prepareROIDenoise(
                    source: windowSource, tokenMask: tokens, shape: shape,
                    constants: constants, seed: seed, initialTargetNoise: noise, allowPruning: false, keep: keep))
            }
            let before = number == 0 ? 0 : starts[number - 1] + windowLatents - slot
            let after = number == starts.count - 1 ? 0 : slot + windowLatents - starts[number + 1]
            let ramp = (0 ..< windowLatents).map { j -> Float in
                min(1, before > 0 ? Float(j + 1) / Float(before + 1) : 1,
                    after > 0 ? Float(windowLatents - j) / Float(after + 1) : 1)
            }
            let drawn = keep.map { keep in zip(tokens, keep).map { $0 > 0.5 && $1 ? Float(1) : 0 } } ?? tokens
            weights.append(MLXArray(ramp, [windowLatents, 1, 1])
                * (MLXArray(drawn, [windowLatents, plane, 1]) .> 0.5).asType(.float32))
            timing.refinedWindows += 1
        }

        // a window's target tokens (target, 128), its pruned ones back among the source tokens it left out
        func targetTokens(_ state: ROIDenoiseWindow) -> MLXArray {
            guard let subset = state.subset else { return state.latent[0 ..< target] }
            let kept = state.targetRows ?? subset.count / 2
            var full = state.sourceTokens
            full[MLXArray(Array(subset[0 ..< kept]))] = state.latent[0 ..< kept]
            return full
        }

        // the weighted average of every drawn slot over the windows that draw it (zero weight where none does)
        func average() -> (sum: MLXArray, weight: MLXArray) {
            var sum = MLXArray.zeros([totalLatents, plane, 128])
            var weight = MLXArray.zeros([totalLatents, plane, 1])
            for (number, slot) in starts.enumerated() {
                guard let state = states[number] else { continue }
                let range = slot ..< slot + windowLatents
                let w = weights[number]
                sum[range] = sum[range] + targetTokens(state).reshaped([windowLatents, plane, 128]) * w
                weight[range] = weight[range] + w
            }
            return (sum / MLX.maximum(weight, 1e-6), weight)
        }
        var mean = (sum: MLXArray.zeros([totalLatents, plane, 128]), weight: MLXArray.zeros([totalLatents, plane, 1]))
        for step in 0 ..< (constants.sigmas.count - 1) {
            for number in states.indices {
                guard let state = states[number] else { continue }
                states[number] = try await pipeline.roiDenoiseStep(state, step: step, constants: constants, dit: dit)
            }
            mean = average()
            MLX.eval(mean.sum, mean.weight)
            for (number, slot) in starts.enumerated() {
                guard var state = states[number] else { continue }
                let own = targetTokens(state).reshaped([windowLatents, plane, 128])
                let shared = MLX.where(weights[number] .> 0, mean.sum[slot ..< slot + windowLatents], own)
                    .reshaped([target, 128])
                if let subset = state.subset {
                    let kept = state.targetRows ?? subset.count / 2
                    state.latent = MLX.concatenated(
                        [shared[MLXArray(Array(subset[0 ..< kept]))], state.latent[kept...]], axis: 0)
                } else {
                    state.latent = MLX.concatenated([shared, state.latent[target...]], axis: 0)
                }
                MLX.eval(state.latent)
                states[number] = state
            }
        }
        timing.denoise = Date().timeIntervalSince(denoiseStart)
        roiLogMemory("denoise (averaged windows)")

        // drawn slots take the average; the rest keep the source scene
        let sceneShape = VideoLatentShape.fromPixelDimensions(
            batch: 1, channels: 128, frames: paddedFrames, height: video.dim(1), width: video.dim(2))
        let sourceTokens = patchify(sourceScene).asType(.float32)[0].reshaped([totalLatents, plane, 128])
        let stitchedTokens = MLX.where(mean.weight .> 0, mean.sum, sourceTokens)
        let stitched = unpatchify(stitchedTokens.reshaped([1, totalLatents * plane, 128]), shape: sceneShape)
        MLX.eval(stitched)

        let decodeStart = Date()
        let decoded = await decodeLatents(stitched)
            .asType(.float32)[0 ..< frames]
        MLX.eval(decoded)
        timing.decode = Date().timeIntervalSince(decodeStart)
        roiLogMemory("scene decode (averaged windows)")
        timing.compose = max(0, Date().timeIntervalSince(operationStart)
            - timing.encode - timing.denoise - timing.decode)
        return ROIRefineWindowsResult(frames: decoded, timing: timing)
    }

    /// Windows (start, frames) over a scene of `paddedFrames` (8n + 1): long windows stepping by
    /// `window - condition`, the last aligned to the scene's end. With a `tail` length, frames left after a long
    /// window that fit in a tail window together with the `condition` kept frames get that short window instead of
    /// another full long one (which would redraw most of the previous window for a few new frames).
    static func windowPlan(paddedFrames: Int, window: Int, condition: Int, tail: Int?) -> [(start: Int, frames: Int)] {
        var plan = [(start: 0, frames: window)]
        while plan.last!.start + plan.last!.frames < paddedFrames {
            let end = plan.last!.start + plan.last!.frames
            if let tail, tail < window, paddedFrames - end + condition <= tail {
                plan.append((paddedFrames - tail, tail))
                break
            }
            plan.append((min(plan.last!.start + window - condition, paddedFrames - window), window))
        }
        return plan
    }

    /// `tokenMask`, or for a composite-reference pack every token once the window has any mosaic.
    private func drawnTokens(
        masks: [Float], height: Int, width: Int, frames: Range<Int>, windowFrames: Int? = nil
    ) -> [Float] {
        let tokens = Self.tokenMask(masks: masks, height: height, width: width, frames: frames,
                                    windowFrames: windowFrames ?? sceneWindowFrames)
        return (compositeReference || mosaicReference) && !preserveRestorationActive && tokens.contains(where: { $0 > 0.5 })
            ? [Float](repeating: 1, count: tokens.count) : tokens
    }

    /// Per frame, where a composite reference shows the guide: the mosaic of the 33 frames centred on it (the v5
    /// training clip's union) grown 16 px in these half-size masks (32 px at the canvas, the v5 held-out samples).
    static func guideRegion(masks: [Float], height: Int, width: Int, frames: Int) -> [Float] {
        let plane = height * width, reach = 16, grow = 16
        // per-pixel running count of mosaic frames, so each frame's 33-frame union is one subtraction
        var counts = [Int32](repeating: 0, count: (frames + 1) * plane)
        for frame in 0 ..< frames {
            for p in 0 ..< plane {
                counts[(frame + 1) * plane + p] = counts[frame * plane + p] + (masks[frame * plane + p] > 0.5 ? 1 : 0)
            }
        }
        var region = [Float](repeating: 0, count: frames * plane)
        var union = [Int32](repeating: 0, count: plane), rows = [Int32](repeating: 0, count: plane)
        for frame in 0 ..< frames {
            let low = max(0, frame - reach), high = min(frames, frame + reach + 1)
            for p in 0 ..< plane { union[p] = counts[high * plane + p] - counts[low * plane + p] > 0 ? 1 : 0 }
            // square dilation by `grow`, separable, each pass a running sum along the line
            for y in 0 ..< height {
                var sum: Int32 = 0
                for x in 0 ..< min(width, grow) { sum += union[y * width + x] }
                for x in 0 ..< width {
                    if x + grow < width { sum += union[y * width + x + grow] }
                    if x - grow - 1 >= 0 { sum -= union[y * width + x - grow - 1] }
                    rows[y * width + x] = sum
                }
            }
            for x in 0 ..< width {
                var sum: Int32 = 0
                for y in 0 ..< min(height, grow) { sum += rows[y * width + x] }
                for y in 0 ..< height {
                    if y + grow < height { sum += rows[(y + grow) * width + x] }
                    if y - grow - 1 >= 0 { sum -= rows[(y - grow - 1) * width + x] }
                    region[frame * plane + y * width + x] = sum > 0 ? 1 : 0
                }
            }
        }
        return region
    }

    /// The trainer's mask condition on the window: union of the mosaic over its frames, grown `maskGrowPixels` (by default 64 px at
    /// the canvas, 32 px in these half-size masks), a token is generated unless more than half of it lies outside.
    static func tokenMask(
        masks: [Float], height: Int, width: Int, frames: Range<Int>, windowFrames: Int = ROIRefineSession.windowFrames
    ) -> [Float] {
        let plane = height * width, grow = maskGrowPixels / 2, cell = 16
        let gridHeight = height / cell, gridWidth = width / cell
        var union = [Bool](repeating: false, count: plane)
        for frame in frames {
            let base = frame * plane
            for p in 0 ..< plane where masks[base + p] > 0.5 { union[p] = true }
        }
        func dilate(_ input: [Bool], horizontal: Bool) -> [Bool] {
            var output = [Bool](repeating: false, count: plane)
            for y in 0 ..< height {
                for x in 0 ..< width where input[y * width + x] {
                    for d in -grow ... grow {
                        let (yy, xx) = horizontal ? (y, x + d) : (y + d, x)
                        if yy >= 0, yy < height, xx >= 0, xx < width { output[yy * width + xx] = true }
                    }
                }
            }
            return output
        }
        let grown = dilate(dilate(union, horizontal: true), horizontal: false)
        var draw = [Float](repeating: 0, count: gridHeight * gridWidth)
        for gy in 0 ..< gridHeight {
            for gx in 0 ..< gridWidth {
                var inside = 0
                for y in gy * cell ..< (gy + 1) * cell {
                    for x in gx * cell ..< (gx + 1) * cell where grown[y * width + x] { inside += 1 }
                }
                draw[gy * gridWidth + gx] = inside * 2 >= cell * cell ? 1 : 0
            }
        }
        let latentFrames = (windowFrames - 1) / 8 + 1
        return (0 ..< latentFrames).flatMap { _ in draw }
    }

    /// LTX_ROI_PRUNE_MARGIN=k (MXFP8 only): the target tokens a window's DiT sees, those within k latent cells of the
    /// window's mosaic condition (its mosaic grown `maskGrowPixels`), the same cells in every latent frame; their
    /// reference tokens go with them. A redrawing pack still draws every token it sees; the ones left out keep the
    /// source, beyond the reach of the paste. Nil (every token) when off or when the footprint is the whole plane.
    private func prunedFootprint(
        masks: [Float], maskHeight: Int, maskWidth: Int, frames: Range<Int>, windowFrames: Int, label: String
    ) -> [Bool]? {
        guard dit.usesNativeMXFP8,
            let margin = ProcessInfo.processInfo.environment["LTX_ROI_PRUNE_MARGIN"].flatMap(Int.init), margin >= 0
        else { return nil }
        let height = maskHeight / 16, width = maskWidth / 16, plane = height * width
        let latentFrames = (windowFrames - 1) / 8 + 1
        var keep: [Bool]
        if ProcessInfo.processInfo.environment["LTX_ROI_PRUNE_TIGHT"] == "1" {
            // per latent frame: the cells its own frames' mosaic touches (latent 0 = frame 0, latent i = frames
            // 8i-7 ... 8i), not grown, then grown `margin` cells; padded frames repeat the last real one
            let maskPlane = maskHeight * maskWidth
            // The decoder mixes neighbouring latent frames and the paste's mask is steadied over time, so each latent
            // frame also takes its neighbours' frames (LTX_ROI_PRUNE_REACH latent frames each way, default 1):
            // without them the source mosaic showed through as vertical streaks at the paste's edge.
            let reach = ProcessInfo.processInfo.environment["LTX_ROI_PRUNE_REACH"].flatMap(Int.init) ?? 1
            keep = (0 ..< latentFrames).flatMap { latent -> [Bool] in
                let first = max(0, 8 * (latent - reach) - 7), last = 8 * (latent + reach)
                var touched = [Float](repeating: 0, count: plane)
                for offset in first ... min(last, max(first, frames.count - 1)) {
                    let frame = frames.lowerBound + min(offset, frames.count - 1)
                    let base = frame * maskPlane
                    for y in 0 ..< maskHeight {
                        for x in 0 ..< maskWidth where masks[base + y * maskWidth + x] > 0.5 {
                            touched[(y / 16) * width + x / 16] = 1
                        }
                    }
                }
                return Self.grownCells(touched, height: height, width: width, margin: margin)
            }
        } else {
            let mosaic = Self.tokenMask(
                masks: masks, height: maskHeight, width: maskWidth, frames: frames, windowFrames: windowFrames)
            let footprint = Self.grownCells(Array(mosaic[0 ..< plane]), height: height, width: width, margin: margin)
            keep = (0 ..< latentFrames).flatMap { _ in footprint }
        }
        // the MXFP8 projections take row counts in multiples of 32: round up with the cells next to the footprint
        var kept = keep.filter { $0 }.count
        let wanted = min(keep.count, (kept + 31) / 32 * 32)
        while kept < wanted {
            var ring: [Int] = []
            for index in keep.indices where !keep[index] {
                let cell = index % plane, y = cell / width, x = cell % width
                let touches = (y > 0 && keep[index - width]) || (y + 1 < height && keep[index + width])
                    || (x > 0 && keep[index - 1]) || (x + 1 < width && keep[index + 1])
                if touches { ring.append(index) }
            }
            if ring.isEmpty { ring = keep.indices.filter { !keep[$0] } }
            for index in ring.prefix(wanted - kept) { keep[index] = true }
            kept = keep.filter { $0 }.count
        }
        FileHandle.standardError.write(Data(
            "ROI Refine: \(label) keeps \(kept) of \(keep.count) target tokens (prune margin \(margin))\n".utf8))
        return kept < keep.count ? keep : nil
    }

    /// The cells of a `height` x `width` latent plane within `margin` cells (square reach) of a set cell of `cells`.
    static func grownCells(_ cells: [Float], height: Int, width: Int, margin: Int) -> [Bool] {
        var grown = [Bool](repeating: false, count: height * width)
        for y in 0 ..< height {
            for x in 0 ..< width where cells[y * width + x] > 0.5 {
                for yy in max(0, y - margin) ... min(height - 1, y + margin) {
                    for xx in max(0, x - margin) ... min(width - 1, x + margin) { grown[yy * width + xx] = true }
                }
            }
        }
        return grown
    }

    /// A window of a (frames, height, width, 3) scene as (1, 3, 33, height, width), the last frame repeated past
    /// the scene's end.
    private static func windowClip(_ scene: MLXArray, start: Int, real: Int, window: Int) -> MLXArray {
        var clip = scene[start ..< start + real]
        if real < window {
            clip = MLX.concatenated([clip, MLX.repeated(clip[(real - 1) ..< real], count: window - real, axis: 0)])
        }
        return clip.transposed(3, 0, 1, 2)[.newAxis]
    }

    /// One 33-frame window: clip (1, 3, 33, side, side) in -1...1 -> frames (33, side, side, 3) in 0...1.
    /// `reference` (same layout): the appended reference when it differs from the clip (the structure guide).
    private func refineWindow(
        clip: MLXArray, reference: MLXArray? = nil, injection: MLXArray? = nil, tokenMask: [Float],
        constants: ROIRefineConstants, seed: UInt64, initialNoise: ROIRefineInitialNoise? = nil, keep: [Bool]? = nil
    ) async throws -> ROIRefineWindowResult {
        let shape = VideoLatentShape.fromPixelDimensions(
            batch: 1, channels: 128, frames: clip.dim(2), height: clip.dim(3), width: clip.dim(4))
        // Debug: the first LTX_ROI_PARITY_WINDOWS (default 1) windows write every stage under LTX_ROI_PARITY_DIR
        let parity = parityDirectory.flatMap { directory -> URL? in
            guard parityWindowsLeft > 0 else { return nil }
            parityWindowsLeft -= 1
            parityWindowNumber += 1
            return directory.appendingPathComponent(String(format: "window-%02d", parityWindowNumber))
        }
        ROIParityTrace.directory = parity
        defer { ROIParityTrace.directory = nil }
        if let parity {
            var inputs: [String: MLXArray] = ["clip": clip.asType(.float16), "token_mask": MLXArray(tokenMask),
                                              "context": constants["context"]]
            if let reference { inputs["reference"] = reference.asType(.float16) }
            if let negative = constants.arrays["context_negative"] { inputs["context_negative"] = negative }
            ROIParityTrace.save("inputs", inputs)
            let guidance = ROIRefineGuidance.current
            try JSONSerialization.data(withJSONObject: [
                "seed": Int(seed), "sigmas": constants.sigmas.map(Double.init), "cfg": Double(guidance.cfg),
                "stg": Double(guidance.stg), "rescale": Double(guidance.rescale), "constants": constants.path,
                "frames": clip.dim(2), "height": clip.dim(3), "width": clip.dim(4),
                "compositeReference": compositeReference,
                "mosaicReference": mosaicReference,
            ], options: [.sortedKeys]).write(to: parity.appendingPathComponent("meta.json"))
        }
        let source: MLXArray
        let encodeStart = Date()
        if ProcessInfo.processInfo.environment["LTX_ROI_MEMORY_LOG"] == "1" { GPU.resetPeakMemory() }
        source = try await pipeline.encodeVideoLatents(frames: vaeType.map { clip.asType($0) } ?? clip)
            .asType(.float32)
        MLX.eval(source)
        roiLogMemory("encode")
        var referenceLatent: MLXArray? = nil
        if var reference {
            if ProcessInfo.processInfo.environment["LTX_ROI_REFERENCE_DOWNSCALE"] == "2" {   // (1, 3, F, H, W)
                let f = reference.dim(2), h = reference.dim(3), w = reference.dim(4)
                reference = reference.reshaped([1, 3, f, h / 2, 2, w / 2, 2]).mean(axes: [4, 6]).asType(reference.dtype)
            }
            // The mosaic-reference packs use the clip itself as the reference: one encode serves both. Checked on the
            // frames, not assumed: chained windows replace clip frames with kept ones.
            let identical = mosaicReference && reference.shape == clip.shape
                && MLX.all(reference .== clip).item(Bool.self)
            Self.logStage("encode source", since: encodeStart)
            if identical && ProcessInfo.processInfo.environment["LTX_ROI_SHARE_ENCODE"] != "0" {
                referenceLatent = source
            } else {
                referenceLatent = try await pipeline.encodeVideoLatents(
                    frames: vaeType.map { reference.asType($0) } ?? reference).asType(.float32)
                MLX.eval(referenceLatent!)
            }
        }
        let encode = Date().timeIntervalSince(encodeStart)
        Self.logStage("encode total", since: encodeStart)
        var encoded = ["source": source]
        if let referenceLatent { encoded["reference"] = referenceLatent }
        ROIParityTrace.save("encode", encoded)

        let latent: MLXArray
        let denoiseStart = Date()
        do {   // the encoded source is released before the decode
            Self.handOver(injection)
            latent = try await pipeline.denoiseROI(
                source: source, reference: referenceLatent, tokenMask: tokenMask, shape: shape,
                constants: constants, dit: dit, seed: seed, initialTargetNoise: initialNoise, keep: keep)
            MLX.eval(latent)
        }
        let denoise = Date().timeIntervalSince(denoiseStart)
        let decodeStart = Date()
        let frames = await decodeLatents(latent)
            .asType(.float32)
        MLX.eval(frames)
        let decode = Date().timeIntervalSince(decodeStart)
        Self.logStage("decode", since: decodeStart)
        ROIParityTrace.save("final", ["latent": latent, "frames": frames.asType(.float16)])
        // No Memory.clearCache() here: source/latent/frames would still be referenced, so nothing would be
        // released. The window loops clear the cache at the start of the next window, once this one's arrays
        // are gone.
        return ROIRefineWindowResult(frames: frames, encode: encode, denoise: denoise, decode: decode)
    }
}

/// Where a crop of true shape `aspect` (width / height) sits in a square canvas, as separable resampling
/// matrices: square crop -> canvas (true shape, centered) and canvas -> square crop of any side.
struct AspectCanvas {
    let aspect: Double

    init(aspect: Double) {
        self.aspect = aspect.isFinite && aspect > 0 && abs(aspect - 1) > 0.02 ? aspect : 1
    }

    /// The largest rectangle with the source aspect that fits in the canvas. Each tuple is (length, offset).
    private func content(height: Int, width: Int) -> (rows: (Int, Int), columns: (Int, Int)) {
        let canvasAspect = Double(width) / Double(height)
        if aspect >= canvasAspect {
            let rows = max(8, min(height, Int((Double(width) / aspect).rounded())))
            return ((rows, (height - rows) / 2), (width, 0))
        }
        let columns = max(8, min(width, Int((Double(height) * aspect).rounded())))
        return ((height, 0), (columns, (width - columns) / 2))
    }

    /// (frames, ..., n, n) -> (frames, ..., height, width). Outside the content the edge rows / columns repeat
    /// (`edges`) or are zero.
    func toCanvas(_ x: MLXArray, canvasHeight: Int, canvasWidth: Int, edges: Bool) -> MLXArray {
        let n = x.dim(-1), span = content(height: canvasHeight, width: canvasWidth)
        let rows = Self.resample(from: n, into: canvasHeight, span: span.rows, edges: edges)
        let columns = Self.resample(from: n, into: canvasWidth, span: span.columns, edges: edges)
        return MLX.matmul(MLX.matmul(rows, x), columns.transposed())
    }

    /// Rectangular canvas -> square crop.
    func fromCanvas(_ x: MLXArray, canvasHeight: Int, canvasWidth: Int, output: Int) -> MLXArray {
        fromCanvas(
            x, canvasHeight: canvasHeight, canvasWidth: canvasWidth,
            outputHeight: output, outputWidth: output)
    }

    /// Rectangular canvas -> requested output dimensions.
    func fromCanvas(
        _ x: MLXArray, canvasHeight: Int, canvasWidth: Int, outputHeight: Int, outputWidth: Int
    ) -> MLXArray {
        let span = content(height: canvasHeight, width: canvasWidth)
        let rows = Self.crop(canvasHeight, span: span.rows, output: outputHeight)
        let columns = Self.crop(canvasWidth, span: span.columns, output: outputWidth)
        return MLX.matmul(MLX.matmul(rows, x), columns.transposed())
    }

    /// (side, n): canvas positions span.1 ..< span.1 + span.0 show the whole input of n samples.
    private static func resample(from n: Int, into side: Int, span: (Int, Int), edges: Bool) -> MLXArray {
        let (length, offset) = span
        var weights = [Float](repeating: 0, count: side * n)
        for o in 0 ..< side {
            let inside = o - offset
            if !edges, inside < 0 || inside >= length { continue }
            let c = min(max(inside, 0), length - 1)
            let row = filter(at: (Double(c) + 0.5) * Double(n) / Double(length) - 0.5,
                             scale: Double(n) / Double(length), count: n)
            for (i, w) in row { weights[o * n + i] = w }
        }
        return MLXArray(weights, [side, n])
    }

    /// (output, side): output position o reads the content back at its full width.
    private static func crop(_ side: Int, span: (Int, Int), output: Int) -> MLXArray {
        let (length, offset) = span
        var weights = [Float](repeating: 0, count: output * side)
        for o in 0 ..< output {
            let row = filter(at: Double(offset) + (Double(o) + 0.5) * Double(length) / Double(output) - 0.5,
                             scale: Double(length) / Double(output), count: side, lower: offset,
                             upper: offset + length - 1)
            for (i, w) in row { weights[o * side + i] = w }
        }
        return MLXArray(weights, [output, side])
    }

    /// Triangle filter around `center`, widened when shrinking (`scale` > 1); taps clamp to lower...upper.
    private static func filter(at center: Double, scale: Double, count: Int, lower: Int = 0, upper: Int? = nil)
        -> [(Int, Float)]
    {
        let upper = upper ?? count - 1
        let support = max(1, scale)
        var taps: [Int: Double] = [:]
        var total = 0.0
        for i in Int((center - support).rounded(.down)) ... Int((center + support).rounded(.up)) {
            let w = max(0, 1 - abs(Double(i) - center) / support)
            guard w > 0 else { continue }
            taps[min(max(i, lower), upper), default: 0] += w
            total += w
        }
        return taps.map { ($0.key, Float($0.value / total)) }
    }
}

/// The structure-only guide of mioh_sulphur_distil_structure_only_guide_v4: the BasicVSR++ restoration area-reduced
/// to one sample per 8 canvas pixels (512 -> 64), blurred (OpenCV GaussianBlur, sigma 0.65, 5 taps, reflect-101)
/// and brought back with OpenCV's bicubic (a = -0.75, replicated border). At 512 the Nyquist period is 16 px, so it
/// carries silhouette, orientation, occlusion and broad shading but none of the fine detail the LoRA must draw.
/// All three steps are linear and separable, so each axis is one (side, side) matrix.
enum ROIStructureGuide {
    static let cell = 8
    static let sigma = 0.65

    /// (frames, channels, height, width) -> the same shape, low-passed per axis.
    static func apply(_ x: MLXArray) -> MLXArray {
        let rows = MLXArray(matrix(side: x.dim(-2)), [x.dim(-2), x.dim(-2)])
        let columns = MLXArray(matrix(side: x.dim(-1)), [x.dim(-1), x.dim(-1)])
        return MLX.matmul(MLX.matmul(rows, x), columns.transposed())
    }

    /// Row-major (side, side): upsample . blur . reduce, for a side divisible by `cell`.
    static func matrix(side: Int) -> [Float] {
        precondition(side % cell == 0, "structure guide side \(side) is not a multiple of \(cell)")
        let grid = side / cell
        var reduce = [Double](repeating: 0, count: grid * side)       // (grid, side): INTER_AREA, integer factor
        for g in 0 ..< grid {
            for i in g * cell ..< (g + 1) * cell { reduce[g * side + i] = 1 / Double(cell) }
        }
        let radius = 2
        let taps = (-radius ... radius).map { exp(-Double($0 * $0) / (2 * sigma * sigma)) }
        let tapSum = taps.reduce(0, +)
        var blur = [Double](repeating: 0, count: grid * grid)         // (grid, grid)
        for g in 0 ..< grid {
            for (k, d) in (-radius ... radius).enumerated() {
                blur[g * grid + reflect101(g + d, count: grid)] += taps[k] / tapSum
            }
        }
        var upsample = [Double](repeating: 0, count: side * grid)     // (side, grid): INTER_CUBIC
        for o in 0 ..< side {
            let position = (Double(o) + 0.5) / Double(cell) - 0.5
            let base = Int(position.rounded(.down)), t = position - Double(base)
            for k in -1 ... 2 {
                upsample[o * grid + min(max(base + k, 0), grid - 1)] += cubic(Double(k) - t)
            }
        }
        let blurred = multiply(blur, reduce, rows: grid, inner: grid, columns: side)
        return multiply(upsample, blurred, rows: side, inner: grid, columns: side).map(Float.init)
    }

    private static func reflect101(_ i: Int, count: Int) -> Int {
        guard count > 1 else { return 0 }
        var i = i
        while i < 0 || i >= count { i = i < 0 ? -i : 2 * (count - 1) - i }
        return i
    }

    /// Keys' cubic convolution kernel with OpenCV's a = -0.75.
    private static func cubic(_ x: Double) -> Double {
        let a = -0.75, x = abs(x)
        if x <= 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a }
        return 0
    }

    private static func multiply(_ a: [Double], _ b: [Double], rows: Int, inner: Int, columns: Int) -> [Double] {
        var out = [Double](repeating: 0, count: rows * columns)
        for r in 0 ..< rows {
            for k in 0 ..< inner where a[r * inner + k] != 0 {
                let w = a[r * inner + k]
                for c in 0 ..< columns { out[r * columns + c] += w * b[k * columns + c] }
            }
        }
        return out
    }
}

/// Opt-in (LTX_ROI_MEMORY_LOG=1): the GPU memory MLX held at a stage of a scene, to find what limits the scene length.
func roiLogMemory(_ stage: String) {
    guard ProcessInfo.processInfo.environment["LTX_ROI_MEMORY_LOG"] == "1" else { return }
    let gib = { (bytes: Int) in Double(bytes) / 1_073_741_824 }
    FileHandle.standardError.write(Data(String(
        format: "ROI Refine: memory after %@: peak %.1f GiB, active %.1f GiB, cache %.1f GiB\n", stage,
        gib(Memory.peakMemory), gib(Memory.activeMemory), gib(Memory.cacheMemory)).utf8))
}
