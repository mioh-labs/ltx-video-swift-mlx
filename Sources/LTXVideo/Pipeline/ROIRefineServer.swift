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
    let frames: MLXArray
    var timing: ROIRefineSceneTiming
}

@available(macOS 27.0, *)
public final class ROIRefineSession: @unchecked Sendable {
    public static let windowFrames = 33
    /// Minimum overlap between neighbouring windows; the windows are then spread evenly over the scene.
    public static let windowOverlap = 4
    /// Frames a window takes over from the previous one as kept tokens (1 = one latent frame, 9 = two). 0 = the
    /// older independent windows with a cross-fade. LTX_ROI_CONDITION_FRAMES overrides it.
    public static let conditionFrames: Int = {
        let value = ProcessInfo.processInfo.environment["LTX_ROI_CONDITION_FRAMES"].flatMap(Int.init) ?? 9
        return value <= 0 ? 0 : min(max(1, (value - 1) / 8 * 8 + 1), 17)
    }()
    static let inputSide = 256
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
    /// Experimental Draw Things-style consolidation: keep the chained scene in latent space and decode once.
    /// It is opt-in until the visual A/B has cleared the different VAE boundary behaviour.
    private let latentWindowStitching: Bool
    /// VAE compute type (nil: float32).
    private let vaeType: DType?
    public private(set) var lastSceneTiming = ROIRefineSceneTiming()

    public init(pack: URL) async throws {
        self.pack = pack
        Memory.cacheLimit = 2 << 30
        var memory = MemoryOptimizationConfig.light
        memory.vaeTemporalTileSize = 8
        memory.vaeTemporalTileOverlap = 1
        pipeline = LTXPipeline(model: .distilled, memoryOptimization: memory)
        // Fast defaults (2026-10-24, a 180-frame scene 134 s -> about 85-105 s at 512 with the same look):
        // - windows chained in latent space and the scene decoded once (no VAE round trip of the kept frames);
        // - the VAE in bfloat16 (its weights are bf16; a float32 input made every convolution float32).
        // LTX_ROI_LATENT_WINDOW_STITCH=0 and LTX_ROI_VAE_DTYPE=fp32 restore the former behaviour.
        let environment = ProcessInfo.processInfo.environment
        latentWindowStitching = environment["LTX_ROI_LATENT_WINDOW_STITCH"] != "0"
        vaeType = switch environment["LTX_ROI_VAE_DTYPE"] {
        case "fp32": nil
        case "fp16": .float16
        default: .bfloat16
        }
        try await pipeline.loadVideoVAEOnly(path: pack.appendingPathComponent("vae.safetensors").path)
        let requestedBlocks = ProcessInfo.processInfo.environment["LTX_ROI_BLOCKS_DIRECTORY"] ?? "blocks"
        guard requestedBlocks == URL(fileURLWithPath: requestedBlocks).lastPathComponent else {
            throw LTXError.invalidConfiguration("LTX_ROI_BLOCKS_DIRECTORY must be one directory name")
        }
        dit = try await CoreAIDiTGroups(directory: pack.appendingPathComponent(requestedBlocks))
        let forced = ProcessInfo.processInfo.environment["LTX_ROI_WINDOW_SIDE"].flatMap(Int.init)
        forcedSquareWindow = forced != nil
        // No 256 window: Core AI keeps a specialisation per token count and re-specialises (10-15 s per call)
        // once a session cycles through more than about four window shapes, so small crops share the 384 window.
        windowSides = forced.map { [$0] } ?? ([384, 512, 768, 1024].filter {
            $0 == 512 || FileManager.default.fileExists(atPath: pack.appendingPathComponent("constants/size-\($0)").path)
        })
        rectangularCanvases = [
            ROIRefineCanvas(width: 512, height: 256),
            ROIRefineCanvas(width: 256, height: 512),
        ].filter { canvas in
            FileManager.default.fileExists(
                atPath: pack.appendingPathComponent("constants/\(canvas.directoryName!)").path)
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
    private func constants(fps: Double, canvas: ROIRefineCanvas) throws -> ROIRefineConstants {
        let directory = canvas.directoryName.map { pack.appendingPathComponent("constants/\($0)") }
            ?? pack.appendingPathComponent("constants")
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
        let value = try constants[key] ?? ROIRefineConstants(path: key)
        constants[key] = value
        if activeConstants != key {
            dit.setConstants(context: value["context"], cosine: value["rope_cosine"], sine: value["rope_sine"])
            activeConstants = key
        }
        return value
    }

    /// `restored`: frames x 3 x 256 x 256 planar RGB in 0...1. `masks`: frames x 256 x 256 (mosaic area > 0.5).
    /// Returns frames x 3 x outputSide x outputSide planar RGB in 0...1.
    /// `aspect` is the true width / height of what the square crop shows (mioh scales a scene's crop width and
    /// height to 256 separately). The model is given the crop at its true shape, centered in the 512 square with
    /// the edges repeated, and its output is stretched back to the square. `cropSide` is the crop's longer side in
    /// source pixels; it picks the window side (`windowSide`). The result is `outputSide` square (512 or 1024).
    public func refineScene(
        restored: [Float16], masks: [Float], frames: Int, fps: Double, aspect: Double = 1, cropSide: Int = 512,
        outputSide: Int = 512, maximumWindowSide: Int = 512, seed: UInt64 = 42,
        steps: Int? = nil
    ) async throws -> [Float16] {
        let totalStart = Date()
        let prepareStart = totalStart
        let side = Self.inputSide, plane = side * side
        guard frames > 0, restored.count == frames * 3 * plane, masks.count == frames * plane else {
            throw LTXError.invalidConfiguration("scene input sizes do not match \(frames) frames")
        }
        let canvas = windowCanvas(cropSide: cropSide, aspect: aspect, maximumSide: maximumWindowSide)
        let constants = try constants(fps: fps, canvas: canvas).scheduled(steps: steps)
        // (frames, 3, 256, 256) -> (frames, canvas height, canvas width, 3) in -1...1; masks at half
        // the canvas (token = 16 px)
        let small = MLXArray(restored, [frames, 3, side, side]).asType(.float32)
        let shape = AspectCanvas(aspect: aspect)
        let video = shape.toCanvas(
            small, canvasHeight: canvas.height, canvasWidth: canvas.width, edges: true
        ).transposed(0, 2, 3, 1) * 2 - 1
        let maskHeight = canvas.height / 2, maskWidth = canvas.width / 2
        let canvasMasks = shape.toCanvas(
            MLXArray(masks, [frames, side, side]), canvasHeight: maskHeight, canvasWidth: maskWidth, edges: false)
            .asArray(Float.self)
        MLX.eval(video)

        let prepareTime = Date().timeIntervalSince(prepareStart)

        var windows = Self.conditionFrames > 0
            ? (latentWindowStitching && frames > Self.windowFrames
                ? try await latentChainedWindows(video: video, masks: canvasMasks, maskHeight: maskHeight,
                                                 maskWidth: maskWidth, frames: frames,
                                                 constants: constants, seed: seed)
                : try await chainedWindows(video: video, masks: canvasMasks, maskHeight: maskHeight,
                                           maskWidth: maskWidth, frames: frames,
                                           constants: constants, seed: seed))
            : try await blendedWindows(video: video, masks: canvasMasks, maskHeight: maskHeight,
                                       maskWidth: maskWidth, frames: frames,
                                       constants: constants, seed: seed)
        let composeStart = Date()
        var result = shape.fromCanvas(
            windows.frames.transposed(0, 3, 1, 2), canvasHeight: canvas.height,
            canvasWidth: canvas.width, output: outputSide)
        result = MLX.clip(result, min: 0, max: 1).asType(.float16)
        MLX.eval(result)
        let output = result.asArray(Float16.self)
        windows.timing.prepare = prepareTime
        windows.timing.compose += Date().timeIntervalSince(composeStart)
        windows.timing.total = Date().timeIntervalSince(totalStart)
        lastSceneTiming = windows.timing
        return output
    }

    /// Returns the MLX buffer cache to the system; call between scenes, when no scene array is referenced.
    public func releaseCache() {
        Memory.clearCache()
    }

    /// Windows spread evenly with at least `windowOverlap` frames in common, each drawn on its own (seed varies per
    /// window) and linearly cross-faded. Detail is redrawn every window, which shows as a change about once a second.
    private func blendedWindows(
        video: MLXArray, masks: [Float], maskHeight: Int, maskWidth: Int, frames: Int,
        constants: ROIRefineConstants, seed: UInt64
    ) async throws -> ROIRefineWindowsResult {
        let operationStart = Date()
        let window = Self.windowFrames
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
            let tokens = Self.tokenMask(
                masks: masks, height: maskHeight, width: maskWidth, frames: start ..< start + real)
            let result: MLXArray
            if tokens.contains(where: { $0 > 0.5 }) {
                let refined = try await refineWindow(
                    clip: clip.transposed(3, 0, 1, 2)[.newAxis], tokenMask: tokens, constants: constants,
                    seed: seed &+ UInt64(start))
                timing.add(refined)
                result = refined.frames[0 ..< real]
            } else {
                result = (clip[0 ..< real] + 1) / 2   // no mosaic in this window: pass the input through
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
        video: MLXArray, masks: [Float], maskHeight: Int, maskWidth: Int, frames: Int,
        constants: ROIRefineConstants, seed: UInt64
    ) async throws -> ROIRefineWindowsResult {
        let operationStart = Date()
        let window = Self.windowFrames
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
            var tokens = Self.tokenMask(
                masks: masks, height: maskHeight, width: maskWidth, frames: start ..< start + real)
            if fresh > 0 {
                let perLatent = tokens.count / ((window - 1) / 8 + 1)
                for index in 0 ..< keptLatents * perLatent { tokens[index] = 0 }
            }
            let result: MLXArray
            if tokens.contains(where: { $0 > 0.5 }) {
                let refined = try await refineWindow(
                    clip: clip.transposed(3, 0, 1, 2)[.newAxis], tokenMask: tokens, constants: constants,
                    seed: seed)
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
        video: MLXArray, masks: [Float], maskHeight: Int, maskWidth: Int, frames: Int,
        constants: ROIRefineConstants, seed: UInt64
    ) async throws -> ROIRefineWindowsResult {
        let operationStart = Date()
        let window = Self.windowFrames
        let condition = Self.conditionFrames
        let keptLatents = (condition - 1) / 8 + 1
        let step = window - condition
        precondition(step.isMultiple(of: 8))

        // Both paddedFrames and every start are 8n+1 / 8n respectively, so latent slots have one unambiguous
        // global position. The repeated tail is removed after the single final decode.
        let paddedFrames = ((frames - 1 + 7) / 8) * 8 + 1
        let finalStart = max(0, paddedFrames - window)
        var starts = [0]
        while starts.last! < finalStart { starts.append(min(starts.last! + step, finalStart)) }

        let windowLatents = (window - 1) / 8 + 1
        let totalLatents = (paddedFrames - 1) / 8 + 1
        let latentHeight = video.dim(1) / 32, latentWidth = video.dim(2) / 32
        let stitched = MLXArray.zeros([1, 128, totalLatents, latentHeight, latentWidth])
        var coveredLatents = 0
        var timing = ROIRefineSceneTiming()
        timing.windows = starts.count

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
        timing.encode = Date().timeIntervalSince(encodeStart)

        for (number, start) in starts.enumerated() {
            Memory.clearCache()
            let latentStart = start / 8
            // `+ 0` materialises a writable value; kept-token replacement must not alter `sourceScene` for later
            // source windows.
            let source = sourceScene[0..., 0..., latentStart ..< latentStart + windowLatents, 0..., 0...] + 0
            if number > 0 {
                source[0..., 0..., 0 ..< keptLatents, 0..., 0...] =
                    stitched[0..., 0..., latentStart ..< latentStart + keptLatents, 0..., 0...]
            }
            MLX.eval(source)

            let real = min(window, max(1, frames - start))
            let tokenEnd = min(start + real, frames)
            var tokens = Self.tokenMask(
                masks: masks, height: maskHeight, width: maskWidth, frames: start ..< tokenEnd)
            if number > 0 {
                let perLatent = tokens.count / windowLatents
                for index in 0 ..< keptLatents * perLatent { tokens[index] = 0 }
            }

            let latent: MLXArray
            if tokens.contains(where: { $0 > 0.5 }) {
                let shape = VideoLatentShape.fromPixelDimensions(
                    batch: 1, channels: 128, frames: window,
                    height: video.dim(1), width: video.dim(2))
                let denoiseStart = Date()
                latent = try await pipeline.denoiseROI(
                    source: source, tokenMask: tokens, shape: shape, constants: constants, dit: dit, seed: seed)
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
        }

        let decodeStart = Date()
        let decoded = await pipeline.decodeFrames(latent: vaeType.map { stitched.asType($0) } ?? stitched)
            .asType(.float32)[0 ..< frames]
        MLX.eval(decoded)
        timing.decode = Date().timeIntervalSince(decodeStart)
        timing.compose = max(0, Date().timeIntervalSince(operationStart)
            - timing.encode - timing.denoise - timing.decode)
        return ROIRefineWindowsResult(frames: decoded, timing: timing)
    }

    /// The trainer's mask condition on the window: union of the mosaic over its frames, grown one token (32 px at
    /// the canvas, 16 px in these half-size masks), a token is generated unless more than half of it lies outside.
    static func tokenMask(masks: [Float], height: Int, width: Int, frames: Range<Int>) -> [Float] {
        let plane = height * width, grow = 16, cell = 16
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

    /// One 33-frame window: clip (1, 3, 33, side, side) in -1...1 -> frames (33, side, side, 3) in 0...1.
    private func refineWindow(clip: MLXArray, tokenMask: [Float], constants: ROIRefineConstants, seed: UInt64)
        async throws -> ROIRefineWindowResult
    {
        let shape = VideoLatentShape.fromPixelDimensions(
            batch: 1, channels: 128, frames: clip.dim(2), height: clip.dim(3), width: clip.dim(4))
        let source: MLXArray
        let encodeStart = Date()
        source = try await pipeline.encodeVideoLatents(frames: vaeType.map { clip.asType($0) } ?? clip)
            .asType(.float32)
        MLX.eval(source)
        let encode = Date().timeIntervalSince(encodeStart)

        let latent: MLXArray
        let denoiseStart = Date()
        do {   // the encoded source is released before the decode
            latent = try await pipeline.denoiseROI(
                source: source, tokenMask: tokenMask, shape: shape, constants: constants, dit: dit, seed: seed)
            MLX.eval(latent)
        }
        let denoise = Date().timeIntervalSince(denoiseStart)
        let decodeStart = Date()
        let frames = await pipeline.decodeFrames(latent: vaeType.map { latent.asType($0) } ?? latent)
            .asType(.float32)
        MLX.eval(frames)
        let decode = Date().timeIntervalSince(decodeStart)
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
