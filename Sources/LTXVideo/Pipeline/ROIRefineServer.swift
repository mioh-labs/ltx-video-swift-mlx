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

    public init(pack: URL) async throws {
        self.pack = pack
        Memory.cacheLimit = 2 << 30
        pipeline = LTXPipeline(model: .distilled)
        try await pipeline.loadVideoVAEOnly(path: pack.appendingPathComponent("vae.safetensors").path)
        dit = try await CoreAIDiTGroups(directory: pack.appendingPathComponent("blocks"))
        let forced = ProcessInfo.processInfo.environment["LTX_ROI_WINDOW_SIDE"].flatMap(Int.init)
        windowSides = forced.map { [$0] } ?? ([256, 384, 512, 768, 1024].filter {
            $0 == 512 || FileManager.default.fileExists(atPath: pack.appendingPathComponent("constants/size-\($0)").path)
        })
    }

    /// The smallest window that holds the crop at its source resolution: a crop of up to 256 source pixels gains
    /// nothing from being drawn at 512, and a 256 window costs about a quarter. Larger crops get a 768 or 1024
    /// window when the pack has its constants (and variable DiT groups that take that many tokens).
    func windowSide(cropSide: Int, maximumSide: Int = 512) -> Int {
        // The 1024 canvas is deliberately opt-in: it measured about 6x slower without a visible gain from this
        // 256->512-trained LoRA. An explicit LTX_ROI_WINDOW_SIDE remains a developer override.
        let permitted = windowSides.filter { $0 <= maximumSide }
        let choices = permitted.isEmpty ? windowSides : permitted
        return choices.first { cropSide <= $0 } ?? choices.last!
    }

    /// RoPE positions depend on the frame rate and the window side, so the constants come per rate and side; the
    /// nearest rate is used. The DiT groups hold one set at a time.
    /// Cached by the file used, so rates written slightly differently (29.97 / 29.97002997) share one copy.
    private func constants(fps: Double, side: Int) throws -> ROIRefineConstants {
        let directory = side == 512
            ? pack.appendingPathComponent("constants") : pack.appendingPathComponent("constants/size-\(side)")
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
        outputSide: Int = 512, maximumWindowSide: Int = 512, seed: UInt64 = 42
    ) async throws -> [Float16] {
        let side = Self.inputSide, plane = side * side
        guard frames > 0, restored.count == frames * 3 * plane, masks.count == frames * plane else {
            throw LTXError.invalidConfiguration("scene input sizes do not match \(frames) frames")
        }
        let canvas = windowSide(cropSide: cropSide, maximumSide: maximumWindowSide)
        let constants = try constants(fps: fps, side: canvas)
        // (frames, 3, 256, 256) -> (frames, canvas, canvas, 3) in -1...1; masks at half the canvas (token = 16 px)
        let small = MLXArray(restored, [frames, 3, side, side]).asType(.float32)
        let shape = AspectCanvas(aspect: aspect)
        let video = shape.toCanvas(small, canvas: canvas, edges: true).transposed(0, 2, 3, 1) * 2 - 1
        let maskSide = canvas / 2
        let canvasMasks = shape.toCanvas(MLXArray(masks, [frames, side, side]), canvas: maskSide, edges: false)
            .asArray(Float.self)
        MLX.eval(video)

        let done = Self.conditionFrames > 0
            ? try await chainedWindows(video: video, masks: canvasMasks, maskSide: maskSide, frames: frames,
                                       constants: constants, seed: seed)
            : try await blendedWindows(video: video, masks: canvasMasks, maskSide: maskSide, frames: frames,
                                       constants: constants, seed: seed)
        var result = shape.fromCanvas(done.transposed(0, 3, 1, 2), canvas: canvas, output: outputSide)
        result = MLX.clip(result, min: 0, max: 1).asType(.float16)
        MLX.eval(result)
        return result.asArray(Float16.self)
    }

    /// Returns the MLX buffer cache to the system; call between scenes, when no scene array is referenced.
    public func releaseCache() {
        Memory.clearCache()
    }

    /// Windows spread evenly with at least `windowOverlap` frames in common, each drawn on its own (seed varies per
    /// window) and linearly cross-faded. Detail is redrawn every window, which shows as a change about once a second.
    private func blendedWindows(video: MLXArray, masks: [Float], maskSide: Int, frames: Int, constants: ROIRefineConstants,
                                seed: UInt64) async throws -> MLXArray {
        let window = Self.windowFrames, out = video.dim(1)
        var starts = [0]
        if frames > window {
            let count = (frames - Self.windowOverlap + window - Self.windowOverlap - 1) / (window - Self.windowOverlap)
            starts = (0 ..< count).map { Int((Double($0) * Double(frames - window) / Double(count - 1)).rounded()) }
        }
        var sum = MLXArray.zeros([frames, out, out, 3])
        var weight = MLXArray.zeros([frames, 1, 1, 1])
        for (number, start) in starts.enumerated() {
            Memory.clearCache()   // the previous window's arrays are out of scope now
            let real = min(window, frames - start)
            var clip = video[start ..< start + real]
            if real < window {   // short scene: repeat the last frame, keep only the real ones
                clip = MLX.concatenated([clip, MLX.repeated(clip[(real - 1) ..< real], count: window - real, axis: 0)])
            }
            let tokens = Self.tokenMask(masks: masks, side: maskSide, frames: start ..< start + real)
            let result: MLXArray
            if tokens.contains(where: { $0 > 0.5 }) {
                result = try await refineWindow(
                    clip: clip.transposed(3, 0, 1, 2)[.newAxis], tokenMask: tokens, constants: constants,
                    seed: seed &+ UInt64(start))[0 ..< real]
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
        return sum / MLX.maximum(weight, 1e-6)
    }

    /// Windows step by `windowFrames - conditionFrames`: each later window starts from the frames the previous one
    /// already drew, given as kept (clean) tokens, so it continues that detail instead of drawing new detail. All
    /// windows share one noise seed. The last window is aligned to the scene's end; its extra overlap cross-fades.
    private func chainedWindows(video: MLXArray, masks: [Float], maskSide: Int, frames: Int, constants: ROIRefineConstants,
                                seed: UInt64) async throws -> MLXArray {
        let window = Self.windowFrames, out = video.dim(1), condition = Self.conditionFrames
        let keptLatents = (condition - 1) / 8 + 1
        let step = window - condition
        var starts = [0]
        while starts.last! + window < frames { starts.append(min(starts.last! + step, frames - window)) }
        var done = MLXArray.zeros([frames, out, out, 3])
        var covered = 0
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
            var tokens = Self.tokenMask(masks: masks, side: maskSide, frames: start ..< start + real)
            if fresh > 0 {
                let perLatent = tokens.count / ((window - 1) / 8 + 1)
                for index in 0 ..< keptLatents * perLatent { tokens[index] = 0 }
            }
            let result: MLXArray
            if tokens.contains(where: { $0 > 0.5 }) {
                result = try await refineWindow(
                    clip: clip.transposed(3, 0, 1, 2)[.newAxis], tokenMask: tokens, constants: constants,
                    seed: seed)[0 ..< real]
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
        return done
    }

    /// The trainer's mask condition on the window: union of the mosaic over its frames, grown one token (32 px at
    /// the canvas, 16 px in these half-size masks), a token is generated unless more than half of it lies outside.
    static func tokenMask(masks: [Float], side: Int, frames: Range<Int>) -> [Float] {
        let plane = side * side, grow = 16, cell = 16, grid = side / cell
        var union = [Bool](repeating: false, count: plane)
        for frame in frames {
            let base = frame * plane
            for p in 0 ..< plane where masks[base + p] > 0.5 { union[p] = true }
        }
        func dilate(_ input: [Bool], horizontal: Bool) -> [Bool] {
            var output = [Bool](repeating: false, count: plane)
            for y in 0 ..< side {
                for x in 0 ..< side where input[y * side + x] {
                    for d in -grow ... grow {
                        let (yy, xx) = horizontal ? (y, x + d) : (y + d, x)
                        if yy >= 0, yy < side, xx >= 0, xx < side { output[yy * side + xx] = true }
                    }
                }
            }
            return output
        }
        let grown = dilate(dilate(union, horizontal: true), horizontal: false)
        var draw = [Float](repeating: 0, count: grid * grid)
        for gy in 0 ..< grid {
            for gx in 0 ..< grid {
                var inside = 0
                for y in gy * cell ..< (gy + 1) * cell {
                    for x in gx * cell ..< (gx + 1) * cell where grown[y * side + x] { inside += 1 }
                }
                draw[gy * grid + gx] = inside * 2 >= cell * cell ? 1 : 0
            }
        }
        let latentFrames = (windowFrames - 1) / 8 + 1
        return (0 ..< latentFrames).flatMap { _ in draw }
    }

    /// One 33-frame window: clip (1, 3, 33, side, side) in -1...1 -> frames (33, side, side, 3) in 0...1.
    private func refineWindow(clip: MLXArray, tokenMask: [Float], constants: ROIRefineConstants, seed: UInt64)
        async throws -> MLXArray
    {
        let shape = VideoLatentShape.fromPixelDimensions(
            batch: 1, channels: 128, frames: clip.dim(2), height: clip.dim(3), width: clip.dim(4))
        let latent: MLXArray
        do {   // the encoded source is released before the decode
            let source = try await pipeline.encodeVideoLatents(frames: clip)
            latent = try await pipeline.denoiseROI(
                source: source, tokenMask: tokenMask, shape: shape, constants: constants, dit: dit, seed: seed)
            MLX.eval(latent)
        }
        let frames = await pipeline.decodeFrames(latent: latent)
        MLX.eval(frames)
        // No Memory.clearCache() here: source/latent/frames would still be referenced, so nothing would be
        // released. The window loops clear the cache at the start of the next window, once this one's arrays
        // are gone.
        return frames
    }
}

/// Where a crop of true shape `aspect` (width / height) sits in a square canvas, as separable resampling
/// matrices: square crop -> canvas (true shape, centered) and canvas -> square crop of any side.
struct AspectCanvas {
    let aspect: Double

    init(aspect: Double) {
        self.aspect = aspect.isFinite && aspect > 0 && abs(aspect - 1) > 0.02 ? aspect : 1
    }

    /// The content's (rows, columns) span and offset in a canvas of `side`.
    private func content(_ side: Int) -> (rows: (Int, Int), columns: (Int, Int)) {
        let short = max(8, min(side, Int((Double(side) / max(aspect, 1 / aspect)).rounded())))
        let span = (short, (side - short) / 2), full = (side, 0)
        return aspect >= 1 ? (span, full) : (full, span)
    }

    /// (frames, ..., n, n) -> (frames, ..., side, side). Outside the content the edge rows / columns repeat
    /// (`edges`) or are zero.
    func toCanvas(_ x: MLXArray, canvas side: Int, edges: Bool) -> MLXArray {
        let n = x.dim(-1), span = content(side)
        let rows = Self.resample(from: n, into: side, span: span.rows, edges: edges)
        let columns = Self.resample(from: n, into: side, span: span.columns, edges: edges)
        return MLX.matmul(MLX.matmul(rows, x), columns.transposed())
    }

    /// (frames, ..., side, side) canvas -> (frames, ..., output, output) square crop.
    func fromCanvas(_ x: MLXArray, canvas side: Int, output: Int) -> MLXArray {
        let span = content(side)
        let rows = Self.crop(side, span: span.rows, output: output)
        let columns = Self.crop(side, span: span.columns, output: output)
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
