// Control maps added to the drawn tokens of a ROI Refine window (the "map injection" LoRA).
//
// The LoRA was trained with two predicted maps, an edge-probability map and a detail-strength map, whose VAE latents
// go through a learned 128x128 layer each and are ADDED to the input of the tokens being generated, before
// patchify_proj (scripts/training/map_inject.py in the lada repository). The maps come from a small U-Net
// (scripts/training/edge_completion_train.py, EdgeNet) that reads, for frame t, the mosaic frame and the BasicVSR++
// restoration at t-3, t and t+3. This file holds that network in MLX, the two layers, and the hand-over of a window's
// injection term to the sampler.
import Foundation
import MLX
import MLXNN

/// The injection latent of the window about to be prepared: (1, 128, F, H, W), already through the learned layers.
/// The server sets it right before `prepareROIDenoise` / `denoiseROI`; the sampler takes it (and clears it). The server
/// runs one window at a time, like `ROIParityTrace`.
enum ROIMapInjectionHandOff {
    nonisolated(unsafe) static var pending: MLXArray?

    static func take() -> MLXArray? {
        defer { pending = nil }
        return pending
    }
}

/// Packs with "fusedReference" {"injector": file}: the student reads the reference (mosaic) latent through one learned
/// 128x128 layer ADDED to its drawn tokens (before patchify), and the DiT gets no reference tokens at all
/// (FUSED_REF in scripts/training/ltx_trainer_dmd.py). Set once by the server; read by `prepareROIDenoise`.
enum ROIFusedReference {
    nonisolated(unsafe) private(set) static var weight: MLXArray?
    static var active: Bool { weight != nil }

    static func load(_ url: URL) throws {
        guard let w = try loadArrays(url: url)["reference_injector.weight"], w.shape == [128, 128] else {
            throw LTXError.invalidConfiguration("fused reference: \(url.lastPathComponent) has no 128x128 reference_injector.weight")
        }
        weight = w.asType(.float32)
    }

    /// The injection latent (1, 128, F, H, W) for a reference latent of the same shape; nil when not a fused pack.
    static func injection(_ reference: MLXArray?) -> MLXArray? {
        guard let weight, let reference else { return nil }
        let channelsLast = reference.asType(.float32).transposed(0, 2, 3, 4, 1)          // (1, F, H, W, 128)
        let result = MLX.matmul(channelsLast, weight.T).transposed(0, 4, 1, 2, 3)          // tokens @ W.T
        MLX.eval(result)
        return result
    }
}

@available(macOS 27.0, *)
struct ROIMapInjection {
    /// EdgeNet weights by PyTorch name; convolutions in MLX layout (out, kh, kw, in).
    private let net: [String: MLXArray]
    /// (128, 128) each, as nn.Linear.weight: applied as `tokens @ weight.T`
    private let edgeLayer: MLXArray
    private let detailLayer: MLXArray
    /// frames between the restoration neighbours the network reads (t - n, t, t + n)
    private let neighbour: Int

    init(edgeNet: URL, injector: URL, neighbour: Int = 3) throws {
        net = try loadArrays(url: edgeNet).mapValues { $0.asType(.float32) }
        let layers = try loadArrays(url: injector).mapValues { $0.asType(.float32) }
        guard let edge = layers["layers.reference_edge_latents.weight"],
              let detail = layers["layers.reference_detail_latents.weight"],
              edge.shape == [128, 128], detail.shape == [128, 128], net["head.weight"] != nil
        else {
            throw LTXError.invalidConfiguration("map injection: edge net or injector weights are incomplete")
        }
        edgeLayer = edge
        detailLayer = detail
        self.neighbour = neighbour
    }

    // MARK: EdgeNet

    private func convolution(_ x: MLXArray, _ name: String, padding: Int) -> MLXArray {
        MLX.conv2d(x, net[name + ".weight"]!, stride: 1, padding: IntOrPair(padding)) + net[name + ".bias"]!
    }

    /// nn.GroupNorm(8, C), eps 1e-5, on (N, H, W, C): groups are runs of C / 8 neighbouring channels.
    private func groupNorm(_ x: MLXArray, _ name: String) -> MLXArray {
        let n = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3)
        let grouped = x.reshaped([n, h * w, 8, c / 8])
        let mean = grouped.mean(axes: [1, 3], keepDims: true)
        let variance = ((grouped - mean) * (grouped - mean)).mean(axes: [1, 3], keepDims: true)
        let normalized = ((grouped - mean) * MLX.rsqrt(variance + 1e-5)).reshaped([n, h, w, c])
        return normalized * net[name + ".weight"]! + net[name + ".bias"]!
    }

    /// conv-norm-gelu twice (`block` in edge_completion_train.py); sequential indices 0, 1, 3, 4.
    private func block(_ x: MLXArray, _ prefix: String) -> MLXArray {
        var y = MLXNN.gelu(groupNorm(convolution(x, prefix + ".0", padding: 1), prefix + ".1"))
        y = MLXNN.gelu(groupNorm(convolution(y, prefix + ".3", padding: 1), prefix + ".4"))
        return y
    }

    private static func maxPool2(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3)
        return x.reshaped([n, h / 2, 2, w / 2, 2, c]).max(axes: [2, 4])
    }

    /// F.interpolate(scale 2, bilinear, align_corners false) along one axis: out[2i] = .25 x[i-1] + .75 x[i],
    /// out[2i+1] = .75 x[i] + .25 x[i+1], with the ends clamped.
    private static func upsample2(_ x: MLXArray, axis: Int) -> MLXArray {
        let count = x.dim(axis)
        let first = x.take(MLXArray([Int32(0)]), axis: axis), last = x.take(MLXArray([Int32(count - 1)]), axis: axis)
        let previous = count > 1
            ? MLX.concatenated([first, x.take(MLXArray((0 ..< count - 1).map(Int32.init)), axis: axis)], axis: axis) : x
        let following = count > 1
            ? MLX.concatenated([x.take(MLXArray((1 ..< count).map(Int32.init)), axis: axis), last], axis: axis) : x
        let even = 0.25 * previous + 0.75 * x, odd = 0.75 * x + 0.25 * following
        var shape = x.shape
        shape[axis] = count * 2
        return MLX.stacked([even, odd], axis: axis + 1).reshaped(shape)
    }

    /// (N, H, W, 12) in 0...1 -> (N, H, W, 2) sigmoid: edge probability, detail strength. H and W divisible by 8.
    func network(_ input: MLXArray) -> MLXArray {
        var skips: [MLXArray] = []
        var x = input
        for level in 0 ..< 4 {
            x = block(level == 0 ? x : Self.maxPool2(x), "down.\(level)")
            skips.append(x)
        }
        for level in (0 ..< 3).reversed() {
            x = Self.upsample2(Self.upsample2(x, axis: 1), axis: 2)
            x = block(MLX.concatenated([x, skips[level]], axis: 3), "up.\(level)")
        }
        return MLX.sigmoid(convolution(x, "head", padding: 0))
    }

    /// The scene's map videos as the trainer's grey clips: [edge, detail], each (frames, H, W, 3) in -1...1.
    /// `mosaic` and `restoration`: (frames, H, W, 3) RGB in -1...1 at the canvas.
    func maps(mosaic: MLXArray, restoration: MLXArray) -> [MLXArray] {
        let frames = mosaic.dim(0)
        // the network was trained on OpenCV frames: BGR, 0...1
        let order = MLXArray([Int32(2), 1, 0])
        let m = ((mosaic + 1) / 2).take(order, axis: 3), r = ((restoration + 1) / 2).take(order, axis: 3)
        var edge: [MLXArray] = [], detail: [MLXArray] = []
        let batch = 4
        for start in stride(from: 0, to: frames, by: batch) {
            let stacks = (start ..< min(start + batch, frames)).map { t -> MLXArray in
                let neighbours = [-neighbour, 0, neighbour].map { r[min(max(t + $0, 0), frames - 1)] }
                return MLX.concatenated([m[t]] + neighbours, axis: 2)
            }
            // the trainer's maps were stored as 8-bit video
            let output = MLX.round(network(MLX.stacked(stacks)) * 255) / 255
            let e = output[0..., 0..., 0..., 0 ..< 1], d = output[0..., 0..., 0..., 1 ..< 2]
            MLX.eval(e, d)
            edge.append(e)
            detail.append(d)
            Memory.clearCache()
        }
        return [edge, detail].map { MLX.repeated(MLX.concatenated($0) * 2 - 1, count: 3, axis: 3) }
    }

    /// The map latents [edge, detail] (1, 128, F, H, W) -> the term added to the drawn tokens, same shape.
    func injection(edge: MLXArray, detail: MLXArray) -> MLXArray {
        func apply(_ latent: MLXArray, _ weight: MLXArray) -> MLXArray {
            MLX.matmul(latent.asType(.float32).transposed(0, 2, 3, 4, 1), weight.transposed()).transposed(0, 4, 1, 2, 3)
        }
        // Opt-in experiment (LTX_ROI_EDGE_GAIN / LTX_ROI_DETAIL_GAIN, default 1): scale how strongly a map is added.
        // The LoRA was trained at 1, so other values leave the trained range.
        let environment = ProcessInfo.processInfo.environment
        let edgeGain = environment["LTX_ROI_EDGE_GAIN"].flatMap(Float.init) ?? 1
        let detailGain = environment["LTX_ROI_DETAIL_GAIN"].flatMap(Float.init) ?? 1
        return edgeGain * apply(edge, edgeLayer) + detailGain * apply(detail, detailLayer)
    }
}
