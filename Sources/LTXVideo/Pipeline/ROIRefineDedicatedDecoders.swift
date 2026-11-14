// Lighter decoders a dedicated-DiT pack can name in place of LTX-2.3's own ("decoder" in dedicatedDiT): PrunaVAED,
// LTX-2.3's decoder with narrower later blocks, and TAEHV's taeltx2_3_wide. Both read the latents the DiT writes
// and return frames as `LTXPipeline.decodeFrames` does, (frames, height, width, 3) in 0...1.
// assemble_roi_dedicated_dit_pack.py converts their published weights to these modules' keys.

import Foundation
@preconcurrency import MLX
import MLXNN

/// PrunaVAED's resnet that narrows the channels. Its shortcut normalises each position over the channels, as
/// diffusers' LayerNorm does (ltx_core's GroupNorm(1) over the whole tensor gives 32 dB instead of 38 dB against
/// LTX's output), then applies the 1x1x1 convolution, held here as a linear layer.
final class PrunaNarrowingResBlock: Module {
    @ModuleInfo(key: "conv1") var conv1: CausalConv3dFull
    @ModuleInfo(key: "conv2") var conv2: CausalConv3dFull
    @ModuleInfo(key: "norm3") var norm3: LayerNorm
    @ModuleInfo(key: "conv_shortcut") var shortcut: Linear

    init(inChannels: Int, outChannels: Int) {
        _conv1.wrappedValue = CausalConv3dFull(
            inChannels: inChannels, outChannels: outChannels, kernelSize: 3, spatialPaddingMode: .zeros)
        _conv2.wrappedValue = CausalConv3dFull(
            inChannels: outChannels, outChannels: outChannels, kernelSize: 3, spatialPaddingMode: .zeros)
        _norm3.wrappedValue = LayerNorm(dimensions: inChannels, eps: 1e-6)
        _shortcut.wrappedValue = Linear(inChannels, outChannels)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = conv1(ROIAlignedVAEDecode.silu(vaePixelNorm(x)), causal: false)
        h = conv2(ROIAlignedVAEDecode.silu(vaePixelNorm(h)), causal: false)
        return h + shortcut(norm3(x.transposed(0, 2, 3, 4, 1))).transposed(0, 4, 1, 2, 3)
    }
}

/// PrunaVAED (PrunaAI/P-LTX-2.3-VAED): LTX-2.3's decoder with up blocks 1-3 at 75%, 50% and 50% of the channels
/// and a narrowing resnet before the first two. Keys follow `VideoDecoder`'s, with the two extra blocks numbered in.
final class PrunaVideoDecoder: Module {
    @ParameterInfo(key: "mean_of_means") var meanOfMeans: MLXArray
    @ParameterInfo(key: "std_of_means") var stdOfMeans: MLXArray
    @ModuleInfo(key: "conv_in") var convIn: CausalConv3dFull
    @ModuleInfo(key: "up_blocks_0") var upBlocks0: VAEResBlockGroup
    @ModuleInfo(key: "up_blocks_1") var upBlocks1: VAEDepthToSpaceUpsample3d
    @ModuleInfo(key: "up_blocks_2") var upBlocks2: VAEResBlockGroup
    @ModuleInfo(key: "up_blocks_3") var upBlocks3: PrunaNarrowingResBlock
    @ModuleInfo(key: "up_blocks_4") var upBlocks4: VAEDepthToSpaceUpsample3d
    @ModuleInfo(key: "up_blocks_5") var upBlocks5: VAEResBlockGroup
    @ModuleInfo(key: "up_blocks_6") var upBlocks6: PrunaNarrowingResBlock
    @ModuleInfo(key: "up_blocks_7") var upBlocks7: VAEDepthToSpaceUpsample3d
    @ModuleInfo(key: "up_blocks_8") var upBlocks8: VAEResBlockGroup
    @ModuleInfo(key: "up_blocks_9") var upBlocks9: VAEDepthToSpaceUpsample3d
    @ModuleInfo(key: "up_blocks_10") var upBlocks10: VAEResBlockGroup
    @ModuleInfo(key: "conv_out") var convOut: CausalConv3dFull

    override init() {
        _meanOfMeans.wrappedValue = MLXArray.zeros([128])
        _stdOfMeans.wrappedValue = MLXArray.ones([128])
        _convIn.wrappedValue = CausalConv3dFull(inChannels: 128, outChannels: 1024, kernelSize: 3, spatialPaddingMode: .zeros)
        _upBlocks0.wrappedValue = VAEResBlockGroup(channels: 1024, numBlocks: 2)
        _upBlocks1.wrappedValue = VAEDepthToSpaceUpsample3d(inChannels: 1024, outChannels: 512, factor: (2, 2, 2))
        _upBlocks2.wrappedValue = VAEResBlockGroup(channels: 512, numBlocks: 2)
        _upBlocks3.wrappedValue = PrunaNarrowingResBlock(inChannels: 512, outChannels: 384)
        _upBlocks4.wrappedValue = VAEDepthToSpaceUpsample3d(inChannels: 384, outChannels: 384, factor: (2, 2, 2))
        _upBlocks5.wrappedValue = VAEResBlockGroup(channels: 384, numBlocks: 4)
        _upBlocks6.wrappedValue = PrunaNarrowingResBlock(inChannels: 384, outChannels: 256)
        _upBlocks7.wrappedValue = VAEDepthToSpaceUpsample3d(inChannels: 256, outChannels: 128, factor: (2, 1, 1))
        _upBlocks8.wrappedValue = VAEResBlockGroup(channels: 128, numBlocks: 6)
        _upBlocks9.wrappedValue = VAEDepthToSpaceUpsample3d(inChannels: 128, outChannels: 64, factor: (1, 2, 2))
        _upBlocks10.wrappedValue = VAEResBlockGroup(channels: 64, numBlocks: 4)
        _convOut.wrappedValue = CausalConv3dFull(inChannels: 64, outChannels: 48, kernelSize: 3, spatialPaddingMode: .zeros)
    }

    private var tensorOpsCache: AnyObject?
    private var packedGPU: ROIPackedVAEConvolution?

    /// `latent`: (1, 128, latent frames, h, w), normalised.
    func frames(latent: MLXArray) -> MLXArray {
        let environment = ProcessInfo.processInfo.environment
        if environment["LTX_PRUNA_PACKED_GPU"] == "1",
           environment["LTX_DEDICATED_PRUNA_ALIGNED"] != "1",
           environment["LTX_PRUNA_TENSOROPS_LIBRARY"] == nil,
           latent.dtype == .bfloat16 {
            let op: ROIPackedVAEConvolution
            if let cached = packedGPU { op = cached }
            else {
                // LTX_PRUNA_CONV_GPU=winograd shares the encoder's Winograd TensorOps libraries.
                let backend = environment["LTX_PRUNA_CONV_GPU"] == "winograd" ? "winograd" : "packed"
                op = ROIPackedVAEConvolution(backend: backend, profile: false, causal: false)
                packedGPU = op
            }
            return frames(latent: latent, convolution: op)
        }
        return framesUsingOptions(latent: latent)
    }

    func frames(latent: MLXArray, convolution: ROIPackedVAEConvolution) -> MLXArray {
        ROIPackedVAEConvolution.$current.withValue(convolution) { framesUsingOptions(latent: latent) }
    }

    private func framesUsingOptions(latent: MLXArray) -> MLXArray {
        let enabled = ProcessInfo.processInfo.environment["LTX_DEDICATED_PRUNA_ALIGNED"] == "1"
            && latent.dtype == .bfloat16
        if #available(macOS 27.0, *),
           let path = ProcessInfo.processInfo.environment["LTX_PRUNA_TENSOROPS_LIBRARY"] {
            let op: PrunaTensorOpsConvolution
            if let cached = tensorOpsCache as? PrunaTensorOpsConvolution { op = cached }
            else { op = try! PrunaTensorOpsConvolution(path: path); tensorOpsCache = op }
            return PrunaTensorOpsConvolution.$current.withValue(op) {
                ROIAlignedVAEDecode.$active.withValue(enabled) { framesImpl(latent: latent) }
            }
        }
        return ROIAlignedVAEDecode.$active.withValue(enabled) {
            framesImpl(latent: latent)
        }
    }

    private func framesImpl(latent: MLXArray) -> MLXArray {
        let mean = meanOfMeans.asType(.float32).reshaped([1, -1, 1, 1, 1])
        let std = stdOfMeans.asType(.float32).reshaped([1, -1, 1, 1, 1])
        var x = (latent.asType(.float32) * std + mean).asType(latent.dtype)
        x = convIn(x, causal: false)
        x = upBlocks2(upBlocks1(upBlocks0(x)))
        x = upBlocks5(upBlocks4(upBlocks3(x)))
        eval(x)  // bound the graph before the full-resolution blocks, as VideoDecoder does
        x = upBlocks10(upBlocks9(upBlocks8(upBlocks7(upBlocks6(x)))))
        x = convOut(ROIAlignedVAEDecode.silu(vaePixelNorm(x)), causal: false)
        let video = MLX.clip((unpatchify(x, patchSizeHW: 4, patchSizeT: 1) + 1) / 2, min: 0, max: 1)
        return video[0].transposed(1, 2, 3, 0)
    }
}

/// TAEHV's wide memory block: the frame and the one before it (zeros before the first) through 1x1, grouped 3x3,
/// 1x1 and grouped 3x3 convolutions, added to the frame. Frames are (frames, height, width, channels).
final class TAEWideMemBlock: Module {
    @ModuleInfo(key: "convs") var convs: [Conv2d]

    init(channels: Int) {
        let groups = max(1, channels / 64)
        _convs.wrappedValue = [
            Conv2d(inputChannels: channels * 2, outputChannels: channels, kernelSize: 1),
            Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1, groups: groups),
            Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 1),
            Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1, groups: groups),
        ]
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let past = concatenated([MLXArray.zeros(like: x[0 ..< 1]), x[0 ..< (x.dim(0) - 1)]], axis: 0)
        var h = relu(convs[0](concatenated([x, past], axis: -1)))
        h = relu(convs[1](h))
        h = relu(convs[2](h))
        return relu(convs[3](h) + x)
    }
}

/// Three memory blocks, then twice the size in height, width and time: nearest-neighbour in space, and a 1x1
/// convolution whose two channel halves become a frame each. A 3x3 convolution then narrows the channels.
final class TAEDecoderStage: Module {
    @ModuleInfo(key: "blocks") var blocks: [TAEWideMemBlock]
    @ModuleInfo(key: "grow") var grow: Conv2d
    @ModuleInfo(key: "project") var project: Conv2d

    init(channels: Int, next: Int) {
        _blocks.wrappedValue = (0 ..< 3).map { _ in TAEWideMemBlock(channels: channels) }
        _grow.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels * 2, kernelSize: 1, bias: false)
        _project.wrappedValue = Conv2d(inputChannels: channels, outputChannels: next, kernelSize: 3, padding: 1, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for block in blocks { h = block(h) }
        h = MLX.repeated(MLX.repeated(h, count: 2, axis: 1), count: 2, axis: 2)
        let (t, height, width, channels) = (h.dim(0), h.dim(1), h.dim(2), h.dim(3))
        h = grow(h).reshaped([t, height, width, 2, channels]).transposed(0, 3, 1, 2, 4)
            .reshaped([t * 2, height, width, channels])
        return project(h)
    }
}

/// taeltx2_3_wide (madebyollin/taehv, MIT): a small per-frame decoder trained for LTX-2.3's latents.
final class TAELTXWideDecoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "stages") var stages: [TAEDecoderStage]
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    override init() {
        _convIn.wrappedValue = Conv2d(inputChannels: 128, outputChannels: 1024, kernelSize: 3, padding: 1)
        _stages.wrappedValue = [TAEDecoderStage(channels: 1024, next: 512), TAEDecoderStage(channels: 512, next: 256),
                                TAEDecoderStage(channels: 256, next: 64)]
        _convOut.wrappedValue = Conv2d(inputChannels: 64, outputChannels: 48, kernelSize: 3, padding: 1)
    }

    /// `latent`: (1, 128, latent frames, h, w), normalised. 8 frames per latent frame; the first 7 only line time up
    /// with LTX's VAE, whose first latent frame is a single frame.
    func frames(latent: MLXArray) -> MLXArray {
        var x = latent[0].transposed(1, 2, 3, 0)
        x = relu(convIn(MLX.tanh(x / 3) * 3))
        for stage in stages { x = stage(x) }
        x = convOut(relu(x))
        let (t, h, w) = (x.dim(0), x.dim(1), x.dim(2))
        // channel c * 16 + i * 4 + j goes to pixel (4y + i, 4x + j), as torch's pixel_shuffle
        x = x.reshaped([t, h, w, 3, 4, 4]).transposed(0, 1, 4, 2, 5, 3).reshaped([t, h * 4, w * 4, 3])
        return MLX.clip(x[7...], min: 0, max: 1)
    }
}

/// TAEHV's memory block, as taeltx2_3's encoder has it: the frame and the one before it (zeros before the first)
/// through three 3x3 convolutions, added to the frame. Frames are (frames, height, width, channels).
final class TAEMemBlock: Module {
    @ModuleInfo(key: "convs") var convs: [Conv2d]

    init(channels: Int) {
        _convs.wrappedValue = [
            Conv2d(inputChannels: channels * 2, outputChannels: channels, kernelSize: 3, padding: 1),
            Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1),
            Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1),
        ]
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let past = concatenated([MLXArray.zeros(like: x[0 ..< 1]), x[0 ..< (x.dim(0) - 1)]], axis: 0)
        var h = relu(convs[0](concatenated([x, past], axis: -1)))
        h = relu(convs[1](h))
        return relu(convs[2](h) + x)
    }
}

/// Half the frames (two frames' channels side by side through a 1x1 convolution), half the size (a strided 3x3
/// convolution), then three memory blocks.
final class TAEEncoderStage: Module {
    @ModuleInfo(key: "pool") var pool: Conv2d
    @ModuleInfo(key: "down") var down: Conv2d
    @ModuleInfo(key: "blocks") var blocks: [TAEMemBlock]

    override init() {
        _pool.wrappedValue = Conv2d(inputChannels: 128, outputChannels: 64, kernelSize: 1, bias: false)
        _down.wrappedValue = Conv2d(inputChannels: 64, outputChannels: 64, kernelSize: 3, stride: 2, padding: 1, bias: false)
        _blocks.wrappedValue = (0 ..< 3).map { _ in TAEMemBlock(channels: 64) }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        // frame 2k's channels, then frame 2k + 1's, as torch's reshape of (frames, channels, h, w)
        var y = pool(x.reshaped([t / 2, 2, h, w, c]).transposed(0, 2, 3, 1, 4).reshaped([t / 2, h, w, 2 * c]))
        y = down(y)
        for block in blocks { y = block(y) }
        return y
    }
}

/// The encoder of taeltx2_3 (madebyollin/taehv, MIT), fine-tuned in lada's PixelBridgeDiT to give the reference latent
/// LTX's encoder would: 4 x 4 pixel unshuffle, three stages that each halve time and space, to LTX's latent layout.
/// `prefixPad` fills LTX's single-frame first latent with seven copies of the first frame, as the direct restoration
/// chain was trained; otherwise a clip is padded at its end to whole groups of 8, as taehv does.
final class TAELTXEncoder: Module {
    let prefixPad: Bool
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "stages") var stages: [TAEEncoderStage]
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    init(prefixPad: Bool = false) {
        self.prefixPad = prefixPad
        _convIn.wrappedValue = Conv2d(inputChannels: 48, outputChannels: 64, kernelSize: 3, padding: 1)
        _stages.wrappedValue = (0 ..< 3).map { _ in TAEEncoderStage() }
        _convOut.wrappedValue = Conv2d(inputChannels: 64, outputChannels: 128, kernelSize: 3, padding: 1)
    }

    /// `frames`: (1 + 8k, height, width, 3) in -1...1, padded at the end to whole groups of 8 as taehv pads.
    /// Returns (1, tokens, 128) in the latent's token order.
    func callAsFunction(_ frames: MLXArray) -> MLXArray {
        var x = (frames + 1) / 2
        if prefixPad {
            x = concatenated([MLX.repeated(x[0 ..< 1], count: 7, axis: 0), x], axis: 0)
        } else {
            let pad = (8 - x.dim(0) % 8) % 8
            if pad > 0 { x = concatenated([x, MLX.repeated(x[(x.dim(0) - 1)...], count: pad, axis: 0)], axis: 0) }
        }
        let (t, h, w) = (x.dim(0), x.dim(1) / 4, x.dim(2) / 4)
        // channel c * 16 + i * 4 + j holds pixel (4y + i, 4x + j), as torch's pixel_unshuffle
        x = x.reshaped([t, h, 4, w, 4, 3]).transposed(0, 1, 3, 5, 2, 4).reshaped([t, h, w, 48])
        x = relu(convIn(x))
        for stage in stages { x = stage(x) }
        x = convOut(x)
        return x.reshaped([1, -1, 128])
    }
}
