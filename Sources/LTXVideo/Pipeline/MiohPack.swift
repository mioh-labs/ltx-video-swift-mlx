// MiohPack.swift - mioh: one file holding a pre-quantized transformer plus the VAE / text-connector tensors
// Copyright 2025

import Foundation
@preconcurrency import MLX
import MLXNN

/// A single `.safetensors` that `loadModels(ltxWeightsPath:)` accepts in place of the 46 GB bf16 checkpoint:
/// the transformer's quantized module parameters under `mioh_q.`, and the checkpoint's own video-VAE,
/// per-channel-statistics, video-connector and text-projection tensors under their original names. Audio is
/// left out (ROI refine is video only).
struct MiohPack {
    static let transformerPrefix = "mioh_q."

    /// Quantized transformer parameters, flattened module paths.
    let transformer: [String: MLXArray]
    /// The non-transformer checkpoint tensors, ready for `splitUnifiedWeightsDict`.
    let components: [String: MLXArray]

    /// `nil` when `path` is an ordinary checkpoint.
    static func open(path: String, expecting quantization: TransformerQuantization) throws -> MiohPack? {
        let (arrays, metadata) = try loadArraysAndMetadata(url: URL(fileURLWithPath: path))
        guard let packed = metadata["mioh_pack_quantization"] else { return nil }
        guard packed == quantization.rawValue else {
            throw LTXError.invalidConfiguration(
                "\(path) holds a \(packed) transformer; load it with --transformer-quant \(packed)")
        }
        var transformer: [String: MLXArray] = [:]
        var components: [String: MLXArray] = [:]
        for (key, value) in arrays {
            if key.hasPrefix(transformerPrefix) {
                transformer[String(key.dropFirst(transformerPrefix.count))] = value
            } else {
                components[key] = value
            }
        }
        LTXDebug.log("[mioh-pack] \(transformer.count) quantized transformer tensors, \(components.count) others")
        return MiohPack(transformer: transformer, components: components)
    }
}

extension LTXPipeline {

    /// Write a mioh pack: the loaded (quantized) transformer plus the video VAE / connector tensors of the bf16
    /// checkpoint it was loaded from.
    public func exportMiohPack(checkpointPath: String, to path: String) throws {
        guard let model = (transformer as Module?) ?? (ltx2Transformer as Module?) else {
            throw LTXError.modelNotLoaded("No transformer loaded")
        }
        guard quantization.transformer.needsQuantization else {
            throw LTXError.invalidConfiguration("load the checkpoint with a --transformer-quant mode first")
        }
        var arrays: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            arrays[MiohPack.transformerPrefix + key] = value
        }
        let checkpoint = try loadArrays(url: URL(fileURLWithPath: checkpointPath))
        let keep = ["model.diffusion_model.video_embeddings_connector.", "model.diffusion_model.text_embedding_projection.",
                    "text_embedding_projection.", "vae."]
        for (key, value) in checkpoint
        where !key.contains("audio") && (keep.contains { key.hasPrefix($0) } || key.contains("per_channel_statistics")) {
            arrays[key] = value
        }
        try save(arrays: arrays, metadata: ["mioh_pack_quantization": quantization.transformer.rawValue],
                 url: URL(fileURLWithPath: path))
        LTXDebug.log("[mioh-pack] wrote \(arrays.count) tensors to \(path)")
    }
}
