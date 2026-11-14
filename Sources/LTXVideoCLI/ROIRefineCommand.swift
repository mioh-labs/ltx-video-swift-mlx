// ROIRefineCommand.swift - mioh: redraw the mosaic-ROI tokens of restored clips with a reference IC-LoRA
// Copyright 2025

import ArgumentParser
import Foundation
import LTXVideo

struct ROIVAEDecodeBenchmark: AsyncParsableCommand {
    static let configuration = CommandConfiguration(commandName: "roi-vae-decode-benchmark",
        abstract: "Replay saved latents through the production bf16 MLX VAE decoder (experimental)")
    @Option(name: .long) var vae: String
    @Option(name: .long) var latents: String
    @Option(name: .long) var output: String
    @Option(name: .long) var repeats: Int = 2
    @Option(name: .long, help: "Experimental fixed 33/57-frame Core ML ANE decoder") var aneModel: String?
    @Option(name: .long) var temporalTileSize: Int = 8
    mutating func run() async throws {
        var memory = MemoryOptimizationConfig.light
        memory.vaeTemporalTileSize = max(2, temporalTileSize)
        memory.vaeTemporalTileOverlap = 1
        let pipeline = LTXPipeline(model: .distilled, memoryOptimization: memory)
        try await pipeline.loadVideoVAEOnly(path: vae)
        try await pipeline.benchmarkROIVideoDecoder(latentsPath: latents, outputDirectory: output,
                                                  repeats: repeats, aneModelPath: aneModel)
    }
}

/// One clip to refine, as written in the --jobs JSON: the restored crop, its latent-grid token mask (raw
/// little-endian Float32, F*H*W values, 1 = draw), where to write, and the sigma schedule.
struct ROIRefineJobSpec: Decodable {
    let source: String
    let tokenMask: String
    let output: String
    let sigmas: [Float]?
    let seed: UInt64?
}

struct ROIRefine: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "roi-refine",
        abstract: "Redraw only the ROI tokens of restored clips (reference IC-LoRA + mask), loading the model once"
    )

    @Option(name: .long, help: "Prompt")
    var prompt: String

    @Option(name: .long, help: "JSON list of jobs: {source, tokenMask, output, sigmas, seed?}")
    var jobs: String

    @Option(name: .long, help: "IC-LoRA .safetensors (ltx-trainer output)")
    var lora: String?

    @Option(name: .long, help: "LoRA scale factor")
    var loraScale: Float = 1.0

    @Option(name: .long, help: "Width") var width: Int = 512
    @Option(name: .long, help: "Height") var height: Int = 512
    @Option(name: .long, help: "Frames (8n+1)") var frames: Int = 33
    @Option(name: .long, help: "Output fps") var fps: Double = 30000.0 / 1001.0

    @Option(name: .long, help: "Transformer quantization: bf16, qint8, int4, nvfp4, mxfp8")
    var transformerQuant: String = "qint8"

    @Option(name: .long, help: "Path to local LTX unified weights file (e.g. a Sulphur 2 checkpoint)")
    var ltxWeights: String?

    @Option(name: .long, help: "Path to local Gemma model directory")
    var gemmaPath: String?

    @Option(name: .long, help: "Custom directory for model storage")
    var modelsDir: String?

    @Option(name: .long, help: "Model variant (default: distilled)")
    var model: String = "distilled"

    @Option(name: .long, help: "Saved prompt embedding (.safetensors): read if present, else written after encoding")
    var promptEmbedding: String?

    @Flag(name: .long, help: "Debug logging") var debug: Bool = false

    mutating func run() async throws {
        if let dir = modelsDir { LTXModelRegistry.customModelsDirectory = URL(fileURLWithPath: dir) }
        if debug { LTXDebug.enableDebugMode() }
        let specs = try JSONDecoder().decode(
            [ROIRefineJobSpec].self, from: Data(contentsOf: URL(fileURLWithPath: jobs)))
        let list = try specs.map { spec -> ROIRefineJob in
            let data = try Data(contentsOf: URL(fileURLWithPath: spec.tokenMask))
            let mask: [Float] = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            guard let sigmas = spec.sigmas else { throw ValidationError("job \(spec.output) has no sigmas") }
            return ROIRefineJob(sourceVideoPath: spec.source, tokenMask: mask, outputPath: spec.output,
                                sigmas: sigmas, seed: spec.seed ?? 42)
        }
        guard let quant = TransformerQuantization(rawValue: transformerQuant) else {
            throw ValidationError("Invalid transformer quantization: \(transformerQuant)")
        }
        let pipeline = LTXPipeline(model: try parseModelVariant(model),
                                   quantization: LTXQuantizationConfig(transformer: quant))
        let printer = DownloadProgressPrinter()
        let start = Date()
        try await pipeline.loadModels(
            progressCallback: { printer.report($0) }, gemmaModelPath: gemmaPath, ltxWeightsPath: ltxWeights,
            skipGemma: promptEmbedding.map { FileManager.default.fileExists(atPath: $0) } ?? false)
        print(String(format: "models loaded in %.1fs", Date().timeIntervalSince(start)))
        fflush(stdout)

        let batchStart = Date()
        try await pipeline.generateROIRefine(
            prompt: prompt, jobs: list, loraPath: lora, width: width, height: height, numFrames: frames,
            fps: fps, loraScale: loraScale, promptEmbeddingPath: promptEmbedding
        ) { index, t in
            print(String(format: "%@  %.1fs (encode %.1f, %d steps %.1f, decode %.1f, export %.1f)",
                         list[index].outputPath, t.total, t.encode, list[index].sigmas.count - 1, t.denoise,
                         t.decode, t.export))
            fflush(stdout)
        }
        print(String(format: "batch %.1fs for %d windows (prompt + LoRA once)",
                     Date().timeIntervalSince(batchStart), list.count))
    }
}

/// Build the fixed prompt cache for a Core AI ROI pack without loading the 22B DiT or video VAE.
/// This is intentionally separate from `roi-refine`: a changed training caption must produce a
/// changed prompt embedding and all constants must then be regenerated from that file.
struct ExportROIPromptEmbedding: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "export-roi-prompt",
        abstract: "Encode one ROI restoration prompt with Gemma + the LTX connector only"
    )

    @Option(name: .long, help: "Prompt, exactly as used by training") var prompt: String
    @Option(name: .shortAndLong, help: "Output .safetensors") var output: String
    @Option(name: .long, help: "Local Sulphur/LTX-2.3 unified checkpoint") var ltxWeights: String
    @Option(name: .long, help: "Local Gemma 3 model directory") var gemmaPath: String?
    @Option(name: .long, help: "Tokenizer directory (defaults to --gemma-path)") var tokenizerPath: String?

    mutating func run() async throws {
        let pipeline = LTXPipeline(model: .distilled)
        let printer = DownloadProgressPrinter()
        try await pipeline.loadTextEncoderModels(
            progressCallback: { printer.report($0) },
            gemmaModelPath: gemmaPath,
            tokenizerPath: tokenizerPath,
            ltxWeightsPath: ltxWeights)
        let result = try await pipeline.savePromptEmbedding(prompt, to: output)
        print(String(format: "wrote %@ shape=%@ mean=%.6f std=%.6f", output,
                     String(describing: result.shape), result.mean, result.std))
    }
}

struct ExportMiohPack: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "export-mioh-pack",
        abstract: "Quantize a bf16 LTX-2.3 checkpoint once and write it with its video VAE / connector as one mioh pack"
    )

    @Option(name: .long, help: "bf16 unified checkpoint (e.g. sulphur_distil_bf16.safetensors)")
    var input: String

    @Option(name: .shortAndLong, help: "Output pack .safetensors")
    var output: String

    @Option(name: .long, help: "Quantization: qint8, int4, nvfp4, mxfp8")
    var mode: String = "qint8"

    @Option(name: .long, help: "IC-LoRA to bake into the pack (then run roi-refine without --lora)")
    var lora: String?

    @Option(name: .long, help: "LoRA scale factor")
    var loraScale: Float = 1.0

    mutating func run() async throws {
        guard let quant = TransformerQuantization(rawValue: mode), quant.needsQuantization else {
            throw ValidationError("Invalid mode: \(mode)")
        }
        let pipeline = LTXPipeline(model: .distilled, quantization: LTXQuantizationConfig(transformer: quant))
        let start = Date()
        try await pipeline.loadModels(progressCallback: nil, ltxWeightsPath: input, skipGemma: true)
        if let lora {
            // fused into the quantized layers exactly as roi-refine --lora does at run time; the unfuse
            // originals it keeps are freed with the pipeline after the write
            let fused = try await pipeline.fuseLoRA(from: lora, scale: loraScale)
            print("baked \(fused) LoRA layer-pairs from \(lora)")
        }
        try await pipeline.exportMiohPack(checkpointPath: input, to: output)
        let size = (try FileManager.default.attributesOfItem(atPath: output)[.size] as? Int64) ?? 0
        print(String(format: "wrote %@ (%.1f GB) in %.0fs", output, Double(size) / 1e9, Date().timeIntervalSince(start)))
    }
}

struct ROIRefineCoreAI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "roi-refine-coreai",
        abstract: "ROI refine with the DiT as Core AI assets and the video VAE in MLX (Gemma and the MLX transformer never load)"
    )

    @Option(name: .long, help: "JSON list of jobs: {source, tokenMask, output, seed?} (sigmas come from --constants)")
    var jobs: String

    @Option(name: .long, help: "Directory of the 12 Core AI groupNN.aimodel assets")
    var groups: String

    @Option(name: .long, help: "Precomputed constants .safetensors (export_ltx23_roi_refine_constants.py)")
    var constants: String

    @Option(name: .long, help: "Video VAE weights (.safetensors with the checkpoint's vae.* tensors)")
    var vae: String

    @Option(name: .long, help: "Optional LTX-2.3 latent spatial upscaler: encode at half size, then refine at full size")
    var spatialUpscaler: String?

    @Option(name: .long, help: "Width") var width: Int = 512
    @Option(name: .long, help: "Height") var height: Int = 512
    @Option(name: .long, help: "Frames (8n+1)") var frames: Int = 33
    @Option(name: .long, help: "Output fps") var fps: Double = 30000.0 / 1001.0

    @Flag(name: .long, help: "Debug logging") var debug: Bool = false

    mutating func run() async throws {
        if debug { LTXDebug.enableDebugMode() }
        let specs = try JSONDecoder().decode(
            [ROIRefineJobSpec].self, from: Data(contentsOf: URL(fileURLWithPath: jobs)))
        let list = try specs.map { spec -> ROIRefineJob in
            let data = try Data(contentsOf: URL(fileURLWithPath: spec.tokenMask))
            let mask: [Float] = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            return ROIRefineJob(sourceVideoPath: spec.source, tokenMask: mask, outputPath: spec.output,
                                sigmas: spec.sigmas ?? [], seed: spec.seed ?? 42)
        }
        let pipeline = LTXPipeline(model: .distilled)
        let start = Date()
        try await pipeline.loadVideoVAEOnly(path: vae)
        print(String(format: "VAE loaded in %.1fs", Date().timeIntervalSince(start)))
        fflush(stdout)
        guard #available(macOS 27.0, *) else { throw ValidationError("roi-refine-coreai needs macOS 27 (Core AI)") }
        let batchStart = Date()
        try await pipeline.generateROIRefineCoreAI(
            jobs: list, groupsDirectory: groups, constantsPath: constants, width: width, height: height,
            numFrames: frames, fps: fps, spatialUpscalerPath: spatialUpscaler
        ) { index, t in
            print(String(format: "%@  %.1fs (encode %.1f, denoise %.1f, decode %.1f, export %.1f)",
                         list[index].outputPath, t.total, t.encode, t.denoise, t.decode, t.export))
            fflush(stdout)
        }
        print(String(format: "batch %.1fs for %d windows (Core AI DiT + MLX VAE)",
                     Date().timeIntervalSince(batchStart), list.count))
    }
}

/// One scene request on the server's stdin (one JSON object per line).
struct ROIRefineSceneRequest: Decodable {
    /// raw Float16, frames x 3 x S x S planar RGB in 0...1 (S = 256 for the BasicVSR++ crop; any square side, such
    /// as the canvas side for a structure-guide pack's original crop)
    let restored: String
    /// raw Float32, frames x M x M (M = 256)
    let masks: String
    let frames: Int
    let fps: Double
    /// written as raw Float16, frames x 3 x outputSide x outputSide planar RGB in 0...1
    let output: String
    let seed: UInt64?
    /// true width / height of the square crops (mioh stretches each axis to 256 separately); default 1
    let aspect: Double?
    /// longer side of the scene's crop in source pixels; picks the window side (default 512)
    let cropSide: Int?
    /// side of the returned square frames (512 or 1024; default 512)
    let outputSide: Int?
    /// largest internal LTX canvas (default 512; set 1024 explicitly to permit it)
    let maximumWindowSide: Int?
    /// denoising steps, 1...8 (default 2; needs constants exported with every distilled sigma)
    let steps: Int?
    /// raw Float16 like `restored`: the BasicVSR++ crop for a structure-only guide pack. With it, `restored` holds
    /// the original mosaic crop and the server derives the low-passed reference from this one.
    let structureGuide: String?
    let preserveRestoration: Bool?
    let maximumNoiseSigma: Float?
    /// the scene's first frame in the whole video (frames from its start): the generation noise follows the video's
    /// time, so clips that overlap in the video start from the same noise there. Absent: the scene draws its own noise.
    let noiseOffset: Int?
}

struct ROIRefineServer: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "roi-refine-server",
        abstract: "Resident ROI refine for mioh: loads a refine pack once, then refines one scene per stdin line"
    )

    @Option(name: .long, help: "Refine pack directory (blocks/, vae.safetensors, constants/)")
    var pack: String

    @Flag(name: .long, help: "Debug logging") var debug: Bool = false

    mutating func run() async throws {
        if debug { LTXDebug.enableDebugMode() }
        guard #available(macOS 27.0, *) else { throw ValidationError("roi-refine-server needs macOS 27 (Core AI)") }
        let start = Date()
        let packURL = URL(fileURLWithPath: pack)
        if ROIRefineDedicatedSession.isDedicated(pack: packURL) {
            try await serveDedicated(pack: packURL, start: start)
            return
        }
        let session = try await ROIRefineSession(pack: packURL)
        print(String(format: "ready %.1f", Date().timeIntervalSince(start)))
        fflush(stdout)
        while let line = readLine() {
            guard !line.isEmpty else { continue }
            let tic = Date()
            do {
                let request = try JSONDecoder().decode(ROIRefineSceneRequest.self, from: Data(line.utf8))
                let restoredData = try Data(contentsOf: URL(fileURLWithPath: request.restored))
                let maskData = try Data(contentsOf: URL(fileURLWithPath: request.masks))
                let restored: [Float16] = restoredData.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
                let masks: [Float] = maskData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let guide: [Float16]? = try request.structureGuide.map { path in
                    try Data(contentsOf: URL(fileURLWithPath: path))
                        .withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
                }
                let output = try await session.refineScene(
                    restored: restored, masks: masks, frames: request.frames, fps: request.fps,
                    aspect: request.aspect ?? 1, cropSide: request.cropSide ?? 512,
                    outputSide: request.outputSide ?? ROIRefineSession.outputSide,
                    maximumWindowSide: request.maximumWindowSide ?? 512, seed: request.seed ?? 42,
                    steps: request.steps, structureGuide: guide,
                    preserveRestoration: request.preserveRestoration ?? false, maximumNoiseSigma: request.maximumNoiseSigma ?? 0.5,
                    noiseOffsetFrames: request.noiseOffset)
                try output.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: request.output)) }
                let timing = session.lastSceneTiming
                session.releaseCache()
                print(String(format:
                    "ok %.1f prepare=%.1f encode=%.1f denoise=%.1f decode=%.1f compose=%.1f windows=%d refined=%d",
                    Date().timeIntervalSince(tic), timing.prepare, timing.encode, timing.denoise,
                    timing.decode, timing.compose, timing.windows, timing.refinedWindows)
                    + " guide=\(guide == nil ? "off" : "on")"
                    + " cfg=\(ROIRefineGuidance.current.cfg) stg=\(ROIRefineGuidance.current.stg)"
                    + " rescale=\(ROIRefineGuidance.current.rescale)")
            } catch {
                print("error \(error.localizedDescription.replacingOccurrences(of: "\n", with: " "))")
            }
            fflush(stdout)
        }
    }

    /// The same protocol for a dedicated-DiT pack ("ditBackend": "dedicated-dit"), which has no LTX DiT or constants.
    @available(macOS 27.0, *)
    private func serveDedicated(pack: URL, start: Date) async throws {
        let session = try await ROIRefineDedicatedSession(pack: pack)
        print(String(format: "ready %.1f", Date().timeIntervalSince(start)))
        fflush(stdout)
        while let line = readLine() {
            guard !line.isEmpty else { continue }
            let tic = Date()
            do {
                let request = try JSONDecoder().decode(ROIRefineSceneRequest.self, from: Data(line.utf8))
                func halfs(_ path: String) throws -> [Float16] {
                    try Data(contentsOf: URL(fileURLWithPath: path)).withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
                }
                let masks: [Float] = try Data(contentsOf: URL(fileURLWithPath: request.masks))
                    .withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let output = try await session.refineScene(
                    restored: try halfs(request.restored), masks: masks, frames: request.frames, fps: request.fps,
                    aspect: request.aspect ?? 1, outputSide: request.outputSide ?? ROIRefineSession.outputSide,
                    seed: request.seed ?? 42, steps: request.steps, structureGuide: try request.structureGuide.map(halfs),
                    preserveRestoration: request.preserveRestoration ?? false)
                try output.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: request.output)) }
                let timing = session.lastSceneTiming
                session.releaseCache()
                print(String(format:
                    "ok %.1f prepare=%.1f encode=%.1f denoise=%.1f decode=%.1f compose=%.1f windows=%d refined=%d",
                    Date().timeIntervalSince(tic), timing.prepare, timing.encode, timing.denoise,
                    timing.decode, timing.compose, timing.windows, timing.refinedWindows) + " dit=dedicated")
            } catch {
                print("error \(error.localizedDescription.replacingOccurrences(of: "\n", with: " "))")
            }
            fflush(stdout)
        }
    }
}
