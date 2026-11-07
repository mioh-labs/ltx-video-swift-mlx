import CoreML
import Foundation
@preconcurrency import MLX

/// Read-only, evaluated MLX hand-off to/from the pipeline actor. Neither side
/// mutates the array while ownership is handed to the other side.
struct ROIRefineDecoderBuffer: @unchecked Sendable { let array: MLXArray }

extension LTXPipeline {
    func decodeROIRemainingTile(_ input: ROIRefineDecoderBuffer) -> ROIRefineDecoderBuffer {
        let frames = decodeFrames(latent: input.array)
        MLX.eval(frames)
        return ROIRefineDecoderBuffer(array: frames)
    }
}

/// Matches production's 8-latent tiles / one-latent overlap. A tile is submitted
/// only after every latent in it is immutable, not merely denoised once.
struct ROIStableDecodePlan {
    struct Tile: Equatable, Sendable {
        let start: Int
        let length: Int
        var end: Int { start + length }
    }
    let totalLatents: Int
    let tileSize: Int
    let tiles: [Tile]
    init(totalLatents: Int, tileSize: Int = 8) {
        precondition(totalLatents > 0 && tileSize > 1)
        self.totalLatents = totalLatents
        self.tileSize = tileSize
        var result: [Tile] = [], start = 0
        while start < totalLatents {
            let end = min(start + tileSize, totalLatents)
            result.append(Tile(start: start, length: end - start))
            if end == totalLatents { break }
            start += tileSize - 1
        }
        tiles = result
    }
}

/// Public Core ML API only. All calls are serialized; no MLX array crosses to
/// the worker. CPU_AND_NE excludes GPU but does not itself prove ANE placement.
final class ROIRefineANEDecoder: @unchecked Sendable {
    private let model: MLModel
    private let tailModel: MLModel?
    private let inputLatents: Int
    var tileLatents: Int { inputLatents }
    private let lock = NSLock()
    static let side = 512
    static let plane = side * side

    init(url: URL) async throws {
        let marker = url.appendingPathComponent("ane-decoder.json")
        if FileManager.default.fileExists(atPath: marker.path) {
            let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: marker)) as? [String: Any]
            guard metadata?["version"] as? Int == 2, metadata?["latent_frames"] as? Int == 8,
                  metadata?["strip_height"] as? Int == 40, metadata?["side"] as? Int == 512,
                  metadata?["halo"] as? Int == 8 else {
                throw LTXError.invalidConfiguration("Unsupported spatial-tail ANE decoder manifest")
            }
            model = try await Self.loadSplitModel(url.appendingPathComponent("prefix.mlpackage"),
                input: [1, 128, 8, 16, 16], output: [1, 256, 57, 64, 64], name: "features")
            tailModel = try await Self.loadSplitModel(url.appendingPathComponent("tail.mlpackage"),
                input: [1, 256, 57, 40, 64], output: [1, 3, 57, 320, 512], name: "result")
            inputLatents = 8
            return
        }
        let compiled: URL
        if url.pathExtension == "mlmodelc" {
            compiled = url
        } else {
            compiled = try await MLModel.compileModel(at: url)
        }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let loaded = try MLModel(contentsOf: compiled, configuration: config)
        let input = loaded.modelDescription.inputDescriptionsByName["value"]?.multiArrayConstraint?.shape.map(\.intValue)
        let output = loaded.modelDescription.outputDescriptionsByName["result"]?.multiArrayConstraint?.shape.map(\.intValue)
        guard let input, input.count == 5, [5, 8].contains(input[2]),
              input == [1, 128, input[2], 16, 16],
              output == [1, 3, (input[2] - 1) * 8 + 1, 512, 512] else {
            throw LTXError.invalidConfiguration("ANE VAE needs a fixed 33/57-frame / 512px decoder: \(url.path)")
        }
        model = loaded
        tailModel = nil
        inputLatents = input[2]
        try await Self.verifyPlacement(compiled, config: config)
    }

    private static func loadSplitModel(_ url: URL, input: [Int], output: [Int], name: String) async throws -> MLModel {
        let compiled = try await MLModel.compileModel(at: url)
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let loaded = try MLModel(contentsOf: compiled, configuration: config)
        guard loaded.modelDescription.inputDescriptionsByName["value"]?.multiArrayConstraint?.shape.map(\.intValue) == input,
              loaded.modelDescription.outputDescriptionsByName[name]?.multiArrayConstraint?.shape.map(\.intValue) == output else {
            throw LTXError.invalidConfiguration("ANE spatial-tail shape mismatch: \(url.path)")
        }
        try await verifyPlacement(compiled, config: config)
        return loaded
    }

    private static func verifyPlacement(_ compiled: URL, config: MLModelConfiguration) async throws {
        let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: config)
        guard case .program(let program) = plan.modelStructure else {
            throw LTXError.invalidConfiguration("ANE VAE must be an ML Program")
        }
        var convolutions = 0, aneConvolutions = 0
        func inspect(_ block: MLModelStructure.Program.Block) {
            for op in block.operations {
                if op.operatorName == "conv" || op.operatorName.hasSuffix(".conv") {
                    convolutions += 1
                    if let usage = plan.deviceUsage(for: op), case .neuralEngine = usage.preferred {
                        aneConvolutions += 1
                    }
                }
                for nested in op.blocks { inspect(nested) }
            }
        }
        for function in program.functions.values { inspect(function.block) }
        guard convolutions > 0, convolutions == aneConvolutions else {
            throw LTXError.invalidConfiguration(
                "ANE VAE rejected: only \(aneConvolutions)/\(convolutions) convolutions assigned to ANE")
        }
    }

    /// Full tiles only: the VAE is noncausal, so padding a short tail is unsafe.
    /// Returns normalized planar [3,F,512,512], clipped exactly once.
    func decode(_ values: [Float], latents: Int) throws -> [Float] {
        try Task.checkCancellation()
        guard latents == inputLatents, values.count == 128 * latents * 256 else {
            throw LTXError.invalidConfiguration("ANE VAE latent tile shape mismatch")
        }
        return try lock.withLock {
            let input = try MLMultiArray(shape: [1, 128, inputLatents, 16, 16].map { NSNumber(value: $0) }, dataType: .float32)
            let pointer = input.dataPointer.bindMemory(to: Float.self, capacity: input.count)
            for c in 0..<128 {
                for t in 0..<inputLatents {
                    let source = (c * latents + min(t, latents - 1)) * 256
                    values.withUnsafeBufferPointer {
                        pointer.advanced(by: (c * inputLatents + t) * 256).update(from: $0.baseAddress! + source, count: 256)
                    }
                }
            }
            let features = try MLDictionaryFeatureProvider(dictionary: ["value": input])
            let prediction = try model.prediction(from: features)
            try Task.checkCancellation()
            let frames = (latents - 1) * 8 + 1
            var result = [Float](repeating: 0, count: 3 * frames * Self.plane)
            if let tailModel {
                guard let packed = prediction.featureValue(for: "features")?.multiArrayValue,
                      packed.dataType == .float16 else {
                    throw LTXError.invalidConfiguration("ANE prefix requires float16 features")
                }
                // Retain the prefix's full spatial context. Each strided view
                // borrows it without a second full feature-buffer allocation.
                for strip in 0..<2 {
                    try Task.checkCancellation()
                    let raw: MLMultiArray = try withExtendedLifetime(packed) {
                        let pointer = packed.dataPointer.advanced(
                            by: strip * 24 * packed.strides[3].intValue * MemoryLayout<Float16>.stride)
                        let view = try MLMultiArray(dataPointer: pointer,
                            shape: [1, 256, 57, 40, 64], dataType: .float16,
                            strides: packed.strides, deallocator: nil)
                        let feed = try MLDictionaryFeatureProvider(dictionary: ["value": view])
                        guard let raw = try tailModel.prediction(from: feed).featureValue(for: "result")?.multiArrayValue else {
                            throw LTXError.invalidConfiguration("ANE VAE tail has no result")
                        }
                        return raw
                    }
                    try Self.copyPixels(raw, into: &result, frames: frames,
                        sourceRow: strip * 64, destinationRow: strip * 256, rows: 256)
                }
            } else {
                guard let raw = prediction.featureValue(for: "result")?.multiArrayValue else {
                    throw LTXError.invalidConfiguration("ANE VAE has no result")
                }
                try Self.copyPixels(raw, into: &result, frames: frames, sourceRow: 0, destinationRow: 0, rows: 512)
            }
            try Task.checkCancellation()
            return result
        }
    }

    private static func copyPixels(_ output: MLMultiArray, into result: inout [Float], frames: Int,
                                   sourceRow: Int, destinationRow: Int, rows: Int) throws {
            let strides = output.strides.map(\.intValue)
            let fp32 = output.dataType == .float32 ? output.dataPointer.assumingMemoryBound(to: Float.self) : nil
            let fp16 = output.dataType == .float16 ? output.dataPointer.assumingMemoryBound(to: Float16.self) : nil
            guard fp32 != nil || fp16 != nil else {
                throw LTXError.invalidConfiguration("ANE VAE output must be float16 or float32")
            }
            var finite = true
            for c in 0..<3 {
                for t in 0..<frames {
                    for y in 0..<rows {
                        let source = c * strides[1] + t * strides[2] + (sourceRow + y) * strides[3]
                        let destination = ((c * frames + t) * Self.side + destinationRow + y) * Self.side
                        for x in 0..<Self.side {
                            let offset = source + x * strides[4]
                            let raw = fp32.map { $0[offset] } ?? Float(fp16![offset])
                            finite = finite && raw.isFinite
                            result[destination + x] = min(1, max(0, (raw + 1) / 2))
                        }
                    }
                }
            }
            guard finite else { throw LTXError.invalidConfiguration("ANE VAE produced non-finite pixels") }
    }
}

/// Exactly one in-flight tile; backpressure is applied before copying another.
/// Accumulates only final output plus that tile, not a queue of scene windows.
final class ROIRefineANEDecodeStream {
    private let decodeTile: @Sendable ([Float], Int) throws -> [Float]
    private let side: Int
    private let plan: ROIStableDecodePlan
    private var next = 0
    private var pending: (ROIStableDecodePlan.Tile, Task<([Float], TimeInterval), Error>)?
    private var output: [Float]
    private(set) var workSeconds: TimeInterval = 0
    private(set) var waitSeconds: TimeInterval = 0

    convenience init(decoder: ROIRefineANEDecoder, totalLatents: Int) {
        self.init(totalLatents: totalLatents, side: 512, tileSize: decoder.tileLatents) { try decoder.decode($0, latents: $1) }
    }

    init(totalLatents: Int, side: Int, tileSize: Int = 8,
         decodeTile: @escaping @Sendable ([Float], Int) throws -> [Float]) {
        precondition(side > 0)
        self.decodeTile = decodeTile
        self.side = side
        plan = ROIStableDecodePlan(totalLatents: totalLatents, tileSize: tileSize)
        output = [Float](repeating: 0, count: 3 * ((totalLatents - 1) * 8 + 1) * side * side)
    }

    func cancel() { pending?.1.cancel() }
    deinit { cancel() }

    private func collect() async throws {
        guard let (tile, task) = pending else { return }
        let start = Date()
        let (pixels, seconds) = try await withTaskCancellationHandler {
            try await task.value
        } onCancel: { task.cancel() }
        try Task.checkCancellation()
        waitSeconds += Date().timeIntervalSince(start)
        workSeconds += seconds
        try store(pixels, tile: tile)
        pending = nil
    }

    private func store(_ pixels: [Float], tile: ROIStableDecodePlan.Tile) throws {
        let frames = (tile.length - 1) * 8 + 1
        let totalFrames = (plan.totalLatents - 1) * 8 + 1
        // overlap=1 latent means one pixel frame. MLX linspace(0,1,count:1)
        // keeps the preceding tile's pixel at this boundary, so skip this one.
        let leading = tile.start == 0 ? 0 : 1
        let plane = side * side
        guard pixels.count == 3 * frames * plane else {
            throw LTXError.invalidConfiguration("ANE VAE decoded tile size mismatch")
        }
        for c in 0..<3 {
            let source = (c * frames + leading) * plane
            let destination = (c * totalFrames + tile.start * 8 + leading) * plane
            let count = (frames - leading) * plane
            output.replaceSubrange(destination..<destination + count, with: pixels[source..<source + count])
        }
    }

    func submitReady(latent: MLXArray, finalized: Int) async throws {
        while next < plan.tiles.count, plan.tiles[next].length == plan.tileSize, plan.tiles[next].end <= finalized {
            try Task.checkCancellation()
            try await collect()
            let tile = plan.tiles[next]
            // Match production's bf16 latent input before crossing the CPU boundary.
            let values = latent[0..., 0..., tile.start..<tile.end, 0..., 0...]
                .asType(.bfloat16).asType(.float32).asArray(Float.self)
            let decodeTile = self.decodeTile
            let task = Task.detached(priority: .userInitiated) {
                let start = Date()
                let result = try decodeTile(values, tile.length)
                return (result, Date().timeIntervalSince(start))
            }
            pending = (tile, task)
            next += 1
        }
    }

    func finish(latent: MLXArray,
                tailDecode: (@Sendable (ROIRefineDecoderBuffer) async throws -> ROIRefineDecoderBuffer)? = nil) async throws -> MLXArray {
        // Do not enqueue slow ANE work once DiT is finished. Keep the remaining
        // full tiles as well as a short tail on the original GPU decoder, hiding
        // these behind the final in-flight ANE tile where possible.
        if next < plan.tiles.count {
            guard let tailDecode else {
                throw LTXError.invalidConfiguration("Remaining VAE tiles require the original MLX decoder")
            }
            for tile in plan.tiles[next...] {
                try Task.checkCancellation()
                let input = latent[0..., 0..., tile.start..<tile.end, 0..., 0...].asType(.bfloat16)
                MLX.eval(input)
                let decoded = try await tailDecode(ROIRefineDecoderBuffer(array: input)).array
                try store(decoded.transposed(3, 0, 1, 2).asType(.float32).asArray(Float.self), tile: tile)
            }
            next = plan.tiles.count
        }
        try await collect()
        try Task.checkCancellation()
        let frames = (plan.totalLatents - 1) * 8 + 1
        return MLXArray(output, [3, frames, side, side]).transposed(1, 2, 3, 0)
    }
}
