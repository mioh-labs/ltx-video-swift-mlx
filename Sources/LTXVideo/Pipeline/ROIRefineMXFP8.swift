// Resident MXFP8 base projections with separate, unquantized LoRA.
// Public Metal 4.1 TensorOps + MLX; no Python worker or expanded base weights.
import Darwin
import Foundation
import Metal
import QuartzCore
@preconcurrency import MLX
import MLXNN

@available(macOS 27.0, *)
final class ROIRefineMXFP8: @unchecked Sendable {
    private struct Layer: Decodable { let prefix: String; let path: String }
    private struct Entry: Decodable { let name: String; let path: String; let n: Int; let k: Int }
    /// `baked`: the LoRA (loraSHA256) was added into the base weights before the MXFP8 quantisation, so the layers carry no adapter.
    private struct Catalog: Decodable { let format: String; let loraSHA256: String; let baked: Bool?; let layers: [Layer]; let linears: [Entry] }
    private struct Projection {
        let n: Int, k: Int
        let packed: any MTLBuffer, scales: any MTLBuffer, bias: any MTLBuffer
    }
    private let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let tile: Int
    private let rowTile: Int
    private let threads: Int
    /// LTX_ROI_MXFP8_ORDER=rows: the 64x64 kernel whose grid walks the activation row tiles first, so neighbouring
    /// threadgroups share a weight column block (17-23% faster per projection on M5 Pro, bit-identical output).
    private let rowsFirst: Bool
    private let kernel: any MTLComputePipelineState
    private let catalog: Catalog
    private let weights: [[String: MLXArray]]
    private let projections: [String: Projection]
    private let profilePath = ProcessInfo.processInfo.environment["LTX_ROI_MXFP8_PROFILE"]
    /// Experiment: the reference rows go through this many layers only (nil: all layers).
    static let referenceLayers = ProcessInfo.processInfo.environment["LTX_ROI_REFERENCE_LAYERS"].flatMap(Int.init)
    private var profile: [String: Double] = [:]
    private var profileCalls = 0
    private var profileRuns = 0
    private func stamp() -> Double { profilePath == nil ? 0 : Date.timeIntervalSinceReferenceDate }
    private func record(_ name: String, _ start: Double) {
        guard profilePath != nil else { return }
        profile[name, default: 0] += Date.timeIntervalSinceReferenceDate - start
    }
    private func saveProfile() {
        guard let profilePath else { return }
        profileRuns += 1
        let payload: [String: Any] = ["calls": profileCalls, "runs": profileRuns, "seconds": profile]
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys, .prettyPrinted]) {
            try? data.write(to: URL(fileURLWithPath: profilePath), options: .atomic)
        }
    }

    private static func fail(_ text: String) -> LTXError {
        .invalidConfiguration("MXFP8: " + text)
    }

    init(directory: URL) throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple10),
              let queue = device.makeCommandQueue() else {
            throw Self.fail("requires an M5/A19-class Apple GPU; choose the Core AI pack on this device")
        }
        self.device = device
        self.queue = queue
        let environment = ProcessInfo.processInfo.environment
        let libraryURL = environment["LTX_ROI_MXFP8_METALLIB"].map { URL(fileURLWithPath: $0) }
            ?? directory.appendingPathComponent("kernels-direct.metallib")
        let library = try device.makeLibrary(URL: libraryURL)
        let requestedTile = environment["LTX_ROI_MXFP8_TILE"] ?? "auto"
        guard ["auto", "32", "64", "128x64"].contains(requestedTile) else {
            throw Self.fail("LTX_ROI_MXFP8_TILE must be auto, 32, 64 or 128x64")
        }
        let largest = requestedTile == "auto" || requestedTile == "128x64"
            ? library.makeFunction(name: "mx_linear_direct_128x64") : nil
        let wider = requestedTile == "32" ? nil : library.makeFunction(name: "mx_linear_direct_64x64")
        if requestedTile == "128x64", largest == nil { throw Self.fail("128x64 kernel not found in metallib") }
        if requestedTile == "64", wider == nil { throw Self.fail("64x64 kernel not found in metallib") }
        tile = largest != nil || wider != nil ? 64 : 32
        rowTile = largest != nil ? 128 : tile
        threads = largest != nil ? 256 : 128
        guard var function = largest ?? wider ?? library.makeFunction(name: "mx_linear_direct") else {
            throw Self.fail("missing mx_linear_direct kernel")
        }
        let order = environment["LTX_ROI_MXFP8_ORDER"] ?? "columns"
        guard ["columns", "rows"].contains(order) else { throw Self.fail("LTX_ROI_MXFP8_ORDER must be columns or rows") }
        rowsFirst = order == "rows"
        if rowsFirst {
            guard largest == nil, wider != nil, let rows = library.makeFunction(name: "mx_linear_direct_64x64_rows") else {
                throw Self.fail("LTX_ROI_MXFP8_ORDER=rows needs the 64x64 tile and mx_linear_direct_64x64_rows in the metallib")
            }
            function = rows
        }
        kernel = try device.makeComputePipelineState(function: function)
        catalog = try JSONDecoder().decode(Catalog.self,
            from: Data(contentsOf: directory.appendingPathComponent("catalog.json")))
        guard catalog.format == "mioh-mxfp8-e4m3-k32-v1", catalog.loraSHA256.count == 64,
              (1 ... 48).contains(catalog.layers.count),
              catalog.layers.enumerated().allSatisfy({ $0.element.prefix == "layer\($0.offset)." }),
              catalog.linears.count == 10 * catalog.layers.count,
              Set(catalog.linears.map(\.name)).count == 10 * catalog.layers.count else {
            throw Self.fail("catalog must cover 1...48 consecutive layers, ten distinct base projections each")
        }
        layerCount = catalog.layers.count
        referenceKV = Array(repeating: nil, count: layerCount)
        // Catalog paths must be relative and remain inside this portable pack.
        func resolved(_ path: String) throws -> URL {
            let value = directory.appendingPathComponent(path).standardizedFileURL.resolvingSymlinksInPath()
            let root = directory.standardizedFileURL.resolvingSymlinksInPath().path + "/"
            guard !path.hasPrefix("/"), value.path.hasPrefix(root) else {
                throw Self.fail("payload escapes pack: \(path)")
            }
            return value
        }
        func mapped(_ url: URL, bytes: Int) throws -> any MTLBuffer {
            let fd = open(url.path, O_RDONLY)
            guard fd >= 0 else { throw Self.fail("cannot open \(url.path)") }
            defer { close(fd) }
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_size == bytes, bytes > 0 else {
                throw Self.fail("incorrect payload size: \(url.lastPathComponent)")
            }
            let page = Int(getpagesize()), padded = (bytes + page - 1) / page * page
            let pointer = mmap(nil, padded, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0)
            guard pointer != MAP_FAILED, let pointer else { throw Self.fail("mmap failed") }
            guard let buffer = device.makeBuffer(bytesNoCopy: pointer, length: padded,
                options: .storageModeShared, deallocator: { munmap($0, $1) }) else {
                munmap(pointer, padded)
                throw Self.fail("cannot map weight buffer")
            }
            return buffer
        }
        var projections: [String: Projection] = [:]
        for entry in catalog.linears {
            guard entry.n > 0, entry.n <= 16384, entry.n % 32 == 0,
                  entry.k > 0, entry.k <= 16384, entry.k % 128 == 0 else {
                throw Self.fail("invalid projection shape: \(entry.name)")
            }
            let path = try resolved(entry.path)
            projections[entry.name] = try Projection(n: entry.n, k: entry.k,
                packed: mapped(path.appendingPathComponent("q.bin"), bytes: entry.n * entry.k),
                scales: mapped(path.appendingPathComponent("scales.bin"), bytes: entry.n * entry.k / 32),
                bias: mapped(path.appendingPathComponent("bias.bin"), bytes: entry.n * 2))
        }
        self.projections = projections
        let baked = catalog.baked == true
        weights = try catalog.layers.map { spec in
            let loaded = try loadArrays(url: resolved(spec.path).appendingPathComponent("rest.safetensors"))
            // A missing adapter must never quietly become a base-only model: a pack either carries every adapter
            // or says it is baked, and a baked pack must carry none (a stray one would be applied twice).
            for name in ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
                         "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
                         "ff.net.0.proj", "ff.net.2"] {
                if baked {
                    guard projections[spec.prefix + name] != nil,
                          loaded[name + ".lora_down"] == nil, loaded[name + ".lora_up"] == nil else {
                        throw Self.fail("baked pack with a missing projection or a stray LoRA: \(spec.prefix + name)")
                    }
                    continue
                }
                guard projections[spec.prefix + name] != nil,
                      let down = loaded[name + ".lora_down"], let up = loaded[name + ".lora_up"],
                      down.ndim == 2, up.ndim == 2, down.dim(0) == up.dim(1),
                      down.dim(1) == projections[spec.prefix + name]!.k,
                      up.dim(0) == projections[spec.prefix + name]!.n else {
                    throw Self.fail("missing/mismatched base or separate LoRA: \(spec.prefix + name)")
                }
            }
            let shapes = ["scale_shift_table": [9, 4096], "prompt_scale_shift_table": [2, 4096],
                          "attn1.q_norm.weight": [4096], "attn1.k_norm.weight": [4096],
                          "attn2.q_norm.weight": [4096], "attn2.k_norm.weight": [4096],
                          "attn1.to_gate_logits.weight": [32, 4096], "attn1.to_gate_logits.bias": [32],
                          "attn2.to_gate_logits.weight": [32, 4096], "attn2.to_gate_logits.bias": [32]]
            for (name, shape) in shapes where loaded[name]?.shape != shape {
                throw Self.fail("missing/mismatched residual weight: \(spec.prefix + name)")
            }
            eval(Array(loaded.values))
            return loaded
        }
        FileHandle.standardError.write(Data("ROI Refine: native MXFP8 DiT, \(catalog.layers.count) resident layers, \(baked ? "LoRA baked in" : "separate LoRA"), Metal 4.1 + MLX; tile \(rowTile)x\(tile)\(rowsFirst ? ", row tiles first" : ""); GPU resources \(device.currentAllocatedSize) bytes\n".utf8))
    }

    private func linear(_ x: MLXArray, _ name: String, layer: Int) throws -> MLXArray {
        try linears([(x, name)], layer: layer)[0]
    }

    /// Several projections of one layer in one command buffer and one wait (LTX_ROI_MXFP8_BATCH=0: one per call).
    /// Inputs that are the same array are converted once. Each projection's output is the same as `linear` alone.
    private static let batchProjections = ProcessInfo.processInfo.environment["LTX_ROI_MXFP8_BATCH"] != "0"
    private func linears(_ items: [(x: MLXArray, name: String)], layer: Int) throws -> [MLXArray] {
        if !Self.batchProjections, items.count > 1 {
            return try items.map { try linears([$0], layer: layer)[0] }
        }
        try Task.checkCancellation()
        let w = weights[layer]
        var outputs = [MLXArray?](repeating: nil, count: items.count)
        var native: [(index: Int, input: Int, projection: Projection, output: MLXArray)] = []
        var inputs: [(source: MLXArray, converted: MLXArray)] = []
        for (index, item) in items.enumerated() {
            guard let p = projections[catalog.layers[layer].prefix + item.name] else { continue }
            let x = item.x
            guard x.ndim == 2, x.dim(1) == p.k, x.dim(0) > 0, x.dim(0) % 32 == 0 else {
                throw Self.fail("unsupported activation shape \(x.shape) for \(item.name)")
            }
            let input: Int
            if let found = inputs.firstIndex(where: { $0.source === x }) {
                input = found
            } else {
                inputs.append((x, x.asType(.bfloat16).asType(.float16).contiguous()))
                input = inputs.count - 1
            }
            native.append((index, input, p, MLXArray.zeros([x.dim(0), p.n], dtype: .uint16)))
        }
        if !native.isEmpty {
            let boundaryStart = stamp()
            let evalStart = stamp()
            eval(inputs.map(\.converted) + native.map(\.output))
            record("input_eval_including_pending_MLX", evalStart)
            let bridgeStart = stamp()
            var inputBuffers: [any MTLBuffer] = []
            for value in inputs {
                guard let buffer = value.converted.asMTLBuffer(device: device, noCopy: true) else {
                    throw Self.fail("unavailable GPU buffer")
                }
                inputBuffers.append(buffer)
            }
            var outputBuffers: [any MTLBuffer] = []
            for item in native {
                guard let buffer = item.output.asMTLBuffer(device: device, noCopy: true) else {
                    throw Self.fail("unavailable GPU buffer")
                }
                outputBuffers.append(buffer)
            }
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                throw Self.fail("unavailable GPU command")
            }
            record("buffer_bridge", bridgeStart)
            let encodeStart = stamp()
            encoder.setComputePipelineState(kernel)
            for (slot, item) in native.enumerated() {
                let p = item.projection, rows = items[item.index].x.dim(0)
                for (index, buffer) in [inputBuffers[item.input], p.packed, p.scales, p.bias, outputBuffers[slot]].enumerated() {
                    encoder.setBuffer(buffer, offset: 0, index: index)
                }
                var dims = SIMD4<UInt32>(UInt32(rows), UInt32(p.n), UInt32(p.k), 0)
                encoder.setBytes(&dims, length: 16, index: 5)
                let columnTiles = (p.n + tile - 1) / tile, rowTiles = (rows + rowTile - 1) / rowTile
                encoder.dispatchThreadgroups(rowsFirst
                    ? MTLSize(width: rowTiles, height: columnTiles, depth: 1)
                    : MTLSize(width: columnTiles, height: rowTiles, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            }
            encoder.endEncoding()
            record("encode_CPU", encodeStart)
            let waitStart = stamp()
            // Unique evaluated MLX buffers remain alive and unmodified until Metal completes.
            var committedAt = 0.0, completedAt = 0.0
            withExtendedLifetime((inputs, native, inputBuffers, outputBuffers)) {
                committedAt = CACurrentMediaTime()
                command.commit()
                command.waitUntilCompleted()
                completedAt = CACurrentMediaTime()
            }
            record("commit_and_wait_wall", waitStart)
            if profilePath != nil {
                profile["gpu_start_latency", default: 0] += max(0, command.gpuStartTime - committedAt)
                profile["completion_notice_latency", default: 0] += max(0, completedAt - command.gpuEndTime)
                profile["TensorOps_GPU", default: 0] += command.gpuEndTime - command.gpuStartTime
                profileCalls += 1
            }
            record("linear_boundary_wall", boundaryStart)
            if let error = command.error { throw error }
            for item in native { outputs[item.index] = item.output.view(dtype: .bfloat16) }
        }
        return try items.enumerated().map { index, item in
            let x = item.x, name = item.name
            var out: MLXArray
            if let native = outputs[index] {
                out = native
            } else {
                guard let weight = w[name + ".weight"], let bias = w[name + ".bias"] else {
                    throw Self.fail("missing projection \(name)")
                }
                out = addMM(bias, x, weight.T)
            }
            if let down = w[name + ".lora_down"], let up = w[name + ".lora_up"] {
                if down.dtype == .float32 {
                    out = (out.asType(.float32) + matmul(matmul(x.asType(.float32), down.T), up.T)).asType(out.dtype)
                } else {
                    out = out + matmul(matmul(x, down.T), up.T)
                }
            }
            return out
        }
    }

    private func rms(_ x: MLXArray, weight: MLXArray? = nil) -> MLXArray {
        let f = x.asType(.float32)
        var out = f * rsqrt((f * f).mean(axis: -1, keepDims: true) + 1e-6)
        if let weight { out = out * weight.asType(.float32) }
        return out.asType(x.dtype)
    }

    /// Elementwise chains as single compiled kernels (same arithmetic and dtypes as the plain ops, fewer passes over
    /// the activations). LTX_ROI_FUSE=0 runs the plain ops.
    private static let fuse = ProcessInfo.processInfo.environment["LTX_ROI_FUSE"] != "0"
    private static let fusedNormModulate = compile(shapeless: true) { (x: MLXArray, scale: MLXArray, shift: MLXArray) -> MLXArray in
        let f = x.asType(.float32)
        let normalized = (f * rsqrt((f * f).mean(axis: -1, keepDims: true) + 1e-6)).asType(x.dtype)
        return normalized * (1 + scale) + shift
    }
    private static let fusedNormWeighted = compile(shapeless: true) { (x: MLXArray, weight: MLXArray) -> MLXArray in
        let f = x.asType(.float32)
        return ((f * rsqrt((f * f).mean(axis: -1, keepDims: true) + 1e-6)) * weight.asType(.float32)).asType(x.dtype)
    }
    private static let fusedGatedResidual = compile(shapeless: true) { (hidden: MLXArray, update: MLXArray, gate: MLXArray) -> MLXArray in
        hidden + update * gate
    }
    private static let fusedRotate = compile(shapeless: false) { (value: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray in
        let pair = value.split(parts: 2, axis: -1)
        return concatenated([pair[0] * cosine - pair[1] * sine, pair[0] * sine + pair[1] * cosine], axis: -1)
    }
    private func normModulate(_ x: MLXArray, scale: MLXArray, shift: MLXArray) -> MLXArray {
        Self.fuse ? Self.fusedNormModulate(x, scale, shift) : rms(x) * (1 + scale) + shift
    }
    private func residual(_ hidden: MLXArray, _ update: MLXArray, gate: MLXArray) -> MLXArray {
        Self.fuse ? Self.fusedGatedResidual(hidden, update, gate) : hidden + update * gate
    }

    /// Reference-token cache (opt-in, LTX_ROI_REFERENCE_CACHE=1): the rows after the first `target` are the appended
    /// reference tokens, always clean (as many as the target rows, or fewer for a downscaled reference). `store` runs every row and keeps the reference half's self-attention keys and
    /// values per layer; `use` then runs only the target half and attends over its own keys plus the stored ones.
    /// The reference rows' hidden states are not recomputed, so they keep the step-0 view of the target (approximate).
    enum ReferenceCache {
        case store(key: Int, target: Int)
        case use(key: Int, target: Int)
    }
    /// The layers of this pack: 48 for the full model, fewer for a pack whose layers were removed and retrained.
    let layerCount: Int
    private var referenceKV: [(k: MLXArray, v: MLXArray)?]
    private var referenceKVKey: Int?
    /// Measurement only (LTX_ROI_SKIP_LAYERS="5,8,11"): layers that are not run. Quality is not meant to hold.
    private let skippedLayers: Set<Int> = Set((ProcessInfo.processInfo.environment["LTX_ROI_SKIP_LAYERS"] ?? "")
        .split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })
    private var referenceKVRows = 0
    func releaseReferenceCache() {
        referenceKV = Array(repeating: nil, count: layerCount)
        referenceKVKey = nil
        referenceKVRows = 0
    }

    private func attention(_ x: MLXArray, context: MLXArray, name: String, layer: Int,
                           cosine: MLXArray? = nil, sine: MLXArray? = nil, skip: Bool = false,
                           cacheMode: ReferenceCache? = nil) throws -> MLXArray {
        let n = x.dim(0), w = weights[layer]
        let projected = try linears([(x, name + ".to_q"), (context, name + ".to_k"), (context, name + ".to_v")], layer: layer)
        func headNorm(_ value: MLXArray, _ weight: MLXArray?) -> MLXArray {
            if Self.fuse, let weight { return Self.fusedNormWeighted(value, weight) }
            return rms(value, weight: weight)
        }
        var q = headNorm(projected[0], w[name + ".q_norm.weight"]).reshaped([n, 32, 128]).transposed(1, 0, 2)
        var k = headNorm(projected[1], w[name + ".k_norm.weight"]).reshaped([-1, 32, 128]).transposed(1, 0, 2)
        var v = projected[2].reshaped([-1, 32, 128]).transposed(1, 0, 2)
        if let cosine, let sine {
            func rotate(_ value: MLXArray) -> MLXArray {
                if Self.fuse { return Self.fusedRotate(value, cosine, sine) }
                let pair = value.split(parts: 2, axis: -1)
                return concatenated([pair[0] * cosine - pair[1] * sine,
                                     pair[0] * sine + pair[1] * cosine], axis: -1)
            }
            q = rotate(q); k = rotate(k)
        }
        switch cacheMode {
        case .store?:
            let half = referenceKVRows
            referenceKV[layer] = (k[0..., half..., 0...].contiguous(), v[0..., half..., 0...].contiguous())
        case .use?:
            guard let cached = referenceKV[layer] else { throw Self.fail("reference cache is missing layer \(layer)") }
            k = concatenated([k, cached.k], axis: 1)
            v = concatenated([v, cached.v], axis: 1)
        case nil:
            break
        }
        var attended = MLXFast.scaledDotProductAttention(queries: q.expandedDimensions(axis: 0),
            keys: k.expandedDimensions(axis: 0), values: v.expandedDimensions(axis: 0),
            scale: Float(1 / sqrt(128.0)), mask: nil)[0]
        // ltx-core STG replaces attention with V before the gate; it does not erase the residual.
        if skip { attended = v }
        let gate = try 2 * sigmoid(linear(x, name + ".to_gate_logits", layer: layer))
        return try linear((attended.transposed(1, 0, 2) * gate.expandedDimensions(axis: -1))
            .reshaped([n, 4096]), name + ".to_out.0", layer: layer)
    }

    func run(x: MLXArray, modulation: MLXArray, rowSelect: MLXArray, promptModulation: MLXArray,
             context: MLXArray, cosine: MLXArray, sine: MLXArray, stgBlocks: Set<Int>,
             paired: Bool = false, skip: Bool = false, referenceCache: ReferenceCache? = nil) throws -> (MLXArray, MLXArray?) {
        let runStart = stamp()
        defer { record("run_wall", runStart); saveProfile() }
        guard !stgBlocks.isEmpty, stgBlocks.allSatisfy({ (0..<layerCount).contains($0) }) else {
            throw Self.fail("invalid STG blocks")
        }
        var cacheMode = paired || skip ? nil : referenceCache
        var x = x, rowSelect = rowSelect, cosine = cosine, sine = sine
        let totalRows = x.dim(0)
        if case .store(let key, let target)? = cacheMode {
            guard target > 0, target < totalRows, target % 32 == 0 else {
                return try run(x: x, modulation: modulation, rowSelect: rowSelect, promptModulation: promptModulation, context: context, cosine: cosine, sine: sine, stgBlocks: stgBlocks, paired: paired, skip: skip)
            }
            releaseReferenceCache()
            referenceKVKey = key
            referenceKVRows = target
        } else if case .use(let key, let target)? = cacheMode {
            guard referenceKVKey == key, referenceKVRows == target, referenceKV.enumerated().allSatisfy({ $0.element != nil || skippedLayers.contains($0.offset) }) else {
                throw Self.fail("reference cache does not belong to this window")
            }
            let half = target
            x = x[0 ..< half]; rowSelect = rowSelect[0 ..< half]
            cosine = cosine[0..., 0 ..< half, 0...]; sine = sine[0..., 0 ..< half, 0...]
        }
        let m = modulation.asType(.bfloat16), rows = rowSelect.asType(.bfloat16)
        let pm = promptModulation.asType(.bfloat16), ctx = context.asType(.bfloat16)
        let c = cosine.asType(.bfloat16), s = sine.asType(.bfloat16)
        func segment(_ start: MLXArray, _ range: Range<Int>, perturbed: Bool) throws -> MLXArray {
            var hidden = start
            for layer in range {
                try Task.checkCancellation()
                if skippedLayers.contains(layer) { continue }
                let w = weights[layer]
                guard let table = w["scale_shift_table"], let prompt = w["prompt_scale_shift_table"] else {
                    throw Self.fail("missing modulation tables")
                }
                let ada = (table.asType(.float32).expandedDimensions(axis: 0) + m.asType(.float32)).asType(hidden.dtype)
                let perToken = matmul(rows, ada.reshaped([ada.dim(0), -1])).reshaped([-1, 9, 4096])
                let normalized = normModulate(hidden, scale: perToken[0..., 1, 0...], shift: perToken[0..., 0, 0...])
                hidden = try residual(hidden, attention(normalized, context: normalized, name: "attn1", layer: layer,
                    cosine: c, sine: s, skip: perturbed && stgBlocks.contains(layer), cacheMode: cacheMode), gate: perToken[0..., 2, 0...])
                let promptParts = (prompt + pm).split(parts: 2, axis: 0).map { $0.squeezed(axis: 0) }
                hidden = try residual(hidden, attention(normModulate(hidden, scale: perToken[0..., 7, 0...], shift: perToken[0..., 6, 0...]),
                    context: ctx * (1 + promptParts[1]) + promptParts[0], name: "attn2", layer: layer), gate: perToken[0..., 8, 0...])
                let ff = try MLXNN.geluApproximate(linear(normModulate(hidden, scale: perToken[0..., 4, 0...], shift: perToken[0..., 3, 0...]),
                    "ff.net.0.proj", layer: layer))
                hidden = try residual(hidden, linear(ff, "ff.net.2", layer: layer), gate: perToken[0..., 5, 0...])
            }
            // Checked per segment, not per projection: NaN and Inf carry through to the hidden state.
            let finite = isFinite(hidden).all()
            if case .store? = cacheMode {
                eval([hidden, finite] + range.filter { !skippedLayers.contains($0) }.flatMap { [referenceKV[$0]!.k, referenceKV[$0]!.v] })
            } else {
                eval(hidden, finite)
            }
            guard finite.item(Bool.self) else { throw Self.fail("nonfinite hidden state") }
            return hidden
        }
        if paired {
            let branch = stgBlocks.min()!
            let common = try segment(x.asType(.bfloat16), 0..<branch, perturbed: false)
            let conditional = try segment(common, branch..<layerCount, perturbed: false)
            let perturbed = try segment(common, branch..<layerCount, perturbed: true)
            return (conditional.asType(.float32), perturbed.asType(.float32))
        }
        // the same layers as `segment` on given rows (no cache, no STG pairing)
        func segmentRows(_ start: MLXArray, _ range: Range<Int>, rows: MLXArray, c: MLXArray, s: MLXArray,
                         perturbed: Bool) throws -> MLXArray {
            var hidden = start
            for layer in range {
                try Task.checkCancellation()
                if skippedLayers.contains(layer) { continue }
                let w = weights[layer]
                guard let table = w["scale_shift_table"], let prompt = w["prompt_scale_shift_table"] else {
                    throw Self.fail("missing modulation tables")
                }
                let ada = (table.asType(.float32).expandedDimensions(axis: 0) + m.asType(.float32)).asType(hidden.dtype)
                let perToken = matmul(rows, ada.reshaped([ada.dim(0), -1])).reshaped([-1, 9, 4096])
                let normalized = normModulate(hidden, scale: perToken[0..., 1, 0...], shift: perToken[0..., 0, 0...])
                hidden = try residual(hidden, attention(normalized, context: normalized, name: "attn1", layer: layer,
                    cosine: c, sine: s, skip: perturbed && stgBlocks.contains(layer), cacheMode: nil), gate: perToken[0..., 2, 0...])
                let promptParts = (prompt + pm).split(parts: 2, axis: 0).map { $0.squeezed(axis: 0) }
                hidden = try residual(hidden, attention(normModulate(hidden, scale: perToken[0..., 7, 0...], shift: perToken[0..., 6, 0...]),
                    context: ctx * (1 + promptParts[1]) + promptParts[0], name: "attn2", layer: layer), gate: perToken[0..., 8, 0...])
                let ff = try MLXNN.geluApproximate(linear(normModulate(hidden, scale: perToken[0..., 4, 0...], shift: perToken[0..., 3, 0...]),
                    "ff.net.0.proj", layer: layer))
                hidden = try residual(hidden, linear(ff, "ff.net.2", layer: layer), gate: perToken[0..., 5, 0...])
            }
            let finite = isFinite(hidden).all()
            eval(hidden, finite)
            guard finite.item(Bool.self) else { throw Self.fail("nonfinite hidden state") }
            return hidden
        }
        // Experiment (LTX_ROI_REFERENCE_LAYERS=N): the reference rows (the second half) go through the first N layers
        // only; the later layers run on the target rows alone. Untrained: the later layers no longer see the reference.
        if cacheMode.map({ _ in false }) ?? true, !paired, let limit = Self.referenceLayers, limit > 0, limit < layerCount,
           totalRows % 2 == 0 {
            let half = totalRows / 2
            let early = try segmentRows(x.asType(.bfloat16), 0..<limit, rows: rows, c: c, s: s, perturbed: skip)
            let late = try segmentRows(early[0 ..< half], limit..<layerCount, rows: rows[0 ..< half],
                                       c: c[0..., 0 ..< half, 0...], s: s[0..., 0 ..< half, 0...], perturbed: skip)
            return (concatenated([late.asType(.float32),
                                  MLXArray.zeros([totalRows - half, late.dim(1)], dtype: .float32)], axis: 0), nil)
        }
        var result = try segment(x.asType(.bfloat16), 0..<layerCount, perturbed: skip).asType(.float32)
        if case .use? = cacheMode {   // the reference rows are never drawn: their output is unused
            result = concatenated([result, MLXArray.zeros([totalRows - result.dim(0), result.dim(1)], dtype: .float32)], axis: 0)
        }
        return (result, nil)
    }
}
