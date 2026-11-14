import Foundation
@preconcurrency import MLX
import MLXNN
import MLXRandom

/// Times the Pruna decoder on a seeded random latent, once per backend in the
/// same process, and reports each backend's difference from the first one.
public func benchmarkROIPrunaDecoder(weights: String, output: String, repeats: Int,
                                     latentFrames: Int, backends: [String]) throws {
    Memory.cacheLimit = 1024 * 1024 * 1024
    let decoder = PrunaVideoDecoder()
    let arrays = try loadArrays(url: URL(fileURLWithPath: weights)).mapValues { $0.asType(.bfloat16) }
    try decoder.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
    eval(decoder.parameters())
    MLXRandom.seed(7)
    let latent = MLXRandom.normal([1, 128, latentFrames, 16, 16]).asType(.bfloat16)
    eval(latent)
    var report: [String: Any] = [:]
    var first: MLXArray?
    for backend in backends {
        Memory.clearCache()
        Memory.peakMemory = 0
        let probe = ROIPackedVAEConvolution(backend: backend, profile: false, causal: false)
        var times: [Double] = []
        var frames = MLXArray.zeros([0])
        for run in 0...repeats {
            let start = Date()
            frames = backend == "reference" ? decoder.frames(latent: latent)
                : decoder.frames(latent: latent, convolution: probe)
            eval(frames)
            let elapsed = Date().timeIntervalSince(start)
            if run > 0 { times.append(elapsed) }
            print("decode backend=\(backend) run=\(run) seconds=\(elapsed)"); fflush(stdout)
        }
        var row: [String: Any] = ["seconds": times, "median": times.sorted()[times.count / 2],
                                  "shape": frames.shape, "gpuPeakBytes": Memory.peakMemory,
                                  "finite": isFinite(frames).all().item(Bool.self)]
        let value = frames.asType(.float32)
        if let first {
            let difference = value - first
            row["maxAbsVsFirst"] = MLX.abs(difference).max().item(Float.self)
            row["relativeL2VsFirst"] = (MLX.sqrt((difference * difference).sum())
                / MLX.sqrt((first * first).sum())).item(Float.self)
        } else { eval(value); first = value }
        // One profiled pass, outside the timed runs: per-convolution seconds.
        let profiled = ROIPackedVAEConvolution(backend: backend, profile: true, causal: false)
        if backend != "reference" {
            eval(decoder.frames(latent: latent, convolution: profiled))
            row["profile"] = profiled.rows
        }
        report[backend] = row
    }
    let root = URL(fileURLWithPath: output)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        .write(to: root.appendingPathComponent("decoder-timing.json"))
}
