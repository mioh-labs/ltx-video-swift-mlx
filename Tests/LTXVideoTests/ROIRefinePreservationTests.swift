import Foundation
import MLX
import Testing
@testable import LTXVideo

struct ROIRefinePreservationTests {
    @Test func truncationPreservesExportedRowIdentityAndTimeEmbeddings() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("constants.safetensors")
        var arrays = ["sigmas": MLXArray([Float(1), 0.9, 0.87, 0.63, 0.4, 0.1, 0]),
                      "context": MLXArray([Float(77)])]
        for row in 0..<6 {
            for name in ["embedding", "modulation", "prompt_modulation"] {
                arrays["\(name)_\(row)"] = MLXArray([Float(row)])
            }
        }
        try MLX.save(arrays: arrays, metadata: ["schedules": "{\"4\":[0,2,3,5]}"], url: url)
        let original = try ROIRefineConstants(path: url.path)
        let scheduled = try original.scheduled(steps: 4)
        #expect(scheduled.exportedRows == [0,2,3,5])
        let partial = try scheduled.preservingRestoration(maximumSigma: 0.5)
        #expect(partial.exportedRows == [5])
        #expect(partial.sigmas == [Float(0.1), 0])
        for name in ["embedding", "modulation", "prompt_modulation"] {
            #expect(partial["\(name)_0"].asArray(Float.self) == [5])
        }
        #expect(partial["context"].asArray(Float.self) == [77])
        #expect(scheduled.exportedRows == [0,2,3,5])
        #expect(scheduled["modulation_0"].asArray(Float.self) == [0])
    }
}
