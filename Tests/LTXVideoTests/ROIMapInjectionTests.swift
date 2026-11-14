// The edge-completion network in MLX against PyTorch's output for the same input (export_edge_net_mlx.py --reference).
import Foundation
import MLX
import XCTest
@testable import LTXVideo

@available(macOS 27.0, *)
final class ROIMapInjectionTests: XCTestCase {
    private let folder = URL(fileURLWithPath: "/path/to/storage/mioh-models/inject-follow-v1-step600")

    func testNetworkMatchesPyTorch() throws {
        let net = folder.appendingPathComponent("edge-net.safetensors")
        let injector = folder.appendingPathComponent("injector_weights_s00600.safetensors")
        let reference = folder.appendingPathComponent("edge-net-reference.safetensors")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: reference.path), "no reference files")
        let injection = try ROIMapInjection(edgeNet: net, injector: injector)
        let arrays = try loadArrays(url: reference)
        let output = injection.network(arrays["input"]!)
        MLX.eval(output)
        let difference = MLX.abs(output - arrays["output"]!).max().item(Float.self)
        print("edge net max abs difference to PyTorch: \(difference)")
        XCTAssertLessThan(difference, 2e-3)
    }

    func testInjectionIsALinearLayerPerMap() throws {
        let injection = try ROIMapInjection(
            edgeNet: folder.appendingPathComponent("edge-net.safetensors"),
            injector: folder.appendingPathComponent("injector_weights_s00600.safetensors"))
        let zero = MLXArray.zeros([1, 128, 2, 2, 2])
        let none = injection.injection(edge: zero, detail: zero)
        MLX.eval(none)
        XCTAssertEqual(none.abs().max().item(Float.self), 0)
        XCTAssertEqual(none.shape, [1, 128, 2, 2, 2])
    }
}
