import MLX
import XCTest
@testable import LTXVideo

/// The generation noise follows the video's time: a latent frame gets the same noise whichever clip draws it, so two clips
/// that overlap in the video start from the same noise where they overlap.
final class ROITimelineNoiseTests: XCTestCase {
    func testNoiseDependsOnTheVideoFrameNotOnTheClip() {
        let plane = 6
        let whole = roiTimelineNoise(seed: 8, first: 0, count: 20, plane: plane)
        let clip = roiTimelineNoise(seed: 8, first: 11, count: 4, plane: plane)   // a clip that starts 88 frames in
        XCTAssertEqual(clip.shape, [4 * plane, 128])
        let slice = whole[11 * plane ..< 15 * plane]
        XCTAssertLessThan(abs(clip - slice).max().item(Float.self), 1e-6)
        let otherSeed = roiTimelineNoise(seed: 9, first: 11, count: 4, plane: plane)
        XCTAssertGreaterThan(abs(clip - otherSeed).max().item(Float.self), 0.1)
        let shifted = roiTimelineNoise(seed: 8, first: 12, count: 4, plane: plane)
        XCTAssertGreaterThan(abs(clip - shifted).max().item(Float.self), 0.1)
    }

    func testNoiseIsStandardNormal() {
        let noise = roiTimelineNoise(seed: 42, first: 0, count: 16, plane: 256)
        let mean = noise.mean().item(Float.self)
        let deviation = noise.variance().sqrt().item(Float.self)
        XCTAssertLessThan(abs(mean), 0.02)
        XCTAssertLessThan(abs(deviation - 1), 0.02)
    }
}
