import Foundation
import MLX
import Testing
@testable import LTXVideo

@Suite("ROI Refine rectangular canvas")
struct ROIRefineCanvasTests {
    @Test("DiT groups may vary in size but must cover all 48 layers")
    func ditGroupCoverage() {
        #expect(validROIRefineLayerGroups(stride(from: 0, to: 48, by: 8).map {
            Array($0..<($0 + 8))
        }))
        #expect(validROIRefineLayerGroups(stride(from: 0, to: 48, by: 4).map {
            Array($0..<($0 + 4))
        }))
        #expect(!validROIRefineLayerGroups([Array(0..<8), Array(9..<48)]))
        #expect(!validROIRefineLayerGroups([Array(0..<47)]))
    }

    @Test("Temporal latent noise keeps variance without RGB averaging")
    func temporalLatentNoiseCorrelation() {
        let independent = MLXArray([Float(1), 0, 5, 6], [4, 1])
        let correlated = roiTemporalNoise(
            independent, frames: 2, height: 1, width: 1, correlation: 0.75
        ).asArray(Float.self)
        #expect(abs(correlated[0] - 1) < 1e-6)
        #expect(abs(correlated[1] - 0.75) < 1e-6)
        #expect(correlated[2] == 5)
        #expect(correlated[3] == 6)
        #expect(roiTemporalNoise(
            independent, frames: 2, height: 1, width: 1, correlation: 0
        ).asArray(Float.self) == independent.asArray(Float.self))
    }

    private let rectangles = [
        ROIRefineCanvas(width: 512, height: 256),
        ROIRefineCanvas(width: 256, height: 512),
    ]

    @Test func elongatedCropUsesMatchingRectangle() {
        #expect(preferredROIRefineCanvas(
            squareSide: 512, aspect: 2, availableRectangles: rectangles, forcedSquare: false
        ) == ROIRefineCanvas(width: 512, height: 256))
        #expect(preferredROIRefineCanvas(
            squareSide: 512, aspect: 0.5, availableRectangles: rectangles, forcedSquare: false
        ) == ROIRefineCanvas(width: 256, height: 512))
    }

    @Test func nonElongatedAndSmallerCropsStaySquare() {
        #expect(preferredROIRefineCanvas(
            squareSide: 512, aspect: 1.99, availableRectangles: rectangles, forcedSquare: false
        ) == ROIRefineCanvas(512))
        #expect(preferredROIRefineCanvas(
            squareSide: 384, aspect: 3, availableRectangles: rectangles, forcedSquare: false
        ) == ROIRefineCanvas(384))
    }

    @Test func missingConstantsAndDeveloperOverrideStaySquare() {
        #expect(preferredROIRefineCanvas(
            squareSide: 512, aspect: 2, availableRectangles: [], forcedSquare: false
        ) == ROIRefineCanvas(512))
        #expect(preferredROIRefineCanvas(
            squareSide: 512, aspect: 2, availableRectangles: rectangles, forcedSquare: true
        ) == ROIRefineCanvas(512))
    }

    @Test func structureGuideKeepsFlatColourAndRemovesFineDetail() {
        let side = 512
        let matrix = ROIStructureGuide.matrix(side: side)
        // every output sample is a weighted mean: a flat colour passes unchanged
        for row in stride(from: 0, to: side, by: 37) {
            let sum = matrix[row * side ..< (row + 1) * side].reduce(0, +)
            #expect(abs(sum - 1) < 1e-4)
        }
        // detail below the 16 px Nyquist period of the 64-sample grid is gone; a 64 px wave survives
        func residual(period: Int) -> Float {
            let signal = (0 ..< side).map { Float(sin(2 * Double.pi * Double($0) / Double(period))) }
            var energy: Float = 0
            for row in 64 ..< side - 64 {
                var value: Float = 0
                for i in 0 ..< side { value += matrix[row * side + i] * signal[i] }
                energy += value * value
            }
            return energy / Float(side - 128)
        }
        #expect(residual(period: 4) < 1e-4)
        #expect(residual(period: 8) < 1e-3)
        #expect(residual(period: 64) > 0.3)
    }

    @Test @available(macOS 27.0, *)
    func sceneInputsMayHaveTheirOwnSquareSide() {
        #expect(ROIRefineSession.squareSide(33 * 3 * 512 * 512, frames: 33, channels: 3) == 512)
        #expect(ROIRefineSession.squareSide(33 * 3 * 256 * 256, frames: 33, channels: 3) == 256)
        #expect(ROIRefineSession.squareSide(33 * 256 * 256, frames: 33, channels: 1) == 256)
        #expect(ROIRefineSession.squareSide(33 * 3 * 512 * 256, frames: 33, channels: 3) == nil)
        #expect(ROIRefineSession.squareSide(33 * 3 * 256 * 256 + 1, frames: 33, channels: 3) == nil)
    }

    @Test func structureGuideFitsEveryCanvasSide() {
        for side in [256, 384, 512, 768, 1024] {
            #expect(ROIStructureGuide.matrix(side: side).count == side * side)
        }
    }

    @Test @available(macOS 27.0, *)
    func rectangularTokenMaskHasExpectedShape() {
        let height = 128, width = 256
        let masks = [Float](repeating: 1, count: height * width)
        let tokens = ROIRefineSession.tokenMask(masks: masks, height: height, width: width, frames: 0 ..< 1)
        #expect(tokens.count == 5 * 8 * 16)
        #expect(tokens.allSatisfy { $0 == 1 })
    }

    @Test @available(macOS 27.0, *)
    func guideRegionGrowsTheCentredUnion() {
        // one mosaic pixel at (32, 32) on frame 0 of 40: frames 0...16 show it grown 16 px, later frames do not
        let height = 64, width = 64, frames = 40
        var masks = [Float](repeating: 0, count: frames * height * width)
        masks[32 * width + 32] = 1
        let region = ROIRefineSession.guideRegion(masks: masks, height: height, width: width, frames: frames)
        func at(_ frame: Int, _ y: Int, _ x: Int) -> Float { region[frame * height * width + y * width + x] }
        #expect(at(16, 16, 16) == 1 && at(16, 48, 48) == 1)
        #expect(at(16, 15, 32) == 0 && at(16, 32, 49) == 0)
        #expect(at(17, 32, 32) == 0)
    }
}
