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

    @Test @available(macOS 27.0, *)
    func rectangularTokenMaskHasExpectedShape() {
        let height = 128, width = 256
        let masks = [Float](repeating: 1, count: height * width)
        let tokens = ROIRefineSession.tokenMask(masks: masks, height: height, width: width, frames: 0 ..< 1)
        #expect(tokens.count == 5 * 8 * 16)
        #expect(tokens.allSatisfy { $0 == 1 })
    }
}
