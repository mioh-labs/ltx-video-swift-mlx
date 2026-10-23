import Testing
@testable import LTXVideo

@Suite("VAE temporal tiling")
struct VAETemporalTilingTests {
    @Test("latent overlap maps to the causal decoder's pixel overlap")
    func overlapFrameCount() {
        #expect(vaeTemporalPixelOverlap(0) == 0)
        #expect(vaeTemporalPixelOverlap(1) == 1)
        #expect(vaeTemporalPixelOverlap(2) == 9)
        #expect(vaeTemporalPixelOverlap(3) == 17)
    }
}
