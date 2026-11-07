import Testing
import Foundation
@preconcurrency import MLX
@testable import LTXVideo

@Suite("ANE decoder stable temporal tiles")
struct ROIStableDecodePlanTests {
    final class Counter: @unchecked Sendable {
        let lock = NSLock()
        var active = 0, peak = 0, started = 0
        func begin() { lock.withLock { active += 1; started += 1; peak = max(peak, active) } }
        func end() { lock.withLock { active -= 1 } }
        var snapshot: (Int, Int, Int) { lock.withLock { (active, peak, started) } }
    }

    @Test("bounded worker stitches all frames without a second decoder in flight")
    func boundedWorker() async throws {
        let counter = Counter()
        let latent = MLXArray((0..<128).flatMap { _ in (0..<13).map(Float.init) }, [1, 128, 13, 1, 1])
        let stream = ROIRefineANEDecodeStream(totalLatents: 13, side: 1) { values, count in
            counter.begin()
            defer { counter.end() }
            Thread.sleep(forTimeInterval: 0.01)
            let frames = (count - 1) * 8 + 1
            return (0..<3).flatMap { _ in (0..<frames).map { values[0] * 8 + Float($0) } }
        }
        try await stream.submitReady(latent: latent, finalized: 7)
        #expect(counter.snapshot.2 == 0)
        try await stream.submitReady(latent: latent, finalized: 8)
        let result = try await stream.finish(latent: latent) { tail in
            let frames = (tail.array.dim(2) - 1) * 8 + 1
            let start = tail.array.asArray(Float.self)[0] * 8
            return ROIRefineDecoderBuffer(array: MLXArray(
                (0..<frames).flatMap { Array(repeating: start + Float($0), count: 3) }, [frames, 1, 1, 3]))
        }.asArray(Float.self)
        #expect(result == (0..<97).flatMap { Array(repeating: Float($0), count: 3) })
        #expect(counter.snapshot.0 == 0)
        #expect(counter.snapshot.1 == 1)
        #expect(counter.snapshot.2 == 1)
    }

    @Test("cancellation stops the stream before submitting a second tile")
    func cancelledWorker() async throws {
        let counter = Counter()
        let task = Task {
            let stream = ROIRefineANEDecodeStream(totalLatents: 13, side: 1) { _, count in
                counter.begin()
                defer { counter.end() }
                Thread.sleep(forTimeInterval: 0.03)
                return [Float](repeating: 0, count: 3 * ((count - 1) * 8 + 1))
            }
            defer { stream.cancel() }
            let latent = MLXArray.zeros([1, 128, 13, 1, 1])
            try await stream.submitReady(latent: latent, finalized: 8)
            _ = try await stream.finish(latent: latent) { tail in
                ROIRefineDecoderBuffer(array: MLXArray.zeros([(tail.array.dim(2) - 1) * 8 + 1, 1, 1, 3]))
            }
        }
        while counter.snapshot.2 == 0 { await Task.yield() }
        task.cancel()
        do {
            try await task.value
            Issue.record("cancelled decoder returned successfully")
        } catch is CancellationError { }
        #expect(counter.snapshot.1 == 1)
        #expect(counter.snapshot.2 == 1)
    }

    @Test("tile boundaries preserve every pixel frame once, including short tails")
    func temporalCoverage() {
        for count in 1...80 {
            let plan = ROIStableDecodePlan(totalLatents: count)
            var coverage: [Int] = []
            for tile in plan.tiles {
                #expect(tile.length >= 1 && tile.length <= 8)
                let pixelStart = tile.start * 8 + (tile.start == 0 ? 0 : 1)
                let pixelEnd = (tile.end - 1) * 8 + 1
                coverage.append(contentsOf: pixelStart..<pixelEnd)
            }
            #expect(coverage == Array(0..<((count - 1) * 8 + 1)))
        }
    }

    @Test("no decoder tile can be submitted before its final latent is stable")
    func finalizedBoundary() {
        let plan = ROIStableDecodePlan(totalLatents: 24)
        #expect(plan.tiles == [
            .init(start: 0, length: 8), .init(start: 7, length: 8),
            .init(start: 14, length: 8), .init(start: 21, length: 3),
        ])
        for stable in 0...24 {
            for tile in plan.tiles where tile.end <= stable {
                #expect((tile.start..<tile.end).allSatisfy { $0 < stable })
                #expect(tile.end <= 24)
            }
        }
        #expect(plan.tiles.filter { $0.end <= 7 }.isEmpty)
        #expect(plan.tiles.filter { $0.end <= 8 }.count == 1)
        #expect(plan.tiles.filter { $0.end <= 14 }.count == 1)
        #expect(plan.tiles.filter { $0.end <= 15 }.count == 2)
    }
}
