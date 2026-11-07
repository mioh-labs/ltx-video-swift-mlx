import Foundation

/// Use only timesteps for which the pack has matching exported modulation.
/// This selects a suffix; it never rescales sigma without its time embedding.
enum ROIRefinePreservationPolicy {
    static func rows(sigmas: [Float], maximumSigma: Float) throws -> [Int] {
        guard maximumSigma.isFinite, maximumSigma > 0, maximumSigma <= 1,
              sigmas.count >= 2, sigmas.last == 0,
              sigmas.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 1 }),
              zip(sigmas, sigmas.dropFirst()).allSatisfy({ $0 > $1 }) else {
            throw NSError(domain: "ROIRefinePreservation", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Invalid noise ceiling or sampler schedule"])
        }
        guard let first = sigmas.dropLast().firstIndex(where: { $0 <= maximumSigma }) else {
            throw NSError(domain: "ROIRefinePreservation", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "This pack has no positive timestep below the requested noise ceiling"])
        }
        return Array(first ..< sigmas.count - 1)
    }
}
