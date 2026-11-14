import ArgumentParser
import LTXVideo
struct ROIPrunaDecoderBenchmark: ParsableCommand {
    static let configuration = CommandConfiguration(commandName: "roi-pruna-decoder-benchmark")
    @Option(name: .long) var weights: String
    @Option(name: .long) var output: String
    @Option(name: .long) var repeats: Int = 3
    @Option(name: .long) var latentFrames: Int = 16
    @Option(name: .long) var backends: String = "packed,winograd"
    mutating func run() throws {
        try benchmarkROIPrunaDecoder(weights: weights, output: output, repeats: repeats,
                                     latentFrames: latentFrames, backends: backends.split(separator: ",").map(String.init))
    }
}
