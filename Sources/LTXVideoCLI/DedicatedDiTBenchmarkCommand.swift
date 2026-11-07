import ArgumentParser
import LTXVideo
struct DedicatedDiTBenchmark:ParsableCommand {
    static let configuration=CommandConfiguration(commandName:"dedicated-dit-benchmark")
    @Option(name:.long) var weights:String
    @Option(name:.long) var output:String
    @Option(name:.long) var repeats:Int=3
    mutating func run() throws { try benchmarkDedicatedDiT(weights:weights,output:output,repeats:repeats) }
}
