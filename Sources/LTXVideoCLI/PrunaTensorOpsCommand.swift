import ArgumentParser
import LTXVideo
struct PrunaTensorOpsBenchmark: ParsableCommand {
 static let configuration=CommandConfiguration(commandName:"pruna-tensorops-benchmark")
 @Option(name:.long) var directory:String
 mutating func run() throws {
  if #available(macOS 27.0, *) {try benchmarkPrunaTensorOps(directory:directory)}
  else {throw ValidationError("requires macOS 27")}
 }
}
