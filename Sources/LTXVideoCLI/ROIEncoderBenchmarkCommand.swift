import ArgumentParser
import LTXVideo
struct ROIEncoderBenchmark:AsyncParsableCommand {
 static let configuration=CommandConfiguration(commandName:"roi-encoder-benchmark")
 @Option(name:.long) var vae:String
 @Option(name:.long) var input:String
 @Option(name:.long) var output:String
 @Option(name:.long) var repeats:Int=3
 mutating func run() async throws {
  let pipeline=LTXPipeline(model:.distilled,memoryOptimization:.light)
  try await pipeline.loadVideoVAEOnly(path:vae)
  try await pipeline.benchmarkROIEncoder(input:input,output:output,repeats:repeats)
 }
}
