import Foundation
@preconcurrency import MLX
extension LTXPipeline {
 public func benchmarkROIEncoder(input:String, output:String, repeats:Int) async throws {
  Memory.cacheLimit=1024*1024*1024
  Memory.clearCache()
  let values=try loadArrays(url:URL(fileURLWithPath:input))
  guard let value=values["value"] else {throw LTXError.invalidConfiguration("missing synthetic value")}
  let x=value.asType(.bfloat16);eval(x)
  let environment=ProcessInfo.processInfo.environment
  let backend=environment["LTX_ENCODER_PROBE_BACKEND"] ?? environment["LTX_ENCODER_CONV_GPU"] ?? (environment["LTX_ENCODER_PACKED_GPU"] == "1" ? "packed" : "reference")
  guard ["reference","packed","native","direct","tensorops","winograd"].contains(backend) else {throw LTXError.invalidConfiguration("unknown encoder probe backend")}
  let probe=ROIPackedVAEConvolution(backend:backend,profile:environment["LTX_ENCODER_PROBE_PROFILE"] == "1")
  var times:[Double]=[];var y=MLXArray.zeros([0])
  for i in 0..<(repeats+1) {
   probe.rows=[]
   let start=Date();y=try await ROIPackedVAEConvolution.$current.withValue(probe) {try await encodeVideoLatents(frames:x)};eval(y)
   let elapsed=Date().timeIntervalSince(start);if i>0 {times.append(elapsed)}
   print("encode run=\(i) seconds=\(elapsed)");fflush(stdout)
  }
  let root=URL(fileURLWithPath:output);try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
  try MLX.save(arrays:["latent":y.asType(.float32)],url:root.appendingPathComponent("latent.safetensors"))
  try JSONSerialization.data(withJSONObject:["seconds":times,"shape":y.shape,"backend":backend,"profile":probe.rows,"gpuPeakBytes":Memory.peakMemory,"gpuActiveBytes":Memory.activeMemory,"gpuCacheBytes":Memory.cacheMemory],options:.prettyPrinted).write(to:root.appendingPathComponent("timing.json"))
 }
}
