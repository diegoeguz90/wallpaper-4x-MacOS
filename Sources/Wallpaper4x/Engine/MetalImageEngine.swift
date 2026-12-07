import Foundation
import Metal
import CoreImage
import AppKit

public enum MetalEngineError: Error, LocalizedError {
    case metalUnavailable
    case pipelineCreationFailed(String)
    case textureCreationFailed
    case commandBufferFailed

    public var errorDescription: String? {
        switch self {
        case .metalUnavailable: return "Metal GPU device is not available on this Mac."
        case .pipelineCreationFailed(let name): return "Failed to compile Metal compute kernel: \(name)"
        case .textureCreationFailed: return "Failed to allocate Metal texture in Unified Memory."
        case .commandBufferFailed: return "Metal command buffer execution failed."
        }
    }
}

/// Hardware-accelerated Metal Compute Engine targeting Apple Silicon Unified Memory.
public final class MetalImageEngine: @unchecked Sendable {
    public static let shared = try? MetalImageEngine()

    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let ciContext: CIContext

    private let casPipeline: MTLComputePipelineState
    private let bilateralPipeline: MTLComputePipelineState
    private let ditherGrainPipeline: MTLComputePipelineState
    private let despecklePipeline: MTLComputePipelineState

    private static let mslSource = """
    #include <metal_stdlib>
    using namespace metal;

    // 0. Selective 3x3 Despeckle (removes isolated 1px JPEG/Float16 dots on flat skin without blurring edges)
    kernel void despeckleFlatRegions(
        texture2d<float, access::read> inTex [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        constant float &threshold [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;

        int w = int(inTex.get_width());
        int h = int(inTex.get_height());
        int2 p = int2(gid);
        float4 c = inTex.read(uint2(p));

        float3 n  = inTex.read(uint2(clamp(p + int2(0, -1), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 s  = inTex.read(uint2(clamp(p + int2(0,  1), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 e  = inTex.read(uint2(clamp(p + int2(1,  0), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 w_ = inTex.read(uint2(clamp(p + int2(-1, 0), int2(0), int2(w - 1, h - 1)))).rgb;

        float3 neighborAvg = (n + s + e + w_) * 0.25f;
        float3 neighborSpread = max(max(n, s), max(e, w_)) - min(min(n, s), min(e, w_));
        float maxSpread = max(neighborSpread.r, max(neighborSpread.g, neighborSpread.b));

        // Only replace pixel if its 4-neighbors agree it's a flat region, yet center pixel is an outlier dot
        float diff = length(c.rgb - neighborAvg);
        if (maxSpread < threshold * 2.5f && diff > threshold * 0.35f) {
            outTex.write(float4(neighborAvg, c.a), gid);
        } else {
            outTex.write(c, gid);
        }
    }

    // 1. Contrast-Adaptive Sharpening (CAS-style)
    kernel void contrastAdaptiveSharpen(
        texture2d<float, access::read> inTex [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        constant float &sharpness [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;

        int w = int(inTex.get_width());
        int h = int(inTex.get_height());
        int2 p = int2(gid);

        float4 c = inTex.read(uint2(p));
        if (sharpness <= 0.001f) {
            outTex.write(c, gid);
            return;
        }

        float3 n = inTex.read(uint2(clamp(p + int2(0, -1), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 s = inTex.read(uint2(clamp(p + int2(0,  1), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 e = inTex.read(uint2(clamp(p + int2(1,  0), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 w_px = inTex.read(uint2(clamp(p + int2(-1, 0), int2(0), int2(w - 1, h - 1)))).rgb;

        float3 minRGB = min(c.rgb, min(min(n, s), min(e, w_px)));
        float3 maxRGB = max(c.rgb, max(max(n, s), max(e, w_px)));

        // Local contrast weight to avoid over-sharpening already high-contrast edges
        // AND suppress sharpening on flat regions (e.g. anime skin) to prevent JPEG/Float16 dots.
        float3 range = max(maxRGB - minRGB, float3(1e-4f));
        float maxRange = max(range.r, max(range.g, range.b));
        float noiseGate = smoothstep(0.03f, 0.10f, maxRange);

        float3 amp = clamp(min(minRGB, 1.0f - maxRGB) / max(maxRGB, float3(1e-4f)), 0.0f, 1.0f);
        amp = sqrt(amp);

        float peak = -1.0f / mix(7.5f, 3.0f, clamp(sharpness / 1.5f, 0.0f, 1.0f));
        float3 weight = amp * peak * noiseGate * (1.0f - smoothstep(0.40f, 0.95f, range));

        float3 sum = n + s + e + w_px;
        float3 result = (c.rgb + sum * weight) / (1.0f + 4.0f * weight);
        outTex.write(float4(clamp(result, 0.0f, 1.0f), c.a), gid);
    }

    // 2. Edge-Preserving Bilateral Denoise (5x5)
    kernel void bilateralDenoise(
        texture2d<float, access::read> inTex [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        constant float &sigmaRange [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;

        float4 center = inTex.read(gid);
        if (sigmaRange <= 0.0005f) {
            outTex.write(center, gid);
            return;
        }

        int w = int(inTex.get_width());
        int h = int(inTex.get_height());
        int2 p = int2(gid);

        float invTwoSigmaSpace2 = 1.0f / (2.0f * 2.0f * 2.0f);
        float invTwoSigmaRange2 = 1.0f / (2.0f * sigmaRange * sigmaRange);

        float3 accum = float3(0.0f);
        float weightSum = 0.0f;

        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                int2 sp = clamp(p + int2(dx, dy), int2(0), int2(w - 1, h - 1));
                float3 sampleRGB = inTex.read(uint2(sp)).rgb;
                float3 diff = sampleRGB - center.rgb;
                float dist2 = float(dx * dx + dy * dy);
                float range2 = dot(diff, diff);

                float w_total = exp(-dist2 * invTwoSigmaSpace2 - range2 * invTwoSigmaRange2);
                accum += sampleRGB * w_total;
                weightSum += w_total;
            }
        }

        float3 outRGB = accum / max(weightSum, 1e-5f);
        outTex.write(float4(clamp(outRGB, 0.0f, 1.0f), center.a), gid);
    }

    // 3. Anti-Banding Film Grain / Dither for 4K/5K Wallpapers
    kernel void antiBandingGrain(
        texture2d<float, access::read> inTex [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        constant float &amount [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;

        float4 c = inTex.read(gid);
        if (amount <= 0.0005f) {
            outTex.write(c, gid);
            return;
        }

        // Fast deterministic hash noise per pixel
        float2 p = float2(gid);
        float n = fract(sin(dot(p, float2(12.9898f, 78.233f))) * 43758.5453f);
        float grain = (n - 0.5f) * amount;
        outTex.write(float4(clamp(c.rgb + grain, 0.0f, 1.0f), c.a), gid);
    }
    """

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw MetalEngineError.metalUnavailable
        }
        self.device = device
        self.commandQueue = queue

        // High-precision Core Image context backed directly by Metal GPU
        self.ciContext = CIContext(mtlDevice: device, options: [
            .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) ?? CGColorSpaceCreateDeviceRGB(),
            .highQualityDownsample: true,
            .useSoftwareRenderer: false
        ])

        let library = try device.makeLibrary(source: Self.mslSource, options: nil)

        guard let casFn = library.makeFunction(name: "contrastAdaptiveSharpen") else {
            throw MetalEngineError.pipelineCreationFailed("contrastAdaptiveSharpen")
        }
        guard let bilFn = library.makeFunction(name: "bilateralDenoise") else {
            throw MetalEngineError.pipelineCreationFailed("bilateralDenoise")
        }
        guard let grainFn = library.makeFunction(name: "antiBandingGrain") else {
            throw MetalEngineError.pipelineCreationFailed("antiBandingGrain")
        }
        guard let despFn = library.makeFunction(name: "despeckleFlatRegions") else {
            throw MetalEngineError.pipelineCreationFailed("despeckleFlatRegions")
        }

        self.casPipeline = try device.makeComputePipelineState(function: casFn)
        self.bilateralPipeline = try device.makeComputePipelineState(function: bilFn)
        self.ditherGrainPipeline = try device.makeComputePipelineState(function: grainFn)
        self.despecklePipeline = try device.makeComputePipelineState(function: despFn)
    }

    // MARK: - Public Compute Operations

    public func applyDespeckle(to ciImage: CIImage, threshold: Float = 0.04) throws -> CIImage {
        guard threshold > 0.001 else { return ciImage }
        return try runSingleFloatKernel(pipeline: despecklePipeline, input: ciImage, parameter: threshold)
    }

    public func applyBilateralDenoise(to ciImage: CIImage, strength: Float) throws -> CIImage {
        guard strength > 0.0005 else { return ciImage }
        return try runSingleFloatKernel(pipeline: bilateralPipeline, input: ciImage, parameter: strength)
    }

    public func applyContrastAdaptiveSharpen(to ciImage: CIImage, sharpness: Float) throws -> CIImage {
        guard sharpness > 0.001 else { return ciImage }
        return try runSingleFloatKernel(pipeline: casPipeline, input: ciImage, parameter: sharpness)
    }

    public func applyAntiBandingGrain(to ciImage: CIImage, amount: Float) throws -> CIImage {
        guard amount > 0.0005 else { return ciImage }
        return try runSingleFloatKernel(pipeline: ditherGrainPipeline, input: ciImage, parameter: amount)
    }

    private func runSingleFloatKernel(
        pipeline: MTLComputePipelineState,
        input: CIImage,
        parameter: Float
    ) throws -> CIImage {
        let extent = input.extent.integral
        let width = Int(extent.width)
        let height = Int(extent.height)
        guard width > 0, height > 0 else { return input }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead, .shaderWrite]
        descriptor.storageMode = .shared

        guard let inTexture = device.makeTexture(descriptor: descriptor),
              let outTexture = device.makeTexture(descriptor: descriptor),
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw MetalEngineError.textureCreationFailed
        }

        // Render CIImage into Metal input texture
        let normalizedInput = input.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
        ciContext.render(
            normalizedInput,
            to: inTexture,
            commandBuffer: commandBuffer,
            bounds: CGRect(x: 0, y: 0, width: width, height: height),
            colorSpace: CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
        )

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalEngineError.commandBufferFailed
        }

        var param = parameter
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(inTexture, index: 0)
        encoder.setTexture(outTexture, index: 1)
        encoder.setBytes(&param, length: MemoryLayout<Float>.size, index: 0)

        let w = pipeline.threadExecutionWidth
        let h = pipeline.maxTotalThreadsPerThreadgroup / w
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let threadsPerGrid = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        if commandBuffer.status == .error {
            throw MetalEngineError.commandBufferFailed
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
        return CIImage(mtlTexture: outTexture, options: [.colorSpace: colorSpace])?
            .transformed(by: CGAffineTransform(translationX: extent.origin.x, y: extent.origin.y)) ?? input
    }
}
