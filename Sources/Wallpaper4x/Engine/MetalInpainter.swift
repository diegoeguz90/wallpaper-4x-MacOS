import Foundation
import Metal
import CoreImage
import CoreImage.CIFilterBuiltins
import Vision
import AppKit

/// Hardware-accelerated Metal GPU Smart Eraser (Multi-Scale Pyramid + PatchMatch Inpainting).
/// Runs 100% locally on Apple Silicon GPU + Unified Memory with zero external model downloads.
public final class MetalInpainter: @unchecked Sendable {
    public static let shared = try? MetalInpainter()

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let ciContext: CIContext

    private let downsamplePipeline: MTLComputePipelineState
    private let diffusePipeline: MTLComputePipelineState
    private let upsampleHolePipeline: MTLComputePipelineState
    private let initNNFPipeline: MTLComputePipelineState
    private let patchMatchPipeline: MTLComputePipelineState
    private let patchVotePipeline: MTLComputePipelineState
    private let dilateMaskPipeline: MTLComputePipelineState
    private let laplacianPipeline: MTLComputePipelineState
    private let poissonJacobiPipeline: MTLComputePipelineState
    private let featherCompositePipeline: MTLComputePipelineState

    private struct PatchMatchParams {
        var iteration: UInt32
        var jumpStep: Int32
        var searchRadius: Int32
        var width: Int32
        var height: Int32
    }

    private static let mslSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct PatchMatchParams {
        uint iteration;
        int jumpStep;
        int searchRadius;
        int width;
        int height;
    };

    inline float hash12(float2 p) {
        float3 p3 = fract(float3(p.xyx) * 0.1031f);
        p3 += dot(p3, p3.yzx + 33.33f);
        return fract((p3.x + p3.y) * p3.z);
    }

    inline float2 hash22(float2 p, uint seed) {
        float s = float(seed) * 17.31f;
        return float2(hash12(p + float2(s, 1.7f)), hash12(p + float2(3.1f, s + 9.2f)));
    }

    // 1. Mask-aware 2x downsample (only averages known pixels if any exist)
    kernel void downsample2x(
        texture2d<float, access::read> inImg [[texture(0)]],
        texture2d<float, access::read> inMask [[texture(1)]],
        texture2d<float, access::write> outImg [[texture(2)]],
        texture2d<float, access::write> outMask [[texture(3)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outImg.get_width() || gid.y >= outImg.get_height()) return;

        int inW = int(inImg.get_width());
        int inH = int(inImg.get_height());
        int2 base = int2(gid) * 2;

        float4 knownSum = float4(0.0f);
        float knownCount = 0.0f;
        float4 allSum = float4(0.0f);

        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                int2 p = clamp(base + int2(dx, dy), int2(0), int2(inW - 1, inH - 1));
                float4 c = inImg.read(uint2(p));
                float m = inMask.read(uint2(p)).r;
                allSum += c;
                if (m < 0.5f) {
                    knownSum += c;
                    knownCount += 1.0f;
                }
            }
        }

        if (knownCount > 0.0f) {
            outImg.write(knownSum / knownCount, gid);
            outMask.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        } else {
            outImg.write(allSum * 0.25f, gid);
            outMask.write(float4(1.0f, 0.0f, 0.0f, 1.0f), gid);
        }
    }

    // 2. Boundary-guided harmonic diffusion step (for coarse initialization)
    kernel void harmonicDiffuseStep(
        texture2d<float, access::read> inImg [[texture(0)]],
        texture2d<float, access::read> maskTex [[texture(1)]],
        texture2d<float, access::write> outImg [[texture(2)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outImg.get_width() || gid.y >= outImg.get_height()) return;

        float4 center = inImg.read(gid);
        float m = maskTex.read(gid).r;
        if (m < 0.5f) {
            outImg.write(center, gid);
            return;
        }

        int w = int(inImg.get_width());
        int h = int(inImg.get_height());
        int2 p = int2(gid);

        const int2 offsets[8] = {
            int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
            int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
        };
        const float weights[8] = {
            1.0f, 1.0f, 1.0f, 1.0f,
            0.707f, 0.707f, 0.707f, 0.707f
        };

        float3 accum = float3(0.0f);
        float wSum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            int2 np = clamp(p + offsets[i], int2(0), int2(w - 1, h - 1));
            float nm = maskTex.read(uint2(np)).r;
            // Give known boundary pixels higher influence
            float bw = weights[i] * (nm < 0.5f ? 2.5f : 1.0f);
            accum += inImg.read(uint2(np)).rgb * bw;
            wSum += bw;
        }

        outImg.write(float4(accum / max(wSum, 1e-5f), center.a), gid);
    }

    // 3. Upsample coarse filled image into masked pixels of fine image
    kernel void upsampleHole(
        texture2d<float, access::read> coarseImg [[texture(0)]],
        texture2d<float, access::read> fineMask [[texture(1)]],
        texture2d<float, access::read_write> fineImg [[texture(2)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= fineImg.get_width() || gid.y >= fineImg.get_height()) return;
        float m = fineMask.read(gid).r;
        if (m < 0.5f) return;

        int cw = int(coarseImg.get_width());
        int ch = int(coarseImg.get_height());
        float2 uv = (float2(gid) + 0.5f) * 0.5f - 0.5f;
        int2 p0 = clamp(int2(floor(uv)), int2(0), int2(cw - 1, ch - 1));
        int2 p1 = clamp(p0 + int2(1, 1), int2(0), int2(cw - 1, ch - 1));
        float2 f = clamp(uv - float2(p0), 0.0f, 1.0f);

        float4 c00 = coarseImg.read(uint2(p0.x, p0.y));
        float4 c10 = coarseImg.read(uint2(p1.x, p0.y));
        float4 c01 = coarseImg.read(uint2(p0.x, p1.y));
        float4 c11 = coarseImg.read(uint2(p1.x, p1.y));

        float4 interp = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
        fineImg.write(interp, gid);
    }

    // Helper: check if 7x7 patch centered at q is completely inside known region (mask < 0.5)
    inline bool isValidSourcePatch(texture2d<float, access::read> maskTex, int2 q, int w, int h) {
        if (q.x < 3 || q.y < 3 || q.x >= w - 3 || q.y >= h - 3) return false;
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
                if (maskTex.read(uint2(q + int2(dx, dy))).r >= 0.5f) {
                    return false;
                }
            }
        }
        return true;
    }

    // Helper: compute 7x7 gradient-aware patch SSD error between p and q
    inline float computePatchError(
        texture2d<float, access::read> imgTex,
        texture2d<float, access::read> maskTex,
        int2 p,
        int2 q,
        int w,
        int h)
    {
        float err = 0.0f;
        float weightSum = 0.0f;
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
                int2 sp = clamp(p + int2(dx, dy), int2(0), int2(w - 1, h - 1));
                int2 sq = q + int2(dx, dy);
                float3 cp = imgTex.read(uint2(sp)).rgb;
                float3 cq = imgTex.read(uint2(sq)).rgb;
                float3 d = cp - cq;

                // Local gradient matching helps lines, edges, and textures continue cleanly across watermarks
                int2 spR = clamp(sp + int2(1, 0), int2(0), int2(w - 1, h - 1));
                int2 spD = clamp(sp + int2(0, 1), int2(0), int2(w - 1, h - 1));
                int2 sqR = clamp(sq + int2(1, 0), int2(0), int2(w - 1, h - 1));
                int2 sqD = clamp(sq + int2(0, 1), int2(0), int2(w - 1, h - 1));
                float3 gp = (imgTex.read(uint2(spR)).rgb - cp) + (imgTex.read(uint2(spD)).rgb - cp);
                float3 gq = (imgTex.read(uint2(sqR)).rgb - cq) + (imgTex.read(uint2(sqD)).rgb - cq);
                float3 gd = gp - gq;

                // Weight known pixels near the boundary much higher than initialized hole pixels
                float wKnown = (maskTex.read(uint2(sp)).r < 0.5f) ? 3.5f : 1.0f;
                err += (dot(d, d) + 0.45f * dot(gd, gd)) * wKnown;
                weightSum += wKnown;
            }
        }
        return err / max(weightSum, 1.0f);
    }

    // 4. Initialize Nearest-Neighbor Field (NNF) for masked pixels
    kernel void initNNF(
        texture2d<float, access::read> imgTex [[texture(0)]],
        texture2d<float, access::read> maskTex [[texture(1)]],
        texture2d<float, access::write> nnfTex [[texture(2)]],
        constant PatchMatchParams &params [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (int(gid.x) >= params.width || int(gid.y) >= params.height) return;

        float m = maskTex.read(gid).r;
        if (m < 0.5f) {
            nnfTex.write(float4(float(gid.x), float(gid.y), 0.0f, 1.0f), gid);
            return;
        }

        int2 p = int2(gid);
        int2 bestQ = int2(3, 3);
        float bestErr = 1e9f;
        bool found = false;

        // Sample random candidates across the crop (preferring nearby context first)
        for (uint attempt = 0; attempt < 28; ++attempt) {
            float2 rnd = hash22(float2(gid), attempt + params.iteration * 31);
            int2 q;
            if (attempt < 16) {
                float angle = rnd.x * 6.2831853f;
                float rad = mix(6.0f, float(max(params.width, params.height)) * 0.45f, rnd.y);
                q = p + int2(cos(angle) * rad, sin(angle) * rad);
            } else {
                q = int2(rnd.x * float(params.width - 7) + 3.5f, rnd.y * float(params.height - 7) + 3.5f);
            }

            if (isValidSourcePatch(maskTex, q, params.width, params.height)) {
                float e = computePatchError(imgTex, maskTex, p, q, params.width, params.height);
                if (!found || e < bestErr) {
                    bestErr = e;
                    bestQ = q;
                    found = true;
                }
            }
        }

        nnfTex.write(float4(float(bestQ.x), float(bestQ.y), bestErr, found ? 1.0f : 0.0f), gid);
    }

    // 5. Parallel Jump-Flood Propagation + Random Search PatchMatch step
    kernel void patchMatchStep(
        texture2d<float, access::read> imgTex [[texture(0)]],
        texture2d<float, access::read> maskTex [[texture(1)]],
        texture2d<float, access::read> nnfIn [[texture(2)]],
        texture2d<float, access::write> nnfOut [[texture(3)]],
        constant PatchMatchParams &params [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (int(gid.x) >= params.width || int(gid.y) >= params.height) return;

        float4 cur = nnfIn.read(gid);
        float m = maskTex.read(gid).r;
        if (m < 0.5f) {
            nnfOut.write(cur, gid);
            return;
        }

        int2 p = int2(gid);
        int2 bestQ = int2(cur.xy);
        float bestErr = cur.z;
        float valid = cur.w;

        // Re-evaluate current match error in case image was updated by voting
        if (valid > 0.5f && isValidSourcePatch(maskTex, bestQ, params.width, params.height)) {
            bestErr = computePatchError(imgTex, maskTex, p, bestQ, params.width, params.height);
        } else {
            bestErr = 1e9f;
            valid = 0.0f;
        }

        // Propagation from 4 neighbors at jumpStep
        int step = max(1, params.jumpStep);
        const int2 dirs[4] = { int2(-step, 0), int2(step, 0), int2(0, -step), int2(0, step) };
        for (int i = 0; i < 4; ++i) {
            int2 np = p + dirs[i];
            if (np.x < 0 || np.y < 0 || np.x >= params.width || np.y >= params.height) continue;
            float4 nVal = nnfIn.read(uint2(np));
            if (nVal.w < 0.5f) continue;

            int2 candQ = int2(nVal.xy) - dirs[i];
            if (isValidSourcePatch(maskTex, candQ, params.width, params.height)) {
                float e = computePatchError(imgTex, maskTex, p, candQ, params.width, params.height);
                if (e < bestErr) {
                    bestErr = e;
                    bestQ = candQ;
                    valid = 1.0f;
                }
            }
        }

        // Exponentially shrinking random search
        int rad = max(2, params.searchRadius);
        uint seed = params.iteration * 13;
        for (int iter = 0; iter < 5 && rad >= 1; ++iter) {
            float2 rnd = hash22(float2(gid), seed + uint(iter)) * 2.0f - 1.0f;
            int2 candQ = bestQ + int2(rnd * float(rad));
            if (isValidSourcePatch(maskTex, candQ, params.width, params.height)) {
                float e = computePatchError(imgTex, maskTex, p, candQ, params.width, params.height);
                if (e < bestErr) {
                    bestErr = e;
                    bestQ = candQ;
                    valid = 1.0f;
                }
            }
            rad /= 2;
        }

        nnfOut.write(float4(float(bestQ.x), float(bestQ.y), bestErr, valid), gid);
    }

    // 6. Patch Voting Reconstruction (averages overlapping 7x7 matched patches with sharp similarity weighting)
    kernel void patchVoteReconstruct(
        texture2d<float, access::read> imgTex [[texture(0)]],
        texture2d<float, access::read> maskTex [[texture(1)]],
        texture2d<float, access::read> nnfTex [[texture(2)]],
        texture2d<float, access::write> outImg [[texture(3)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (int(gid.x) >= int(outImg.get_width()) || int(gid.y) >= int(outImg.get_height())) return;

        float4 orig = imgTex.read(gid);
        float m = maskTex.read(gid).r;
        if (m < 0.5f) {
            outImg.write(orig, gid);
            return;
        }

        int w = int(imgTex.get_width());
        int h = int(imgTex.get_height());
        int2 p = int2(gid);

        float3 colorAccum = float3(0.0f);
        float weightAccum = 0.0f;

        for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
                int2 np = p + int2(dx, dy);
                if (np.x < 0 || np.y < 0 || np.x >= w || np.y >= h) continue;
                float4 nVal = nnfTex.read(uint2(np));
                if (nVal.w < 0.5f) continue;

                int2 sampleQ = int2(nVal.xy) - int2(dx, dy);
                if (sampleQ.x < 0 || sampleQ.y < 0 || sampleQ.x >= w || sampleQ.y >= h) continue;

                float spatialW = exp(-float(dx * dx + dy * dy) / 7.5f);
                float simW = exp(-min(nVal.z * 28.0f, 12.0f));
                float weight = spatialW * simW;

                colorAccum += imgTex.read(uint2(sampleQ)).rgb * weight;
                weightAccum += weight;
            }
        }

        if (weightAccum > 1e-6f) {
            outImg.write(float4(clamp(colorAccum / weightAccum, 0.0f, 1.0f), orig.a), gid);
        } else {
            outImg.write(orig, gid);
        }
    }

    // 6b. 1px Mask Dilation (covers anti-aliased watermark halos cleanly)
    kernel void dilateMask1px(
        texture2d<float, access::read> inMask [[texture(0)]],
        texture2d<float, access::write> outMask [[texture(1)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outMask.get_width() || gid.y >= outMask.get_height()) return;
        int w = int(inMask.get_width());
        int h = int(inMask.get_height());
        int2 p = int2(gid);

        float maxM = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int2 sp = clamp(p + int2(dx, dy), int2(0), int2(w - 1, h - 1));
                maxM = max(maxM, inMask.read(uint2(sp)).r);
            }
        }
        outMask.write(float4(maxM > 0.35f ? 1.0f : 0.0f, 0.0f, 0.0f, 1.0f), gid);
    }

    // 6c. Compute target Laplacian from synthesized texture for Poisson seamless color matching
    kernel void computeLaplacian(
        texture2d<float, access::read> srcTex [[texture(0)]],
        texture2d<float, access::write> lapTex [[texture(1)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= lapTex.get_width() || gid.y >= lapTex.get_height()) return;
        int w = int(srcTex.get_width());
        int h = int(srcTex.get_height());
        int2 p = int2(gid);

        float3 c = srcTex.read(gid).rgb;
        float3 n = srcTex.read(uint2(clamp(p + int2(0, -1), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 s = srcTex.read(uint2(clamp(p + int2(0,  1), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 e = srcTex.read(uint2(clamp(p + int2(1,  0), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 w_px = srcTex.read(uint2(clamp(p + int2(-1, 0), int2(0), int2(w - 1, h - 1)))).rgb;

        float3 lap = 4.0f * c - (n + s + e + w_px);
        lapTex.write(float4(lap, 1.0f), gid);
    }

    // 6d. Poisson Jacobi relaxation step (matches surrounding brightness/color gradients seamlessly)
    kernel void poissonJacobiStep(
        texture2d<float, access::read> curTex [[texture(0)]],
        texture2d<float, access::read> origTex [[texture(1)]],
        texture2d<float, access::read> lapTex [[texture(2)]],
        texture2d<float, access::read> maskTex [[texture(3)]],
        texture2d<float, access::write> outTex [[texture(4)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
        float m = maskTex.read(gid).r;
        if (m < 0.5f) {
            outTex.write(origTex.read(gid), gid);
            return;
        }

        int w = int(curTex.get_width());
        int h = int(curTex.get_height());
        int2 p = int2(gid);

        float3 n = curTex.read(uint2(clamp(p + int2(0, -1), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 s = curTex.read(uint2(clamp(p + int2(0,  1), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 e = curTex.read(uint2(clamp(p + int2(1,  0), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 w_px = curTex.read(uint2(clamp(p + int2(-1, 0), int2(0), int2(w - 1, h - 1)))).rgb;
        float3 lap = lapTex.read(gid).rgb;

        float3 solved = (n + s + e + w_px + lap) * 0.25f;
        float4 orig = origTex.read(gid);
        outTex.write(float4(clamp(solved, 0.0f, 1.0f), orig.a), gid);
    }

    // 7. Zero-ghosting boundary composite (100% filled inside mask, 1px soft outer feather)
    kernel void featherComposite(
        texture2d<float, access::read> origTex [[texture(0)]],
        texture2d<float, access::read> inpaintedTex [[texture(1)]],
        texture2d<float, access::read> maskTex [[texture(2)]],
        texture2d<float, access::write> outTex [[texture(3)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;

        int w = int(origTex.get_width());
        int h = int(origTex.get_height());
        int2 p = int2(gid);

        float4 orig = origTex.read(gid);
        float4 filled = inpaintedTex.read(gid);
        float centerM = maskTex.read(gid).r;

        if (centerM >= 0.5f) {
            outTex.write(filled, gid);
            return;
        }

        float mSum = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int2 sp = clamp(p + int2(dx, dy), int2(0), int2(w - 1, h - 1));
                mSum += maskTex.read(uint2(sp)).r;
            }
        }
        float outerAlpha = clamp(mSum / 9.0f, 0.0f, 1.0f) * 0.45f;
        outTex.write(outerAlpha > 0.01f ? mix(orig, filled, outerAlpha) : orig, gid);
    }
    """

    public init() throws {
        guard let engine = MetalImageEngine.shared else {
            throw MetalEngineError.metalUnavailable
        }
        self.device = engine.device
        self.commandQueue = engine.commandQueue
        self.ciContext = engine.ciContext

        let dev = engine.device
        let library = try dev.makeLibrary(source: Self.mslSource, options: nil)
        func makePipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw MetalEngineError.pipelineCreationFailed(name)
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        self.downsamplePipeline = try makePipeline("downsample2x")
        self.diffusePipeline = try makePipeline("harmonicDiffuseStep")
        self.upsampleHolePipeline = try makePipeline("upsampleHole")
        self.initNNFPipeline = try makePipeline("initNNF")
        self.patchMatchPipeline = try makePipeline("patchMatchStep")
        self.patchVotePipeline = try makePipeline("patchVoteReconstruct")
        self.dilateMaskPipeline = try makePipeline("dilateMask1px")
        self.laplacianPipeline = try makePipeline("computeLaplacian")
        self.poissonJacobiPipeline = try makePipeline("poissonJacobiStep")
        self.featherCompositePipeline = try makePipeline("featherComposite")
    }

    // MARK: - Public Inpainting API

    /// Removes the masked region (mask > 0.5) from `sourceCGImage` using multi-scale Metal PatchMatch
    /// and returns a new `CGImage` with the surrounding texture seamlessly filled in.
    public func inpaint(
        sourceCGImage: CGImage,
        maskCGImage: CGImage,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) throws -> CGImage {
        let fullW = sourceCGImage.width
        let fullH = sourceCGImage.height
        guard fullW > 4, fullH > 4 else { return sourceCGImage }

        progress?(0.1, "Analyzing selection bounds…")

        // Find bounding box of masked pixels in image pixel coordinates (top-left origin)
        guard let maskBounds = Self.findMaskBoundingBox(maskCGImage: maskCGImage, targetWidth: fullW, targetHeight: fullH) else {
            return sourceCGImage
        }

        // Expand crop around the mask so PatchMatch has rich surrounding context
        let pad = max(96, max(maskBounds.width, maskBounds.height))
        let cropX = max(0, maskBounds.x - pad)
        let cropY = max(0, maskBounds.y - pad)
        let cropMaxX = min(fullW, maskBounds.x + maskBounds.width + pad)
        let cropMaxY = min(fullH, maskBounds.y + maskBounds.height + pad)
        let cropW = cropMaxX - cropX
        let cropH = cropMaxY - cropY

        guard cropW >= 8, cropH >= 8 else { return sourceCGImage }

        // Note: CIImage coordinates have origin at bottom-left, whereas CGImage/pixel bounds have origin at top-left.
        let ciCropRect = CGRect(
            x: cropX,
            y: fullH - (cropY + cropH),
            width: cropW,
            height: cropH
        )

        let fullSourceCI = CIImage(cgImage: sourceCGImage)
        var fullMaskCI = CIImage(cgImage: maskCGImage)
        if maskCGImage.width != fullW || maskCGImage.height != fullH {
            let sx = CGFloat(fullW) / CGFloat(max(1, maskCGImage.width))
            let sy = CGFloat(fullH) / CGFloat(max(1, maskCGImage.height))
            fullMaskCI = fullMaskCI.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        }

        let cropSourceCI = fullSourceCI
            .cropped(to: ciCropRect)
            .transformed(by: CGAffineTransform(translationX: -ciCropRect.origin.x, y: -ciCropRect.origin.y))
        let cropMaskCI = fullMaskCI
            .cropped(to: ciCropRect)
            .transformed(by: CGAffineTransform(translationX: -ciCropRect.origin.x, y: -ciCropRect.origin.y))

        let colorSpace = sourceCGImage.colorSpace ?? (CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB())
        let linearMaskCS = CGColorSpaceCreateDeviceGray()

        let baseImgTex = try makeTexture(width: cropW, height: cropH, format: .rgba16Float)
        let rawMaskTex = try makeTexture(width: cropW, height: cropH, format: .r16Float)
        let baseMaskTex = try makeTexture(width: cropW, height: cropH, format: .r16Float)
        let origImgTex = try makeTexture(width: cropW, height: cropH, format: .rgba16Float)

        guard let uploadCB = commandQueue.makeCommandBuffer() else {
            throw MetalEngineError.commandBufferFailed
        }
        let bounds = CGRect(x: 0, y: 0, width: cropW, height: cropH)
        ciContext.render(cropSourceCI, to: baseImgTex, commandBuffer: uploadCB, bounds: bounds, colorSpace: colorSpace)
        ciContext.render(cropSourceCI, to: origImgTex, commandBuffer: uploadCB, bounds: bounds, colorSpace: colorSpace)
        ciContext.render(cropMaskCI, to: rawMaskTex, commandBuffer: uploadCB, bounds: bounds, colorSpace: linearMaskCS)
        uploadCB.commit()
        uploadCB.waitUntilCompleted()

        // Dilate mask by 1px so anti-aliased watermark edges leave zero halo
        try runCommand { enc in
            enc.setComputePipelineState(dilateMaskPipeline)
            enc.setTexture(rawMaskTex, index: 0)
            enc.setTexture(baseMaskTex, index: 1)
            dispatch(enc, pipeline: dilateMaskPipeline, width: cropW, height: cropH)
        }

        // Build multi-scale pyramid down to <= 96px
        progress?(0.25, "Building GPU pyramid…")
        var imgPyramid: [MTLTexture] = [baseImgTex]
        var maskPyramid: [MTLTexture] = [baseMaskTex]

        var curW = cropW
        var curH = cropH
        while max(curW, curH) > 96 && min(curW, curH) > 16 {
            let nextW = max(8, curW / 2)
            let nextH = max(8, curH / 2)
            let nextImg = try makeTexture(width: nextW, height: nextH, format: .rgba16Float)
            let nextMask = try makeTexture(width: nextW, height: nextH, format: .r16Float)

            try runCommand { enc in
                enc.setComputePipelineState(downsamplePipeline)
                enc.setTexture(imgPyramid.last!, index: 0)
                enc.setTexture(maskPyramid.last!, index: 1)
                enc.setTexture(nextImg, index: 2)
                enc.setTexture(nextMask, index: 3)
                dispatch(enc, pipeline: downsamplePipeline, width: nextW, height: nextH)
            }
            imgPyramid.append(nextImg)
            maskPyramid.append(nextMask)
            curW = nextW
            curH = nextH
        }

        // Coarse-to-fine reconstruction
        let levels = imgPyramid.count
        for level in stride(from: levels - 1, through: 0, by: -1) {
            let levelProgress = 0.30 + 0.60 * Double(levels - 1 - level) / Double(max(1, levels))
            progress?(levelProgress, "Synthesizing texture (scale \(level + 1)/\(levels))…")

            let lvlImg = imgPyramid[level]
            let lvlMask = maskPyramid[level]
            let w = lvlImg.width
            let h = lvlImg.height

            if level == levels - 1 {
                // Coarse initialization via harmonic boundary diffusion
                let tempImg = try makeTexture(width: w, height: h, format: .rgba16Float)
                for step in 0..<28 {
                    let src = (step % 2 == 0) ? lvlImg : tempImg
                    let dst = (step % 2 == 0) ? tempImg : lvlImg
                    try runCommand { enc in
                        enc.setComputePipelineState(diffusePipeline)
                        enc.setTexture(src, index: 0)
                        enc.setTexture(lvlMask, index: 1)
                        enc.setTexture(dst, index: 2)
                        dispatch(enc, pipeline: diffusePipeline, width: w, height: h)
                    }
                }
            } else {
                // Upsample previous level's result into this level's masked hole
                let coarserImg = imgPyramid[level + 1]
                try runCommand { enc in
                    enc.setComputePipelineState(upsampleHolePipeline)
                    enc.setTexture(coarserImg, index: 0)
                    enc.setTexture(lvlMask, index: 1)
                    enc.setTexture(lvlImg, index: 2)
                    dispatch(enc, pipeline: upsampleHolePipeline, width: w, height: h)
                }
            }

            // Run alternating EM (PatchMatch -> Patch Vote) rounds at this scale
            let nnfA = try makeTexture(width: w, height: h, format: .rgba32Float)
            let nnfB = try makeTexture(width: w, height: h, format: .rgba32Float)
            var currentImg = lvlImg

            let emRounds = (level == 0) ? 2 : 3
            let pmIterations = (level == 0) ? 4 : 6
            let jumpSteps: [Int32] = [8, 4, 2, 1, 2, 1]

            var params = PatchMatchParams(
                iteration: UInt32(level + 1),
                jumpStep: 4,
                searchRadius: Int32(max(8, max(w, h) / 3)),
                width: Int32(w),
                height: Int32(h)
            )

            for em in 0..<emRounds {
                if em == 0 {
                    try runCommand { enc in
                        enc.setComputePipelineState(initNNFPipeline)
                        enc.setTexture(currentImg, index: 0)
                        enc.setTexture(lvlMask, index: 1)
                        enc.setTexture(nnfA, index: 2)
                        enc.setBytes(&params, length: MemoryLayout<PatchMatchParams>.stride, index: 0)
                        dispatch(enc, pipeline: initNNFPipeline, width: w, height: h)
                    }
                }

                for iter in 0..<pmIterations {
                    params.iteration = UInt32(em * 10 + iter + 1)
                    params.jumpStep = jumpSteps[iter % jumpSteps.count]
                    let nnfSrc = (iter % 2 == 0) ? nnfA : nnfB
                    let nnfDst = (iter % 2 == 0) ? nnfB : nnfA

                    try runCommand { enc in
                        enc.setComputePipelineState(patchMatchPipeline)
                        enc.setTexture(currentImg, index: 0)
                        enc.setTexture(lvlMask, index: 1)
                        enc.setTexture(nnfSrc, index: 2)
                        enc.setTexture(nnfDst, index: 3)
                        enc.setBytes(&params, length: MemoryLayout<PatchMatchParams>.stride, index: 0)
                        dispatch(enc, pipeline: patchMatchPipeline, width: w, height: h)
                    }
                }

                let finalNNF = (pmIterations % 2 == 0) ? nnfA : nnfB
                let voteOut = try makeTexture(width: w, height: h, format: .rgba16Float)
                try runCommand { enc in
                    enc.setComputePipelineState(patchVotePipeline)
                    enc.setTexture(currentImg, index: 0)
                    enc.setTexture(lvlMask, index: 1)
                    enc.setTexture(finalNNF, index: 2)
                    enc.setTexture(voteOut, index: 3)
                    dispatch(enc, pipeline: patchVotePipeline, width: w, height: h)
                }
                currentImg = voteOut
            }

            // Store EM-refined result for next finer level
            imgPyramid[level] = currentImg
        }

        // Gradient-domain Poisson seamless color/luminance matching at full resolution
        progress?(0.90, "Matching lighting & gradients…")
        let lapTex = try makeTexture(width: cropW, height: cropH, format: .rgba16Float)
        try runCommand { enc in
            enc.setComputePipelineState(laplacianPipeline)
            enc.setTexture(imgPyramid[0], index: 0)
            enc.setTexture(lapTex, index: 1)
            dispatch(enc, pipeline: laplacianPipeline, width: cropW, height: cropH)
        }

        let poissonA = imgPyramid[0]
        let poissonB = try makeTexture(width: cropW, height: cropH, format: .rgba16Float)
        for step in 0..<20 {
            let src = (step % 2 == 0) ? poissonA : poissonB
            let dst = (step % 2 == 0) ? poissonB : poissonA
            try runCommand { enc in
                enc.setComputePipelineState(poissonJacobiPipeline)
                enc.setTexture(src, index: 0)
                enc.setTexture(origImgTex, index: 1)
                enc.setTexture(lapTex, index: 2)
                enc.setTexture(baseMaskTex, index: 3)
                enc.setTexture(dst, index: 4)
                dispatch(enc, pipeline: poissonJacobiPipeline, width: cropW, height: cropH)
            }
        }
        let poissonSolved = poissonA

        // Final zero-ghosting composite over original crop
        progress?(0.96, "Blending edges…")
        let finalCropTex = try makeTexture(width: cropW, height: cropH, format: .rgba16Float)
        try runCommand { enc in
            enc.setComputePipelineState(featherCompositePipeline)
            enc.setTexture(origImgTex, index: 0)
            enc.setTexture(poissonSolved, index: 1)
            enc.setTexture(baseMaskTex, index: 2)
            enc.setTexture(finalCropTex, index: 3)
            dispatch(enc, pipeline: featherCompositePipeline, width: cropW, height: cropH)
        }

        guard let cropOutCI = CIImage(mtlTexture: finalCropTex, options: [.colorSpace: colorSpace]) else {
            throw MetalEngineError.commandBufferFailed
        }

        let positionedCrop = cropOutCI.transformed(by: CGAffineTransform(translationX: ciCropRect.origin.x, y: ciCropRect.origin.y))
        let compositedFull = positionedCrop.composited(over: fullSourceCI).cropped(to: fullSourceCI.extent)

        guard let resultCG = ciContext.createCGImage(compositedFull, from: fullSourceCI.extent, format: .RGBA8, colorSpace: colorSpace) else {
            throw MetalEngineError.commandBufferFailed
        }

        progress?(1.0, "Erased cleanly")
        return resultCG
    }

    // MARK: - Vision Foreground Subject Auto-Selection (macOS 14+ Neural Engine)

    /// Uses Apple Vision's `VNGenerateForegroundInstanceMaskRequest` to auto-select a subject/object.
    /// If `normalizedPoint` (top-left origin 0...1) is given, selects the instance at that point; otherwise all foreground instances.
    public static func detectSubjectMask(
        in cgImage: CGImage,
        at normalizedPoint: CGPoint? = nil
    ) -> CGImage? {
        guard #available(macOS 14.0, *) else { return nil }
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        do {
            try handler.perform([request])
            guard let obs = request.results?.first else { return nil }
            let instances = obs.allInstances
            guard !instances.isEmpty else { return nil }

            let maskBuffer: CVPixelBuffer
            if let pt = normalizedPoint {
                // Convert top-left normalized point to Vision's normalized coordinates and pick matching instance
                let instanceMap = obs.instanceMask
                CVPixelBufferLockBaseAddress(instanceMap, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(instanceMap, .readOnly) }
                let mw = CVPixelBufferGetWidth(instanceMap)
                let mh = CVPixelBufferGetHeight(instanceMap)
                let px = min(max(Int(pt.x * CGFloat(mw)), 0), mw - 1)
                let py = min(max(Int(pt.y * CGFloat(mh)), 0), mh - 1)
                var chosen = instances
                if let base = CVPixelBufferGetBaseAddress(instanceMap) {
                    let bpr = CVPixelBufferGetBytesPerRow(instanceMap)
                    let val = base.advanced(by: py * bpr).assumingMemoryBound(to: UInt8.self)[px]
                    if val > 0 && instances.contains(Int(val)) {
                        chosen = IndexSet(integer: Int(val))
                    }
                }
                maskBuffer = try obs.generateScaledMaskForImage(forInstances: chosen, from: handler)
            } else {
                maskBuffer = try obs.generateScaledMaskForImage(forInstances: instances, from: handler)
            }

            // Dilate slightly (~5px) so edges & anti-aliased halos around the object are also erased
            var maskCI = CIImage(cvPixelBuffer: maskBuffer)
            let morph = CIFilter.morphologyMaximum()
            morph.inputImage = maskCI
            morph.radius = 5.0
            if let dilated = morph.outputImage?.cropped(to: maskCI.extent) {
                maskCI = dilated
            }

            let ctx = MetalImageEngine.shared?.ciContext ?? CIContext()
            return ctx.createCGImage(maskCI, from: maskCI.extent, format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
        } catch {
            return nil
        }
    }

    // MARK: - Mask Rasterization & Helpers

    /// Rasterizes normalized brush strokes (top-left origin `0...1`) into a grayscale `CGImage` mask.
    public static func rasterizeStrokes(
        _ strokes: [EraserStroke],
        width: Int,
        height: Int
    ) -> CGImage? {
        guard !strokes.isEmpty, width > 0, height > 0 else { return nil }
        let grayCS = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: grayCS,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }

        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))

        ctx.setStrokeColor(gray: 1.0, alpha: 1.0)
        ctx.setFillColor(gray: 1.0, alpha: 1.0)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)

        let minDim = CGFloat(min(width, height))
        for stroke in strokes where !stroke.points.isEmpty {
            let lineWidth = max(2.0, CGFloat(stroke.normalizedRadius) * 2.0 * minDim)
            ctx.setLineWidth(lineWidth)

            if stroke.points.count == 1 {
                let p = stroke.points[0]
                let cx = p.x * CGFloat(width)
                let cy = (1.0 - p.y) * CGFloat(height)
                let r = lineWidth * 0.5
                ctx.fillEllipse(in: CGRect(x: cx - r, y: cy - r, width: lineWidth, height: lineWidth))
            } else {
                ctx.beginPath()
                for (i, pt) in stroke.points.enumerated() {
                    let x = pt.x * CGFloat(width)
                    let y = (1.0 - pt.y) * CGFloat(height)
                    if i == 0 {
                        ctx.move(to: CGPoint(x: x, y: y))
                    } else {
                        ctx.addLine(to: CGPoint(x: x, y: y))
                    }
                }
                ctx.strokePath()
            }
        }
        return ctx.makeImage()
    }

    /// Combines manual brush strokes and an optional Vision foreground mask into one grayscale `CGImage` mask.
    public static func combineMask(
        strokes: [EraserStroke],
        visionMask: CGImage?,
        width: Int,
        height: Int
    ) -> CGImage? {
        let strokeMask = rasterizeStrokes(strokes, width: width, height: height)
        if let sMask = strokeMask, let vMask = visionMask {
            let sCI = CIImage(cgImage: sMask)
            let vCI = CIImage(cgImage: vMask).transformed(
                by: CGAffineTransform(
                    scaleX: CGFloat(width) / CGFloat(max(1, vMask.width)),
                    y: CGFloat(height) / CGFloat(max(1, vMask.height))
                )
            )
            let maxFilter = CIFilter.maximumCompositing()
            maxFilter.inputImage = sCI
            maxFilter.backgroundImage = vCI
            if let out = maxFilter.outputImage?.cropped(to: CGRect(x: 0, y: 0, width: width, height: height)) {
                let ctx = MetalImageEngine.shared?.ciContext ?? CIContext()
                return ctx.createCGImage(out, from: out.extent, format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
            }
            return sMask
        }
        return strokeMask ?? visionMask
    }

    private struct PixelBounds {
        let x: Int
        let y: Int
        let width: Int
        let height: Int
    }

    private static func findMaskBoundingBox(maskCGImage: CGImage, targetWidth: Int, targetHeight: Int) -> PixelBounds? {
        let w = maskCGImage.width
        let h = maskCGImage.height
        guard w > 0, h > 0 else { return nil }

        var pixels = [UInt8](repeating: 0, count: w * h)
        let grayCS = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: &pixels,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w,
            space: grayCS,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }
        ctx.draw(maskCGImage, in: CGRect(x: 0, y: 0, width: w, height: h))

        var minX = w
        var minY = h
        var maxX = -1
        var maxY = -1
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                if pixels[row + x] > 128 {
                    if x < minX { minX = x }
                    if x > maxX { maxX = x }
                    if y < minY { minY = y }
                    if y > maxY { maxY = y }
                }
            }
        }

        guard maxX >= minX, maxY >= minY else { return nil }
        let sx = Double(targetWidth) / Double(w)
        let sy = Double(targetHeight) / Double(h)
        let rx = Int(floor(Double(minX) * sx))
        let ry = Int(floor(Double(minY) * sy))
        let rMaxX = Int(ceil(Double(maxX + 1) * sx))
        let rMaxY = Int(ceil(Double(maxY + 1) * sy))
        return PixelBounds(x: rx, y: ry, width: max(1, rMaxX - rx), height: max(1, rMaxY - ry))
    }

    private func makeTexture(width: Int, height: Int, format: MTLPixelFormat) throws -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw MetalEngineError.textureCreationFailed
        }
        return tex
    }

    private func runCommand(_ encode: (MTLComputeCommandEncoder) -> Void) throws {
        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw MetalEngineError.commandBufferFailed
        }
        encode(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.status == .error {
            throw MetalEngineError.commandBufferFailed
        }
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, width: Int, height: Int) {
        let w = pipeline.threadExecutionWidth
        let h = max(1, pipeline.maxTotalThreadsPerThreadgroup / w)
        encoder.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1)
        )
    }
}

/// A single normalized brush stroke for the Smart Eraser (top-left origin `0...1`).
public struct EraserStroke: Identifiable, Sendable {
    public let id = UUID()
    public var points: [CGPoint]
    public var normalizedRadius: Float

    public init(points: [CGPoint], normalizedRadius: Float) {
        self.points = points
        self.normalizedRadius = normalizedRadius
    }
}
