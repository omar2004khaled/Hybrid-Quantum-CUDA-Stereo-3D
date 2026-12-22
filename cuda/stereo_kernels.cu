// Hybrid Quantum-CUDA Stereo 3D Reconstruction
// Native CUDA Kernels for:
//   1. RGB -> Grayscale + Horizontal Sobel Gradient
//   2. 9x7 62-bit Census Transform
//   3. AD-Census + Gradient Matching Cost Volume (Left & Right views)
//   4. Edge-Aware Separable Bilateral Cost Aggregation
//   5. 8-Direction Semi-Global Matching (SGM) DP Aggregation on GPU
//   6. Winner-Takes-All + Quadratic Subpixel Refinement + Left-Right Consistency
//   7. Per-Region Cost Profile Aggregation (for QUBO/QAOA Candidate Extraction)
//   8. Region-Guided Narrow-Band Subpixel Refinement + Edge-Aware Bilateral Median
//   9. 3D Point Cloud Back-Projection
//
// Compiled as a Windows DLL via nvcc targeting RTX 3060 (sm_86).

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

#ifdef _WIN32
#define STEREO_API extern "C" __declspec(dllexport)
#else
#define STEREO_API extern "C"
#endif

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t _err = (expr);                                                \
        if (_err != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",                      \
                    (int)_err, cudaGetErrorString(_err), __FILE__, __LINE__);     \
            return (int)_err;                                                     \
        }                                                                         \
    } while (0)

// -----------------------------------------------------------------------------
// Kernel 1: BGR uint8 -> float grayscale [0..255] + horizontal Sobel gradient
// -----------------------------------------------------------------------------
__global__ void k_bgr_to_gray(
    const uint8_t* __restrict__ bgr,
    float* __restrict__ gray,
    int H, int W)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = (y * W + x) * 3;
    float b = (float)bgr[idx + 0];
    float g = (float)bgr[idx + 1];
    float r = (float)bgr[idx + 2];
    gray[y * W + x] = 0.114f * b + 0.587f * g + 0.299f * r;
}

__global__ void k_sobel_x(
    const float* __restrict__ gray,
    float* __restrict__ grad_x,
    int H, int W)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int xm = max(0, x - 1), xp = min(W - 1, x + 1);
    int ym = max(0, y - 1), yp = min(H - 1, y + 1);
    float gx = -gray[ym * W + xm] + gray[ym * W + xp]
               - 2.0f * gray[y * W + xm] + 2.0f * gray[y * W + xp]
               - gray[yp * W + xm] + gray[yp * W + xp];
    grad_x[y * W + x] = 0.25f * gx;
}

// -----------------------------------------------------------------------------
// Kernel 2: 9x7 62-bit Census Transform (stored in uint64_t)
// -----------------------------------------------------------------------------
__global__ void k_census_9x7(
    const float* __restrict__ gray,
    uint64_t* __restrict__ census,
    int H, int W)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float center = gray[y * W + x];
    uint64_t bits = 0ULL;
    int bit = 0;
    #pragma unroll
    for (int dy = -3; dy <= 3; ++dy) {
        int yy = min(max(y + dy, 0), H - 1);
        #pragma unroll
        for (int dx = -4; dx <= 4; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int xx = min(max(x + dx, 0), W - 1);
            if (gray[yy * W + xx] < center) {
                bits |= (1ULL << bit);
            }
            ++bit;
        }
    }
    census[y * W + x] = bits;
}

// -----------------------------------------------------------------------------
// Kernel 3: AD-Census + Horizontal Gradient Cost Volume
// direction = +1 for left-to-right (x_r = x - d)
// direction = -1 for right-to-left (x_l = x + d)
// Output layout: cost[(y * W + x) * D + d]
// -----------------------------------------------------------------------------
__global__ void k_ad_census_cost(
    const uint8_t* __restrict__ ref_bgr,
    const uint8_t* __restrict__ tgt_bgr,
    const uint64_t* __restrict__ ref_census,
    const uint64_t* __restrict__ tgt_census,
    const float* __restrict__ ref_gx,
    const float* __restrict__ tgt_gx,
    float* __restrict__ cost_vol,
    int H, int W, int D,
    int direction,
    float lambda_ad,
    float lambda_census,
    float lambda_grad)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int p_idx = y * W + x;
    int rgb_p = p_idx * 3;
    float b0 = (float)ref_bgr[rgb_p + 0];
    float g0 = (float)ref_bgr[rgb_p + 1];
    float r0 = (float)ref_bgr[rgb_p + 2];
    uint64_t c0 = ref_census[p_idx];
    float gx0 = ref_gx[p_idx];

    float* out_row = cost_vol + ((size_t)p_idx * (size_t)D);
    const float inv_norm = 1.0f / 2.5f;

    for (int d = 0; d < D; ++d) {
        int tx = x - direction * d;
        if (tx < 0 || tx >= W) {
            // Border penalty: high neutral cost so in-bounds matches are preferred
            out_row[d] = 0.85f;
            continue;
        }
        int q_idx = y * W + tx;
        int rgb_q = q_idx * 3;
        float ad = (fabsf(b0 - (float)tgt_bgr[rgb_q + 0])
                  + fabsf(g0 - (float)tgt_bgr[rgb_q + 1])
                  + fabsf(r0 - (float)tgt_bgr[rgb_q + 2])) * (1.0f / 3.0f);
        int hd = __popcll(c0 ^ tgt_census[q_idx]);
        float gd = fabsf(gx0 - tgt_gx[q_idx]);

        float cad = 1.0f - __expf(-ad / lambda_ad);
        float ccen = 1.0f - __expf(-(float)hd / lambda_census);
        float cgrad = 1.0f - __expf(-gd / lambda_grad);
        out_row[d] = (cad + ccen + 0.5f * cgrad) * inv_norm;
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: Separable Edge-Aware Bilateral Cost Aggregation (Horizontal & Vertical)
// -----------------------------------------------------------------------------
__global__ void k_bilateral_agg_horiz(
    const float* __restrict__ cost_in,
    const uint8_t* __restrict__ bgr,
    float* __restrict__ cost_out,
    int H, int W, int D,
    int radius,
    float inv_2sigma_s2,
    float inv_2sigma_c2)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y;
    int y = blockIdx.z;
    if (d >= D || x >= W || y >= H) return;

    int c_rgb = (y * W + x) * 3;
    float b0 = (float)bgr[c_rgb + 0];
    float g0 = (float)bgr[c_rgb + 1];
    float r0 = (float)bgr[c_rgb + 2];

    float num = 0.0f;
    float den = 0.0f;
    int x_start = max(0, x - radius);
    int x_end = min(W - 1, x + radius);

    for (int xx = x_start; xx <= x_end; ++xx) {
        int q_rgb = (y * W + xx) * 3;
        float db = (float)bgr[q_rgb + 0] - b0;
        float dg = (float)bgr[q_rgb + 1] - g0;
        float dr = (float)bgr[q_rgb + 2] - r0;
        float c2 = db * db + dg * dg + dr * dr;
        float s2 = (float)((xx - x) * (xx - x));
        float w = __expf(-s2 * inv_2sigma_s2 - c2 * inv_2sigma_c2);
        num += w * cost_in[((size_t)(y * W + xx) * (size_t)D) + d];
        den += w;
    }
    cost_out[((size_t)(y * W + x) * (size_t)D) + d] = num / fmaxf(den, 1e-6f);
}

__global__ void k_bilateral_agg_vert(
    const float* __restrict__ cost_in,
    const uint8_t* __restrict__ bgr,
    float* __restrict__ cost_out,
    int H, int W, int D,
    int radius,
    float inv_2sigma_s2,
    float inv_2sigma_c2)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y;
    int y = blockIdx.z;
    if (d >= D || x >= W || y >= H) return;

    int c_rgb = (y * W + x) * 3;
    float b0 = (float)bgr[c_rgb + 0];
    float g0 = (float)bgr[c_rgb + 1];
    float r0 = (float)bgr[c_rgb + 2];

    float num = 0.0f;
    float den = 0.0f;
    int y_start = max(0, y - radius);
    int y_end = min(H - 1, y + radius);

    for (int yy = y_start; yy <= y_end; ++yy) {
        int q_rgb = (yy * W + x) * 3;
        float db = (float)bgr[q_rgb + 0] - b0;
        float dg = (float)bgr[q_rgb + 1] - g0;
        float dr = (float)bgr[q_rgb + 2] - r0;
        float c2 = db * db + dg * dg + dr * dr;
        float s2 = (float)((yy - y) * (yy - y));
        float w = __expf(-s2 * inv_2sigma_s2 - c2 * inv_2sigma_c2);
        num += w * cost_in[((size_t)(yy * W + x) * (size_t)D) + d];
        den += w;
    }
    cost_out[((size_t)(y * W + x) * (size_t)D) + d] = num / fmaxf(den, 1e-6f);
}

// -----------------------------------------------------------------------------
// Kernel 5: 8-Direction Semi-Global Matching (SGM) DP on GPU
// One CUDA block per scanline, blockDim.x = next_pow2(D) (<= 256).
// Supports all 8 directions (dx, dy) in {(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(1,-1),(-1,1)}.
// Accumulates directional path cost directly into agg_vol (using float +=, no atomics needed
// because each pass visits every pixel along exactly one scanline!).
// -----------------------------------------------------------------------------
__global__ void k_sgm_direction(
    const float* __restrict__ cost_vol,
    const float* __restrict__ gray,
    float* __restrict__ agg_vol,
    int H, int W, int D,
    int dx, int dy,
    float P1, float P2, float edge_scale)
{
    extern __shared__ float smem[];
    // smem[0 .. blockDim.x-1]               : L_prev
    // smem[blockDim.x .. 2*blockDim.x-1]    : reduce_buf
    float* L_prev = smem;
    float* red = smem + blockDim.x;

    int tid = threadIdx.x;
    int line_id = blockIdx.x;

    // Compute starting (x, y) and step count for this scanline
    int x = 0, y = 0;
    if (dx != 0 && dy == 0) {
        // Horizontal scanlines: H lines
        if (line_id >= H) return;
        y = line_id;
        x = (dx > 0) ? 0 : (W - 1);
    } else if (dx == 0 && dy != 0) {
        // Vertical scanlines: W lines
        if (line_id >= W) return;
        x = line_id;
        y = (dy > 0) ? 0 : (H - 1);
    } else {
        // Diagonal scanlines: H + W - 1 lines
        if (line_id >= H + W - 1) return;
        if (dx > 0 && dy > 0) {
            // Start along top edge (y=0, x=0..W-1) and left edge (x=0, y=1..H-1)
            if (line_id < W) { x = line_id; y = 0; }
            else { x = 0; y = line_id - W + 1; }
        } else if (dx < 0 && dy < 0) {
            // Start along bottom edge (y=H-1, x=0..W-1) and right edge (x=W-1, y=0..H-2)
            if (line_id < W) { x = line_id; y = H - 1; }
            else { x = W - 1; y = line_id - W; }
        } else if (dx > 0 && dy < 0) {
            // Start along bottom edge (y=H-1, x=0..W-1) and left edge (x=0, y=0..H-2)
            if (line_id < W) { x = line_id; y = H - 1; }
            else { x = 0; y = line_id - W; }
        } else {
            // dx < 0 && dy > 0: top edge (y=0, x=0..W-1) and right edge (x=W-1, y=1..H-1)
            if (line_id < W) { x = line_id; y = 0; }
            else { x = W - 1; y = line_id - W + 1; }
        }
    }

    // Initialize first pixel along scanline
    size_t p_idx = (size_t)(y * W + x);
    float c0 = (tid < D) ? cost_vol[p_idx * (size_t)D + tid] : 1e20f;
    L_prev[tid] = c0;
    if (tid < D) {
        agg_vol[p_idx * (size_t)D + tid] += c0;
    }
    float prev_g = gray[p_idx];
    __syncthreads();

    x += dx;
    y += dy;
    while (x >= 0 && x < W && y >= 0 && y < H) {
        // Compute min_k L_prev[k] in shared memory
        red[tid] = (tid < D) ? L_prev[tid] : 1e20f;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                red[tid] = fminf(red[tid], red[tid + s]);
            }
            __syncthreads();
        }
        float min_prev = red[0];

        p_idx = (size_t)(y * W + x);
        float curr_g = gray[p_idx];
        float dg = fabsf(curr_g - prev_g);
        float p2_adapt = fmaxf(P1 * 1.15f, P2 / (1.0f + dg * edge_scale));

        float L_new = 1e20f;
        if (tid < D) {
            float c_pd = cost_vol[p_idx * (size_t)D + tid];
            float v_same = L_prev[tid];
            float v_m1 = (tid > 0) ? (L_prev[tid - 1] + P1) : 1e20f;
            float v_p1 = (tid + 1 < D) ? (L_prev[tid + 1] + P1) : 1e20f;
            float v_jump = min_prev + p2_adapt;
            float best = fminf(fminf(v_same, v_m1), fminf(v_p1, v_jump));
            L_new = c_pd + best - min_prev;
            agg_vol[p_idx * (size_t)D + tid] += L_new;
        }
        __syncthreads();
        L_prev[tid] = L_new;
        prev_g = curr_g;
        __syncthreads();

        x += dx;
        y += dy;
    }
}

// -----------------------------------------------------------------------------
// Kernel 6: Winner-Takes-All + Subpixel Quadratic Fit + Confidence
// -----------------------------------------------------------------------------
__global__ void k_wta_subpixel(
    const float* __restrict__ vol,
    float* __restrict__ disp_out,
    float* __restrict__ conf_out,
    int H, int W, int D)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    size_t base = (size_t)(y * W + x) * (size_t)D;
    float best_c = 1e30f;
    float second_c = 1e30f;
    int best_d = 0;

    for (int d = 0; d < D; ++d) {
        float c = vol[base + d];
        if (c < best_c) {
            best_c = c;
            best_d = d;
        }
    }
    // Second best non-adjacent disparity for uniqueness confidence
    for (int d = 0; d < D; ++d) {
        if (abs(d - best_d) <= 2) continue;
        float c = vol[base + d];
        if (c < second_c) second_c = c;
    }

    float d_sub = (float)best_d;
    if (best_d > 0 && best_d < D - 1) {
        float cm = vol[base + best_d - 1];
        float c0 = vol[base + best_d];
        float cp = vol[base + best_d + 1];
        float denom = 2.0f * (cm - 2.0f * c0 + cp);
        if (fabsf(denom) > 1e-6f) {
            float delta = (cm - cp) / denom;
            if (delta > -0.5f && delta < 0.5f) {
                d_sub += delta;
            }
        }
    }
    disp_out[y * W + x] = d_sub;
    if (conf_out != nullptr) {
        conf_out[y * W + x] = (second_c > 1e20f) ? 0.0f : (second_c - best_c) / fmaxf(second_c, 1e-6f);
    }
}

// -----------------------------------------------------------------------------
// Kernel 6b: Left-Right Consistency Check + Edge-Aware Hole Fill
// -----------------------------------------------------------------------------
__global__ void k_lrc_mask(
    const float* __restrict__ disp_L,
    const float* __restrict__ disp_R,
    uint8_t* __restrict__ valid_mask,
    int H, int W, float max_diff)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float dL = disp_L[y * W + x];
    int xr = (int)roundf((float)x - dL);
    uint8_t ok = 0;
    if (xr >= 0 && xr < W && dL > 0.5f) {
        float dR = disp_R[y * W + xr];
        if (fabsf(dL - dR) <= max_diff) {
            ok = 1;
        }
    }
    valid_mask[y * W + x] = ok;
}

__global__ void k_fill_occlusions_bg(
    const float* __restrict__ disp_in,
    const uint8_t* __restrict__ valid_mask,
    float* __restrict__ disp_out,
    int H, int W)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    if (valid_mask[idx]) {
        disp_out[idx] = disp_in[idx];
        return;
    }
    // Search left and right for nearest valid disparities and take background (minimum disparity)
    float d_left = -1.0f, d_right = -1.0f;
    for (int xx = x - 1; xx >= 0; --xx) {
        if (valid_mask[y * W + xx]) { d_left = disp_in[y * W + xx]; break; }
    }
    for (int xx = x + 1; xx < W; ++xx) {
        if (valid_mask[y * W + xx]) { d_right = disp_in[y * W + xx]; break; }
    }
    if (d_left >= 0.0f && d_right >= 0.0f) {
        disp_out[idx] = fminf(d_left, d_right);
    } else if (d_left >= 0.0f) {
        disp_out[idx] = d_left;
    } else if (d_right >= 0.0f) {
        disp_out[idx] = d_right;
    } else {
        disp_out[idx] = disp_in[idx];
    }
}

// -----------------------------------------------------------------------------
// Kernel 7: Per-Region Cost Profile Aggregation on GPU
// Sums cost_vol[(y, x, d)] over all pixels belonging to superpixel labels[y, x]
// -----------------------------------------------------------------------------
__global__ void k_aggregate_region_costs(
    const float* __restrict__ cost_vol,
    const int32_t* __restrict__ labels,
    float* __restrict__ region_costs,
    int32_t* __restrict__ region_counts,
    int H, int W, int D, int num_regions)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int p = blockIdx.y * blockDim.y + threadIdx.y;
    int N = H * W;
    if (p >= N || d >= D) return;

    int r = labels[p];
    if (r < 0 || r >= num_regions) return;

    atomicAdd(&region_costs[(size_t)r * (size_t)D + d], cost_vol[(size_t)p * (size_t)D + d]);
    if (d == 0) {
        atomicAdd(&region_counts[r], 1);
    }
}

__global__ void k_normalize_region_costs(
    float* __restrict__ region_costs,
    const int32_t* __restrict__ region_counts,
    int num_regions, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= num_regions || d >= D) return;
    int cnt = region_counts[r];
    if (cnt > 0) {
        region_costs[(size_t)r * (size_t)D + d] /= (float)cnt;
    }
}

// -----------------------------------------------------------------------------
// Kernel 8: QAOA-Guided Narrow-Band Subpixel Disparity Extraction + Bilateral Smooth
// Searches ONLY inside [region_disp(y,x) - band, region_disp(y,x) + band]
// -----------------------------------------------------------------------------
__global__ void k_guided_narrow_band_wta(
    const float* __restrict__ cost_vol,
    const float* __restrict__ region_disp,
    float* __restrict__ refined_disp,
    int H, int W, int D,
    int half_band,
    float prior_weight)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float d_prior = region_disp[idx];
    int d_center = (int)roundf(d_prior);
    int d_lo = max(0, d_center - half_band);
    int d_hi = min(D - 1, d_center + half_band);

    size_t base = (size_t)idx * (size_t)D;
    float best_val = 1e30f;
    int best_d = min(max(d_center, 0), D - 1);

    for (int d = d_lo; d <= d_hi; ++d) {
        float diff = (float)d - d_prior;
        float val = cost_vol[base + d] + prior_weight * (diff * diff);
        if (val < best_val) {
            best_val = val;
            best_d = d;
        }
    }

    float d_sub = (float)best_d;
    if (best_d > d_lo && best_d < d_hi) {
        float dm = (float)(best_d - 1) - d_prior;
        float d0 = (float)best_d - d_prior;
        float dp = (float)(best_d + 1) - d_prior;
        float cm = cost_vol[base + best_d - 1] + prior_weight * dm * dm;
        float c0 = cost_vol[base + best_d]     + prior_weight * d0 * d0;
        float cp = cost_vol[base + best_d + 1] + prior_weight * dp * dp;
        float denom = 2.0f * (cm - 2.0f * c0 + cp);
        if (fabsf(denom) > 1e-6f) {
            float delta = (cm - cp) / denom;
            if (delta > -0.5f && delta < 0.5f) {
                d_sub += delta;
            }
        }
    }
    refined_disp[idx] = d_sub;
}

__global__ void k_joint_bilateral_disp(
    const float* __restrict__ disp_in,
    const uint8_t* __restrict__ bgr,
    float* __restrict__ disp_out,
    int H, int W,
    int radius,
    float inv_2sigma_s2,
    float inv_2sigma_c2,
    float inv_2sigma_d2)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float d0 = disp_in[idx];
    float b0 = (float)bgr[idx * 3 + 0];
    float g0 = (float)bgr[idx * 3 + 1];
    float r0 = (float)bgr[idx * 3 + 2];

    float num = 0.0f;
    float den = 0.0f;
    int y0 = max(0, y - radius), y1 = min(H - 1, y + radius);
    int x0 = max(0, x - radius), x1 = min(W - 1, x + radius);

    for (int yy = y0; yy <= y1; ++yy) {
        for (int xx = x0; xx <= x1; ++xx) {
            int q = yy * W + xx;
            float dq = disp_in[q];
            float dd = dq - d0;
            float db = (float)bgr[q * 3 + 0] - b0;
            float dg = (float)bgr[q * 3 + 1] - g0;
            float dr = (float)bgr[q * 3 + 2] - r0;
            float s2 = (float)((xx - x) * (xx - x) + (yy - y) * (yy - y));
            float c2 = db * db + dg * dg + dr * dr;
            float w = __expf(-s2 * inv_2sigma_s2 - c2 * inv_2sigma_c2 - (dd * dd) * inv_2sigma_d2);
            num += w * dq;
            den += w;
        }
    }
    disp_out[idx] = num / fmaxf(den, 1e-6f);
}

// -----------------------------------------------------------------------------
// Kernel 9: 3D Back-Projection on GPU (Disparity -> XYZ in meters)
// -----------------------------------------------------------------------------
__global__ void k_backproject_3d(
    const float* __restrict__ disp,
    float* __restrict__ xyz_out,
    int H, int W,
    float fx, float fy, float cx, float cy,
    float baseline_m, float doffs, float min_disp)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float d = disp[idx];
    float denom = d + doffs;
    float* out = xyz_out + (size_t)idx * 3;
    if (d > min_disp && denom > min_disp && isfinite(d)) {
        float Z = (baseline_m * fx) / denom;
        float X = ((float)x - cx) * Z / fx;
        float Y = ((float)y - cy) * Z / fy;
        out[0] = X;
        out[1] = Y;
        out[2] = Z;
    } else {
        out[0] = NAN;
        out[1] = NAN;
        out[2] = NAN;
    }
}

// =============================================================================
// Exported C API Functions
// =============================================================================

static int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

STEREO_API int cuda_get_device_info(
    char* name_buf, int name_len,
    int* cc_major, int* cc_minor,
    size_t* total_mem_bytes, size_t* free_mem_bytes)
{
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    snprintf(name_buf, (size_t)name_len, "%s", prop.name);
    *cc_major = prop.major;
    *cc_minor = prop.minor;
    CUDA_CHECK(cudaMemGetInfo(free_mem_bytes, total_mem_bytes));
    return 0;
}

// Compute aggregated AD-Census + Gradient cost volume on GPU.
// Returns cost volume (H*W*D floats) and optional right-view cost volume.
STEREO_API int cuda_compute_cost_volume(
    const uint8_t* h_left_bgr,
    const uint8_t* h_right_bgr,
    int H, int W, int D,
    float lambda_ad, float lambda_census, float lambda_grad,
    int agg_radius, float sigma_s, float sigma_c,
    float* h_cost_L,
    float* h_cost_R,   // optional, pass nullptr to skip
    float* elapsed_ms,
    size_t* peak_vram_bytes)
{
    size_t img_bytes = (size_t)H * W * 3 * sizeof(uint8_t);
    size_t pix_f_bytes = (size_t)H * W * sizeof(float);
    size_t pix_u64_bytes = (size_t)H * W * sizeof(uint64_t);
    size_t vol_bytes = (size_t)H * W * D * sizeof(float);

    uint8_t *d_lbgr = nullptr, *d_rbgr = nullptr;
    float *d_lgray = nullptr, *d_rgray = nullptr, *d_lgx = nullptr, *d_rgx = nullptr;
    uint64_t *d_lcensus = nullptr, *d_rcensus = nullptr;
    float *d_vol_a = nullptr, *d_vol_b = nullptr;

    CUDA_CHECK(cudaMalloc(&d_lbgr, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_rbgr, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_lgray, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_rgray, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_lgx, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_rgx, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_lcensus, pix_u64_bytes));
    CUDA_CHECK(cudaMalloc(&d_rcensus, pix_u64_bytes));
    CUDA_CHECK(cudaMalloc(&d_vol_a, vol_bytes));
    CUDA_CHECK(cudaMalloc(&d_vol_b, vol_bytes));

    if (peak_vram_bytes) {
        *peak_vram_bytes = 2 * img_bytes + 4 * pix_f_bytes + 2 * pix_u64_bytes + 2 * vol_bytes;
    }

    CUDA_CHECK(cudaMemcpy(d_lbgr, h_left_bgr, img_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rbgr, h_right_bgr, img_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start));

    dim3 blk2d(16, 16);
    dim3 grd2d((W + 15) / 16, (H + 15) / 16);

    k_bgr_to_gray<<<grd2d, blk2d>>>(d_lbgr, d_lgray, H, W);
    k_bgr_to_gray<<<grd2d, blk2d>>>(d_rbgr, d_rgray, H, W);
    k_sobel_x<<<grd2d, blk2d>>>(d_lgray, d_lgx, H, W);
    k_sobel_x<<<grd2d, blk2d>>>(d_rgray, d_rgx, H, W);
    k_census_9x7<<<grd2d, blk2d>>>(d_lgray, d_lcensus, H, W);
    k_census_9x7<<<grd2d, blk2d>>>(d_rgray, d_rcensus, H, W);

    float inv_2s2 = 1.0f / (2.0f * sigma_s * sigma_s);
    float inv_2c2 = 1.0f / (2.0f * sigma_c * sigma_c);
    dim3 blk_d(min(256, next_pow2(D)));
    dim3 grd_d((D + blk_d.x - 1) / blk_d.x, W, H);

    // Left-to-right cost volume + bilateral aggregation
    k_ad_census_cost<<<grd2d, blk2d>>>(
        d_lbgr, d_rbgr, d_lcensus, d_rcensus, d_lgx, d_rgx,
        d_vol_a, H, W, D, +1, lambda_ad, lambda_census, lambda_grad);

    if (agg_radius > 0) {
        k_bilateral_agg_horiz<<<grd_d, blk_d>>>(d_vol_a, d_lbgr, d_vol_b, H, W, D, agg_radius, inv_2s2, inv_2c2);
        k_bilateral_agg_vert<<<grd_d, blk_d>>>(d_vol_b, d_lbgr, d_vol_a, H, W, D, agg_radius, inv_2s2, inv_2c2);
    }

    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms_left = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_left, ev_start, ev_stop));
    CUDA_CHECK(cudaMemcpy(h_cost_L, d_vol_a, vol_bytes, cudaMemcpyDeviceToHost));

    float ms_right = 0.0f;
    if (h_cost_R != nullptr) {
        CUDA_CHECK(cudaEventRecord(ev_start));
        k_ad_census_cost<<<grd2d, blk2d>>>(
            d_rbgr, d_lbgr, d_rcensus, d_lcensus, d_rgx, d_lgx,
            d_vol_a, H, W, D, -1, lambda_ad, lambda_census, lambda_grad);
        if (agg_radius > 0) {
            k_bilateral_agg_horiz<<<grd_d, blk_d>>>(d_vol_a, d_rbgr, d_vol_b, H, W, D, agg_radius, inv_2s2, inv_2c2);
            k_bilateral_agg_vert<<<grd_d, blk_d>>>(d_vol_b, d_rbgr, d_vol_a, H, W, D, agg_radius, inv_2s2, inv_2c2);
        }
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        CUDA_CHECK(cudaEventElapsedTime(&ms_right, ev_start, ev_stop));
        CUDA_CHECK(cudaMemcpy(h_cost_R, d_vol_a, vol_bytes, cudaMemcpyDeviceToHost));
    }

    if (elapsed_ms) *elapsed_ms = ms_left + ms_right;

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_lbgr); cudaFree(d_rbgr);
    cudaFree(d_lgray); cudaFree(d_rgray);
    cudaFree(d_lgx); cudaFree(d_rgx);
    cudaFree(d_lcensus); cudaFree(d_rcensus);
    cudaFree(d_vol_a); cudaFree(d_vol_b);
    return 0;
}

// Full GPU-accelerated Stereo Pipeline:
//   AD-Census + Bilateral Cost Aggregation -> 8-dir SGM (Left & Right) ->
//   WTA Subpixel -> Left-Right Consistency -> Background Fill -> Joint Bilateral Polish
STEREO_API int cuda_run_sgm_stereo(
    const uint8_t* h_left_bgr,
    const uint8_t* h_right_bgr,
    int H, int W, int D,
    float lambda_ad, float lambda_census, float lambda_grad,
    int agg_radius, float sigma_s, float sigma_c,
    float sgm_P1, float sgm_P2, float edge_scale,
    float lrc_thresh,
    float* h_disp_out,
    float* h_conf_out,
    uint8_t* h_valid_mask_out,
    float* cost_ms_out,
    float* opt_ms_out,
    float* post_ms_out,
    size_t* peak_vram_bytes)
{
    if (D > 256) {
        fprintf(stderr, "cuda_run_sgm_stereo supports D <= 256 (got %d)\n", D);
        return -1;
    }

    size_t img_bytes = (size_t)H * W * 3 * sizeof(uint8_t);
    size_t pix_f_bytes = (size_t)H * W * sizeof(float);
    size_t pix_u8_bytes = (size_t)H * W * sizeof(uint8_t);
    size_t pix_u64_bytes = (size_t)H * W * sizeof(uint64_t);
    size_t vol_bytes = (size_t)H * W * D * sizeof(float);

    uint8_t *d_lbgr = nullptr, *d_rbgr = nullptr, *d_valid = nullptr;
    float *d_lgray = nullptr, *d_rgray = nullptr, *d_lgx = nullptr, *d_rgx = nullptr;
    uint64_t *d_lcensus = nullptr, *d_rcensus = nullptr;
    float *d_vol_a = nullptr, *d_vol_b = nullptr, *d_sgm = nullptr;
    float *d_disp_L = nullptr, *d_disp_R = nullptr, *d_disp_fill = nullptr, *d_disp_fin = nullptr;
    float *d_conf = nullptr;

    CUDA_CHECK(cudaMalloc(&d_lbgr, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_rbgr, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_valid, pix_u8_bytes));
    CUDA_CHECK(cudaMalloc(&d_lgray, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_rgray, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_lgx, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_rgx, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_lcensus, pix_u64_bytes));
    CUDA_CHECK(cudaMalloc(&d_rcensus, pix_u64_bytes));
    CUDA_CHECK(cudaMalloc(&d_vol_a, vol_bytes));
    CUDA_CHECK(cudaMalloc(&d_vol_b, vol_bytes));
    CUDA_CHECK(cudaMalloc(&d_sgm, vol_bytes));
    CUDA_CHECK(cudaMalloc(&d_disp_L, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_disp_R, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_disp_fill, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_disp_fin, pix_f_bytes));
    CUDA_CHECK(cudaMalloc(&d_conf, pix_f_bytes));

    if (peak_vram_bytes) {
        *peak_vram_bytes = 2 * img_bytes + pix_u8_bytes + 9 * pix_f_bytes
                         + 2 * pix_u64_bytes + 3 * vol_bytes;
    }

    CUDA_CHECK(cudaMemcpy(d_lbgr, h_left_bgr, img_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rbgr, h_right_bgr, img_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));

    dim3 blk2d(16, 16);
    dim3 grd2d((W + 15) / 16, (H + 15) / 16);
    float inv_2s2 = 1.0f / (2.0f * sigma_s * sigma_s);
    float inv_2c2 = 1.0f / (2.0f * sigma_c * sigma_c);
    int sgm_threads = next_pow2(D);
    size_t sgm_smem = (size_t)sgm_threads * 2 * sizeof(float);
    dim3 blk_d(sgm_threads);
    dim3 grd_d((D + blk_d.x - 1) / blk_d.x, W, H);

    const int dirs[8][2] = {
        { 1,  0}, {-1,  0}, { 0,  1}, { 0, -1},
        { 1,  1}, {-1, -1}, { 1, -1}, {-1,  1}
    };

    float total_cost_ms = 0.0f, total_opt_ms = 0.0f, total_post_ms = 0.0f;

    // --- Stage 1: Left features & cost volume ---
    CUDA_CHECK(cudaEventRecord(e0));
    k_bgr_to_gray<<<grd2d, blk2d>>>(d_lbgr, d_lgray, H, W);
    k_bgr_to_gray<<<grd2d, blk2d>>>(d_rbgr, d_rgray, H, W);
    k_sobel_x<<<grd2d, blk2d>>>(d_lgray, d_lgx, H, W);
    k_sobel_x<<<grd2d, blk2d>>>(d_rgray, d_rgx, H, W);
    k_census_9x7<<<grd2d, blk2d>>>(d_lgray, d_lcensus, H, W);
    k_census_9x7<<<grd2d, blk2d>>>(d_rgray, d_rcensus, H, W);

    k_ad_census_cost<<<grd2d, blk2d>>>(
        d_lbgr, d_rbgr, d_lcensus, d_rcensus, d_lgx, d_rgx,
        d_vol_a, H, W, D, +1, lambda_ad, lambda_census, lambda_grad);
    if (agg_radius > 0) {
        k_bilateral_agg_horiz<<<grd_d, blk_d>>>(d_vol_a, d_lbgr, d_vol_b, H, W, D, agg_radius, inv_2s2, inv_2c2);
        k_bilateral_agg_vert<<<grd_d, blk_d>>>(d_vol_b, d_lbgr, d_vol_a, H, W, D, agg_radius, inv_2s2, inv_2c2);
    }
    CUDA_CHECK(cudaEventRecord(e1));

    // --- Stage 2: Left 8-direction SGM optimization ---
    CUDA_CHECK(cudaMemset(d_sgm, 0, vol_bytes));
    for (int k = 0; k < 8; ++k) {
        int dx = dirs[k][0], dy = dirs[k][1];
        int nlines = (dy == 0) ? H : ((dx == 0) ? W : (H + W - 1));
        k_sgm_direction<<<nlines, sgm_threads, sgm_smem>>>(
            d_vol_a, d_lgray, d_sgm, H, W, D, dx, dy, sgm_P1, sgm_P2, edge_scale);
    }
    k_wta_subpixel<<<grd2d, blk2d>>>(d_sgm, d_disp_L, d_conf, H, W, D);
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaEventSynchronize(e2));
    float ms1 = 0.0f, ms2 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms1, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms2, e1, e2));
    total_cost_ms += ms1;
    total_opt_ms += ms2;

    // --- Stage 1b & 2b: Right view cost + SGM for Left-Right Consistency ---
    CUDA_CHECK(cudaEventRecord(e0));
    k_ad_census_cost<<<grd2d, blk2d>>>(
        d_rbgr, d_lbgr, d_rcensus, d_lcensus, d_rgx, d_lgx,
        d_vol_a, H, W, D, -1, lambda_ad, lambda_census, lambda_grad);
    if (agg_radius > 0) {
        k_bilateral_agg_horiz<<<grd_d, blk_d>>>(d_vol_a, d_rbgr, d_vol_b, H, W, D, agg_radius, inv_2s2, inv_2c2);
        k_bilateral_agg_vert<<<grd_d, blk_d>>>(d_vol_b, d_rbgr, d_vol_a, H, W, D, agg_radius, inv_2s2, inv_2c2);
    }
    CUDA_CHECK(cudaEventRecord(e1));

    CUDA_CHECK(cudaMemset(d_sgm, 0, vol_bytes));
    for (int k = 0; k < 8; ++k) {
        int dx = dirs[k][0], dy = dirs[k][1];
        int nlines = (dy == 0) ? H : ((dx == 0) ? W : (H + W - 1));
        k_sgm_direction<<<nlines, sgm_threads, sgm_smem>>>(
            d_vol_a, d_rgray, d_sgm, H, W, D, dx, dy, sgm_P1, sgm_P2, edge_scale);
    }
    k_wta_subpixel<<<grd2d, blk2d>>>(d_sgm, d_disp_R, nullptr, H, W, D);
    CUDA_CHECK(cudaEventRecord(e2));

    // --- Stage 3: Postprocessing (LRC check + Background Occlusion Fill + Joint Bilateral Filter) ---
    k_lrc_mask<<<grd2d, blk2d>>>(d_disp_L, d_disp_R, d_valid, H, W, lrc_thresh);
    k_fill_occlusions_bg<<<grd2d, blk2d>>>(d_disp_L, d_valid, d_disp_fill, H, W);
    k_joint_bilateral_disp<<<grd2d, blk2d>>>(
        d_disp_fill, d_lbgr, d_disp_fin, H, W,
        3, 1.0f / (2.0f * 2.5f * 2.5f), 1.0f / (2.0f * 18.0f * 18.0f), 1.0f / (2.0f * 2.0f * 2.0f));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    float ms1b = 0.0f, ms2b = 0.0f, ms3 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms1b, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms2b, e1, e2));
    CUDA_CHECK(cudaEventElapsedTime(&ms3, e2, e3));
    total_cost_ms += ms1b;
    total_opt_ms += ms2b;
    total_post_ms += ms3;

    CUDA_CHECK(cudaMemcpy(h_disp_out, d_disp_fin, pix_f_bytes, cudaMemcpyDeviceToHost));
    if (h_conf_out) CUDA_CHECK(cudaMemcpy(h_conf_out, d_conf, pix_f_bytes, cudaMemcpyDeviceToHost));
    if (h_valid_mask_out) CUDA_CHECK(cudaMemcpy(h_valid_mask_out, d_valid, pix_u8_bytes, cudaMemcpyDeviceToHost));

    if (cost_ms_out) *cost_ms_out = total_cost_ms;
    if (opt_ms_out) *opt_ms_out = total_opt_ms;
    if (post_ms_out) *post_ms_out = total_post_ms;

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(d_lbgr); cudaFree(d_rbgr); cudaFree(d_valid);
    cudaFree(d_lgray); cudaFree(d_rgray); cudaFree(d_lgx); cudaFree(d_rgx);
    cudaFree(d_lcensus); cudaFree(d_rcensus);
    cudaFree(d_vol_a); cudaFree(d_vol_b); cudaFree(d_sgm);
    cudaFree(d_disp_L); cudaFree(d_disp_R); cudaFree(d_disp_fill); cudaFree(d_disp_fin);
    cudaFree(d_conf);
    return 0;
}

// Aggregate full-resolution cost volume over superpixels on GPU
STEREO_API int cuda_aggregate_region_costs(
    const float* h_cost_vol,
    const int32_t* h_labels,
    int H, int W, int D, int num_regions,
    float* h_region_costs,
    int32_t* h_region_counts,
    float* elapsed_ms)
{
    size_t vol_bytes = (size_t)H * W * D * sizeof(float);
    size_t lbl_bytes = (size_t)H * W * sizeof(int32_t);
    size_t reg_bytes = (size_t)num_regions * D * sizeof(float);
    size_t cnt_bytes = (size_t)num_regions * sizeof(int32_t);

    float *d_vol = nullptr, *d_reg = nullptr;
    int32_t *d_lbl = nullptr, *d_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_vol, vol_bytes));
    CUDA_CHECK(cudaMalloc(&d_lbl, lbl_bytes));
    CUDA_CHECK(cudaMalloc(&d_reg, reg_bytes));
    CUDA_CHECK(cudaMalloc(&d_cnt, cnt_bytes));

    CUDA_CHECK(cudaMemcpy(d_vol, h_cost_vol, vol_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lbl, h_labels, lbl_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_reg, 0, reg_bytes));
    CUDA_CHECK(cudaMemset(d_cnt, 0, cnt_bytes));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    int N = H * W;
    dim3 blk(32, 8);
    dim3 grd((D + 31) / 32, (N + 7) / 8);
    k_aggregate_region_costs<<<grd, blk>>>(d_vol, d_lbl, d_reg, d_cnt, H, W, D, num_regions);

    dim3 blk2(32, 8);
    dim3 grd2((D + 31) / 32, (num_regions + 7) / 8);
    k_normalize_region_costs<<<grd2, blk2>>>(d_reg, d_cnt, num_regions, D);

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    if (elapsed_ms) CUDA_CHECK(cudaEventElapsedTime(elapsed_ms, ev0, ev1));

    CUDA_CHECK(cudaMemcpy(h_region_costs, d_reg, reg_bytes, cudaMemcpyDeviceToHost));
    if (h_region_counts) CUDA_CHECK(cudaMemcpy(h_region_counts, d_cnt, cnt_bytes, cudaMemcpyDeviceToHost));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_vol); cudaFree(d_lbl); cudaFree(d_reg); cudaFree(d_cnt);
    return 0;
}

// QAOA-guided narrow-band subpixel refinement + joint bilateral filter on GPU
STEREO_API int cuda_guided_refine_disparity(
    const float* h_cost_vol,
    const uint8_t* h_left_bgr,
    const float* h_region_disp,
    int H, int W, int D,
    int half_band, float prior_weight,
    float* h_refined_disp,
    float* elapsed_ms)
{
    size_t vol_bytes = (size_t)H * W * D * sizeof(float);
    size_t img_bytes = (size_t)H * W * 3 * sizeof(uint8_t);
    size_t pix_bytes = (size_t)H * W * sizeof(float);

    float *d_vol = nullptr, *d_rdisp = nullptr, *d_tmp = nullptr, *d_out = nullptr;
    uint8_t *d_bgr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_vol, vol_bytes));
    CUDA_CHECK(cudaMalloc(&d_bgr, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_rdisp, pix_bytes));
    CUDA_CHECK(cudaMalloc(&d_tmp, pix_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, pix_bytes));

    CUDA_CHECK(cudaMemcpy(d_vol, h_cost_vol, vol_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bgr, h_left_bgr, img_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rdisp, h_region_disp, pix_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16);
    k_guided_narrow_band_wta<<<grd, blk>>>(d_vol, d_rdisp, d_tmp, H, W, D, half_band, prior_weight);
    k_joint_bilateral_disp<<<grd, blk>>>(
        d_tmp, d_bgr, d_out, H, W,
        3, 1.0f / (2.0f * 2.5f * 2.5f), 1.0f / (2.0f * 18.0f * 18.0f), 1.0f / (2.0f * 2.5f * 2.5f));

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    if (elapsed_ms) CUDA_CHECK(cudaEventElapsedTime(elapsed_ms, ev0, ev1));

    CUDA_CHECK(cudaMemcpy(h_refined_disp, d_out, pix_bytes, cudaMemcpyDeviceToHost));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_vol); cudaFree(d_bgr); cudaFree(d_rdisp); cudaFree(d_tmp); cudaFree(d_out);
    return 0;
}

// Back-project disparity to 3D XYZ coordinates on GPU
STEREO_API int cuda_backproject_3d(
    const float* h_disp,
    int H, int W,
    float fx, float fy, float cx, float cy,
    float baseline_m, float doffs, float min_disp,
    float* h_xyz_out,
    float* elapsed_ms)
{
    size_t pix_bytes = (size_t)H * W * sizeof(float);
    size_t xyz_bytes = (size_t)H * W * 3 * sizeof(float);

    float *d_disp = nullptr, *d_xyz = nullptr;
    CUDA_CHECK(cudaMalloc(&d_disp, pix_bytes));
    CUDA_CHECK(cudaMalloc(&d_xyz, xyz_bytes));
    CUDA_CHECK(cudaMemcpy(d_disp, h_disp, pix_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16);
    k_backproject_3d<<<grd, blk>>>(d_disp, d_xyz, H, W, fx, fy, cx, cy, baseline_m, doffs, min_disp);

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    if (elapsed_ms) CUDA_CHECK(cudaEventElapsedTime(elapsed_ms, ev0, ev1));

    CUDA_CHECK(cudaMemcpy(h_xyz_out, d_xyz, xyz_bytes, cudaMemcpyDeviceToHost));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_disp); cudaFree(d_xyz);
    return 0;
}
