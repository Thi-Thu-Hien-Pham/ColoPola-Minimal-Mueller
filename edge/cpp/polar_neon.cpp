#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace {

/**
 * Fused red-channel (BGR index 2) extraction + box/area-average downsampling
 * from (src_h, src_w, 3) uint8 to (dst_h, dst_w) float32.
 * Uses a 1-row L1-resident uint16 accumulator with ARM NEON vld3_u8 + vaddw_u8.
 */
void extract_red_and_area_downsample(
    const uint8_t* __restrict__ bgr,
    int src_h,
    int src_w,
    int dst_h,
    int dst_w,
    float* __restrict__ out_f32
) {
    std::vector<uint16_t> col_sum(static_cast<size_t>(src_w), 0);
    const int src_stride = src_w * 3;

    // Precompute horizontal bin boundaries [x0, x1)
    std::vector<int> x0_arr(static_cast<size_t>(dst_w));
    std::vector<int> x1_arr(static_cast<size_t>(dst_w));
    for (int ox = 0; ox < dst_w; ++ox) {
        int x0 = (ox * src_w) / dst_w;
        int x1 = ((ox + 1) * src_w) / dst_w;
        if (x1 <= x0) x1 = std::min(x0 + 1, src_w);
        x0_arr[ox] = x0;
        x1_arr[ox] = x1;
    }

    for (int oy = 0; oy < dst_h; ++oy) {
        int y0 = (oy * src_h) / dst_h;
        int y1 = ((oy + 1) * src_h) / dst_h;
        if (y1 <= y0) y1 = std::min(y0 + 1, src_h);
        const int dy = y1 - y0;

        std::fill(col_sum.begin(), col_sum.end(), static_cast<uint16_t>(0));

        for (int sy = y0; sy < y1; ++sy) {
            const uint8_t* row_ptr = bgr + static_cast<size_t>(sy) * src_stride;
            uint16_t* acc_ptr = col_sum.data();
            int x = 0;
#ifdef __ARM_NEON
            for (; x + 8 <= src_w; x += 8) {
                uint8x8x3_t pix = vld3_u8(row_ptr + x * 3);
                uint16x8_t acc = vld1q_u16(acc_ptr + x);
                acc = vaddw_u8(acc, pix.val[2]);  // BGR channel 2 = Red (633 nm)
                vst1q_u16(acc_ptr + x, acc);
            }
#endif
            for (; x < src_w; ++x) {
                acc_ptr[x] = static_cast<uint16_t>(acc_ptr[x] + row_ptr[x * 3 + 2]);
            }
        }

        float* dst_row = out_f32 + static_cast<size_t>(oy) * dst_w;
        const uint16_t* acc_ptr = col_sum.data();
        for (int ox = 0; ox < dst_w; ++ox) {
            const int x0 = x0_arr[ox];
            const int x1 = x1_arr[ox];
            uint32_t s = 0;
            for (int x = x0; x < x1; ++x) {
                s += acc_ptr[x];
            }
            const float area = static_cast<float>(dy * (x1 - x0));
            dst_row[ox] = static_cast<float>(static_cast<int>(static_cast<float>(s) / area + 0.5f));
        }
    }
}

void compute_mueller_planes(
    const uint8_t** frames_bgr,
    int n_states,
    int src_h,
    int src_w,
    int dst_h,
    int dst_w,
    int norm_mode,
    int num_threads,
    float* __restrict__ m22_norm_out,
    float* __restrict__ m33_norm_out
) {
    const int k_states = (n_states >= 8) ? 8 : 4;
    const size_t plane_elems = static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w);
    std::vector<float> planes(static_cast<size_t>(k_states) * plane_elems);

    const int n_thr = std::max(1, std::min(num_threads, k_states));
    if (n_thr == 1) {
        for (int i = 0; i < k_states; ++i) {
            extract_red_and_area_downsample(
                frames_bgr[i], src_h, src_w, dst_h, dst_w,
                planes.data() + static_cast<size_t>(i) * plane_elems
            );
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_thr));
        for (int tid = 0; tid < n_thr; ++tid) {
            workers.emplace_back([&, tid]() {
                for (int i = tid; i < k_states; i += n_thr) {
                    extract_red_and_area_downsample(
                        frames_bgr[i], src_h, src_w, dst_h, dst_w,
                        planes.data() + static_cast<size_t>(i) * plane_elems
                    );
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
    }

    const float* hh = planes.data() + 0 * plane_elems;
    const float* hv = planes.data() + 1 * plane_elems;
    const float* vh = planes.data() + 2 * plane_elems;
    const float* vv = planes.data() + 3 * plane_elems;

    std::vector<float> m11(plane_elems);
    double pos_sum = 0.0;
    size_t pos_cnt = 0;

    for (size_t idx = 0; idx < plane_elems; ++idx) {
        float v = hh[idx] + hv[idx] + vh[idx] + vv[idx];
        m11[idx] = v;
        if (v > 0.0f) {
            pos_sum += static_cast<double>(v);
            ++pos_cnt;
        }
    }
    const float fill_m11 = (pos_cnt > 0) ? static_cast<float>(pos_sum / static_cast<double>(pos_cnt)) : 1.0f;

    auto compute_and_norm = [&](const float* a, const float* b, const float* c, const float* d, float* out_plane) {
        // Store raw ratio in out_plane first
        float vmin = 1e30f;
        float vmax = -1e30f;
        for (size_t idx = 0; idx < plane_elems; ++idx) {
            const float denom = (m11[idx] > 0.0f) ? m11[idx] : fill_m11;
            const float ratio = (a[idx] - b[idx] - c[idx] + d[idx]) / denom;
            out_plane[idx] = ratio;
            if (ratio < vmin) vmin = ratio;
            if (ratio > vmax) vmax = ratio;
        }

        if (norm_mode == 0) {
            // Exact match to ColoPola minmax -> uint8 -> [-1, 1]
            const float span = vmax - vmin;
            if (span > 1e-8f) {
                const float inv_span_255 = 255.0f / span;
                const float inv_255_2 = 2.0f / 255.0f;
                for (size_t idx = 0; idx < plane_elems; ++idx) {
                    uint8_t u8 = static_cast<uint8_t>((out_plane[idx] - vmin) * inv_span_255);
                    out_plane[idx] = static_cast<float>(u8) * inv_255_2 - 1.0f;
                }
            } else {
                std::fill(out_plane, out_plane + plane_elems, -1.0f);
            }
        } else {
            // Single-pass physical normalization: clip(ratio, -1, 1)
            for (size_t idx = 0; idx < plane_elems; ++idx) {
                float v = out_plane[idx];
                if (v < -1.0f) v = -1.0f;
                else if (v > 1.0f) v = 1.0f;
                out_plane[idx] = v;
            }
        }
    };

    compute_and_norm(hh, hv, vh, vv, m22_norm_out);

    if (k_states == 8 && m33_norm_out != nullptr) {
        const float* pp = planes.data() + 4 * plane_elems;
        const float* pm = planes.data() + 5 * plane_elems;
        const float* mp = planes.data() + 6 * plane_elems;
        const float* mm = planes.data() + 7 * plane_elems;
        compute_and_norm(pp, pm, mp, mm, m33_norm_out);
    }
}

}  // namespace

extern "C" {

/**
 * Computes (1, 3, dst_h, dst_w) NCHW float32 tensor in [-1, 1] directly from
 * 8 states [HH,HV,VH,VV,PP,PM,MP,MM] or 4 states [HH,HV,VH,VV] BGR uint8 camera frames.
 * norm_mode: 0 = minmax (matches ColoPola data_mm), 1 = physical clip [-1, 1].
 */
void polar_preprocess_nchw_f32(
    const uint8_t** frames_bgr,
    int n_states,
    int src_h,
    int src_w,
    int dst_h,
    int dst_w,
    int norm_mode,
    int num_threads,
    float* out_nchw
) {
    const size_t plane_elems = static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w);
    float* ch0 = out_nchw;
    float* ch1 = out_nchw + plane_elems;
    float* ch2 = out_nchw + 2 * plane_elems;

    if (n_states >= 8) {
        compute_mueller_planes(frames_bgr, 8, src_h, src_w, dst_h, dst_w, norm_mode, num_threads, ch0, ch1);
        std::memcpy(ch2, ch0, plane_elems * sizeof(float));
    } else {
        compute_mueller_planes(frames_bgr, 4, src_h, src_w, dst_h, dst_w, norm_mode, num_threads, ch0, nullptr);
        std::memcpy(ch1, ch0, plane_elems * sizeof(float));
        std::memcpy(ch2, ch0, plane_elems * sizeof(float));
    }
}

/**
 * Computes (1, dst_h, dst_w, 3) NHWC int8 quantized tensor directly for Xilinx Vitis AI DPU
 * (`vart.Runner`), fusing BGR->Red, area downsample, Mueller math, normalization, transpose, and
 * power-of-two `int8` scaling into a single native C++/NEON call.
 */
void polar_preprocess_nhwc_i8(
    const uint8_t** frames_bgr,
    int n_states,
    int src_h,
    int src_w,
    int dst_h,
    int dst_w,
    int norm_mode,
    int num_threads,
    float in_scale,
    int8_t* out_nhwc
) {
    const size_t plane_elems = static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w);
    std::vector<float> m22(plane_elems);
    std::vector<float> m33(plane_elems);

    if (n_states >= 8) {
        compute_mueller_planes(frames_bgr, 8, src_h, src_w, dst_h, dst_w, norm_mode, num_threads, m22.data(), m33.data());
    } else {
        compute_mueller_planes(frames_bgr, 4, src_h, src_w, dst_h, dst_w, norm_mode, num_threads, m22.data(), nullptr);
    }

    auto quant_i8 = [in_scale](float v) -> int8_t {
        long q = std::lrintf(v * in_scale);
        if (q < -128L) q = -128L;
        else if (q > 127L) q = 127L;
        return static_cast<int8_t>(q);
    };

    const float* c1_ptr = (n_states >= 8) ? m33.data() : m22.data();
    for (size_t idx = 0; idx < plane_elems; ++idx) {
        const int8_t q0 = quant_i8(m22[idx]);
        const int8_t q1 = quant_i8(c1_ptr[idx]);
        out_nhwc[idx * 3 + 0] = q0;
        out_nhwc[idx * 3 + 1] = q1;
        out_nhwc[idx * 3 + 2] = q0;
    }
}

}  // extern "C"
