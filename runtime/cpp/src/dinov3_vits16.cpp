#include "dinov3_vits16.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace dinov3 {

namespace {

constexpr int kSize = 224;
constexpr int kShortSide = 256;
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
// Fallback scales from io_spec.json, used if the runtime does not report them.
constexpr float kInputScale = 1.0f / 8192;    // 2^-13
constexpr float kClsScale = 1.0f / 8192;      // 2^-13
constexpr float kTokensScale = 1.0f / 2048;   // 2^-11

double now_ms() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

// ---- PIL-compatible bicubic resampling (Image.resize(..., BICUBIC)) ----
// Same algorithm as Pillow's Resample.c for 8-bit images: the filter is widened when downscaling
// (antialiasing), weights are converted to fixed point (22 fraction bits), and the image is resampled
// horizontally then vertically with rounding to uint8 after each pass. OpenCV's INTER_CUBIC differs,
// so it is reimplemented here to match host/preprocess.py bit for bit.
constexpr int kPrecisionBits = 32 - 8 - 2;

double bicubic(double x) {
  const double a = -0.5;
  x = std::fabs(x);
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

struct Coeffs {
  std::vector<int> start, count;
  std::vector<int32_t> w;  // fixed-point weights, max_count per output
  int max_count = 0;
};

Coeffs make_coeffs(int in_size, int out_size) {
  const double scale = static_cast<double>(in_size) / out_size;
  const double filterscale = std::max(scale, 1.0);
  const double support = 2.0 * filterscale;
  const double ss = 1.0 / filterscale;
  Coeffs c;
  c.max_count = static_cast<int>(std::ceil(support)) * 2 + 1;
  c.start.resize(out_size);
  c.count.resize(out_size);
  c.w.assign(static_cast<size_t>(out_size) * c.max_count, 0);
  std::vector<double> k(c.max_count);
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      const double v = bicubic((x + xmin - center + 0.5) * ss);
      k[x] = v;
      ww += v;
    }
    int32_t* kk = &c.w[static_cast<size_t>(xx) * c.max_count];
    for (int x = 0; x < xmax; ++x) {
      const double v = ww != 0.0 ? k[x] / ww : k[x];
      kk[x] = static_cast<int32_t>(v < 0 ? -0.5 + v * (1 << kPrecisionBits) : 0.5 + v * (1 << kPrecisionBits));
    }
    c.start[xx] = xmin;
    c.count[xx] = xmax;
  }
  return c;
}

inline uint8_t clip_u8(int32_t acc) {
  const int32_t v = acc >> kPrecisionBits;
  return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// src: 8-bit, 3 channels (any channel order). Returns resized 8-bit image.
cv::Mat pil_resize_bicubic(const cv::Mat& src, int out_w, int out_h) {
  CV_Assert(src.type() == CV_8UC3);
  cv::Mat tmp = src;
  if (out_w != src.cols) {
    const Coeffs c = make_coeffs(src.cols, out_w);
    cv::Mat dst(src.rows, out_w, CV_8UC3);
    for (int y = 0; y < src.rows; ++y) {
      const uint8_t* s = src.ptr<uint8_t>(y);
      uint8_t* d = dst.ptr<uint8_t>(y);
      for (int xx = 0; xx < out_w; ++xx) {
        const int32_t* k = &c.w[static_cast<size_t>(xx) * c.max_count];
        const int32_t half = 1 << (kPrecisionBits - 1);
        int32_t acc[3] = {half, half, half};
        for (int x = 0; x < c.count[xx]; ++x) {
          const uint8_t* p = s + 3 * (c.start[xx] + x);
          acc[0] += p[0] * k[x];
          acc[1] += p[1] * k[x];
          acc[2] += p[2] * k[x];
        }
        d[3 * xx] = clip_u8(acc[0]);
        d[3 * xx + 1] = clip_u8(acc[1]);
        d[3 * xx + 2] = clip_u8(acc[2]);
      }
    }
    tmp = dst;
  }
  if (out_h != tmp.rows) {
    const Coeffs c = make_coeffs(tmp.rows, out_h);
    cv::Mat dst(out_h, tmp.cols, CV_8UC3);
    const int row = tmp.cols * 3;
    std::vector<int32_t> acc(row);
    for (int yy = 0; yy < out_h; ++yy) {
      const int32_t* k = &c.w[static_cast<size_t>(yy) * c.max_count];
      std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
      // Accumulate whole source rows so memory is read sequentially (integer sums, same result).
      for (int y = 0; y < c.count[yy]; ++y) {
        const uint8_t* s = tmp.ptr<uint8_t>(c.start[yy] + y);
        const int32_t w = k[y];
        for (int x = 0; x < row; ++x) acc[x] += s[x] * w;
      }
      uint8_t* d = dst.ptr<uint8_t>(yy);
      for (int x = 0; x < row; ++x) d[x] = clip_u8(acc[x]);
    }
    tmp = dst;
  }
  return tmp.clone();
}

// Python round(): round half to even.
int py_round(double v) {
  const int old = std::fegetround();
  std::fesetround(FE_TONEAREST);
  const int r = static_cast<int>(std::nearbyint(v));
  std::fesetround(old);
  return r;
}

}  // namespace

DinoV3ViTS16::DinoV3ViTS16(const std::string& part1_meta, const std::string& part2_meta)
    : part1_(new BsnnModel(part1_meta)), part2_(new BsnnModel(part2_meta)) {
  const TensorInfo& mid_out = part1_->output();
  const TensorInfo& mid_in = part2_->input();
  if (mid_out.size != mid_in.size || mid_out.dtype != mid_in.dtype ||
      std::memcmp(mid_out.pitches, mid_in.pitches, sizeof(mid_out.pitches)) != 0 ||
      (mid_out.scale != 0.f && mid_in.scale != 0.f && mid_out.scale != mid_in.scale)) {
    throw std::runtime_error("part1 output and part2 input formats differ; models do not belong together");
  }
  const TensorInfo& in = part1_->input();
  if (in.dtype != BSNN_TENSOR_INT16 || in.dims[0] != 3 || in.dims[1] != kSize || in.dims[2] != kSize) {
    throw std::runtime_error("unexpected part1 input tensor (want int16 [3, 224, 224])");
  }
  in_scale_ = in.scale != 0.f ? in.scale : kInputScale;
  const TensorInfo& out = part2_->output();
  const size_t n = static_cast<size_t>(out.dims[0]) * std::max(1u, out.dims[1]);
  out_scale_ = out.scale != 0.f ? out.scale : (n == 384 ? kClsScale : kTokensScale);
}

std::vector<float> DinoV3ViTS16::preprocess(const cv::Mat& bgr, ResizeMode mode) {
  if (bgr.empty()) throw std::runtime_error("empty image");
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  cv::Mat img;
  if (mode == ResizeMode::kResize) {
    img = pil_resize_bicubic(rgb, kSize, kSize);
  } else {
    const double s = static_cast<double>(kShortSide) / std::min(rgb.cols, rgb.rows);
    const int w = std::max(kShortSide, py_round(rgb.cols * s));
    const int h = std::max(kShortSide, py_round(rgb.rows * s));
    cv::Mat r = pil_resize_bicubic(rgb, w, h);
    const int left = (w - kSize) / 2, top = (h - kSize) / 2;
    img = r(cv::Rect(left, top, kSize, kSize)).clone();
  }
  std::vector<float> chw(3 * kSize * kSize);
  for (int y = 0; y < kSize; ++y) {
    const uint8_t* p = img.ptr<uint8_t>(y);
    for (int x = 0; x < kSize; ++x) {
      for (int c = 0; c < 3; ++c) {
        // Same float32 arithmetic as the Python version: (v / 255 - mean) / std
        const float v = static_cast<float>(p[3 * x + c]) / 255.0f;
        chw[(c * kSize + y) * kSize + x] = (v - kMean[c]) / kStd[c];
      }
    }
  }
  return chw;
}

void DinoV3ViTS16::write_input(const std::vector<float>& chw) {
  const TensorInfo& t = part1_->input();
  // dims = [D=3, W=224, H=224]; element (c, x, y) is at c + pitch0 * (x + pitch1 * y).
  int16_t* buf = static_cast<int16_t*>(part1_->input_va());
  std::memset(buf, 0, t.size);
  const float inv = 1.0f / in_scale_;
  for (int y = 0; y < kSize; ++y)
    for (int x = 0; x < kSize; ++x)
      for (int c = 0; c < 3; ++c) {
        float q = std::nearbyint(chw[(c * kSize + y) * kSize + x] * inv);
        q = std::min(32767.f, std::max(-32768.f, q));
        buf[c + t.pitches[0] * (x + static_cast<size_t>(t.pitches[1]) * y)] = static_cast<int16_t>(q);
      }
}

Features DinoV3ViTS16::run_models(Timing* timing) {
  Timing t;
  t.part1_ms = part1_->run() / 1000.0;

  double t0 = now_ms();
  std::memcpy(part2_->input_va(), part1_->output_va(), part2_->input().size);
  t.copy_ms = now_ms() - t0;

  t.part2_ms = part2_->run() / 1000.0;

  t0 = now_ms();
  const TensorInfo& o = part2_->output();
  // dims = [384, tokens]; element (d, n) is at d + pitch0 * n.
  Features f;
  f.dim = static_cast<int>(o.dims[0]);
  f.num_tokens = static_cast<int>(std::max(1u, o.dims[1]));
  f.data.resize(static_cast<size_t>(f.num_tokens) * f.dim);
  f.raw.resize(f.data.size());
  const int16_t* src = static_cast<const int16_t*>(part2_->output_va());
  for (int n = 0; n < f.num_tokens; ++n)
    for (int d = 0; d < f.dim; ++d) {
      const int16_t v = src[d + static_cast<size_t>(o.pitches[0]) * n];
      f.raw[static_cast<size_t>(n) * f.dim + d] = v;
      f.data[static_cast<size_t>(n) * f.dim + d] = v * out_scale_;
    }
  t.postprocess_ms = now_ms() - t0;
  if (timing) {
    t.preprocess_ms = timing->preprocess_ms;
    *timing = t;
  }
  return f;
}

Features DinoV3ViTS16::infer(const cv::Mat& bgr, ResizeMode mode, Timing* timing) {
  const double t0 = now_ms();
  write_input(preprocess(bgr, mode));
  if (timing) timing->preprocess_ms = now_ms() - t0;
  return run_models(timing);
}

Features DinoV3ViTS16::infer_bin(const std::string& bin_path, Timing* timing) {
  const double t0 = now_ms();
  std::ifstream ifs(bin_path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("cannot open " + bin_path);
  const size_t size = static_cast<size_t>(ifs.tellg());
  if (size != part1_->input().size)
    throw std::runtime_error(bin_path + ": size " + std::to_string(size) + " != " +
                             std::to_string(part1_->input().size));
  ifs.seekg(0);
  ifs.read(static_cast<char*>(part1_->input_va()), size);
  if (timing) timing->preprocess_ms = now_ms() - t0;
  return run_models(timing);
}

}  // namespace dinov3
