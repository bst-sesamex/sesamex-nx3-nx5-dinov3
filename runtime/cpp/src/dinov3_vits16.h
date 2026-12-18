// DINOv3 ViT-S/16 on BST C1200: two compiled models run back to back in one process.
//   part1: image [224, 224, 3] -> hidden state after layer 5  (mid0, int16, [201, 384])
//   part2: mid0 -> CLS feature [384]                (dinov3_vits16_part2)
//          or  -> all tokens [201, 384]            (dinov3_vits16_part2_tokens)
// part1 output and part2 input have the same format, so the buffer is copied as is.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "bsnn_model.h"

namespace dinov3 {

enum class ResizeMode { kCrop, kResize };

struct Timing {
  double preprocess_ms = 0;
  double part1_ms = 0;   // NPU run + wait
  double copy_ms = 0;    // part1 output -> part2 input
  double part2_ms = 0;   // NPU run + wait
  double postprocess_ms = 0;
  double total_ms() const { return preprocess_ms + part1_ms + copy_ms + part2_ms + postprocess_ms; }
};

struct Features {
  int num_tokens = 0;        // 1 for the CLS model, 201 for the tokens model
  int dim = 0;               // 384
  std::vector<float> data;   // row-major [num_tokens, dim]; token 0 = CLS, 1..4 registers, 5..200 patches
  std::vector<int16_t> raw;  // the same values as int16 before scaling
};

class DinoV3ViTS16 {
 public:
  DinoV3ViTS16(const std::string& part1_meta, const std::string& part2_meta);

  // Image (BGR, as returned by cv::imread) -> features.
  Features infer(const cv::Mat& bgr, ResizeMode mode, Timing* timing = nullptr);
  // Pre-quantized part1 input file (made by host/preprocess.py) -> features. For bit-exact checks.
  Features infer_bin(const std::string& bin_path, Timing* timing = nullptr);

  // Normalized float image [3, 224, 224] (CHW, RGB) -> writes the part1 input buffer.
  void write_input(const std::vector<float>& chw);
  static std::vector<float> preprocess(const cv::Mat& bgr, ResizeMode mode);

  const BsnnModel& part1() const { return *part1_; }
  const BsnnModel& part2() const { return *part2_; }
  float input_scale() const { return in_scale_; }
  float output_scale() const { return out_scale_; }

 private:
  Features run_models(Timing* timing);

  std::unique_ptr<BsnnModel> part1_;
  std::unique_ptr<BsnnModel> part2_;
  float in_scale_ = 0.f;
  float out_scale_ = 0.f;
};

}  // namespace dinov3
