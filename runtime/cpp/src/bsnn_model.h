// Thin RAII wrapper around one BSNN model (one context, batch 1).
// Follows the C1200 path of the vendor sample (bsnn_sample_bench.cpp):
//   bsnn_init -> query attrs -> bsnn_mem_create (input/output/internal) -> bsnn_set_*_mem
//   -> bsnn_get_dataunit -> [write input, sync to device, bsnn_run, bsnn_wait, sync from device]
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "bsnn.h"

namespace dinov3 {

struct TensorInfo {
  std::string name;         // tensor name inside the compiled model
  std::string tensor_name;  // ONNX tensor name
  size_t size = 0;          // buffer size in bytes (includes pitch padding)
  bsnn_tensor_dtype dtype = BSNN_TENSOR_INT16;
  bsnn_tensor_order dorder = BSNN_TENSOR_NCHW;
  int dims_size = 0;
  uint32_t dims[BSNN_TENSOR_MAX_DIMENSIONS] = {0};     // dims[0] is the fastest-moving axis
  uint32_t pitches[BSNN_TENSOR_MAX_PITCHES] = {0};     // padded sizes of dims[0..2]
  float scale = 0.f;        // quant scale reported by the runtime, 0 if not reported
};

class BsnnModel {
 public:
  explicit BsnnModel(const std::string& meta_path, int core_mask = BSNN_CORE_MASK_AUTO);
  ~BsnnModel();
  BsnnModel(const BsnnModel&) = delete;
  BsnnModel& operator=(const BsnnModel&) = delete;

  const TensorInfo& input() const { return in_info_; }
  const TensorInfo& output() const { return out_info_; }
  void* input_va() const { return in_mem_->va; }
  const void* output_va() const { return out_mem_->va; }

  // Flush input to device, run once (blocking), invalidate output. Returns NPU time in microseconds.
  uint64_t run(int timeout_ms = 8000);

  const std::string& meta() const { return meta_; }

 private:
  std::string meta_;
  BSNN_CTX ctx_ = nullptr;
  BSNN_MEM in_mem_ = nullptr;
  BSNN_MEM out_mem_ = nullptr;
  BSNN_MEM act_mem_ = nullptr;
  BSNN_DATAUNIT dtu_ = nullptr;
  TensorInfo in_info_;
  TensorInfo out_info_;
};

size_t element_size(bsnn_tensor_dtype dtype);

}  // namespace dinov3
