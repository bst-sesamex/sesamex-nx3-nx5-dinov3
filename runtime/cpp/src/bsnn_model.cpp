#include "bsnn_model.h"

#include <chrono>
#include <cstring>
#include <ctime>

namespace dinov3 {

namespace {

constexpr int kMaxTensors = 256;

uint64_t now_us() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000ULL + ts.tv_nsec / 1000;
}

void check(BSNN_RET ret, const char* what, const std::string& meta) {
  if (ret != BSNN_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed (ret=" + std::to_string(ret) + ") for " + meta);
  }
}

TensorInfo to_info(const bsnn_tensor_attr& a) {
  TensorInfo t;
  t.name = a.name ? a.name : "";
  t.tensor_name = a.tensor_name ? a.tensor_name : "";
  t.size = a.size;
  t.dtype = a.dtype;
  t.dorder = a.dorder;
  t.dims_size = a.dims_size;
  for (int i = 0; i < BSNN_TENSOR_MAX_DIMENSIONS; ++i) t.dims[i] = a.dims[i];
  for (int i = 0; i < BSNN_TENSOR_MAX_PITCHES; ++i) t.pitches[i] = a.pitches[i];
  if (a.quant && a.quant->quantized && a.quant->channel_count >= 1) {
    t.scale = a.quant->quant_infos[0].scale;
  }
  return t;
}

}  // namespace

size_t element_size(bsnn_tensor_dtype dtype) {
  switch (dtype) {
    case BSNN_TENSOR_INT8:
    case BSNN_TENSOR_UINT8:
      return 1;
    case BSNN_TENSOR_INT16:
    case BSNN_TENSOR_UINT16:
    case BSNN_TENSOR_FP16:
      return 2;
    case BSNN_TENSOR_INT32:
    case BSNN_TENSOR_UINT32:
    case BSNN_TENSOR_FP32:
      return 4;
    default:
      return 0;
  }
}

BsnnModel::BsnnModel(const std::string& meta_path, int core_mask) : meta_(meta_path) {
  // Same flags as the vendor sample: the caller owns the buffers and the cache maintenance.
  const int flag = BSNN_FLAG_DISABLE_AUTO_FLUSH | BSNN_FLAG_DISABLE_AUTO_INVLD | BSNN_FLAG_ENABLE_BUFFER_OUTSIDE;
  check(bsnn_init(&ctx_, meta_.c_str(), flag, 0, core_mask), "bsnn_init", meta_);

  int inp_nums = 0, out_nums = 0, batch = 0;
  check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_NUMS, &inp_nums, sizeof(int)), "query inputs", meta_);
  check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &out_nums, sizeof(int)), "query outputs", meta_);
  check(bsnn_query(ctx_, BSNN_QUERY_MODEL_BATCH_SIZE, &batch, sizeof(int)), "query batch", meta_);
  if (inp_nums != 1 || out_nums != 1 || batch != 1) {
    throw std::runtime_error("expected 1 input, 1 output, batch 1 in " + meta_ + " (got " + std::to_string(inp_nums) +
                             ", " + std::to_string(out_nums) + ", " + std::to_string(batch) + ")");
  }
  uint64_t internal_size = 0;
  check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INTERNAL_SIZE, &internal_size, sizeof(uint64_t)), "query internal size",
        meta_);

  std::vector<bsnn_tensor_attr> in_attrs(kMaxTensors), out_attrs(kMaxTensors);
  check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_ATTR, in_attrs.data(), sizeof(bsnn_tensor_attr) * kMaxTensors),
        "query input attr", meta_);
  check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_ATTR, out_attrs.data(), sizeof(bsnn_tensor_attr) * kMaxTensors),
        "query output attr", meta_);
  in_info_ = to_info(in_attrs[0]);
  out_info_ = to_info(out_attrs[0]);

  in_mem_ = bsnn_mem_create(ctx_, in_info_.size);
  out_mem_ = bsnn_mem_create(ctx_, out_info_.size);
  act_mem_ = bsnn_mem_create(ctx_, internal_size);
  if (!in_mem_ || !out_mem_ || !act_mem_) throw std::runtime_error("bsnn_mem_create failed for " + meta_);
  std::memset(in_mem_->va, 0, in_info_.size);

  check(bsnn_set_input_mem(ctx_, 0, 0, in_mem_), "bsnn_set_input_mem", meta_);
  check(bsnn_set_output_mem(ctx_, 0, 0, out_mem_), "bsnn_set_output_mem", meta_);
  check(bsnn_set_internal_mem(ctx_, 0, act_mem_), "bsnn_set_internal_mem", meta_);
  dtu_ = bsnn_get_dataunit(ctx_);
  if (!dtu_) throw std::runtime_error("bsnn_get_dataunit failed for " + meta_);
}

BsnnModel::~BsnnModel() {
  if (ctx_) {
    if (dtu_) bsnn_put_dataunit(ctx_, dtu_);
    if (in_mem_) bsnn_mem_destroy(ctx_, in_mem_);
    if (out_mem_) bsnn_mem_destroy(ctx_, out_mem_);
    if (act_mem_) bsnn_mem_destroy(ctx_, act_mem_);
    bsnn_deinit(ctx_);
  }
}

uint64_t BsnnModel::run(int timeout_ms) {
  check(bsnn_mem_sync(ctx_, in_mem_, BSNN_MEM_SYNC_TO_DEVICE), "sync input", meta_);
  bsnn_infer infer = {};
  infer.non_block = 1;
  infer.timeout_ms = timeout_ms;
  infer.dataunit = dtu_;
  const uint64_t t0 = now_us();
  check(bsnn_run(ctx_, &infer), "bsnn_run", meta_);
  check(bsnn_wait(ctx_, &infer), "bsnn_wait", meta_);
  const uint64_t t1 = now_us();
  check(bsnn_mem_sync(ctx_, out_mem_, BSNN_MEM_SYNC_FROM_DEVICE), "sync output", meta_);
  return t1 - t0;
}

}  // namespace dinov3
