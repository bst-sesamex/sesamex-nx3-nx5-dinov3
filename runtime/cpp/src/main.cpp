// dinov3_infer: run DINOv3 ViT-S/16 (two BSNN models) on images and save the features.
//
//   dinov3_infer --model_dir ../board [--output cls|tokens] [--mode crop|resize]
//                [--out out_dir] [--bench N] [-v] image_or_bin [image_or_bin ...]
//
// Inputs ending in .bin are treated as pre-quantized part1 inputs (host/preprocess.py),
// everything else is decoded with OpenCV and preprocessed here.
// For every input, <out_dir>/<name>.bin (int16, same format as board/run_chain.sh) and
// <out_dir>/<name>.f32 (float32, [tokens, 384]) are written.
#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "dinov3_vits16.h"

using namespace dinov3;

namespace {

void usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " [options] input [input ...]\n"
      << "  --model_dir DIR   folder with dinov3_vits16_part1/part2/part2_tokens (default: ../board)\n"
      << "  --part1 META      part1 .meta (overrides --model_dir)\n"
      << "  --part2 META      part2 .meta (overrides --model_dir / --output)\n"
      << "  --output cls|tokens  CLS feature [384] or all tokens [201, 384] (default: cls)\n"
      << "  --mode crop|resize   crop: short side 256 + center crop 224 (default); resize: whole image to 224x224\n"
      << "  --out DIR         save features to DIR (default: do not save)\n"
      << "  --bench N         run the first input N more times and report average timing\n"
      << "  --dump_input DIR  also save the part1 input buffer (same format as host/preprocess.py)\n"
      << "  -v                print per-image timing\n"
      << "Inputs: image files (jpg/png/...) or .bin files made by host/preprocess.py.\n";
}

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string stem(const std::string& path) {
  std::string base = path.substr(path.find_last_of('/') + 1);
  const size_t dot = base.find_last_of('.');
  return dot == std::string::npos ? base : base.substr(0, dot);
}

std::string find_meta(const std::string& dir) {
  const std::string mdir = dir + "/model";
  DIR* d = opendir(mdir.c_str());
  if (!d) throw std::runtime_error("cannot open " + mdir);
  std::string found;
  while (dirent* e = readdir(d)) {
    const std::string n = e->d_name;
    if (ends_with(n, ".meta")) found = mdir + "/" + n;
  }
  closedir(d);
  if (found.empty()) throw std::runtime_error("no .meta in " + mdir);
  return found;
}

void save(const std::string& out_dir, const std::string& name, const Features& f) {
  std::ofstream(out_dir + "/" + name + ".bin", std::ios::binary)
      .write(reinterpret_cast<const char*>(f.raw.data()), f.raw.size() * sizeof(int16_t));
  std::ofstream(out_dir + "/" + name + ".f32", std::ios::binary)
      .write(reinterpret_cast<const char*>(f.data.data()), f.data.size() * sizeof(float));
}

Features run_one(DinoV3ViTS16& net, const std::string& path, ResizeMode mode, Timing* t) {
  if (ends_with(path, ".bin")) return net.infer_bin(path, t);
  cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
  if (img.empty()) throw std::runtime_error("cannot read image " + path);
  return net.infer(img, mode, t);
}

void print_tensor(const char* tag, const TensorInfo& t) {
  std::printf("  %-12s %-24s dims=[%u,%u,%u] pitches=[%u,%u,%u] bytes=%zu scale=%g\n", tag, t.tensor_name.c_str(),
              t.dims[0], t.dims[1], t.dims[2], t.pitches[0], t.pitches[1], t.pitches[2], t.size, t.scale);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "../board", part1, part2, output = "cls", out_dir, dump_dir;
  ResizeMode mode = ResizeMode::kCrop;
  int bench = 0;
  bool verbose = false;
  std::vector<std::string> inputs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* opt) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + opt);
      return argv[++i];
    };
    if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else if (a == "--model_dir") model_dir = next("--model_dir");
    else if (a == "--part1") part1 = next("--part1");
    else if (a == "--part2") part2 = next("--part2");
    else if (a == "--output") output = next("--output");
    else if (a == "--mode") {
      const std::string m = next("--mode");
      if (m == "crop") mode = ResizeMode::kCrop;
      else if (m == "resize") mode = ResizeMode::kResize;
      else { std::cerr << "--mode must be crop or resize\n"; return 1; }
    }
    else if (a == "--out") out_dir = next("--out");
    else if (a == "--bench") bench = std::stoi(next("--bench"));
    else if (a == "--dump_input") dump_dir = next("--dump_input");
    else if (a == "-v") verbose = true;
    else if (!a.empty() && a[0] == '-') { std::cerr << "unknown option " << a << "\n"; usage(argv[0]); return 1; }
    else inputs.push_back(a);
  }
  if (inputs.empty()) { usage(argv[0]); return 1; }
  if (output != "cls" && output != "tokens") { std::cerr << "--output must be cls or tokens\n"; return 1; }

  try {
    if (part1.empty()) part1 = find_meta(model_dir + "/dinov3_vits16_part1");
    if (part2.empty())
      part2 = find_meta(model_dir + (output == "cls" ? "/dinov3_vits16_part2" : "/dinov3_vits16_part2_tokens"));
    if (!out_dir.empty()) mkdir(out_dir.c_str(), 0755);
    if (!dump_dir.empty()) mkdir(dump_dir.c_str(), 0755);

    DinoV3ViTS16 net(part1, part2);
    std::printf("part1: %s\npart2: %s\n", part1.c_str(), part2.c_str());
    print_tensor("input", net.part1().input());
    print_tensor("mid", net.part1().output());
    print_tensor("output", net.part2().output());
    std::printf("  scales used: input %g, output %g\n", net.input_scale(), net.output_scale());

    for (const std::string& p : inputs) {
      Timing t;
      const Features f = run_one(net, p, mode, &t);
      double norm = 0;
      for (int d = 0; d < f.dim; ++d) norm += double(f.data[d]) * f.data[d];
      std::printf("%s: tokens=%d dim=%d |CLS|=%.4f CLS[0:4]=%.4f %.4f %.4f %.4f\n", p.c_str(), f.num_tokens, f.dim,
                  std::sqrt(norm), f.data[0], f.data[1], f.data[2], f.data[3]);
      if (verbose)
        std::printf("  time ms: pre %.2f  part1 %.2f  copy %.3f  part2 %.2f  post %.3f  total %.2f\n",
                    t.preprocess_ms, t.part1_ms, t.copy_ms, t.part2_ms, t.postprocess_ms, t.total_ms());
      if (!out_dir.empty()) save(out_dir, stem(p), f);
      if (!dump_dir.empty())
        std::ofstream(dump_dir + "/" + stem(p) + ".bin", std::ios::binary)
            .write(static_cast<const char*>(net.part1().input_va()), net.part1().input().size);
    }

    if (bench > 0) {
      Timing sum;
      run_one(net, inputs[0], mode, nullptr);  // warm-up
      for (int i = 0; i < bench; ++i) {
        Timing t;
        run_one(net, inputs[0], mode, &t);
        sum.preprocess_ms += t.preprocess_ms;
        sum.part1_ms += t.part1_ms;
        sum.copy_ms += t.copy_ms;
        sum.part2_ms += t.part2_ms;
        sum.postprocess_ms += t.postprocess_ms;
      }
      const double n = bench;
      std::printf("bench %d runs on %s, average ms: pre %.2f  part1 %.2f  copy %.3f  part2 %.2f  post %.3f  "
                  "total %.2f  (%.1f FPS, NPU only %.2f ms)\n",
                  bench, inputs[0].c_str(), sum.preprocess_ms / n, sum.part1_ms / n, sum.copy_ms / n,
                  sum.part2_ms / n, sum.postprocess_ms / n, sum.total_ms() / n, 1000.0 * n / sum.total_ms(),
                  (sum.part1_ms + sum.part2_ms) / n);
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
