#include "rfdetr_model.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

auto jsonEscape(const std::string &s) -> std::string {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == '"') {
      out += "\\\"";
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out += c;
    }
  }
  return out;
}

} // namespace

struct Stats {
  float mean;
  float median;
  float std;
  float min;
  float max;
};

auto calculateStats(std::vector<float> times) -> Stats {
  if (times.empty()) {
    return {0, 0, 0, 0, 0};
  }

  double sum = 0.0;
  for (float t : times) {
    sum += static_cast<double>(t);
  }
  const double mean = sum / static_cast<double>(times.size());

  // Numerically stable two-pass variance prevents negative rounding -> NaN
  double var_sum = 0.0;
  for (float t : times) {
    const double diff = static_cast<double>(t) - mean;
    var_sum += diff * diff;
  }
  const float std_val =
      static_cast<float>(std::sqrt(std::max(0.0, var_sum / times.size())));

  auto [min_it, max_it] = std::minmax_element(times.begin(), times.end());
  const float min_val = *min_it;
  const float max_val = *max_it;

  std::sort(times.begin(), times.end());
  float median = 0.0F;
  const size_t size = times.size();
  if (size % 2 == 0) {
    median = (times[size / 2 - 1] + times[size / 2]) / 2.0F;
  } else {
    median = times[size / 2];
  }

  return {static_cast<float>(mean), median, std_val, min_val, max_val};
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0]
              << " <model_path> <input_path> <device> [iterations] "
                 "[sleep_sec] [verbose]\n";
    return 1;
  }

  const std::string model_path = argv[1];
  const std::string input_path = argv[2];
  const std::string device = argv[3];
  const int num_iterations = (argc > 4) ? std::stoi(argv[4]) : 100;
  const float sleep_per_image = (argc > 5) ? std::stof(argv[5]) : 0.0F;
  const bool verbose = (argc > 6 && std::string(argv[6]) == "verbose");
  const int warmup_iterations = 10;

  std::cout << "Initializing model: " << model_path << " on " << device << '\n';
  rfdetr::RFDETRModel model(model_path, device);

  std::vector<cv::Mat> images;

  if (fs::is_directory(input_path)) {
    std::vector<fs::path> paths;
    for (const auto &entry : fs::directory_iterator(input_path)) {
      std::string ext = entry.path().extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
        paths.push_back(entry.path());
      }
    }
    std::sort(paths.begin(), paths.end());
    for (const auto &p : paths) {
      cv::Mat img = cv::imread(p.string());
      if (!img.empty()) {
        images.push_back(img);
      }
    }
    if (images.empty()) {
      std::cerr << "Error: No images found in directory " << input_path << '\n';
      return 1;
    }
    std::cout << "Loaded " << images.size() << " images from directory.\n";
  } else if (input_path.find(".mp4") != std::string::npos ||
             input_path.find(".avi") != std::string::npos) {
    cv::VideoCapture cap(input_path);
    if (!cap.isOpened()) {
      std::cerr << "Error: Could not open video " << input_path << '\n';
      return 1;
    }
    cv::Mat frame;
    int count = 0;
    while (count < num_iterations + warmup_iterations && cap.read(frame)) {
      images.push_back(frame.clone());
      ++count;
    }
    cap.release();
    if (images.empty()) {
      std::cerr << "Error: No frames could be read from video " << input_path
                << '\n';
      return 1;
    }
    std::cout << "Loaded " << images.size() << " frames from video.\n";
  } else {
    cv::Mat img = cv::imread(input_path);
    if (img.empty()) {
      std::cerr << "Error: Could not load image " << input_path << '\n';
      return 1;
    }
    images.push_back(img);
  }

  std::cout << "Running " << warmup_iterations << " warmup iterations...\n";
  for (int i = 0; i < warmup_iterations; ++i) {
    std::vector<detectiondata::Detection> dets;
    rfdetr::Timings timings;
    model.predict(images[i % images.size()], dets, timings);
  }

  std::cout << "Running " << num_iterations << " benchmark iterations...\n";
  std::vector<float> pre_times, ort_times, post_times, total_processing_times;

  for (int i = 0; i < num_iterations; ++i) {
    if (sleep_per_image > 0.0F) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(static_cast<int>(sleep_per_image * 1000)));
    }
    std::vector<detectiondata::Detection> dets;
    rfdetr::Timings timings;
    model.predict(images[i % images.size()], dets, timings);

    const float total = timings.preprocess + timings.ort_run + timings.postprocess;
    pre_times.push_back(timings.preprocess);
    ort_times.push_back(timings.ort_run);
    post_times.push_back(timings.postprocess);
    total_processing_times.push_back(total);

    if (verbose) {
      std::printf(
          "Iteration %3d: Pre: %6.2fms, ORT: %6.2fms, Post: %6.2fms, Total: "
          "%6.2fms\n",
          i + 1, timings.preprocess, timings.ort_run, timings.postprocess,
          total);
    } else if ((i + 1) % 10 == 0) {
      std::cout << "Iteration " << (i + 1) << "/" << num_iterations << '\n';
    }
  }

  const auto pre_stats = calculateStats(pre_times);
  const auto ort_stats = calculateStats(ort_times);
  const auto post_stats = calculateStats(post_times);
  const auto total_stats = calculateStats(total_processing_times);
  const double fps =
      total_stats.median > 0.0F ? (1000.0 / total_stats.median) : 0.0;

  const std::string output_filename = "benchmark_cpp_" + device + ".json";
  std::ofstream ofs(output_filename);
  ofs << "{\n"
      << "  \"implementation\": \"C++\",\n"
      << "  \"device\": \"" << jsonEscape(device) << "\",\n"
      << "  \"num_iterations\": " << num_iterations << ",\n"
      << "  \"data_source\": \"" << jsonEscape(input_path) << "\",\n"
      << "  \"metrics\": {\n"
      << "    \"preprocessing\": {\"mean\": " << pre_stats.mean
      << ", \"median\": " << pre_stats.median << ", \"std\": " << pre_stats.std
      << ", \"min\": " << pre_stats.min << ", \"max\": " << pre_stats.max
      << "},\n"
      << "    \"ort_run\": {\"mean\": " << ort_stats.mean
      << ", \"median\": " << ort_stats.median << ", \"std\": " << ort_stats.std
      << ", \"min\": " << ort_stats.min << ", \"max\": " << ort_stats.max
      << "},\n"
      << "    \"postprocessing\": {\"mean\": " << post_stats.mean
      << ", \"median\": " << post_stats.median
      << ", \"std\": " << post_stats.std << ", \"min\": " << post_stats.min
      << ", \"max\": " << post_stats.max << "},\n"
      << "    \"total_processing\": {\"mean\": " << total_stats.mean
      << ", \"median\": " << total_stats.median
      << ", \"std\": " << total_stats.std << ", \"min\": " << total_stats.min
      << ", \"max\": " << total_stats.max << ", \"fps\": " << fps << "}\n"
      << "  },\n"
      << "  \"iterations\": [\n";

  for (int i = 0; i < num_iterations; ++i) {
    ofs << "    {\n"
        << "      \"index\": " << i + 1 << ",\n"
        << "      \"preprocessing\": " << pre_times[i] << ",\n"
        << "      \"ort_run\": " << ort_times[i] << ",\n"
        << "      \"postprocessing\": " << post_times[i] << ",\n"
        << "      \"total\": " << total_processing_times[i] << "\n"
        << "    }" << (i == num_iterations - 1 ? "" : ",") << "\n";
  }

  ofs << "  ]\n"
      << "}\n";

  std::cout << "Results saved to " << output_filename << '\n';
  return 0;
}
