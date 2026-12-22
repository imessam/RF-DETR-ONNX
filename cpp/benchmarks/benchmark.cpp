#include "rfdetr_model.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

struct Stats {
  float mean;
  float median;
  float std;
  float min;
  float max;
};

Stats calculate_stats(std::vector<float> times) {
  if (times.empty())
    return {0, 0, 0, 0, 0};

  float sum = std::accumulate(times.begin(), times.end(), 0.0f);
  float mean = sum / times.size();

  float sq_sum =
      std::inner_product(times.begin(), times.end(), times.begin(), 0.0f);
  float std = std::sqrt(sq_sum / times.size() - mean * mean);

  auto [min_it, max_it] = std::minmax_element(times.begin(), times.end());
  float min_val = *min_it;
  float max_val = *max_it;

  // Calculate median
  std::sort(times.begin(), times.end());
  float median;
  size_t size = times.size();
  if (size % 2 == 0) {
    median = (times[size / 2 - 1] + times[size / 2]) / 2;
  } else {
    median = times[size / 2];
  }

  return {mean, median, std, min_val, max_val};
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0]
              << " <model_path> <input_path> <device> [iterations]"
              << std::endl;
    return 1;
  }

  std::string model_path = argv[1];
  std::string input_path = argv[2];
  std::string device = argv[3];
  int num_iterations = (argc > 4) ? std::stoi(argv[4]) : 100;
  float sleep_per_image = (argc > 5) ? std::stof(argv[5]) : 0.0f;
  bool verbose = (argc > 6 && std::string(argv[6]) == "verbose");
  int warmup_iterations = 10;

  std::cout << "Initializing model: " << model_path << " on " << device
            << std::endl;
  rfdetr::RFDETRModel model(model_path, device);

  std::vector<cv::Mat> images;

  // Check if input is a directory, video, or image
  if (fs::is_directory(input_path)) {
    for (const auto &entry : fs::directory_iterator(input_path)) {
      std::string ext = entry.path().extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
        cv::Mat img = cv::imread(entry.path().string());
        if (!img.empty())
          images.push_back(img);
      }
    }
    if (images.empty()) {
      std::cerr << "Error: No images found in directory " << input_path
                << std::endl;
      return 1;
    }
    std::cout << "Loaded " << images.size() << " images from directory."
              << std::endl;
  } else if (input_path.find(".mp4") != std::string::npos ||
             input_path.find(".avi") != std::string::npos) {
    cv::VideoCapture cap(input_path);
    if (!cap.isOpened()) {
      std::cerr << "Error: Could not open video " << input_path << std::endl;
      return 1;
    }
    cv::Mat frame;
    int count = 0;
    while (count < num_iterations + warmup_iterations && cap.read(frame)) {
      images.push_back(frame.clone());
      count++;
    }
    cap.release();
    std::cout << "Loaded " << images.size() << " frames from video."
              << std::endl;
  } else {
    cv::Mat img = cv::imread(input_path);
    if (img.empty()) {
      std::cerr << "Error: Could not load image " << input_path << std::endl;
      return 1;
    }
    images.push_back(img);
  }

  std::cout << "Running " << warmup_iterations << " warmup iterations..."
            << std::endl;
  for (int i = 0; i < warmup_iterations; ++i) {
    std::vector<detectiondata::Detection> dets;
    rfdetr::Timings timings;
    model.predict(images[i % images.size()], dets, timings);
  }

  std::cout << "Running " << num_iterations << " benchmark iterations..."
            << std::endl;
  std::vector<float> pre_times, ort_times, post_times, total_processing_times;

  for (int i = 0; i < num_iterations; ++i) {
    if (sleep_per_image > 0) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(static_cast<int>(sleep_per_image * 1000)));
    }
    std::vector<detectiondata::Detection> dets;
    rfdetr::Timings timings;
    model.predict(images[i % images.size()], dets, timings);

    float total = timings.preprocess + timings.ort_run + timings.postprocess;
    pre_times.push_back(timings.preprocess);
    ort_times.push_back(timings.ort_run);
    post_times.push_back(timings.postprocess);
    total_processing_times.push_back(total);

    if (verbose) {
      printf("Iteration %3d: Pre: %6.2fms, ORT: %6.2fms, Post: %6.2fms, Total: "
             "%6.2fms\n",
             i + 1, timings.preprocess, timings.ort_run, timings.postprocess,
             total);
    } else if ((i + 1) % 10 == 0) {
      std::cout << "Iteration " << (i + 1) << "/" << num_iterations
                << std::endl;
    }
  }

  auto pre_stats = calculate_stats(pre_times);
  auto ort_stats = calculate_stats(ort_times);
  auto post_stats = calculate_stats(post_times);
  auto total_stats = calculate_stats(total_processing_times);

  std::string output_filename = "benchmark_cpp_" + device + ".json";
  std::ofstream ofs(output_filename);
  ofs << "{\n"
      << "  \"implementation\": \"C++\",\n"
      << "  \"device\": \"" << device << "\",\n"
      << "  \"num_iterations\": " << num_iterations << ",\n"
      << "  \"data_source\": \"" << input_path << "\",\n"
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
      << ", \"max\": " << total_stats.max
      << ", \"fps\": " << 1000.0 / total_stats.median << "}\n"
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

  std::cout << "Results saved to " << output_filename << std::endl;

  return 0;
}
