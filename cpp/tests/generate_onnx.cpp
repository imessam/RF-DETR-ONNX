#include "rfdetr_model.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace fs = std::filesystem;

void saveDetectionsJson(const std::string &output_path,
                        const std::string &asset_name,
                        const std::vector<detectiondata::Detection> &detections,
                        float latency_ms) {
  std::ofstream ofs(output_path);
  ofs << "{\n"
      << "  \"asset\": \"" << asset_name << "\",\n"
      << "  \"implementation\": \"C++ ONNX\",\n"
      << "  \"latency_ms\": " << latency_ms << ",\n"
      << "  \"detections\": [\n";

  for (size_t i = 0; i < detections.size(); ++i) {
    const auto &det = detections[i];
    ofs << "    {\n"
        << "      \"bbox\": [" << det.normalized_box.x_left << ", "
        << det.normalized_box.y_top << ", " << det.normalized_box.width << ", "
        << det.normalized_box.height << "],\n"
        << "      \"class_id\": " << det.class_id << ",\n"
        << "      \"score\": " << det.conf << "\n"
        << "    }" << (i == detections.size() - 1 ? "" : ",") << "\n";
  }

  ofs << "  ]\n"
      << "}\n";
}

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <model_path> <input_dir> <device> <output_dir>\n";
    return 1;
  }

  const std::string model_path = argv[1];
  const std::string input_dir = argv[2];
  const std::string device = argv[3];
  const std::string output_dir = argv[4];

  std::cout << "Initializing C++ ONNX Model on " << device << "...\n";
  rfdetr::RFDETRModel model(model_path, device);

  if (!fs::exists(output_dir)) {
    fs::create_directories(output_dir);
  }

  for (const auto &entry : fs::directory_iterator(input_dir)) {
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
      const std::string asset_name = entry.path().filename().string();
      cv::Mat img = cv::imread(entry.path().string());
      if (img.empty()) {
        continue;
      }

      std::vector<detectiondata::Detection> detections;
      rfdetr::Timings timings;

      auto start = std::chrono::high_resolution_clock::now();
      model.predict(img, detections, timings);
      auto end = std::chrono::high_resolution_clock::now();
      const float latency =
          std::chrono::duration<float, std::milli>(end - start).count();

      const std::string base_name = entry.path().stem().string();
      const std::string json_path = output_dir + "/" + base_name + ".json";

      saveDetectionsJson(json_path, asset_name, detections, latency);
      std::cout << "  - " << asset_name << ": " << detections.size()
                << " detections (" << latency << " ms)\n";
    }
  }

  return 0;
}
