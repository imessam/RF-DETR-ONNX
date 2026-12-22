#include "rfdetr_model.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace fs = std::filesystem;

void saveDetectionsJson(const std::string &outputPath,
                        const std::string &assetName,
                        const std::vector<detectiondata::Detection> &detections,
                        float latencyMs) {
  std::ofstream ofs(outputPath);
  ofs << "{\n"
      << R"(  "asset": ")" << assetName << "\",\n"
      << "  \"implementation\": \"C++ ONNX\",\n"
      << "  \"latency_ms\": " << latencyMs << ",\n"
      << "  \"detections\": [\n";

  for (size_t i = 0; i < detections.size(); ++i) {
    const auto &det = detections.at(i);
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

// NOLINTBEGIN
auto main(int argc, char **argv) -> int {

  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <model_path> <input_dir> <device> <output_dir>" << '\n';
    return 1;
  }

  std::string modelPath = argv[1];
  std::string inputDir = argv[2];
  std::string device = argv[3];
  std::string outputDir = argv[4];

  std::cout << "Initializing C++ ONNX Model on " << device << "..." << '\n';
  rfdetr::RFDETRModel model(modelPath, device);

  if (!fs::exists(outputDir)) {
    fs::create_directories(outputDir);
  }

  for (const auto &entry : fs::directory_iterator(inputDir)) {
    std::string ext = entry.path().extension().string();
    std::ranges::transform(ext, ext.begin(), ::tolower);
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
      std::string assetName = entry.path().filename().string();
      cv::Mat img = cv::imread(entry.path().string());
      if (img.empty()) {
        continue;
      }

      std::vector<detectiondata::Detection> detections;
      rfdetr::Timings timings;

      auto start = std::chrono::high_resolution_clock::now();
      model.predict(img, detections, timings);
      auto end = std::chrono::high_resolution_clock::now();
      float latency =
          std::chrono::duration<float, std::milli>(end - start).count();

      std::string baseName = entry.path().stem().string();
      std::string jsonPath = outputDir + "/" + baseName + ".json";

      saveDetectionsJson(jsonPath, assetName, detections, latency);
      std::cout << "  - " << assetName << ": " << detections.size()
                << " detections (" << latency << " ms)" << '\n';
    }
  }

  return 0;
}
// NOLINTEND