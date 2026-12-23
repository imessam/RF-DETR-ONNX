#include "rfdetr_model.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

int main(int argc, char **argv) {
  const std::string model_path =
      (argc > 1) ? argv[1] : "models/onnx/onnx/rf-detr-nanol.sim.onnx";
  const std::string image_path = (argc > 2) ? argv[2] : "assets/drone.jpg";
  const std::string device = (argc > 3) ? argv[3] : "cpu";
  const std::string output_path =
      (argc > 4) ? argv[4] : "output/demo_rfdetr_cpp.jpg";

  try {
    rfdetr::RFDETRModel model(model_path, device);

    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
      std::cerr << "Error: Could not load image: " << image_path << '\n';
      return 1;
    }

    std::vector<detectiondata::Detection> detections;
    rfdetr::Timings timings;
    model.predict(image, detections, timings);

    const float proc_ms =
        timings.preprocess + timings.ort_run + timings.postprocess;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== RF-DETR C++ Demo ===\n"
              << "Model:       " << model_path << '\n'
              << "Provider:    " << model.getActiveProvider() << '\n'
              << "Image:       " << image_path << " (" << image.cols << "x"
              << image.rows << ")\n"
              << "Timings:     pre=" << timings.preprocess
              << " ms, ort=" << timings.ort_run
              << " ms, post=" << timings.postprocess << " ms, total=" << proc_ms
              << " ms (" << (proc_ms > 0.0F ? 1000.0F / proc_ms : 0.0F)
              << " FPS)\n"
              << "Detections:  " << detections.size() << '\n';

    const size_t show = std::min<size_t>(detections.size(), 10);
    for (size_t i = 0; i < show; ++i) {
      const auto &d = detections[i];
      std::cout << "  [" << i << "] class_id=" << d.class_id
                << " conf=" << d.conf << " box=[" << d.box.x_left << ", "
                << d.box.y_top << ", " << d.box.width << ", " << d.box.height
                << "]" << (d.mask.empty() ? "" : " (mask)") << '\n';
    }

    rfdetr::RFDETRModel::saveDetections(image, detections, output_path);
    std::cout << "Saved annotated output to: " << output_path << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
