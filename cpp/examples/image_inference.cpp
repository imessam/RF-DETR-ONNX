#include "rfdetr_model.hpp"
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>

class ImageCliArgs {
public:
  std::string model_path;
  std::string image_path;
  std::string output_path = "../output/output.jpg";
  float threshold = rfdetr::RFDETRModel::DEFAULT_CONFIDENCE_THRESHOLD;
  int max_boxes = rfdetr::RFDETRModel::DEFAULT_MAX_NUMBER_BOXES;
  std::string device = "gpu";
  std::string provider = "auto";
  std::string trt_cache_path;
  bool show_help = false;

  static void printUsage(const char *program_name) {
    std::cout
        << "Usage: " << program_name << " [OPTIONS]\n"
        << "Run image inference with a RF-DETR ONNX model.\n\n"
        << "Required arguments:\n"
        << "  --model PATH        Path to the ONNX model file\n"
        << "  --image PATH        Path to the input image\n\n"
        << "Optional arguments:\n"
        << "  --output PATH       Path to save output image (default: "
           "../output/output.jpg)\n"
        << "  --threshold FLOAT   Confidence threshold (default: 0.5)\n"
        << "  --max_boxes INT     Maximum number of boxes (default: 300)\n"
        << "  --device STRING     Device to use: 'gpu' or 'cpu' (default: gpu)\n"
        << "  --provider STRING   Provider filter: auto|tensorrt|cuda|cpu "
           "(default: auto)\n"
        << "  --trt-cache PATH    Optional TensorRT engine cache directory\n"
        << "  --help              Show this help message\n";
  }

  [[nodiscard]] static auto parse(int argc, char **argv)
      -> std::optional<ImageCliArgs> {
    ImageCliArgs args;
    for (int idx = 1; idx < argc; ++idx) {
      const std::string arg = argv[idx];
      if (arg == "--help" || arg == "-h") {
        args.show_help = true;
        return args;
      }
      if (arg == "--model" && idx + 1 < argc) {
        args.model_path = argv[++idx];
      } else if (arg == "--image" && idx + 1 < argc) {
        args.image_path = argv[++idx];
      } else if (arg == "--output" && idx + 1 < argc) {
        args.output_path = argv[++idx];
      } else if (arg == "--threshold" && idx + 1 < argc) {
        try {
          args.threshold = std::stof(argv[++idx]);
        } catch (const std::exception &) {
          std::cerr << "Error: invalid value for --threshold\n";
          return std::nullopt;
        }
      } else if (arg == "--max_boxes" && idx + 1 < argc) {
        try {
          args.max_boxes = std::stoi(argv[++idx]);
        } catch (const std::exception &) {
          std::cerr << "Error: invalid value for --max_boxes\n";
          return std::nullopt;
        }
      } else if (arg == "--device" && idx + 1 < argc) {
        args.device = argv[++idx];
      } else if (arg == "--provider" && idx + 1 < argc) {
        args.provider = argv[++idx];
      } else if (arg == "--trt-cache" && idx + 1 < argc) {
        args.trt_cache_path = argv[++idx];
      } else {
        std::cerr << "Unknown argument: " << arg << '\n';
        return std::nullopt;
      }
    }

    if (args.model_path.empty()) {
      std::cerr << "Error: --model is required\n";
      return std::nullopt;
    }
    if (args.image_path.empty()) {
      std::cerr << "Error: --image is required\n";
      return std::nullopt;
    }
    return args;
  }
};

int main(int argc, char **argv) {
  const auto args_opt = ImageCliArgs::parse(argc, argv);
  if (!args_opt || args_opt->show_help) {
    ImageCliArgs::printUsage(argv[0]);
    return (args_opt && args_opt->show_help) ? 0 : 1;
  }
  const ImageCliArgs &args = *args_opt;

  std::cout << "Initializing RF-DETR model..." << '\n';
  const auto provider_res = rfdetr::OnnxUtils::providerFromString(args.provider);
  if (!provider_res) {
    std::cerr << "Error: "
              << rfdetr::OnnxUtils::errorToString(provider_res.error()) << '\n';
    return 1;
  }

  auto model_res = rfdetr::RFDETRModel::create(
      args.model_path, args.device, *provider_res, args.trt_cache_path);
  if (!model_res) {
    std::cerr << "Error: " << rfdetr::RfdetrUtils::errorToString(model_res.error())
              << '\n';
    return 1;
  }
  const auto &model = *(*model_res);

  std::cout << "Loading image: " << args.image_path << '\n';
  const cv::Mat image = cv::imread(args.image_path);
  if (image.empty()) {
    std::cerr << "Error: Could not load image: " << args.image_path << '\n';
    return 1;
  }

  std::cout << "Running inference..." << '\n';
  const auto pred_res = model.predict(image, args.threshold, args.max_boxes);
  if (!pred_res) {
    std::cerr << "Error: " << rfdetr::RfdetrUtils::errorToString(pred_res.error())
              << '\n';
    return 1;
  }
  const auto &detections = pred_res->detections;
  const auto &timings = pred_res->timings;

  const float processing_time =
      timings.preprocess + timings.ort_run + timings.postprocess;
  const float processing_fps =
      processing_time > 0.0F ? (1000.0F / processing_time) : 0.0F;
  const float total_fps = timings.total > 0.0F ? (1000.0F / timings.total) : 0.0F;

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "\n--- Inference Results ---\n";
  std::cout << "Preprocessing:  " << timings.preprocess << " ms\n";
  std::cout << "ORT Run:        " << timings.ort_run << " ms\n";
  std::cout << "Postprocessing: " << timings.postprocess << " ms\n";
  std::cout << "---------------------------------\n";
  std::cout << "Processing (Pre+ORT+Post): " << processing_time << " ms\n";
  std::cout << "Processing FPS:           " << processing_fps << "\n";
  std::cout << "---------------------------------\n";
  std::cout << "Total Latency (inc. I/O):  " << timings.total << " ms\n";
  std::cout << "Total FPS:                " << total_fps << "\n";
  std::cout << "---------------------------------\n";
  std::cout << "Detections found: " << detections.size() << "\n";

  std::cout << "Saving detections to: " << args.output_path << '\n';
  const auto save_res =
      rfdetr::RFDETRModel::saveDetections(image, detections, args.output_path);
  if (!save_res) {
    std::cerr << "Error: " << rfdetr::RfdetrUtils::errorToString(save_res.error())
              << '\n';
    return 1;
  }

  std::cout << "Done!\n";
  return 0;
}
