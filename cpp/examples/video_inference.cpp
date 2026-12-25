#include "rfdetr_model.hpp"
#include "utils.hpp"
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

class VideoCliArgs {
public:
  std::string model_path;
  std::string video_path;
  std::string output_path = "../output/output.mp4";
  float threshold = rfdetr::RFDETRModel::DEFAULT_CONFIDENCE_THRESHOLD;
  int max_boxes = rfdetr::RFDETRModel::DEFAULT_MAX_NUMBER_BOXES;
  size_t max_frames = 0;
  std::string device = "gpu";
  std::string provider = "auto";
  std::string trt_cache_path;
  bool show_help = false;

  static void printUsage(const char *program_name) {
    std::cout
        << "Usage: " << program_name << " [OPTIONS]\n"
        << "Run video inference with a RF-DETR ONNX model.\n\n"
        << "Required arguments:\n"
        << "  --model PATH        Path to the ONNX model file\n"
        << "  --video PATH        Path to the input video\n\n"
        << "Optional arguments:\n"
        << "  --output PATH       Path to save output video (default: "
           "../output/output.mp4)\n"
        << "  --threshold FLOAT   Confidence threshold (default: 0.5)\n"
        << "  --max_boxes INT     Maximum number of boxes (default: 300)\n"
        << "  --max_frames INT    Optional max frames to process (0 = all, "
           "default: 0)\n"
        << "  --device STRING     Device to use: 'gpu' or 'cpu' (default: gpu)\n"
        << "  --provider STRING   Provider filter: auto|tensorrt|cuda|cpu "
           "(default: auto)\n"
        << "  --trt-cache PATH    Optional TensorRT engine cache directory\n"
        << "  --help              Show this help message\n";
  }

  [[nodiscard]] static auto parse(int argc, char **argv)
      -> std::optional<VideoCliArgs> {
    VideoCliArgs args;
    for (int idx = 1; idx < argc; ++idx) {
      const std::string arg = argv[idx];
      if (arg == "--help" || arg == "-h") {
        args.show_help = true;
        return args;
      }
      if (arg == "--model" && idx + 1 < argc) {
        args.model_path = argv[++idx];
      } else if (arg == "--video" && idx + 1 < argc) {
        args.video_path = argv[++idx];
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
      } else if (arg == "--max_frames" && idx + 1 < argc) {
        try {
          args.max_frames = static_cast<size_t>(std::stoull(argv[++idx]));
        } catch (const std::exception &) {
          std::cerr << "Error: invalid value for --max_frames\n";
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
    if (args.video_path.empty()) {
      std::cerr << "Error: --video is required\n";
      return std::nullopt;
    }
    return args;
  }
};

int main(int argc, char **argv) {
  const auto args_opt = VideoCliArgs::parse(argc, argv);
  if (!args_opt || args_opt->show_help) {
    VideoCliArgs::printUsage(argv[0]);
    return (args_opt && args_opt->show_help) ? 0 : 1;
  }
  const VideoCliArgs &args = *args_opt;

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

  cv::VideoCapture cap(args.video_path);
  if (!cap.isOpened()) {
    std::cerr << "Error: Could not open video: " << args.video_path << '\n';
    return 1;
  }

  const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  double fps = cap.get(cv::CAP_PROP_FPS);
  if (fps <= 0.0) {
    fps = 30.0;
  }

  const std::filesystem::path out_p(args.output_path);
  if (out_p.has_parent_path() && !out_p.parent_path().empty()) {
    std::filesystem::create_directories(out_p.parent_path());
  }

  int fourcc = cv::VideoWriter::fourcc('a', 'v', 'c', '1');
  cv::VideoWriter writer(args.output_path, fourcc, fps,
                         cv::Size(width, height));
  if (!writer.isOpened()) {
    fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    writer.open(args.output_path, fourcc, fps, cv::Size(width, height));
  }
  if (!writer.isOpened()) {
    std::cerr << "Error: Could not open output video: " << args.output_path
              << '\n';
    return 1;
  }

  std::cout << "Processing video..." << '\n';

  cv::Mat frame;
  size_t frame_count = 0;
  while (cap.read(frame)) {
    const auto pred_res = model.predict(frame, args.threshold, args.max_boxes);
    if (!pred_res) {
      std::cerr << "Error: "
                << rfdetr::RfdetrUtils::errorToString(pred_res.error()) << '\n';
      return 1;
    }
    const auto &timings = pred_res->timings;
    const double current_fps =
        timings.total > 0.0F ? (1000.0 / timings.total) : 0.0;
    const auto annotated_res =
        rfdetr::RfdetrUtils::drawDetections(frame, pred_res->detections, current_fps);
    if (!annotated_res) {
      std::cerr << "Error: "
                << rfdetr::RfdetrUtils::errorToString(annotated_res.error())
                << '\n';
      return 1;
    }
    writer.write(*annotated_res);

    ++frame_count;
    if (frame_count % 50 == 0) {
      std::cout << "Processed " << frame_count << " frames...\n"
                << "  - PRE:   " << timings.preprocess << " ms\n"
                << "  - ORT:   " << timings.ort_run << " ms\n"
                << "  - POST:  " << timings.postprocess << " ms\n"
                << "  - TOTAL: " << timings.total << " ms (" << current_fps
                << " FPS)\n";
    }
    if (args.max_frames > 0 && frame_count >= args.max_frames) {
      break;
    }
  }

  std::cout << "Done! Saved to: " << args.output_path << '\n';
  return 0;
}
