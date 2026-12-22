#define STRING(x) #x
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define XSTRING(x) STRING(x)

#include "rfdetr_model.hpp"
#include <filesystem>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

namespace rfdetr {

TEST(ModelTest, NonExistentModelFile) {
  // Attempting to initialize with a non-existent file throws std::runtime_error
  EXPECT_THROW(
      { RFDETRModel model("non_existent_model.onnx", "cpu"); },
      std::runtime_error);
}

TEST(ModelTest, EndToEndInference) {
  std::string source_root = XSTRING(SOURCE_ROOT_DETECTION);
  std::string modelPath = source_root + "models/onnx/rf-detr-nano.onnx";
  std::string imagePath = source_root + "assets/drone.jpg";

  ASSERT_TRUE(fs::exists(modelPath)) << "Model file not found: " << modelPath;
  ASSERT_TRUE(fs::exists(imagePath)) << "Test image not found: " << imagePath;

  // Load the image
  cv::Mat img = cv::imread(imagePath);
  ASSERT_FALSE(img.empty()) << "Failed to load image " << imagePath;

  // Initialize the model
  RFDETRModel model(modelPath, "cpu");

  // Run prediction
  std::vector<detectiondata::Detection> detections;
  Timings timings;
  EXPECT_NO_THROW({ model.predict(img, detections, timings); });

  // Check the detections
  EXPECT_GT(detections.size(), 0)
      << "Expected at least 1 detection for the given image.";

  // check the number of detection
  EXPECT_EQ(detections.size(), 16)
      << "Expected 16 detections for the given image.";
}

} // namespace rfdetr

auto main(int argc, char **argv) -> int {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
