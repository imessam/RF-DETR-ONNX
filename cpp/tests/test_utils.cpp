#include "utils.hpp"
#include <cmath>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace rfdetr {

TEST(UtilsTest, BoxConversionTest) {
  // Input: cx, cy, w, h
  cv::Mat input = (cv::Mat_<float>(1, 4) << 0.5f, 0.5f, 0.2f, 0.4f);
  cv::Mat output;
  boxCxcywhToXyxyn(input, output);

  // Expected: xmin = 0.5 - 0.1 = 0.4
  //           ymin = 0.5 - 0.2 = 0.3
  //           xmax = 0.5 + 0.1 = 0.6
  //           ymax = 0.5 + 0.2 = 0.7
  EXPECT_NEAR(output.at<float>(0, 0), 0.4f, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 1), 0.3f, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 2), 0.6f, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 3), 0.7f, 1e-6);
}

TEST(UtilsTest, BoxConversionToXywhTest) {
  // Input: cx, cy, w, h
  cv::Mat input = (cv::Mat_<float>(1, 4) << 0.5f, 0.5f, 0.2f, 0.4f);
  cv::Mat output;
  boxCxcywhToXywh(input, output);

  EXPECT_NEAR(output.at<float>(0, 0), 0.4f, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 1), 0.3f, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 2), 0.2f, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 3), 0.4f, 1e-6);
}

TEST(UtilsTest, DrawDetectionsRendersMasksAndBoxes) {
  cv::Mat img(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
  Detection det;
  det.score = 0.95f;
  det.label = 3;
  det.normalizedBox = {0.25f, 0.25f, 0.5f, 0.5f};
  det.unnormalizedBox = {16.0f, 16.0f, 32.0f, 32.0f};
  det.mask = cv::Mat::zeros(64, 64, CV_8U);
  det.mask(cv::Rect(20, 20, 20, 20)).setTo(255);

  cv::Mat output;
  drawDetections(img, {det}, output, 123.4);

  EXPECT_EQ(output.size(), img.size());
  // Inside the mask interior (away from box border) pixels should be non-zero
  cv::Vec3b interior = output.at<cv::Vec3b>(30, 30);
  EXPECT_GT(interior[0] + interior[1] + interior[2], 0);
}

} // namespace rfdetr

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
