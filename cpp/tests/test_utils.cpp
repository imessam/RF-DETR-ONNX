#include "detection_cv.hpp"
#include "utils.hpp"
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace rfdetr {

TEST(UtilsTest, BoxConversionTest) {
  cv::Mat input = (cv::Mat_<float>(1, 4) << 0.5F, 0.5F, 0.2F, 0.4F);
  cv::Mat output;
  boxCxcywhToXyxyn(input, output);

  EXPECT_NEAR(output.at<float>(0, 0), 0.4F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 1), 0.3F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 2), 0.6F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 3), 0.7F, 1e-6);
}

TEST(UtilsTest, BoxConversionToXywhTest) {
  cv::Mat input = (cv::Mat_<float>(1, 4) << 0.5F, 0.5F, 0.2F, 0.4F);
  cv::Mat output;
  boxCxcywhToXywh(input, output);

  EXPECT_NEAR(output.at<float>(0, 0), 0.4F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 1), 0.3F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 2), 0.2F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 3), 0.4F, 1e-6);
}

TEST(UtilsTest, DrawDetectionsRendersMasksAndBoxes) {
  cv::Mat img(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
  detectiondata::Detection det;
  det.conf = 0.95F;
  det.class_id = 3;
  det.normalized_box =
      detectiondata::NormalizedBoundingBox(0.25F, 0.25F, 0.5F, 0.5F);
  det.box = detectiondata::BoundingBox(16, 16, 32, 32);

  cv::Mat mask_mat = cv::Mat::zeros(64, 64, CV_8UC1);
  mask_mat(cv::Rect(20, 20, 20, 20)).setTo(255);
  det.mask = detectiondata::maskFromCvMat(mask_mat);
  ASSERT_FALSE(det.mask.empty());

  cv::Mat output;
  drawDetections(img, {det}, output, 123.4);

  EXPECT_EQ(output.size(), img.size());
  const cv::Vec3b interior = output.at<cv::Vec3b>(30, 30);
  EXPECT_GT(interior[0] + interior[1] + interior[2], 0);
}

TEST(UtilsTest, MaskRoundTripViewAndEmpty) {
  detectiondata::Mask empty_mask;
  EXPECT_TRUE(empty_mask.empty());
  EXPECT_TRUE(detectiondata::maskToCvMatView(empty_mask).empty());

  cv::Mat src = cv::Mat::zeros(12, 16, CV_8UC1);
  src.at<uint8_t>(5, 7) = 255;
  const detectiondata::Mask m = detectiondata::maskFromCvMat(src);
  EXPECT_FALSE(m.empty());
  EXPECT_EQ(m.width, 16);
  EXPECT_EQ(m.height, 12);

  cv::Mat view = detectiondata::maskToCvMatView(m);
  EXPECT_EQ(view.rows, 12);
  EXPECT_EQ(view.cols, 16);
  EXPECT_EQ(view.at<uint8_t>(5, 7), 255);
  EXPECT_EQ(view.data, m.data.data());
}

} // namespace rfdetr

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
