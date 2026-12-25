#include "detection_cv.hpp"
#include "utils.hpp"
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace rfdetr {

TEST(UtilsTest, BoxConversionTest) {
  const cv::Mat input = (cv::Mat_<float>(1, 4) << 0.5F, 0.5F, 0.2F, 0.4F);
  const auto output_res = RfdetrUtils::boxCxcywhToXyxyn(input);
  ASSERT_TRUE(output_res.has_value());
  const cv::Mat &output = *output_res;

  EXPECT_NEAR(output.at<float>(0, 0), 0.4F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 1), 0.3F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 2), 0.6F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 3), 0.7F, 1e-6);
}

TEST(UtilsTest, BoxConversionToXywhTest) {
  const cv::Mat input = (cv::Mat_<float>(1, 4) << 0.5F, 0.5F, 0.2F, 0.4F);
  const auto output_res = RfdetrUtils::boxCxcywhToXywh(input);
  ASSERT_TRUE(output_res.has_value());
  const cv::Mat &output = *output_res;

  EXPECT_NEAR(output.at<float>(0, 0), 0.4F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 1), 0.3F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 2), 0.2F, 1e-6);
  EXPECT_NEAR(output.at<float>(0, 3), 0.4F, 1e-6);
}

TEST(UtilsTest, DrawDetectionsRendersMasksAndBoxes) {
  const cv::Mat img(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
  detectiondata::Detection det;
  det.conf = 0.95F;
  det.class_id = 3;
  det.normalized_box =
      detectiondata::NormalizedBoundingBox(0.25F, 0.25F, 0.5F, 0.5F);
  det.box = detectiondata::BoundingBox(16, 16, 32, 32);

  cv::Mat mask_mat = cv::Mat::zeros(64, 64, CV_8UC1);
  mask_mat(cv::Rect(20, 20, 20, 20)).setTo(255);
  const auto mask_res = detectiondata::DetectionCv::maskFromCvMat(mask_mat);
  ASSERT_TRUE(mask_res.has_value());
  det.mask = *mask_res;
  ASSERT_FALSE(det.mask.empty());

  const auto output_res = RfdetrUtils::drawDetections(img, {det}, 123.4);
  ASSERT_TRUE(output_res.has_value());

  EXPECT_EQ(output_res->size(), img.size());
  const cv::Vec3b interior = output_res->at<cv::Vec3b>(30, 30);
  EXPECT_GT(interior[0] + interior[1] + interior[2], 0);
}

TEST(UtilsTest, MaskRoundTripViewAndEmpty) {
  const detectiondata::Mask empty_mask;
  EXPECT_TRUE(empty_mask.empty());
  const auto empty_view =
      detectiondata::DetectionCv::maskToCvMatView(empty_mask);
  ASSERT_FALSE(empty_view.has_value());
  EXPECT_EQ(empty_view.error(), detectiondata::DetectionDataError::EmptyMask);

  cv::Mat src = cv::Mat::zeros(12, 16, CV_8UC1);
  src.at<uint8_t>(5, 7) = 255;
  const auto mask_res = detectiondata::DetectionCv::maskFromCvMat(src);
  ASSERT_TRUE(mask_res.has_value());
  EXPECT_FALSE(mask_res->empty());
  EXPECT_EQ(mask_res->width, 16);
  EXPECT_EQ(mask_res->height, 12);

  const auto view_res = detectiondata::DetectionCv::maskToCvMatView(*mask_res);
  ASSERT_TRUE(view_res.has_value());
  EXPECT_EQ(view_res->rows, 12);
  EXPECT_EQ(view_res->cols, 16);
  EXPECT_EQ(view_res->at<uint8_t>(5, 7), 255);
  EXPECT_EQ(view_res->data, mask_res->data.data());
}

} // namespace rfdetr

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
