#include "detection_cv.hpp"
#include "rfdetr_model.hpp"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

#define RF_STR(x) #x
#define RF_XSTR(x) RF_STR(x)

namespace rfdetr {

class SyntheticRfdetrModelBuilder {
public:
  static auto write(const std::string &filename, int height, int width,
                    int num_queries, int num_classes, bool fp16,
                    bool with_masks, bool dynamic_batch = false)
      -> std::filesystem::path {
    const int32_t elem_type = fp16 ? 10 : 1;

    std::vector<float> boxes(num_queries * 4, 0.0F);
    boxes[0] = 0.5F;
    boxes[1] = 0.5F;
    boxes[2] = 0.4F;
    boxes[3] = 0.2F;

    std::vector<float> logits(num_queries * num_classes, -15.0F);
    logits[0 * num_classes + 2] = 4.0F;
    logits[1 * num_classes + 3] = 2.0F;
    boxes[4 + 0] = 0.25F;
    boxes[4 + 1] = 0.75F;
    boxes[4 + 2] = 0.2F;
    boxes[4 + 3] = 0.3F;

    std::string graph;
    appendBytes(graph, 1, encodeIdentityNode("boxes_init", "dets"));
    appendBytes(graph, 1, encodeIdentityNode("logits_init", "labels"));
    if (with_masks) {
      appendBytes(graph, 1, encodeIdentityNode("masks_init", "masks"));
    }
    appendBytes(graph, 2, "synthetic_rfdetr");

    appendBytes(
        graph, 5,
        encodeTensor("boxes_init", elem_type, {1, num_queries, 4}, boxes));
    appendBytes(graph, 5,
                encodeTensor("logits_init", elem_type,
                             {1, num_queries, num_classes}, logits));
    if (with_masks) {
      std::vector<float> masks(num_queries * 8 * 8, -2.0F);
      for (int row = 2; row < 6; ++row) {
        for (int col = 2; col < 6; ++col) {
          masks[row * 8 + col] = 3.0F;
        }
      }
      appendBytes(
          graph, 5,
          encodeTensor("masks_init", elem_type, {1, num_queries, 8, 8}, masks));
    }

    appendBytes(graph, 11,
                encodeValueInfo("input", elem_type, {1, 3, height, width},
                                dynamic_batch));
    appendBytes(graph, 12,
                encodeValueInfo("dets", elem_type, {1, num_queries, 4}));
    appendBytes(graph, 12,
                encodeValueInfo("labels", elem_type,
                                {1, num_queries, num_classes}));
    if (with_masks) {
      appendBytes(graph, 12,
                  encodeValueInfo("masks", elem_type, {1, num_queries, 8, 8}));
    }

    std::string opset;
    appendBytes(opset, 1, "");
    appendInt64(opset, 2, 17);

    std::string model;
    appendInt64(model, 1, 8);
    appendBytes(model, 7, graph);
    appendBytes(model, 8, opset);

    auto path = std::filesystem::temp_directory_path() / filename;
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(model.data(), static_cast<std::streamsize>(model.size()));
    return path;
  }

private:
  static void appendVarint(std::string &out, uint64_t val) {
    while (val >= 0x80) {
      out.push_back(static_cast<char>((val & 0x7F) | 0x80));
      val >>= 7;
    }
    out.push_back(static_cast<char>(val));
  }

  static void appendTag(std::string &out, uint32_t field_num,
                        uint32_t wire_type) {
    appendVarint(out, (static_cast<uint64_t>(field_num) << 3) | wire_type);
  }

  static void appendBytes(std::string &out, uint32_t field_num,
                          const std::string &data) {
    appendTag(out, field_num, 2);
    appendVarint(out, data.size());
    out.append(data);
  }

  static void appendInt64(std::string &out, uint32_t field_num, int64_t val) {
    appendTag(out, field_num, 0);
    appendVarint(out, static_cast<uint64_t>(val));
  }

  static auto encodeValueInfo(const std::string &name, int32_t elem_type,
                              const std::vector<int64_t> &dims,
                              bool dynamic_batch = false) -> std::string {
    std::string shape_msg;
    for (size_t idx = 0; idx < dims.size(); ++idx) {
      std::string dim_msg;
      if (idx == 0 && dynamic_batch) {
        appendBytes(dim_msg, 2, "batch_size");
      } else {
        appendInt64(dim_msg, 1, dims[idx]);
      }
      appendBytes(shape_msg, 1, dim_msg);
    }
    std::string tensor_type_msg;
    appendInt64(tensor_type_msg, 1, elem_type);
    appendBytes(tensor_type_msg, 2, shape_msg);

    std::string type_msg;
    appendBytes(type_msg, 1, tensor_type_msg);

    std::string vi_msg;
    appendBytes(vi_msg, 1, name);
    appendBytes(vi_msg, 2, type_msg);
    return vi_msg;
  }

  static auto encodeTensor(const std::string &name, int32_t elem_type,
                           const std::vector<int64_t> &dims,
                           const std::vector<float> &f32_values)
      -> std::string {
    std::string t_msg;
    for (int64_t dim : dims) {
      appendInt64(t_msg, 1, dim);
    }
    appendInt64(t_msg, 2, elem_type);
    appendBytes(t_msg, 8, name);

    std::string raw;
    if (elem_type == 10) {
      cv::Mat src(1, static_cast<int>(f32_values.size()), CV_32F,
                  const_cast<float *>(f32_values.data()));
      cv::Mat dst;
      cv::convertFp16(src, dst);
      raw.resize(f32_values.size() * sizeof(uint16_t));
      std::memcpy(raw.data(), dst.data, raw.size());
    } else {
      raw.resize(f32_values.size() * sizeof(float));
      std::memcpy(raw.data(), f32_values.data(), raw.size());
    }
    appendBytes(t_msg, 9, raw);
    return t_msg;
  }

  static auto encodeIdentityNode(const std::string &in_name,
                                 const std::string &out_name) -> std::string {
    std::string node;
    appendBytes(node, 1, in_name);
    appendBytes(node, 2, out_name);
    appendBytes(node, 4, "Identity");
    return node;
  }
};

TEST(ModelTest, NonExistentModelFileReturnsError) {
  const auto model_res = RFDETRModel::create("non_existent_model.onnx", "cpu");
  ASSERT_FALSE(model_res.has_value());
  EXPECT_EQ(model_res.error(), RfdetrError::ModelInitFailed);
}

TEST(ModelTest, InvalidDeviceReturnsError) {
  const auto path = SyntheticRfdetrModelBuilder::write(
      "rfdetr_invalid_dev.onnx", 32, 32, 10, 5, false, false);
  const auto model_res = RFDETRModel::create(path.string(), "tpu");
  ASSERT_FALSE(model_res.has_value());
  EXPECT_EQ(model_res.error(), RfdetrError::ModelInitFailed);
  std::filesystem::remove(path);
}

TEST(ModelTest, ProviderFilterParsingAndCPU) {
  EXPECT_EQ(OnnxUtils::providerFromString("auto").value(), Provider::AUTO);
  EXPECT_EQ(OnnxUtils::providerFromString("TensorRT").value(),
            Provider::TensorRT);
  EXPECT_EQ(OnnxUtils::providerFromString("cuda").value(), Provider::CUDA);
  EXPECT_EQ(OnnxUtils::providerFromString("CPU").value(), Provider::CPU);
  EXPECT_EQ(OnnxUtils::providerFromString("rocm").error(),
            OnnxError::InvalidProvider);

  const auto path = SyntheticRfdetrModelBuilder::write(
      "rfdetr_provider_cpu.onnx", 32, 32, 10, 5, false, false);
  const auto model_res =
      RFDETRModel::create(path.string(), "gpu", Provider::CPU);
  ASSERT_TRUE(model_res.has_value());
  EXPECT_EQ((*model_res)->getActiveProvider(), "CPUExecutionProvider");
  std::filesystem::remove(path);
}

TEST(ModelTest, FP32Femto200QueryInference) {
  const auto path = SyntheticRfdetrModelBuilder::write(
      "rfdetr_femto_200q.onnx", 384, 384, 200, 5, false, false, true);
  const auto model_res = RFDETRModel::create(path.string(), "cpu");
  ASSERT_TRUE(model_res.has_value());

  const cv::Mat img(100, 200, CV_8UC3, cv::Scalar(120, 120, 120));
  const auto pred_res = (*model_res)->predict(img, 0.5F, 300);
  ASSERT_TRUE(pred_res.has_value());
  const auto &dets = pred_res->detections;

  ASSERT_EQ(dets.size(), 2U);
  EXPECT_EQ(dets[0].class_id, 2);
  EXPECT_GT(dets[0].conf, 0.95F);
  EXPECT_NEAR(dets[0].normalized_box.x_left, 0.3F, 1e-4F);
  EXPECT_NEAR(dets[0].normalized_box.y_top, 0.4F, 1e-4F);
  EXPECT_EQ(dets[0].box.x_left, 60);
  EXPECT_EQ(dets[0].box.y_top, 40);
  EXPECT_TRUE(dets[0].mask.empty());
  EXPECT_EQ(dets[1].class_id, 3);

  std::filesystem::remove(path);
}

TEST(ModelTest, PureFP16SegmentationInferenceAndSave) {
  const auto path = SyntheticRfdetrModelBuilder::write(
      "rfdetr_seg_fp16.onnx", 32, 32, 8, 5, true, true, false);
  const auto model_res = RFDETRModel::create(path.string(), "cpu");
  ASSERT_TRUE(model_res.has_value());

  const cv::Mat img(64, 80, CV_8UC3, cv::Scalar(50, 50, 50));
  const auto pred_res = (*model_res)->predict(img, 0.5F, 300);
  ASSERT_TRUE(pred_res.has_value());
  const auto &dets = pred_res->detections;

  ASSERT_EQ(dets.size(), 2U);
  EXPECT_EQ(dets[0].class_id, 2);
  EXPECT_GT(dets[0].conf, 0.95F);
  EXPECT_NEAR(dets[0].normalized_box.x_left, 0.3F, 5e-3F);
  EXPECT_NEAR(dets[0].normalized_box.y_top, 0.4F, 5e-3F);
  ASSERT_FALSE(dets[0].mask.empty());
  EXPECT_EQ(dets[0].mask.height, 64);
  EXPECT_EQ(dets[0].mask.width, 80);
  const auto mask_view =
      detectiondata::DetectionCv::maskToCvMatView(dets[0].mask);
  ASSERT_TRUE(mask_view.has_value());
  EXPECT_GT(cv::countNonZero(*mask_view), 0);

  const auto out_img = std::filesystem::temp_directory_path() /
                       "rfdetr_test_out" / "seg_fp16.jpg";
  ASSERT_TRUE(
      RFDETRModel::saveDetections(img, dets, out_img.string()).has_value());
  EXPECT_TRUE(std::filesystem::exists(out_img));

  std::filesystem::remove_all(out_img.parent_path());
  std::filesystem::remove(path);
}

TEST(ModelTest, EndToEndInferenceIfModelPresent) {
#ifdef SOURCE_ROOT_RFDETR
  const std::filesystem::path root(RF_XSTR(SOURCE_ROOT_RFDETR));
#else
  const std::filesystem::path root(".");
#endif
  const auto model_path = root / "models" / "onnx" / "rf-detr-nano.onnx";
  const auto image_path = root / "assets" / "drone.jpg";

  if (!std::filesystem::exists(model_path) ||
      !std::filesystem::exists(image_path)) {
    GTEST_SKIP() << "Real RF-DETR nano model or drone.jpg not present.";
  }

  const cv::Mat img = cv::imread(image_path.string());
  ASSERT_FALSE(img.empty());

  const auto model_res = RFDETRModel::create(model_path.string(), "cpu");
  ASSERT_TRUE(model_res.has_value());
  const auto pred_res = (*model_res)->predict(img);
  ASSERT_TRUE(pred_res.has_value());
  EXPECT_GT(pred_res->detections.size(), 0U);
}

} // namespace rfdetr

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
