#include "rfdetr_model.hpp"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace rfdetr {

namespace {

// Minimal protobuf wire encoder to synthesize valid ONNX opset-17 test graphs
// without external test-model dependencies.
void appendVarint(std::string &out, uint64_t val) {
  while (val >= 0x80) {
    out.push_back(static_cast<char>((val & 0x7F) | 0x80));
    val >>= 7;
  }
  out.push_back(static_cast<char>(val));
}

void appendTag(std::string &out, uint32_t field_num, uint32_t wire_type) {
  appendVarint(out, (static_cast<uint64_t>(field_num) << 3) | wire_type);
}

void appendBytes(std::string &out, uint32_t field_num, const std::string &data) {
  appendTag(out, field_num, 2);
  appendVarint(out, data.size());
  out.append(data);
}

void appendInt64(std::string &out, uint32_t field_num, int64_t val) {
  appendTag(out, field_num, 0);
  appendVarint(out, static_cast<uint64_t>(val));
}

std::string encodeValueInfo(const std::string &name, int32_t elem_type,
                            const std::vector<int64_t> &dims,
                            bool dynamic_batch = false) {
  std::string shape_msg;
  for (size_t i = 0; i < dims.size(); ++i) {
    std::string dim_msg;
    if (i == 0 && dynamic_batch) {
      appendBytes(dim_msg, 2, "batch_size");
    } else {
      appendInt64(dim_msg, 1, dims[i]);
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

std::string encodeTensor(const std::string &name, int32_t elem_type,
                         const std::vector<int64_t> &dims,
                         const std::vector<float> &f32_values) {
  std::string t_msg;
  for (int64_t d : dims) {
    appendInt64(t_msg, 1, d);
  }
  appendInt64(t_msg, 2, elem_type);
  appendBytes(t_msg, 8, name);

  std::string raw;
  if (elem_type == 10 /* FLOAT16 */) {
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

std::string encodeIdentityNode(const std::string &in_name,
                               const std::string &out_name) {
  std::string node;
  appendBytes(node, 1, in_name);
  appendBytes(node, 2, out_name);
  appendBytes(node, 4, "Identity");
  return node;
}

std::filesystem::path writeSyntheticModel(const std::string &filename,
                                          int height, int width,
                                          int num_queries, int num_classes,
                                          bool fp16, bool with_masks,
                                          bool dynamic_batch = false) {
  const int32_t elem_type = fp16 ? 10 : 1; // 10=FLOAT16, 1=FLOAT

  std::vector<float> boxes(num_queries * 4, 0.0f);
  boxes[0] = 0.5f;
  boxes[1] = 0.5f;
  boxes[2] = 0.4f;
  boxes[3] = 0.2f; // xywh -> [0.3, 0.4, 0.4, 0.2]

  std::vector<float> logits(num_queries * num_classes, -15.0f);
  logits[0 * num_classes + 2] = 4.0f; // class 2, sigmoid ~ 0.982
  logits[1 * num_classes + 3] = 2.0f; // class 3, sigmoid ~ 0.881
  boxes[4 + 0] = 0.25f;
  boxes[4 + 1] = 0.75f;
  boxes[4 + 2] = 0.2f;
  boxes[4 + 3] = 0.3f;

  std::string graph;
  appendBytes(graph, 1, encodeIdentityNode("boxes_init", "dets"));
  appendBytes(graph, 1, encodeIdentityNode("logits_init", "labels"));
  if (with_masks) {
    appendBytes(graph, 1, encodeIdentityNode("masks_init", "masks"));
  }
  appendBytes(graph, 2, "synthetic_rfdetr");

  appendBytes(graph, 5,
              encodeTensor("boxes_init", elem_type, {1, num_queries, 4}, boxes));
  appendBytes(
      graph, 5,
      encodeTensor("logits_init", elem_type, {1, num_queries, num_classes}, logits));
  if (with_masks) {
    std::vector<float> masks(num_queries * 8 * 8, -2.0f);
    for (int r = 2; r < 6; ++r) {
      for (int c = 2; c < 6; ++c) {
        masks[r * 8 + c] = 3.0f;
      }
    }
    appendBytes(graph, 5,
                encodeTensor("masks_init", elem_type, {1, num_queries, 8, 8},
                             masks));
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
  appendInt64(model, 1, 8); // ir_version
  appendBytes(model, 7, graph);
  appendBytes(model, 8, opset);

  auto path = std::filesystem::temp_directory_path() / filename;
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(model.data(), static_cast<std::streamsize>(model.size()));
  return path;
}

} // namespace

TEST(ModelTest, NonExistentModelFileThrows) {
  EXPECT_THROW(RFDETRModel("non_existent_model.onnx", "cpu"), std::exception);
}

TEST(ModelTest, InvalidDeviceThrows) {
  auto path =
      writeSyntheticModel("rfdetr_invalid_dev.onnx", 32, 32, 10, 5, false, false);
  EXPECT_THROW(RFDETRModel(path.string(), "tpu"), std::invalid_argument);
  std::filesystem::remove(path);
}

TEST(ModelTest, FP32Femto200QueryInference) {
  auto path = writeSyntheticModel("rfdetr_femto_200q.onnx", 384, 384, 200, 5,
                                  false, false, true);
  RFDETRModel model(path.string(), "cpu");

  cv::Mat img(100, 200, CV_8UC3, cv::Scalar(120, 120, 120));
  std::vector<Detection> dets;
  Timings timings;
  model.predict(img, dets, timings, 0.5f, 300);

  ASSERT_EQ(dets.size(), 2u);
  EXPECT_EQ(dets[0].label, 2);
  EXPECT_GT(dets[0].score, 0.95f);
  EXPECT_NEAR(dets[0].normalizedBox.x, 0.3f, 1e-4f);
  EXPECT_NEAR(dets[0].normalizedBox.y, 0.4f, 1e-4f);
  EXPECT_NEAR(dets[0].unnormalizedBox.x, 60.0f, 1e-2f);
  EXPECT_NEAR(dets[0].unnormalizedBox.y, 40.0f, 1e-2f);
  EXPECT_TRUE(dets[0].mask.empty());
  EXPECT_EQ(dets[1].label, 3);

  std::filesystem::remove(path);
}

TEST(ModelTest, PureFP16SegmentationInferenceAndSave) {
  // Regression test for C1: pure FP16 inputs AND FP16 outputs (boxes, logits, masks)
  auto path = writeSyntheticModel("rfdetr_seg_fp16.onnx", 32, 32, 8, 5, true,
                                  true, false);
  RFDETRModel model(path.string(), "cpu");

  cv::Mat img(64, 80, CV_8UC3, cv::Scalar(50, 50, 50));
  std::vector<Detection> dets;
  Timings timings;
  model.predict(img, dets, timings, 0.5f, 300);

  ASSERT_EQ(dets.size(), 2u);
  EXPECT_EQ(dets[0].label, 2);
  EXPECT_GT(dets[0].score, 0.95f);
  EXPECT_NEAR(dets[0].normalizedBox.x, 0.3f, 5e-3f);
  EXPECT_NEAR(dets[0].normalizedBox.y, 0.4f, 5e-3f);
  ASSERT_FALSE(dets[0].mask.empty());
  EXPECT_EQ(dets[0].mask.rows, 64);
  EXPECT_EQ(dets[0].mask.cols, 80);
  EXPECT_EQ(dets[0].mask.type(), CV_8U);
  EXPECT_GT(cv::countNonZero(dets[0].mask), 0);

  auto out_img = std::filesystem::temp_directory_path() / "rfdetr_test_out" /
                 "seg_fp16.jpg";
  EXPECT_NO_THROW(model.saveDetections(img, dets, out_img.string()));
  EXPECT_TRUE(std::filesystem::exists(out_img));

  std::filesystem::remove_all(out_img.parent_path());
  std::filesystem::remove(path);
}

} // namespace rfdetr

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
