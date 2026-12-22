#pragma once

#include "detection.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace detectiondata {

/**
 * @brief Return a zero-copy CV_8UC1 cv::Mat view over a Mask buffer.
 *
 * The returned cv::Mat does not own its memory; it stays valid while `mask`
 * remains alive and unmodified. Returns an empty cv::Mat if `mask.empty()`.
 */
[[nodiscard]] inline auto maskToCvMatView(const Mask &mask) -> cv::Mat {
  if (mask.empty()) {
    return {};
  }
  return cv::Mat(mask.height, mask.width, CV_8UC1,
                 const_cast<std::uint8_t *>(mask.data.data()));
}

/**
 * @brief Copy a cv::Mat mask into an owning contiguous Mask (CV_8UC1).
 */
[[nodiscard]] inline auto maskFromCvMat(const cv::Mat &mat) -> Mask {
  Mask out;
  if (mat.empty()) {
    return out;
  }

  cv::Mat single_channel;
  if (mat.channels() == 1) {
    single_channel = mat;
  } else if (mat.channels() == 3) {
    cv::cvtColor(mat, single_channel, cv::COLOR_BGR2GRAY);
  } else if (mat.channels() == 4) {
    cv::cvtColor(mat, single_channel, cv::COLOR_BGRA2GRAY);
  } else {
    return out;
  }

  cv::Mat mask_u8;
  if (single_channel.type() == CV_8UC1) {
    mask_u8 = single_channel;
  } else {
    single_channel.convertTo(mask_u8, CV_8UC1);
  }

  if (!mask_u8.isContinuous()) {
    mask_u8 = mask_u8.clone();
  }

  out.width = mask_u8.cols;
  out.height = mask_u8.rows;
  const std::size_t num_bytes =
      static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height);
  out.data.resize(num_bytes);
  std::memcpy(out.data.data(), mask_u8.data, num_bytes);
  return out;
}

} // namespace detectiondata
