#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace detectiondata {

/**
 * @brief Struct to represent a bounding box in pixel coordinates.
 *
 * Represented by its left x coordinate, top y coordinate, width, and height.
 */
struct BoundingBox {
  int x_left{0}; ///< left x coordinate
  int y_top{0};  ///< top y coordinate
  int width{0};  ///< width of box
  int height{0}; ///< height of box

  BoundingBox() = default;

  BoundingBox(int x_left_, int y_top_, int width_, int height_)
      : x_left(x_left_), y_top(y_top_), width(width_), height(height_) {}
};

/**
 * @brief Struct to represent a normalized bounding box in [0, 1].
 *
 * Represented by its left x coordinate, top y coordinate, width, and height.
 */
struct NormalizedBoundingBox {
  float x_left{0.0F}; ///< left x coordinate (normalized)
  float y_top{0.0F};  ///< top y coordinate (normalized)
  float width{0.0F};  ///< width of box (normalized)
  float height{0.0F}; ///< height of box (normalized)

  NormalizedBoundingBox() = default;

  NormalizedBoundingBox(float x_left_, float y_top_, float width_,
                        float height_)
      : x_left(x_left_), y_top(y_top_), width(width_), height(height_) {}
};

/**
 * @brief Lightweight OpenCV-free single-channel uint8 segmentation mask.
 */
struct Mask {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> data; ///< Row-major H x W mask values (0 or 255)

  [[nodiscard]] auto empty() const noexcept -> bool {
    return width <= 0 || height <= 0 || data.empty() ||
           data.size() !=
               static_cast<std::size_t>(width) *
                   static_cast<std::size_t>(height);
  }
};

/**
 * @brief Struct to represent a single object detection.
 */
struct Detection {
  BoundingBox box;                      ///< bounding box in pixel coordinates
  NormalizedBoundingBox normalized_box; ///< normalized bounding box [0, 1]
  float conf{0.0F};                     ///< confidence score
  int class_id{-1};                     ///< class id
  int track_id{-1};                     ///< optional track id
  bool is_tracked{false};               ///< whether the detection is tracked
  Mask mask;                            ///< optional segmentation mask
};

/**
 * @brief Struct to represent a collection of detections.
 */
struct Detections {
  std::vector<Detection> vec_detections; ///< vector of detections
  float fps_detection{0.0F};             ///< frames per second of detection
};

} // namespace detectiondata
