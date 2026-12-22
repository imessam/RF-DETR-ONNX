#pragma once

#include <vector>

namespace detectiondata {

/**
 * @brief Struct to represent a bounding box.
 *
 * A bounding box is represented by its left x coordinate, top y coordinate,
 * width and height.
 */
struct BoundingBox {
  int x_left{0}; ///< left x coordinate
  int y_top{0};  ///< top y coordinate
  int width{0};  ///< width of box
  int height{0}; ///< height of box

  /**
   * @brief Constructor with default values.
   */
  BoundingBox() = default;

  /**
   * @brief Constructor with specified values.
   *
   * @param x_left_ left x coordinate
   * @param y_top_ top y coordinate
   * @param width_ width of box
   * @param height_ height of box
   */
  BoundingBox(int x_left_, int y_top_, int width_, int height_) //
      : x_left(x_left_), y_top(y_top_), width(width_), height(height_) {}
};

/**
 * @brief Struct to represent a normalized bounding box.
 *
 * A normalized bounding box is represented by its left x coordinate, top y
 * coordinate, width and height. All coordinates are normalized to be between 0
 * and 1.
 */
struct NormalizedBoundingBox {
  float x_left{0.0F}; ///< left x coordinate (normalized)
  float y_top{0.0F};  ///< top y coordinate (normalized)
  float width{0.0F};  ///< width of box (normalized)
  float height{0.0F}; ///< height of box (normalized)

  /**
   * @brief Constructor with default values.
   */
  NormalizedBoundingBox() = default;

  /**
   * @brief Constructor with specified values.
   *
   * @param x_left_ left x coordinate (normalized)
   * @param y_top_ top y coordinate (normalized)
   * @param width_ width of box (normalized)
   * @param height_ height of box (normalized)
   */
  NormalizedBoundingBox(float x_left_, float y_top_, float width_,
                        float height_)
      : x_left(x_left_), y_top(y_top_), width(width_), height(height_) {}
};

/**
 * @brief Struct to represent a detection.
 *
 * A detection is represented by its bounding box, normalized bounding box,
 * confidence, class id, track id and whether it is tracked or not.
 */
struct Detection {
  BoundingBox box;                      ///< bounding box
  NormalizedBoundingBox normalized_box; ///< normalized bounding box
  float conf{};                         ///< confidence
  int class_id{};                       ///< class id
  int track_id{-1};                     ///< track id
  bool is_tracked{false};               ///< whether it is tracked or not
};

/**
 * @brief Struct to represent a collection of detections.
 *
 * A collection of detections is represented by a vector of detections
 * and the frames per second of detection.
 */
struct Detections {
  std::vector<Detection> vec_detections; ///< a vector of detections
  float fps_detection;                   ///< the frames per second of detection
};

} // namespace detectiondata