# DetectionData

Shared, lightweight C++ and Python detection data structures (bounding boxes,
normalized bounding boxes, confidence, class ID, optional tracking metadata,
and optional binary/uint8 segmentation mask).

The core C++ header (`cpp/include/detection.h`) is OpenCV-free. Projects using
OpenCV can include `cpp/include/detection_cv.hpp` for zero-copy `cv::Mat` mask
views and conversion helpers.
