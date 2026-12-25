# Accuracy Validation Report

| Asset | Implementation | Torch (ms) | ONNX (ms) | Speedup | Avg IOU | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| coco_1 | Python ONNX | 1145.08 | 285.45 | 4.0x | 0.9973 | ✅ PASS |
| | C++ ONNX | 1145.08 | 230.45 | 5.0x | 0.9973 | ✅ PASS |
| | | | | | | |