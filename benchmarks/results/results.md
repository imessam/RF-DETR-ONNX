# RF-DETR ONNX Benchmark Results

**Generated:** 2026-03-03 14:32:33

## System Information

| Component | Details |
| :--- | :--- |
| **CPU** | Intel Xeon Processor (Icelake) |
| **CPU Cores / Threads** | 32 cores / 32 threads |
| **RAM** | 125.7 GB |
| **GPU** | NVIDIA A16-16Q (16.0 GB VRAM, driver 550.127.05) |

---

## Summary

- **Total benchmarks:** 12
- **Python benchmarks:** 6
- **C++ benchmarks:** 6
- **CPU benchmarks:** 6
- **GPU benchmarks:** 6

- **Iterations per benchmark:** 100

## Model: rf-detr-nano.sim

### Images

| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python | CPU | 2.56 | 97.62 | 0.38 | 100.85 | 9.92 |
| Python | GPU | 2.63 | 15.97 | 0.31 | 18.92 | 52.85 |
| C++ | CPU | **0.90** | 63.74 | 0.05 | 64.67 | 15.46 |
| C++ | GPU | 0.94 | **15.62** | **0.05** | **16.62** | **60.18** 🚀 |

---

## Model: rf-detr-nano.sim_fp16

### Images

| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python | CPU | 2.61 | 125.28 | 1.40 | 131.10 | 7.63 |
| Python | GPU | 2.53 | 16.22 | 1.12 | 19.90 | 50.25 |
| C++ | CPU | 0.91 | 207.67 | 0.06 | 208.67 | 4.79 |
| C++ | GPU | **0.90** | **12.37** | **0.05** | **13.35** | **74.91** 🚀 |

---

## Model: rf-detr-nano.sim_keep_io_types_fp16

### Images

| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python | CPU | 2.64 | 118.49 | 0.54 | 122.16 | 8.19 |
| Python | GPU | 2.54 | 18.93 | 0.41 | 21.86 | 45.75 |
| C++ | CPU | 0.89 | 168.57 | 0.05 | 169.56 | 5.90 |
| C++ | GPU | **0.87** | **12.31** | **0.05** | **13.23** | **75.58** 🚀 |

---

*Note: Best performance values are **highlighted in bold**. For timing metrics (ms), lower is better. For FPS, higher is better.*
