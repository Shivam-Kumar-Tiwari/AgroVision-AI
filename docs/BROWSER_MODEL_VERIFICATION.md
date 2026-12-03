# Browser verification for the six evaluated models

Each row uses the same 114 images, three distinct leaf groups per class across all 38 classes. Every selected image has the same path, RGB checksum, class and test membership in both experiments. This class-balanced panel checks conversion agreement. See the research tables for the original full-test accuracy and F1 scores.

All six native ONNX exports matched Keras on 114 of 114 top predictions and ordered top-three results. Native maximum absolute score differences ranged from 8.34e-7 to 5.07e-6. Desktop Edge and a mobile viewport with touch emulation ran on the same Windows host. The page used the application’s EXIF-aware RGB decoder, fixed-point Pillow bilinear resize, and single-thread ONNX Runtime Web WASM. Opaque PNG and EXIF-rotated JPEG fixtures matched the resized Pillow RGB bytes exactly.

| Experiment | Model | ONNX (MB) | Browser/Keras top-1 and ordered top-three agreement | Panel accuracy, both runtimes | Max absolute score delta | Desktop cold / warm p50 (ms) | Emulated mobile cold / warm p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QUICK | Custom CNN | 4.85 | 114/114 each | 104/114 (91.23%) | 9.5e-07 | 450 / 33.9 | 435 / 35.0 |
| QUICK | MobileNetV2 | 9.10 | 114/114 each | 103/114 (90.35%) | 4.9e-06 | 322 / 27.6 | 349 / 27.0 |
| QUICK | ResNet50 | 94.27 | 114/114 each | 104/114 (91.23%) | 2e-06 | 756 / 195.1 | 855 / 192.7 |
| FULL | Custom CNN | 4.85 | 114/114 each | 111/114 (97.37%) | 1.4e-06 | 293 / 34.3 | 278 / 35.0 |
| FULL | MobileNetV2 | 9.10 | 114/114 each | 110/114 (96.49%) | 4.6e-06 | 315 / 27.4 | 323 / 27.4 |
| FULL | ResNet50 | 94.37 | 114/114 each | 108/114 (94.74%) | 1.6e-06 | 862 / 196.8 | 784 / 196.2 |

Cold timings include a loopback model fetch, SHA-256, WebAssembly session initialization and the first decode and inference. Warm timings are the median decode and inference across the remaining 113 images. Internet download times and physical-phone memory usage vary. The approximately 94 MB ResNet50 files completed local browser tests and still warrant separate mobile-device testing before deployment.

All six models remain available for local research. The authorized browser deployment uses the two scratch CNNs. See [publication and online-use rights](ONLINE_MODEL_RIGHTS.md) for the transfer checkpoints.
