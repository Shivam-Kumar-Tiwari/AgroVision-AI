# Cloud deployment feasibility

The Windows Research Edition uses the original TensorFlow and Keras graphs. For a zero-cost Vercel deployment, a browser-side ONNX candidate can keep image processing on the visitor’s device and avoid a hosted inference process. The application should advertise an online model only after end-to-end browser parity and deployment checks pass.

## Hosting limits checked on December 3, 2026

| Option | Verified limits | Effect on AgroVision AI |
| --- | --- | --- |
| Vercel Hobby standard Python function | 500 MB uncompressed Python bundle, 2 GB RAM and 1 vCPU, 4.5 MB HTTP request or response, up to 300 seconds for a Fluid Compute invocation | The Linux TensorFlow CPU runtime exceeds the bundle limit before models and supporting packages are added. |
| Vercel Large Functions | 5 GB on Fluid Compute. Public beta with automatic enrollment for new projects and an opt-in for existing ones | The original TensorFlow runtime can fit by size. Account eligibility and user approval are needed to rely on the beta. Runtime memory and cold starts require a production check. |
| Vercel Services | Private beta with access granted by request | The deployment should work without this feature. |
| Render free web service | 512 MB RAM, 0.1 CPU and suspension after 15 minutes idle. Render reports roughly a minute for restart | The observed TensorFlow process exceeded 512 MB during multi-model use on Windows. That measurement does not establish Linux memory usage, but the free plan offers little headroom for this research edition. |
| Hugging Face Spaces | CPU Basic lists 2 vCPUs, 16 GB RAM and 50 GB nonpersistent disk. The provider now documents a paid-plan requirement for creating a Docker or Gradio compute Space | New compute hosting is outside the requested budget. |
| Vercel static Vite site and browser inference | Browser bandwidth, device memory, and WASM support determine which models work well. Hobby includes 100 GB of fast data transfer and the CLI has a 100 MB source-upload limit | Serve validated models only when selected. Size and transfer matter for the transfer models, especially ResNet50. A checksum-pinned private preview may use validated assets without publishing weights to an open repository. |

References: [Vercel Functions limits](https://vercel.com/docs/functions/limitations), [Large Functions announcement](https://vercel.com/changelog/vercel-functions-can-now-be-up-to-5-gb-in-package-size), [Services eligibility](https://vercel.com/docs/services), [Vercel Hobby](https://vercel.com/docs/plans/hobby), [Vercel platform limits](https://vercel.com/docs/limits), [Render compute plans](https://render.com/docs/compute-plans), [Render free service behaviour](https://render.com/docs/free), [Spaces hardware and plan eligibility](https://huggingface.co/docs/hub/spaces-overview), [ONNX Runtime Web production assets](https://onnxruntime.ai/docs/tutorials/web/deploy.html).

## Measured footprint

- The Windows project had 1.65 GB of installed Python packages, including testing utilities, with 1.37 GB under the TensorFlow package. The Linux x86-64 TensorFlow CPU 2.20.0 wheel for CPython 3.11 was 258.88 MB compressed and 1.168 GB uncompressed. Its largest required shared library alone was 720.03 MB. These numbers come from installed files and the Linux wheel’s ZIP central directory. Vercel’s Python runtime supports 3.12 through 3.14. A TensorFlow 2.20.0 deployment would need to pin 3.12 or 3.13 because that release lacks a 3.14 wheel. [TensorFlow CPU wheels](https://pypi.org/project/tensorflow-cpu/2.20.0/) · [Vercel Python versions](https://vercel.com/changelog/python-3-13-and-3-14-are-now-available)
- The FULL artifact snapshot was 137.66 MB and QUICK was 114.90 MB, including research artifacts and samples. Model archives alone are about 4.99 MB for the scratch CNN, 9.83 MB for MobileNetV2, and 95.34 MB for ResNet50 for either experiment. These are decimal units.
- In a separate local Windows probe, loading TensorFlow took 4.97 seconds. Model deserialization took 0.30 seconds for the FULL CNN, 0.73 seconds for MobileNetV2, and 0.99 seconds for ResNet50. The existing two-model cache and a pair of simultaneous predictions reached a peak working set of 770.1 MB and 1,436 MB of private committed memory after exercising all three FULL architectures. The probe describes one local process and one held-out image. Vercel startup, production concurrency and web latency require separate measurements.

## Parity and deployment gates

Each native ONNX candidate matched the original Keras top-1 and ordered top-3 on 114 frozen test images, with three distinct groups per class. The fixture compares runtimes and remains separate from published held-out benchmark scores.

| Candidate | File size | Largest probability difference |
| --- | ---: | ---: |
| FULL Custom CNN | 4.85 MB | 7.15e-7 |
| FULL MobileNetV2 | 9.10 MB | 7.99e-6 |
| FULL ResNet50 | 94.37 MB | 1.25e-6 |
| QUICK Custom CNN | 4.85 MB | 8.34e-7 |
| QUICK MobileNetV2 | 9.10 MB | 5.07e-6 |
| QUICK ResNet50 | 94.27 MB | 1.67e-6 |

The six graphs total 216.54 MB. The ONNX Runtime Web 1.32 standard WASM and module take about 14.87 MB before compression. The runtime and FULL CNN together would take about 15.8 seconds to transfer at 10 Mb/s without compression or caching. This transfer estimate excludes browser initialization and device compute.

An independent Edge 158 WebAssembly run decoded all 114 original images with the staged frontend, then passed their RGB tensors to the FULL ONNX CNN. It agreed on 114 top-1 and 112 ordered top-3 predictions. Both engines classified 112 images correctly. The mean absolute probability difference was 0.0000100 and the largest was 0.00436. JPEG decoding and resizing occur in the browser for this check.

The same local headless browser run measured 80.2 ms median and 109.3 ms p95 for the warm forward call, and 89.6 ms median and 122.5 ms p95 for warm decoding and inference combined. The first WASM session took approximately 582 ms to initialize on localhost, with model transfer from the local harness measured separately. These measurements describe the test computer and do not establish deployment latency. The browser returned errors for corrupt data and a file exceeding the 10 MB limit.

Model files, model fixtures containing dataset paths, and original dataset images stay private until redistribution rights and publication are approved.
