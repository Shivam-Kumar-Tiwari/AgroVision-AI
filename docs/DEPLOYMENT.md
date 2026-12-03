# Deployment and operations

## Deployment status

The Windows Research Edition runs on loopback with all six evaluated QUICK and FULL Keras models in the private research workspace. The public source contains the frontend, API, tests, notebooks, and sanitized research analytics.

The [production site](https://agrovision-ai-jade.vercel.app/) runs on Vercel Hobby. The [GitHub repository](https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI) is public and connected to Vercel. The browser loads the approved FULL CNN from [v1.0.0](https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI/releases/tag/v1.0.0) and the approved QUICK CNN from [v1.1.0](https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI/releases/tag/v1.1.0). Each release carries the model, attribution and checksums. Inference runs in the browser.

[Hosting feasibility, measured footprints, and platform limits](CLOUD_FEASIBILITY.md)

## Browser architecture

```mermaid
flowchart LR
    A["Vite build and asset checks"] --> B["Static host"]
    B --> C["Browser loads React and research summaries"]
    B --> D["Download selected ONNX model on first use"]
    D --> E["Verify bytes and SHA-256"]
    F["User selects JPEG or PNG"] --> G["Decode locally and resize to 224 × 224 RGB"]
    E --> H["ONNX Runtime Web WASM inference"]
    G --> H
    H --> I["Top-three classes and measured forward time"]
```

The browser reads comparison and analytics from static QUICK and FULL research summaries, downloads the selected model on first use, and retains one active inference session. Image pixels stay on the visitor’s device. A single analysis runs at a time. Use HTTPS for any future hosted build. SHA-256 verification uses Web Crypto, which requires a secure context such as HTTPS or local loopback.

The hosted browser edition offers predictions from the optimized Custom CNN for QUICK and FULL. All six evaluated snapshots appear in the static research pages. On a single held-out 114-image panel covering 38 classes, both desktop Edge and mobile viewport emulation matched Keras on every top-1 and ordered top-three prediction for all six exports. [Parity and latency results](BROWSER_MODEL_VERIFICATION.md)

In a production Edge test, an uncached healthy apple prediction took 18.15 s from click to result, including the model and WebAssembly downloads, with 45.9 ms of model time. A subsequent potato early blight prediction took 125.6 ms from click to result, with 32.5 ms of model time. Both matched Keras. These measurements depend on the browser, device and connection. The 26.01 ms research figure uses the local Windows CPU protocol, including preprocessing.

## Build a private preview

Use Node.js 22.12 or later with npm. Keep the converted model, verification fixture, and model index in the private workspace. Vite copies the ignored `frontend/public/private-models/` directory to `frontend/dist/` for a browser build. Treat that generated folder as private.

`scripts/export_browser_models.py` verifies the original Keras SHA-256 and class order, validates the ONNX graph, and compares candidate outputs with Keras before saving a converted model. It requires the original color dataset and imported FULL snapshot. Use `--help` for the required paths.

From the source root, set the private export path and populate the asset index using the matching parity report.

```powershell
$export = 'C:\path\to\private-converted-models'
$name = 'full-63a0a0dd0ce760a2-custom_cnn'
$assetDir = 'frontend/public/private-models'
$report = Get-Content -LiteralPath "$export/$name.parity.json" -Raw | ConvertFrom-Json

New-Item -ItemType Directory -Path $assetDir -Force | Out-Null
Copy-Item -LiteralPath "$export/$name.onnx" -Destination $assetDir
@{
    'full-63a0a0dd0ce760a2/custom_cnn' = @{
        file = "/private-models/$name.onnx"
        bytes = $report.summary.onnx_bytes
        sha256 = $report.summary.onnx_sha256
        classes = $report.class_names
    }
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$assetDir/index.json" -Encoding ascii

npm.cmd --prefix frontend ci
node frontend/scripts/verify-browser-assets.mjs
npm.cmd --prefix frontend run build -- --mode browser
npm.cmd --prefix frontend run dev -- --mode browser
```

Use the loopback URL shown by Vite. In Leaf Detection, choose **FULL**, select **Optimized Custom CNN**, and analyze a held-out image whose Keras result you saved. Check the top-three classes and confidence scores before testing a second image.

## Environment and routing

| Setting | Role |
| --- | --- |
| `VITE_INFERENCE_MODE` | `frontend/.env.browser` enables the browser runtime for `--mode browser`. The standard build uses FastAPI. |
| `VITE_API_BASE_URL` | Keep unset for same-origin Windows API requests and the browser edition. A deliberately separate API would need an HTTPS base ending in `/api`. |
| `AGROVISION_API_PORT` | Changes the local Vite proxy target port. |
| `AGROVISION_ARTIFACTS_DIR` | Overrides the FastAPI directory for imported research artifacts. |
| `AGROVISION_RELEASE_CNN_SHA256` | Provisioned in Vercel Preview and Production. The build downloads the version-pinned GitHub release model and checks its byte length, SHA-256 and frozen class order. |
| `AGROVISION_RELEASE_QUICK_CNN_SHA256` | Pins the approved QUICK CNN asset. The build includes QUICK when this variable is configured alongside the required FULL pin. |

`vercel.json` uses the repository root, the Vite framework preset, `npm --prefix frontend ci`, the guarded build, and `frontend/dist` output. Explicit SPA rewrites support the application pages on refresh. Store credentials in the account or a secret store. Frontend `VITE_` values are public.

## Updates and rollback

```mermaid
flowchart LR
    A["Pull request"] --> B["Source CI"]
    B --> C["Approved preview with authorized model assets"]
    C --> D["Verify routes and real predictions"]
    D --> E["Promote to production"]
```

1. Use a pull request for changes and check CI and the Vercel preview before merging to `main`.
2. For model updates, verify rights, record the artifact and class map, run browser parity, publish a new versioned asset and update the pinned build configuration. Browser-delivered files are downloadable by visitors.
3. Check direct routes and refresh, desktop and mobile layouts, genuine predictions, invalid and oversized uploads, inactive models and network targets. Measure cold and warm page-to-prediction time separately from model time.
4. Roll back Vercel to an earlier verified deployment if a regression occurs. Roll back the Windows default with `python -m backend.app.import_bundle --select quick-57dd22e00b33561e` from the project virtual environment.

[Vercel Git deployments](https://vercel.com/docs/git) · [Project configuration](https://vercel.com/docs/project-configuration) · [Rollback](https://vercel.com/docs/deployments/rollback)

## Cost and troubleshooting

The public GitHub repository and Vercel Hobby site use free hosting. The project uses no paid compute, storage add-on, inference service or domain. Serving ONNX and WebAssembly files consumes Hobby transfer quota. Inference uses each visitor’s CPU and memory. [Vercel Hobby](https://vercel.com/docs/plans/hobby)

| Symptom | Recovery |
| --- | --- |
| Browser build requires authorized assets | Restore the matching `index.json` and FULL CNN `.onnx` file from the private, validated export. Run the guard again. |
| Browser reports a checksum mismatch | Compare byte length and SHA-256 with the parity report. Restore the validated candidate. |
| Model displays unavailable | Check the experiment and exact model ID in the asset index. Static research data remain usable. |
| Browser rejects the image | Use an opaque JPEG or PNG within 10 MiB, 12 megapixels, and 8,192 pixels on either side. Verify WebAssembly and image decoding support. |
| A hosted nested route fails after refresh | Check which Vercel configuration and output directory the deployment used. |
| Windows launcher cannot find Python | Install supported 64-bit Python and double-click the launcher. It checks the interpreter, saves an invalid environment in the cache, and installs pinned dependencies. |
