# Deployment and operations

## Deployment status

The Windows Research Edition runs on loopback with all six evaluated QUICK and FULL Keras models in the private research workspace. The public source contains the frontend, API, tests, notebooks, and sanitized research analytics.

The Vercel browser edition is configured for local preview while model redistribution rights are reviewed. The public production URL, API URL, and online latency are pending. The deployment build requires the authorized FULL Custom CNN asset before it produces a site.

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

The local preview prioritizes the optimized FULL Custom CNN. Other models display as unavailable until the preview has their approved and tested assets. Native ONNX parity was checked on 114 frozen FULL test images across 38 classes. The 26.01 ms in the research UI is the median measured Windows CPU time with image preparation. Browser forward time measures the ONNX session run. Transfer, preprocessing, initialization, and full request-to-result time need separate measurements.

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

`vercel.json` uses the repository root, the Vite framework preset, `npm --prefix frontend ci`, the guarded build, and `frontend/dist` output. Explicit SPA rewrites support the application pages on refresh. Store credentials in the account or a secret store. Frontend `VITE_` values are public.

## Future publication, updates, and rollback

```mermaid
flowchart LR
    A["Pull request"] --> B["Source CI"]
    B --> C["Approved preview with authorized model assets"]
    C --> D["Verify routes and real predictions"]
    D --> E["Promote to production"]
```

1. Confirm rights to redistribute the intended converted models. Browser-delivered files are downloadable by visitors. Confirm the current personal Vercel Hobby terms cover the project.
2. Provision the approved assets outside Git history, with pinned SHA-256 values and class order. A stock public checkout lacks weights and the deployment guard rejects that build. Repeat local browser parity after any model update.
3. Create a preview over HTTPS. Check each route and refresh, desktop and mobile sizes, healthy and diseased predictions, invalid and oversized images, unavailable-model handling, network targets, and browser errors. Turn off the local Windows API during the hosted check.
4. Measure model transfer, cold and warm end-to-end prediction, and forward-only time on recorded devices. Add the verified GitHub release, Vercel URL, and deployed model list to the README after the checks pass.
5. Use pull requests for updates, run CI, and promote a verified preview. Roll back Vercel to an earlier verified deployment if a regression occurs. Roll back the Windows default with `python -m backend.app.import_bundle --select quick-57dd22e00b33561e` from the project virtual environment.

[Vercel Git deployments](https://vercel.com/docs/git) · [Project configuration](https://vercel.com/docs/project-configuration) · [Rollback](https://vercel.com/docs/deployments/rollback)

## Cost and troubleshooting

The local preview uses existing device resources and incurs **$0 hosting cost**. The contemplated static Vercel edition targets **$0** within eligible Hobby usage. Serving ONNX and WebAssembly files consumes static transfer quota. Inference uses each visitor’s CPU and memory. [Vercel Hobby](https://vercel.com/docs/plans/hobby)

| Symptom | Recovery |
| --- | --- |
| Browser build requires authorized assets | Restore the matching `index.json` and FULL CNN `.onnx` file from the private, validated export. Run the guard again. |
| Browser reports a checksum mismatch | Compare byte length and SHA-256 with the parity report. Restore the validated candidate. |
| Model displays unavailable | Check the experiment and exact model ID in the asset index. Static research data remain usable. |
| Browser rejects the image | Use an opaque JPEG or PNG within 10 MiB, 12 megapixels, and 8,192 pixels on either side. Verify WebAssembly and image decoding support. |
| A hosted nested route fails after refresh | Check which Vercel configuration and output directory the deployment used. |
| Windows launcher cannot find Python | Install supported 64-bit Python and double-click the launcher. It checks the interpreter, saves an invalid environment in the cache, and installs pinned dependencies. |
