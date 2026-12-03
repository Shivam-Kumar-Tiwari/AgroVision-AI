# Security and privacy

## Reporting a vulnerability

Use the repository’s private vulnerability reporting form in the **Security** tab when available. Include the affected version, relevant request metadata without image contents, observed impact, and minimal reproduction steps. If private reporting is unavailable, ask the maintainer for a private channel. Keep sensitive details out of public issues.

## Image handling

The Windows edition binds to the loopback interface. An uploaded image is passed to the local API, validated as JPEG or PNG by Pillow, orientation-corrected, and resized to 224 × 224 RGB. The app limits image payloads to 10 MiB and decoded images to 20 megapixels. The application keeps no permanent image archive. Online deployments publish their own image-handling details and upload limits.

Import bundles from known sources and check the release SHA-256 before running the importer. The importer validates file paths, hashes, experiment metadata, class ordering, and model outputs before selecting a snapshot.

## Deployment

Keep installation tokens and hosting credentials in the official account or CI secret store. Values prefixed with `VITE_` are public build configuration. Use HTTPS for an online edition and expose only the application operations it requires.
