import { createHash } from 'node:crypto'
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'

const publicRoot = new URL('../public/', import.meta.url)
const modelDirectory = new URL('private-models/', publicRoot)
const indexUrl = new URL('index.json', modelDirectory)
const cnnKey = 'full-63a0a0dd0ce760a2/custom_cnn'
const filename = 'full-63a0a0dd0ce760a2-custom_cnn.onnx'

// Automatic deploys can fetch an authorized release asset at build time.
// Local preview still reads a manifest from the ignored model directory.
if (process.env.AGROVISION_RELEASE_CNN_SHA256) {
  const expectedHash = process.env.AGROVISION_RELEASE_CNN_SHA256
  if (!/^[a-f0-9]{64}$/.test(expectedHash)) throw new Error('Expected a lowercase SHA-256 for the v1.0.0 model asset.')
  const release = 'https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI/releases/download/v1.0.0/'
  const response = await fetch(new URL(filename, release), { signal: AbortSignal.timeout(60_000) })
  if (!response.ok) throw new Error(`The approved FULL CNN asset is unavailable (HTTP ${response.status}).`)
  const bytes = Buffer.from(await response.arrayBuffer())
  if (bytes.length !== 4_846_977 || createHash('sha256').update(bytes).digest('hex') !== expectedHash) {
    throw new Error('The downloaded FULL CNN does not match the pinned release.')
  }
  const classes = JSON.parse(await readFile(new URL('research/class-map.json', publicRoot), 'utf8'))
  await mkdir(modelDirectory, { recursive: true })
  await writeFile(new URL(filename, modelDirectory), bytes)
  const pending = new URL('index.pending', modelDirectory)
  await writeFile(pending, JSON.stringify({
    [cnnKey]: { file: '/private-models/' + filename, sha256: expectedHash, bytes: bytes.length, classes },
  }))
  await rename(pending, indexUrl)
}
const assets = JSON.parse(await readFile(indexUrl, 'utf8').catch(() => {
  throw new Error('The browser build requires authorized model files. See docs/DEPLOYMENT.md.')
}))
if (!assets[cnnKey]) {
  throw new Error('The FULL Custom CNN must be available before deployment.')
}
for (const asset of Object.values(assets)) {
  if (!/^\/private-models\/[a-z0-9_-]+\.onnx$/.test(asset.file)) throw new Error('Invalid browser model filename.')
  const bytes = await readFile(new URL(asset.file.slice(1), publicRoot))
  if (bytes.length !== asset.bytes || createHash('sha256').update(bytes).digest('hex') !== asset.sha256) {
    throw new Error(`Invalid browser model checksum for ${asset.file}.`)
  }
}
