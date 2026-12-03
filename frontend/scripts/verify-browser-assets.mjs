import { createHash } from 'node:crypto'
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'

const publicRoot = new URL('../public/', import.meta.url)
const modelDirectory = new URL('private-models/', publicRoot)
const indexUrl = new URL('index.json', modelDirectory)
const cnnKey = 'full-63a0a0dd0ce760a2/custom_cnn'
const releases = {
  [cnnKey]: {
    tag: 'v1.0.0', file: 'full-63a0a0dd0ce760a2-custom_cnn.onnx', bytes: 4_846_977,
    sha256: process.env.AGROVISION_RELEASE_CNN_SHA256,
  },
  'quick-57dd22e00b33561e/custom_cnn': {
    tag: 'v1.1.0', file: 'quick-57dd22e00b33561e-custom_cnn.onnx', bytes: 4_847_485,
    sha256: process.env.AGROVISION_RELEASE_QUICK_CNN_SHA256,
  },
}
const classes = JSON.parse(await readFile(new URL('research/class-map.json', publicRoot), 'utf8'))
if (classes.length !== 38 || new Set(classes).size !== 38) throw new Error('Invalid frozen class map.')

// Automatic deploys can fetch an authorized release asset at build time.
// Local preview still reads a manifest from the ignored model directory.
if (Object.values(releases).some((release) => release.sha256)) {
  if (!releases[cnnKey].sha256) throw new Error('An automated build must pin the working FULL CNN.')
  const downloaded = {}
  await mkdir(modelDirectory, { recursive: true })
  for (const [key, release] of Object.entries(releases)) {
    if (!release.sha256) continue
    if (!/^[a-f0-9]{64}$/.test(release.sha256)) throw new Error(`Invalid SHA-256 pin for ${key}.`)
    const origin = 'https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI/releases/download/'
    const response = await fetch(new URL(`${release.tag}/${release.file}`, origin), { signal: AbortSignal.timeout(60_000) })
    if (!response.ok) throw new Error(`The approved asset for ${key} is unavailable (HTTP ${response.status}).`)
    const bytes = Buffer.from(await response.arrayBuffer())
    if (bytes.length !== release.bytes || createHash('sha256').update(bytes).digest('hex') !== release.sha256) {
      throw new Error(`The downloaded ${key} does not match the pinned release.`)
    }
    await writeFile(new URL(release.file, modelDirectory), bytes)
    downloaded[key] = { file: '/private-models/' + release.file, sha256: release.sha256, bytes: release.bytes, classes }
  }
  const pending = new URL('index.pending', modelDirectory)
  await writeFile(pending, JSON.stringify(downloaded))
  await rename(pending, indexUrl)
}
const assets = JSON.parse(await readFile(indexUrl, 'utf8').catch(() => {
  throw new Error('The browser build requires authorized model files. See docs/DEPLOYMENT.md.')
}))
if (!assets[cnnKey]) {
  throw new Error('The FULL Custom CNN must be available before deployment.')
}
for (const [key, asset] of Object.entries(assets)) {
  const release = releases[key]
  if (!release || asset.file !== '/private-models/' + release.file || asset.bytes !== release.bytes
      || JSON.stringify(asset.classes) !== JSON.stringify(classes)) {
    throw new Error(`Browser asset is outside the approved model set or has the wrong class map: ${key}.`)
  }
  const bytes = await readFile(new URL(asset.file.slice(1), publicRoot))
  if (bytes.length !== asset.bytes || createHash('sha256').update(bytes).digest('hex') !== asset.sha256) {
    throw new Error(`Invalid browser model checksum for ${asset.file}.`)
  }
}
