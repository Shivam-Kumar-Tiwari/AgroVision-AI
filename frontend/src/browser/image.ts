export const IMAGE_SIZE = 224
// Match Pillow's fixed-point coefficients and rounding for 8-bit RGB resampling.
const coefficientScale = 2 ** 22
const halfScale = coefficientScale / 2

// Inspect encoded dimensions before allocating a decoded bitmap.
function dimensions(bytes: Uint8Array): [number, number] {
  const view = new DataView(bytes.buffer)
  if (bytes.length >= 29 && view.getUint32(0) === 0x89504e47 && view.getUint32(4) === 0x0d0a1a0a
      && view.getUint32(8) === 13 && view.getUint32(12) === 0x49484452) {
    return [view.getUint32(16), view.getUint32(20)]
  }
  if (bytes.length >= 4 && view.getUint16(0) === 0xffd8) {
    for (let offset = 2; offset < bytes.length - 3;) {
      if (bytes[offset++] !== 0xff) break
      while (bytes[offset] === 0xff) offset++
      const marker = bytes[offset++]
      if (marker === 0xda || marker === 0xd9 || offset + 2 > bytes.length) break
      const length = view.getUint16(offset)
      if (length < 2 || offset + length > bytes.length) break
      if (length >= 8 && [0xc0, 0xc1, 0xc2].includes(marker)) {
        return [view.getUint16(offset + 5), view.getUint16(offset + 3)]
      }
      offset += length
    }
  }
  throw new Error('Choose a valid JPG or PNG image.')
}

function bilinearWeights(size: number, output: number) {
  const scale = size / IMAGE_SIZE
  const radius = Math.max(1, scale)
  const inverseRadius = 1 / radius
  const center = (output + 0.5) * scale
  const first = Math.max(0, Math.floor(center - radius + 0.5))
  const limit = Math.min(size, Math.floor(center + radius + 0.5))
  const weights = Array.from({ length: limit - first }, (_, i) =>
    Math.max(0, 1 - Math.abs((first + i - center + 0.5) * inverseRadius)))
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  return { first, weights: weights.map((weight) => Math.round(weight / total * coefficientScale)) }
}

function resize(rgb: Uint8ClampedArray, width: number, height: number) {
  const horizontal = new Uint8Array(height * IMAGE_SIZE * 3)
  for (let x = 0; x < IMAGE_SIZE; x++) {
    const { first, weights } = bilinearWeights(width, x)
    for (let y = 0; y < height; y++) {
      for (let channel = 0; channel < 3; channel++) {
        let sum = halfScale
        for (let i = 0; i < weights.length; i++) {
          sum += rgb[(y * width + first + i) * 4 + channel] * weights[i]
        }
        horizontal[(y * IMAGE_SIZE + x) * 3 + channel] = Math.floor(sum / coefficientScale)
      }
    }
  }
  const pixels = new Float32Array(IMAGE_SIZE * IMAGE_SIZE * 3)
  const rowSize = IMAGE_SIZE * 3
  for (let y = 0; y < IMAGE_SIZE; y++) {
    const { first, weights } = bilinearWeights(height, y)
    for (let x = 0; x < rowSize; x++) {
      let sum = halfScale
      for (let i = 0; i < weights.length; i++) sum += horizontal[(first + i) * rowSize + x] * weights[i]
      pixels[y * rowSize + x] = Math.floor(sum / coefficientScale)
    }
  }
  return pixels
}

export async function leafPixels(file: Blob) {
  if (file.size > 10 * 1024 * 1024) throw new Error('Maximum file size is 10 MB.')
  const [width, height] = dimensions(new Uint8Array(await file.arrayBuffer()))
  if (!width || !height || width > 8192 || height > 8192 || width * height > 12_000_000) {
    throw new Error('The browser edition accepts images up to 12 megapixels and 8,192 pixels on each side.')
  }
  const image = await createImageBitmap(file, {
    imageOrientation: 'from-image', premultiplyAlpha: 'none', colorSpaceConversion: 'none',
  }).catch(() => { throw new Error('The image could not be decoded.') })
  try {
    const canvas = document.createElement('canvas')
    canvas.width = image.width
    canvas.height = image.height
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) throw new Error('This device cannot decode images for browser inference.')
    context.drawImage(image, 0, 0)
    const { data } = context.getImageData(0, 0, image.width, image.height)
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] !== 255) throw new Error('Choose an opaque leaf image. Transparent PNG files are not supported in the browser edition.')
    }
    return resize(data, image.width, image.height)
  } finally {
    image.close()
  }
}
