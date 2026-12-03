import catalog from '../../../data/diseases.json'
import type { Dataset, Experiments, LeafClass, Metrics, Model, Prediction } from '../api'
import { IMAGE_SIZE, leafPixels } from './image'

type Research = { dataset: Dataset; metrics: Metrics[]; models: Model[] }
type ModelAsset = { file: string; sha256: string; bytes: number; classes: string[] }
type ModelIndex = Record<string, ModelAsset>
const diseases = new Map<string, LeafClass>((catalog as LeafClass[]).map((disease) => [disease.class_id, disease]))

const documents = new Map<string, Promise<unknown>>()
function documentData<T>(file: string): Promise<T> {
  if (!documents.has(file)) {
    documents.set(file, fetch(file, { signal: AbortSignal.timeout(30_000) }).then((response) => {
      if (!response.ok) throw new Error('The browser edition could not load its research data.')
      return response.json()
    }).catch((error: unknown) => {
      documents.delete(file)
      throw error
    }))
  }
  return documents.get(file) as Promise<T>
}

let activeSession: { key: string; session: import('onnxruntime-web').InferenceSession } | undefined
let predicting = false

async function predict(experiment: string, data: FormData, research: Research, assets: ModelIndex): Promise<Prediction> {
  if (predicting) throw new Error('Wait for the current analysis to finish.')
  const id = String(data.get('model_id') ?? '')
  const file = data.get('file')
  const key = `${experiment}/${id}`
  const asset = assets[key]
  const model = research.models.find((entry) => entry.id === id)
  if (!asset || !model) throw new Error('This model has no browser inference asset.')
  if (!(file instanceof File)) throw new Error('Choose a leaf image before starting the analysis.')
  predicting = true
  try {
    const pixels = await leafPixels(file)
    const ort = await import('onnxruntime-web/wasm')
    ort.env.wasm.numThreads = 1
    if (activeSession?.key !== key) {
      if (activeSession) await activeSession.session.release()
      activeSession = undefined
      const response = await fetch(asset.file, { signal: AbortSignal.timeout(90_000) })
      if (!response.ok) throw new Error('The browser model could not be downloaded. Try again.')
      const bytes = await response.arrayBuffer()
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
      const sha256 = Array.from(digest, (part) => part.toString(16).padStart(2, '0')).join('')
      if (bytes.byteLength !== asset.bytes || sha256 !== asset.sha256) {
        throw new Error('The browser model failed its checksum verification.')
      }
      activeSession = { key, session: await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }) }
    }
    const session = activeSession.session
    const started = performance.now()
    const output = await session.run({
      [session.inputNames[0]]: new ort.Tensor('float32', pixels, [1, IMAGE_SIZE, IMAGE_SIZE, 3]),
    })
    const inference_ms = performance.now() - started
    const scores = output[session.outputNames[0]].data
    if (!(scores instanceof Float32Array) || scores.length !== 38 || new Set(asset.classes).size !== 38
        || !asset.classes.every((name) => diseases.has(name))
        || scores.some((score) => !Number.isFinite(score) || score < 0 || score > 1)
        || Math.abs(scores.reduce((sum, score) => sum + score, 0) - 1) > 0.0001) {
      throw new Error('The model returned an invalid prediction.')
    }
    const top_predictions = asset.classes.map((class_id, index) => {
      const record = diseases.get(class_id)!
      return { class_id, species: record.species, disease: record.disease, status: record.status, confidence: scores[index] }
    }).sort((a, b) => b.confidence - a.confidence).slice(0, 3)
    return {
      experiment_id: experiment, model_id: id, model_name: model.name, inference_ms,
      prediction: top_predictions[0], top_predictions,
      warning: top_predictions[0].confidence < 0.55 ? 'Low confidence. Try a clearer image or seek an independent assessment.' : null,
    }
  } finally {
    predicting = false
  }
}

export async function browserRequest(path: string, init?: RequestInit) {
  const url = new URL(path, location.origin)
  if (url.pathname === '/diseases') return catalog
  const inventory = await documentData<Experiments>('/research/index.json')
  const assets = await documentData<ModelIndex>('/private-models/index.json').catch(() => ({}))
  const experiments = inventory.experiments.map((entry) => ({
    ...entry, installed_models: Object.keys(assets).filter((key) => key.startsWith(`${entry.id}/`)).length,
  }))
  if (url.pathname === '/experiments') return { ...inventory, experiments }
  const predictionForm = url.pathname === '/predict' && init?.body instanceof FormData ? init.body : undefined
  const submitted = predictionForm?.get('experiment_id')
  const query = url.searchParams.get('experiment_id')
  if (submitted !== null && submitted !== undefined && (typeof submitted !== 'string' || (query && submitted !== query))) {
    throw new Error('The prediction specifies an invalid experiment.')
  }
  const experiment = submitted ?? query ?? inventory.default_id
  if (!experiment || !experiments.some((entry) => entry.id === experiment)) throw new Error('This experiment is unavailable.')
  const research = await documentData<Research>(`/research/${experiment}.json`)
  switch (url.pathname) {
    case '/dataset':
      return research.dataset
    case '/metrics':
      return research.metrics
    case '/models':
      return research.models.map((model) => {
        if (Object.hasOwn(assets, `${experiment}/${model.id}`)) return { ...model, status: 'installed' }
        const reason = model.id === 'custom_cnn'
          ? 'This deployment is missing the browser model file.'
          : model.id === 'resnet50'
            ? 'Pretrained weight rights are unresolved. The browser download is also about 94 MB.'
            : 'Pretrained weight rights for public online use and redistribution are unresolved.'
        return { ...model, status: 'missing', message: reason }
      })
    case '/predict':
      if (predictionForm) return predict(experiment, predictionForm, research, assets)
      break
  }
  throw new Error('The browser edition does not support this request.')
}
