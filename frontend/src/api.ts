import { useEffect, useState } from 'react'

export type Health = { status: 'ok'; installed_models: number; experiment_id: string | null }
export type Experiment = { id: string; mode: string; installed_models: number }
export type Experiments = { default_id: string | null; experiments: Experiment[] }
export type Model = {
  id: string; name: string; status: 'missing' | 'installed' | 'ready' | 'error'
  class_count: number; experiment_id: string | null; message?: string
}
export type LeafClass = {
  class_id: string; species: string; disease: string; status: 'healthy' | 'diseased'
}
export type Disease = LeafClass & { description: string; symptoms: string; prevention: string; source: string }
export type Prediction = {
  model_id: string; model_name: string; experiment_id: string; inference_ms: number; warning: string | null
  prediction: LeafClass & { confidence: number }
  top_predictions: (LeafClass & { confidence: number })[]
}
export type Sample = { filename: string; class_id: string; source: string }
export type Distribution = {
  class_id: string; raw: number; valid_distinct: number; train: number; validation: number; test: number
}
export type Dataset = {
  benchmark: { images: number; species: number; classes: number }
  experiment: null | {
    experiment_id: string; mode: string; selected_images: number; valid_images: number; raw_images: number
    invalid_images: number; exact_duplicates_removed: number; conflicting_group_images_removed: number
    class_count: number; species_count: number; split_counts: Record<string, number>; split_sha256: string
    provenance: { provider: string; identifier: string; source_version: string | null }
    selected_images_with_source_leaf_id: number; grouping_limit: string
    test_subsets?: { shared_test: number; independent_test: number }
    independent_test_groups?: number
  }
  distribution: Distribution[]; samples: Sample[]
}
type ReportRow = { precision: number; recall: number; 'f1-score': number; support: number }
type Interval = { lower: number; upper: number; groups: number }
export type Scores = {
  status: string; test_samples: number; accuracy: number; macro_f1: number
  accuracy_ci: Interval | null; class_indices_scored: number[]
}
export type Metrics = {
  model_id: string; name: string
  research_only?: boolean
  metadata: {
    experiment_id: string; split_sha256: string; training_mode: string; best_epoch: number; best_stage?: string
    runtime: { device: string; precision: string }
  }
  metrics: {
    accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number; weighted_f1: number
    parameters: number; model_size_mb: number; training_seconds: number; test_samples: number
    benchmark: { device: string; device_type: string; median_ms: number; p95_ms: number }
    accuracy_ci?: Interval | null
    research?: {
      shared_test: Scores; quick_shared_test: Scores; independent_test: Scores
      paired_shared_test: { accuracy_delta: number; accuracy_delta_ci: Interval | null }
    }
  }
  history: { epoch: number; accuracy: number; val_accuracy: number; loss: number; val_loss: number; stage?: string }[]
  confusion_matrix: { class_names: string[]; matrix: number[][] }
  classification_report: Record<string, ReportRow | number>
  cpu_benchmark: null | { median_ms: number; p95_ms: number; hardware: string; protocol?: string }
}

export const browserInference = import.meta.env.VITE_INFERENCE_MODE === 'browser'
const configuredApi = import.meta.env.VITE_API_BASE_URL?.trim().replace(/\/$/, '') ?? ''
const apiBase = configuredApi.startsWith('https://') ? configuredApi : '/api'

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  if (browserInference) {
    const { browserRequest } = await import('./browser/api')
    return browserRequest(path, init) as Promise<T>
  }
  let response: Response
  try {
    const timeout = AbortSignal.timeout(60_000)
    const signal = init?.signal ? AbortSignal.any([init.signal, timeout]) : timeout
    response = await fetch(`${apiBase}${path}`, { ...init, signal })
  } catch (error) {
    if (init?.signal?.aborted) throw error
    if (error instanceof DOMException && error.name === 'TimeoutError') throw new Error('The prediction service took too long. Try again.')
    throw new Error('The AgroVision API could not be reached. Check the connection and try again.')
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : 'The local API could not complete this request.')
  }
  return response.json() as Promise<T>
}

type ApiState<T> = { data?: T; error?: string; loading: boolean }

export function useApi<T>(path: string | null): ApiState<T> {
  const [state, setState] = useState<ApiState<T> & { path: string }>()
  useEffect(() => {
    if (path === null) return
    const controller = new AbortController()
    request<T>(path, { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setState({ path, data, loading: false })
      })
      .catch((error: Error) => {
        if (!controller.signal.aborted) setState({ path, error: error.message, loading: false })
      })
    return () => controller.abort()
  }, [path])
  return state?.path === path ? state : { loading: path !== null }
}

export const percent = (value: number) => `${(value * 100).toFixed(2)}%`
export const number = (value: number) => new Intl.NumberFormat('en-IN').format(value)
export const classLabel = (id: string) => id.split('___').map((part) => part.replaceAll('_', ' ').trim()).join(' · ')
export const withExperiment = (path: string, experimentId?: string) => experimentId
  ? `${path}${path.includes('?') ? '&' : '?'}experiment_id=${encodeURIComponent(experimentId)}`
  : path
export const sampleUrl = (filename: string, experimentId?: string) => withExperiment(`${apiBase}/samples/${encodeURIComponent(filename)}`, experimentId)
