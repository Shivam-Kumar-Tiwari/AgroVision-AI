import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, ChevronRight, CircleCheck, Cpu, ImagePlus, LoaderCircle, ScanLine, UploadCloud, X } from 'lucide-react'
import { Link } from 'react-router'
import { browserInference, classLabel, type Dataset, type Disease, type Experiment, type Model, percent, type Prediction, request, sampleUrl, useApi, withExperiment } from '../api'

export function DiseaseNotes({ record }: { record: Disease }) {
  return <div className="disease-notes">
    <p>{record.description}</p>
    <dl><dt>Typical symptoms</dt><dd>{record.symptoms}</dd><dt>General precautions</dt><dd>{record.prevention}</dd></dl>
    <a className="text-link" href={record.source} target="_blank" rel="noreferrer">Reference <ChevronRight size={15} /></a>
  </div>
}

export function Detection({ experiment }: { experiment?: Experiment }) {
  const models = useApi<Model[]>(withExperiment('/models', experiment?.id))
  const dataset = useApi<Dataset>(withExperiment('/dataset', experiment?.id))
  const diseases = useApi<Disease[]>('/diseases')
  const input = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File>()
  const [preview, setPreview] = useState('')
  const [preferred, setPreferred] = useState('')
  const [selectedSample, setSelectedSample] = useState('')
  const [result, setResult] = useState<Prediction>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
  const available = models.data?.filter((model) => ['installed', 'ready'].includes(model.status)) ?? []
  const defaultModel = experiment?.mode === 'FULL' ? available.find((model) => model.id === 'custom_cnn') : undefined
  const modelId = available.some((model) => model.id === preferred) ? preferred : defaultModel?.id ?? available[0]?.id ?? ''
  const notes = diseases.data?.find((entry) => entry.class_id === result?.prediction.class_id)

  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function choose(next?: File, sample = '') {
    setError('')
    setResult(undefined)
    setSelectedSample(sample)
    if (!next) {
      setFile(undefined)
      setPreview('')
      if (input.current) input.current.value = ''
      return
    }
    if (!/\.(jpe?g|png)$/i.test(next.name) || next.size > 10 * 1024 * 1024) {
      setFile(undefined)
      setPreview('')
      setError('Choose a JPG or PNG image no larger than 10 MB.')
      return
    }
    setFile(next)
  }

  async function chooseSample(filename: string) {
    if (!filename) return
    setBusy(true)
    setError('')
    try {
      const response = await fetch(sampleUrl(filename, experiment?.id))
      if (!response.ok) throw new Error('The held-out sample could not be opened.')
      const blob = await response.blob()
      choose(new File([blob], filename, { type: blob.type }), filename)
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The held-out sample could not be opened.')
    } finally {
      setBusy(false)
    }
  }

  async function analyze() {
    if (!file || !modelId || busy) return
    setError('')
    setResult(undefined)
    setBusy(true)
    try {
      const data = new FormData()
      data.append('file', file)
      data.append('model_id', modelId)
      if (experiment?.id) data.append('experiment_id', experiment.id)
      setResult(await request<Prediction>('/predict', { method: 'POST', body: data }))
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Analysis failed.')
    } finally {
      setBusy(false)
    }
  }

  return <>
    <div className="page-heading"><div className="eyebrow"><ScanLine size={15} /> IMAGE CLASSIFICATION</div><h1>Leaf detection</h1><p>{experiment && <strong>{experiment.mode} experiment. </strong>}{browserInference ? 'Choose a clear leaf image. The model runs on this device and the image stays in your browser.' : 'Upload a clear leaf image to check for conditions represented in PlantVillage.'}</p></div>
    <div className="detection-grid">
      <section className="card section-card">
        <div className="section-heading"><div><h2>Leaf image</h2><p>Use a single leaf with clear lighting.</p></div><ImagePlus size={20} /></div>
        <input ref={input} type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" className="sr-only" aria-label="Choose leaf image" tabIndex={-1}
          onChange={(event) => { choose(event.target.files?.[0]); event.target.value = '' }} disabled={busy} />
        <div className={`dropzone ${dragging ? 'dragging' : ''} ${file ? 'has-preview' : ''}`}
          onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => { event.preventDefault(); setDragging(false); if (!busy) choose(event.dataTransfer.files[0]) }}>
          {file && preview ? <>
            <img className="leaf-preview" src={preview} alt="Selected leaf for analysis" />
            <div className="file-bar"><span>{file.name}</span><button className="icon-button" type="button" onClick={() => choose()} disabled={busy} aria-label="Remove image"><X size={17} /></button></div>
          </> : <>
            <div className="upload-icon"><UploadCloud size={25} /></div>
            <strong>Drop your leaf image here</strong><p>JPG or PNG · up to 10 MB</p>
            <button type="button" className="button secondary" onClick={() => input.current?.click()} disabled={busy}>Choose image</button>
          </>}
        </div>
        {file && <button type="button" className="plain-button" onClick={() => input.current?.click()} disabled={busy}>Replace image</button>}
        {Boolean(dataset.data?.samples.length) && <label className="field">Held-out sample
          <select value={selectedSample} onChange={(event) => void chooseSample(event.target.value)} disabled={busy}>
            <option value="">Choose a test image</option>
            {dataset.data?.samples.map((sample) => <option key={sample.filename} value={sample.filename}>{classLabel(sample.class_id)}</option>)}
          </select>
        </label>}
        <label className="field">Classification model
          <select value={modelId} onChange={(event) => { setPreferred(event.target.value); setResult(undefined) }} disabled={busy || !available.length}>
            {!available.length && <option value="">{models.loading ? 'Checking installed models…' : 'No evaluated model available'}</option>}
            {models.data?.map((model) => <option key={model.id} value={model.id} disabled={!available.includes(model)}>{model.name}{!available.includes(model) ? ' · unavailable' : ''}</option>)}
          </select>
        </label>
        {browserInference && models.data?.filter((model) => !available.includes(model) && model.message).map((model) =>
          <p className="notice" key={model.id}><strong>{model.name}</strong> {model.message}</p>)}
        {!models.loading && !available.length && <p className="notice">{models.error ?? 'Import an evaluated model to enable analysis.'} <Link to="/about">Model setup</Link></p>}
        {error && <p className="notice error" role="alert"><AlertTriangle size={16} />{error}</p>}
        <button type="button" className="button primary full" onClick={() => void analyze()} disabled={!file || !modelId || busy}>
          {busy ? <LoaderCircle size={18} className="spin" /> : <ScanLine size={18} />}{busy ? 'Processing…' : 'Analyze leaf'}
        </button>
      </section>
      <section className="card section-card result-card" aria-live="polite" aria-busy={busy}>
        <div className="section-heading"><div><h2>Analysis result</h2><p>Plant, condition and model confidence.</p></div><Cpu size={20} /></div>
        {!result ? <div className="result-empty">
          <div className="upload-icon">{busy ? <LoaderCircle size={26} className="spin" /> : <ScanLine size={27} />}</div>
          <h3>{busy ? 'Processing image' : 'No analysis yet'}</h3><p>{busy ? (browserInference ? 'Your browser is preparing the model and image.' : 'The API is processing your request.') : 'Select a leaf and an available model to view results here.'}</p>
        </div> : <>
          <div className="result-head">
            <div><span className={`condition ${result.prediction.status}`}><CircleCheck size={15} />{result.prediction.status}</span>
              <h3>{result.prediction.disease}</h3><p>{result.prediction.species}</p></div>
            <div className="confidence"><strong>{percent(result.prediction.confidence)}</strong><small>Confidence</small></div>
          </div>
          <p className="model-line">{result.model_name} · {experiment?.id === result.experiment_id ? experiment.mode : result.experiment_id} · {result.inference_ms.toFixed(2)} ms {browserInference ? 'on-device inference' : 'CPU inference'}</p>
          {result.warning && <p className="notice" role="status"><AlertTriangle size={16} />{result.warning}</p>}
          <h3 className="subheading">Top predictions</h3>
          <div className="probabilities">{result.top_predictions.map((prediction) => <div key={prediction.class_id}>
            <div><span>{prediction.species} · {prediction.disease}</span><span>{percent(prediction.confidence)}</span></div>
            <progress max={1} value={prediction.confidence} aria-label={`${prediction.species}: ${prediction.disease}`} />
          </div>)}</div>
          {notes && <><h3 className="subheading">About this classification</h3><DiseaseNotes record={notes} /></>}
          <button type="button" className="button secondary" onClick={() => choose()}>Analyze another image</button>
        </>}
        <p className="result-disclaimer">The confidence score ranks supported labels. Unfamiliar crops, field photographs and non-leaf images can receive high scores for incorrect labels.</p>
      </section>
    </div>
  </>
}
