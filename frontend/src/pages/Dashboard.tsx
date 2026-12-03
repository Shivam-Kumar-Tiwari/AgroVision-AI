import { Link } from 'react-router'
import { ArrowDownToLine, ArrowRight, Camera, ChevronRight, CircleCheck, Cpu, Database, Files, GraduationCap, Layers3, Leaf, ScanLine, Sprout, Waypoints } from 'lucide-react'
import { type Dataset, type Model, number, useApi, withExperiment } from '../api'

const flow = [
  { icon: Camera, title: 'Upload a leaf', detail: 'Choose a clear JPG or PNG photo, or try a held-out sample.' },
  { icon: Waypoints, title: 'Run the model', detail: 'An evaluated model classifies the image locally on your CPU.' },
  { icon: Leaf, title: 'Review the result', detail: 'Read the top predictions, confidence and disease information.' },
]

export function Dashboard({ experimentId }: { experimentId?: string }) {
  const dataset = useApi<Dataset>(withExperiment('/dataset', experimentId))
  const models = useApi<Model[]>(withExperiment('/models', experimentId))
  const experiment = dataset.data?.experiment
  const active = models.data?.filter((model) => model.status === 'installed' || model.status === 'ready').length
  const splitCount = (name: string) => experiment ? number(experiment.split_counts[name]) : '—'
  const stats = [
    { icon: Database, label: 'Published benchmark', value: number(dataset.data?.benchmark.images ?? 54306), note: 'PlantVillage images' },
    { icon: Files, label: 'Verified usable images', value: experiment ? number(experiment.selected_images) : '—', note: experiment ? `${number(experiment.raw_images)} downloaded color files` : 'Awaiting dataset' },
    { icon: GraduationCap, label: 'Training images', value: splitCount('train'), note: 'Used to fit model weights' },
    { icon: CircleCheck, label: 'Validation images', value: splitCount('validation'), note: 'Used to select checkpoints' },
    { icon: ScanLine, label: 'Test images', value: splitCount('test'), note: 'Held out for evaluation' },
    { icon: Sprout, label: 'Crop species', value: number(experiment?.species_count ?? dataset.data?.benchmark.species ?? 14), note: 'Across PlantVillage classes' },
    { icon: Layers3, label: 'Trained classes', value: experiment ? number(experiment.class_count) : '—', note: 'Crop and condition pairs' },
    { icon: Cpu, label: 'Available models', value: active === undefined ? '—' : number(active), note: 'Evaluated imports for CPU' },
  ]
  return <>
    <section className="hero">
      <div className="hero-content">
        <div className="eyebrow"><Sprout size={15} /> PLANT HEALTH RESEARCH</div>
        <h1>Smarter detection.<br /><span>Healthier plants.</span></h1>
        <p>Identify plant diseases from leaf images and explore how three deep learning models perform on PlantVillage.</p>
        <div className="hero-actions">
          <Link className="button primary" to="/detect"><ScanLine size={17} /> Analyze a leaf <ArrowRight size={17} /></Link>
          <Link className="button secondary" to="/comparison">Compare models <ChevronRight size={16} /></Link>
        </div>
      </div>
    </section>
    <div className="stats-grid">
      {stats.map(({ icon: Icon, label, value, note }) => <article className="card stat" key={label}>
        <div className="stat-label"><span className="small-icon"><Icon size={17} /></span>{label}</div>
        <strong>{value}</strong><small>{note}</small>
      </article>)}
    </div>
    <div className="dashboard-grid">
      <section className="card section-card">
        <div className="section-heading"><div><h2>How detection works</h2><p>From leaf image to classification.</p></div></div>
        <div className="flow-grid">{flow.map(({ icon: Icon, title, detail }) => <div key={title}>
          <span className="flow-icon"><Icon size={21} /></span><h3>{title}</h3><p>{detail}</p>
        </div>)}</div>
      </section>
      <section className="card section-card">
        <div className="section-heading"><div><h2>Model availability</h2><p>{experiment ? `${experiment.mode} experiment` : 'Local inference artifacts'}</p></div><Cpu size={19} /></div>
        {experiment?.mode === 'FULL' && <p>Three models evaluated on the expanded, grouped split. All QUICK assignments were preserved.</p>}
        {experiment?.mode === 'QUICK' && <p>The smaller frozen experiment includes the optimized CNN and the two original transfer models.</p>}
        {models.error ? <p role="alert">{models.error}</p> : <div className="runtime-list">{(models.data ?? []).map((model) => <div key={model.id}><span>{model.name}</span><span className={`runtime-state ${['ready', 'installed'].includes(model.status) ? 'available' : ''}`}><i />{model.status === 'error' ? 'Load error' : model.status === 'missing' ? 'Awaiting import' : 'Available'}</span></div>)}</div>}
        {models.loading && <p role="status">Checking models…</p>}
        {active === 0 && <Link className="text-link" to="/about"><ArrowDownToLine size={15} /> Model setup</Link>}
      </section>
    </div>
  </>
}
