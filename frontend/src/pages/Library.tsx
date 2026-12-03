import { useState } from 'react'
import { BookOpen, CircleHelp, ExternalLink, Leaf, Search } from 'lucide-react'
import { browserInference, type Dataset, type Disease, sampleUrl, useApi, withExperiment } from '../api'
import { DiseaseNotes } from './Detection'
import student from '../../../data/student_info.json'

const studentFields = [
  ['Name', 'name'], ['Roll Number', 'roll_number'], ['College', 'college'],
  ['University', 'university'], ['Department', 'department'], ['Course', 'course'],
  ['Year', 'year'], ['Semester', 'semester'], ['Section', 'section'],
  ['Academic Session', 'academic_session'], ['Project Guide', 'guide'],
] as const

export function Library({ experimentId }: { experimentId?: string }) {
  const catalog = useApi<Disease[]>('/diseases')
  const dataset = useApi<Dataset>(withExperiment('/dataset', experimentId))
  const [query, setQuery] = useState('')
  const [crop, setCrop] = useState('')
  const [status, setStatus] = useState('')
  const species = [...new Set(catalog.data?.map((entry) => entry.species))].sort()
  const entries = catalog.data?.filter((entry) => (!crop || crop === entry.species) && (!status || status === entry.status)
    && `${entry.species} ${entry.disease}`.toLowerCase().includes(query.trim().toLowerCase())) ?? []
  return <>
    <div className="page-heading"><div className="eyebrow"><BookOpen size={15} /> PLANTVILLAGE REFERENCE</div><h1>Disease library</h1><p>Browse the 38 crop and condition categories covered by the benchmark.</p></div>
    <div className="library-filters">
      <label className="field">Search conditions<span className="search-field"><Search size={17} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search by plant or disease" /></span></label>
      <label className="field">Crop<select value={crop} onChange={(event) => setCrop(event.target.value)}><option value="">All crops</option>{species.map((name) => <option key={name}>{name}</option>)}</select></label>
      <label className="field">Condition<select value={status} onChange={(event) => setStatus(event.target.value)}><option value="">All conditions</option><option value="healthy">Healthy</option><option value="diseased">Diseased</option></select></label>
    </div>
    <p className="library-count" role="status">{catalog.loading ? 'Loading library…' : catalog.error ?? `${entries.length} categories`}</p>
    <div className="library-grid">{entries.map((entry) => {
      const image = dataset.data?.samples.find((sample) => sample.class_id === entry.class_id)
      return <article key={entry.class_id} className="card section-card">
        {image && <img className="library-photo" loading="lazy" src={sampleUrl(image.filename, experimentId)} alt={`PlantVillage example: ${entry.species}, ${entry.disease}`} />}
        <div className="section-heading"><div><h2>{entry.disease}</h2><p>{entry.species}</p></div><Leaf size={19} /></div>
        <DiseaseNotes record={entry} />
      </article>
    })}</div>
  </>
}

export function About() {
  return <>
    <div className="page-heading"><div className="eyebrow"><CircleHelp size={15} /> {student.course.toUpperCase()} {student.project_type.toUpperCase()}</div><h1>About the project</h1><p>{student.academic_title}</p></div>
    <div className="about-grid">
      <section className="card section-card"><h2>Project overview</h2><p>AgroVision AI classifies PlantVillage leaf images into crop and condition pairs. It studies the trade-off between held-out classification quality and the resources required for local deployment.</p>
        <h3 className="subheading">Methodology</h3><p>QUICK and FULL use original RGB images and group known views of the same leaf after exact deduplication. The three architectures share one frozen split per experiment. FULL preserves the QUICK test images for paired comparison and adds an independent subset of documented leaf groups.</p>
        <h3 className="subheading">Technology</h3><p>TensorFlow and Keras train and serialize the models. FastAPI runs local CPU inference, and React presents predictions and experiment metrics.</p>
      </section>
      <section className="card section-card"><h2>Student information</h2><dl className="student">
        {studentFields.filter(([, key]) => student[key]).map(([label, key]) => <div key={key}><dt>{label}</dt><dd>{student[key]}</dd></div>)}
      </dl></section>
      <section className="card section-card"><h2>Model setup</h2>
        {browserInference ? <>
          <p>The browser edition uses the optimized FULL Custom CNN. The QUICK results and other evaluated models remain available for research comparison.</p>
          <p>Leaf images stay on your device. The browser downloads the model and runs it locally. AgroVision is a free academic classifier for PlantVillage labels. Consult a qualified specialist for field diagnosis.</p>
          <p>Trained on original PlantVillage images by David P. Hughes and Marcel Salathé. FULL CNN browser weights are available under <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a>.</p>
        </> : <>
          <p>Import a trusted training bundle to enable predictions and evaluation analytics. When QUICK and FULL are installed, use the experiment selector to switch between them.</p>
          <p>Start the Windows application by opening <code>Start_AgroVision.cmd</code>.</p>
        </>}
        <a className="text-link" href="https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI" target="_blank" rel="noreferrer">GitHub source and model attribution <ExternalLink size={14} /></a>
      </section>
      <section className="card section-card"><h2>Limitations and future work</h2><p>PlantVillage images were largely collected in controlled conditions. Unknown crops, visually similar disorders and variable lighting can reduce reliability. Some images have no physical leaf grouping metadata.</p><p>Future work includes testing on independently collected field images and evaluating confidence calibration.</p>
      <a className="text-link" href="https://doi.org/10.3389/fpls.2016.01419" target="_blank" rel="noreferrer">PlantVillage research paper <ExternalLink size={14} /></a></section>
    </div>
  </>
}
