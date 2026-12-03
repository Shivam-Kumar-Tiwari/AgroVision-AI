import { useState } from 'react'
import { BarChart3, ChartNoAxesCombined, Database, FlaskConical } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { classLabel, type Dataset, type Experiment, type Metrics, number, percent, useApi, withExperiment } from '../api'

const modelNames = { mobilenetv2: 'MobileNetV2', custom_cnn: 'Custom CNN', resnet50: 'ResNet50' }
const chartColors = ['#3ecf8e', '#a5b4fc', '#f0b968']
const tooltipStyle = { backgroundColor: '#19221e', borderColor: '#364a40', color: '#eef6f1' }

function Pending({ error, loading }: { error?: string; loading?: boolean }) {
  return <section className="card research-empty"><FlaskConical size={28} />
    <h2>{loading ? 'Loading experiment data' : error ? 'Could not load the experiment' : 'Evaluation pending'}</h2>
    <p role={error ? 'alert' : 'status'}>{error ?? (loading ? 'Reading the artifacts from the local API.' : 'Import an evaluated bundle to display held-out results.')}</p>
  </section>
}

const points = (value: number) => `${value >= 0 ? '+' : ''}${(100 * value).toFixed(2)} pp`
const compactName = (model: Metrics) => model.model_id === 'custom_cnn' ? 'Custom CNN' : model.name
const stageName = (stage?: string) => ({ scratch: 'Scratch training', head: 'Frozen head', fine: 'Fine-tuning' }[stage ?? ''])

function Scorecard({ title, models }: { title: string; models: Metrics[] }) {
  const rows = Object.entries(modelNames).map(([id, fallback]) => {
    const model = models.find((entry) => entry.model_id === id)
    return { name: model?.name ?? fallback, model }
  })
  return <section className="card section-card research-card">
    <div className="section-heading"><div><h2>{title}</h2><p>{models.length > 0 ? `${number(models[0].metrics.test_samples)} held-out test images. ` : ''}Precision, recall and F1 are macro averages unless marked weighted.</p></div></div>
    <div className="table-scroll" tabIndex={0} aria-label={title}>
      <table><thead><tr><th>Architecture</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Macro F1</th><th>Weighted F1</th><th>Parameters</th><th>Size</th><th>Fit time</th><th>CPU median</th><th>CPU p95</th></tr></thead>
        <tbody>{rows.map(({ name, model }) => <tr key={name}><th scope="row">{name}</th>
          {model ? <>
            <td>{percent(model.metrics.accuracy)}</td><td>{percent(model.metrics.macro_precision)}</td>
            <td>{percent(model.metrics.macro_recall)}</td><td>{percent(model.metrics.macro_f1)}</td>
            <td>{percent(model.metrics.weighted_f1)}</td>
            <td>{number(model.metrics.parameters)}</td><td>{model.metrics.model_size_mb.toFixed(2)} MB</td>
            <td>{(model.metrics.training_seconds / 60).toFixed(1)} min</td>
            <td>{model.cpu_benchmark ? `${model.cpu_benchmark.median_ms.toFixed(2)} ms` : 'Pending'}</td>
            <td>{model.cpu_benchmark ? `${model.cpu_benchmark.p95_ms.toFixed(2)} ms` : 'Pending'}</td>
          </> : <td colSpan={10}>Pending evaluation</td>}
        </tr>)}</tbody></table></div>
  </section>
}

export function Comparison({ experimentId, experiments }: { experimentId?: string; experiments: Experiment[] }) {
  const quick = experiments.find((experiment) => experiment.mode === 'QUICK')
  const full = experiments.find((experiment) => experiment.mode === 'FULL')
  const quickMetrics = useApi<Metrics[]>(quick ? withExperiment('/metrics', quick.id) : null)
  const fullMetrics = useApi<Metrics[]>(full ? withExperiment('/metrics', full.id) : null)
  const other = useApi<Metrics[]>(!quick && !full ? withExperiment('/metrics', experimentId) : null)
  const quickModels = quickMetrics.data?.filter((model) => !model.research_only) ?? []
  const fullModels = fullMetrics.data ?? []
  const selectedFull = experimentId === full?.id
  const models = selectedFull && full ? fullMetrics : quick ? quickMetrics : other
  const chosen = models.data?.filter((model) => !model.research_only) ?? []
  const fallbackName = selectedFull && full ? 'FULL' : quick ? 'QUICK' : 'Experiment'
  const archived = (quickMetrics.data ?? other.data)?.find((model) => model.research_only)
  const optimized = (quickMetrics.data ?? other.data)?.find((model) => model.model_id === 'custom_cnn')
  const bestFull = fullModels.length ? [...fullModels].sort((a, b) => b.metrics.accuracy - a.metrics.accuracy)[0] : undefined
  const fastest = [...quickModels, ...fullModels].filter((model) => model.cpu_benchmark?.protocol === 'release-v1')
    .sort((a, b) => a.cpu_benchmark!.median_ms - b.cpu_benchmark!.median_ms)[0]
  const shared = fullModels.flatMap((model) => model.metrics.research ? [{ model, ...model.metrics.research }] : [])
  const [chartMetric, setChartMetric] = useState<'accuracy' | 'macro_f1'>('accuracy')
  const chart = shared.map((row) => ({
    name: compactName(row.model), quick: row.quick_shared_test[chartMetric], full: row.shared_test[chartMetric],
  }))
  return <>
    <div className="page-heading"><div className="eyebrow"><BarChart3 size={15} /> EVALUATION</div><h1>Model comparison</h1><p>Compare both experiments on the same leaf images and inspect their deployment costs.</p></div>
    {chosen.length === 0 && <Pending loading={models.loading} error={models.error} />}
    {bestFull && bestFull.cpu_benchmark && <section className="card section-card research-card">
      <h2>Deployment choice</h2>
      <p><strong>Highest FULL test accuracy</strong> · {bestFull.name} at {percent(bestFull.metrics.accuracy)} accuracy and {percent(bestFull.metrics.macro_f1)} macro F1.</p>
      {fastest && <p><strong>Fastest on this CPU</strong> · {fastest.metadata.training_mode.toUpperCase()} {fastest.name}, {fastest.cpu_benchmark!.median_ms.toFixed(2)} ms median across the matched benchmark.</p>}
      <p><strong>Recommended for this application</strong> · FULL {bestFull.name}, with a {bestFull.metrics.model_size_mb.toFixed(2)} MB model and {bestFull.cpu_benchmark.median_ms.toFixed(2)} ms CPU median.</p>
    </section>}
    {shared.length > 0 && <section className="card section-card research-card">
      <div className="section-heading"><div><h2>Shared-test comparison</h2><p>{number(shared[0].shared_test.test_samples)} identical held-out images. Intervals resample leaf groups.</p></div></div>
      <label className="field filter-field">Chart metric
        <select value={chartMetric} onChange={(e) => setChartMetric(e.target.value === 'accuracy' ? 'accuracy' : 'macro_f1')}>
          <option value="accuracy">Accuracy</option><option value="macro_f1">Macro F1</option>
        </select>
      </label>
      <div className="chart-box compact" role="img" aria-label="Paired QUICK and FULL performance chart">
        <ResponsiveContainer><BarChart data={chart}>
          <CartesianGrid stroke="#293831" vertical={false} /><XAxis dataKey="name" stroke="#a3aca7" fontSize={12} />
          <YAxis domain={[0, 1]} tickFormatter={(x: number) => `${Math.round(x * 100)}%`} stroke="#a3aca7" width={45} />
          <Tooltip contentStyle={tooltipStyle} formatter={(x) => percent(Number(x))} /><Legend />
          <Bar dataKey="quick" name="QUICK" fill={chartColors[1]} isAnimationActive={false} />
          <Bar dataKey="full" name="FULL" fill={chartColors[0]} isAnimationActive={false} />
        </BarChart></ResponsiveContainer>
      </div>
      <div className="table-scroll" tabIndex={0} aria-label="Shared-test results"><table>
        <thead><tr><th>Architecture</th><th>QUICK accuracy</th><th>FULL accuracy</th><th>QUICK macro F1</th><th>FULL macro F1</th><th>Accuracy change</th><th>95% interval</th></tr></thead>
        <tbody>{shared.map(({ model, quick_shared_test: before, shared_test: after, paired_shared_test: paired }) => {
          const ci = paired.accuracy_delta_ci
          return <tr key={model.model_id}><th scope="row">{model.name}</th><td>{percent(before.accuracy)}</td><td>{percent(after.accuracy)}</td>
            <td>{percent(before.macro_f1)}</td><td>{percent(after.macro_f1)}</td><td>{points(paired.accuracy_delta)}</td>
            <td>{ci ? `${points(ci.lower)} to ${points(ci.upper)}` : 'Unavailable'}</td></tr>
        })}</tbody>
      </table></div>
      <p>QUICK test results were examined during earlier phases. The paired improvements are exploratory, and FULL also changed the training schedules.</p>
    </section>}
    <Scorecard title={`${fallbackName} model scorecard`} models={chosen} />
    {selectedFull && quickModels.length > 0 && <Scorecard title="QUICK model scorecard" models={quickModels} />}
    {!selectedFull && fullModels.length > 0 && <Scorecard title="FULL model scorecard" models={fullModels} />}
    {archived && optimized && <section className="card section-card research-card"><h2>Original and optimized CNN</h2>
      <p>On the frozen QUICK test set, accuracy rose from {percent(archived.metrics.accuracy)} to {percent(optimized.metrics.accuracy)} and macro F1 from {percent(archived.metrics.macro_f1)} to {percent(optimized.metrics.macro_f1)}.</p>
      <p>The original CNN is available in QUICK analytics as a research baseline.</p>
    </section>}
  </>
}

function LearningCurve({ model, metric }: { model: Metrics; metric: 'accuracy' | 'loss' }) {
  const fineStart = model.history.find((point) => point.stage === 'fine')?.epoch
  return <section className="card section-card"><h2>{metric === 'accuracy' ? 'Accuracy' : 'Loss'} by epoch</h2>
    <div className="chart-box compact" role="img" aria-label={`Training and validation ${metric} by epoch`}><ResponsiveContainer>
      <LineChart data={model.history} margin={{ top: 18, right: 12, bottom: 0, left: 0 }}>
        <CartesianGrid stroke="#293831" vertical={false} /><XAxis dataKey="epoch" type="number" domain={['dataMin', 'dataMax']} allowDecimals={false} stroke="#a3aca7" />
        <YAxis stroke="#a3aca7" width={42} domain={metric === 'accuracy' ? [0, 1] : [0, 'auto']} />
        <Tooltip contentStyle={tooltipStyle} /><Legend />
        {fineStart && <ReferenceLine x={fineStart - 0.5} stroke={chartColors[2]} strokeDasharray="4 4" label={{ value: 'Fine-tuning', fill: chartColors[2], fontSize: 11, position: 'top' }} />}
        <Line dataKey={metric} name="Training" stroke={chartColors[0]} strokeWidth={2} isAnimationActive={false} />
        <Line dataKey={`val_${metric}`} name="Validation" stroke={chartColors[1]} strokeWidth={2} isAnimationActive={false} />
      </LineChart></ResponsiveContainer></div>
  </section>
}

export function Analytics({ experimentId }: { experimentId?: string }) {
  const models = useApi<Metrics[]>(withExperiment('/metrics', experimentId))
  const dataset = useApi<Dataset>(withExperiment('/dataset', experimentId))
  const [selected, setSelected] = useState('')
  const model = models.data?.find((item) => item.model_id === selected) ?? models.data?.[0]
  const experiment = dataset.data?.experiment
  const matrix = model?.confusion_matrix
  const maxCell = matrix ? Math.max(1, ...matrix.matrix.flat()) : 1
  const errors = matrix?.matrix.flatMap((counts, from) => counts.flatMap((count, to) =>
    to === from || !count ? [] : [{ from: matrix.class_names[from], to: matrix.class_names[to], count }]))
    .sort((a, b) => b.count - a.count).slice(0, 5) ?? []
  const research = model?.metrics.research
  const fineStart = model?.history.find((point) => point.stage === 'fine')?.epoch
  const distribution = dataset.data?.distribution.map((row, i) => ({ ...row, index: i + 1 })) ?? []
  return <>
    <div className="page-heading"><div className="eyebrow"><ChartNoAxesCombined size={15} /> EXPERIMENT DATA</div><h1>Analytics</h1><p>Inspect learning curves, class-level results and the frozen dataset split.</p></div>
    {!model && <Pending loading={models.loading} error={models.error} />}
    {model && <>
      <label className="field filter-field">Evaluated model<select value={model.model_id} onChange={(event) => setSelected(event.target.value)}>
        {models.data?.map((entry) => <option key={entry.model_id} value={entry.model_id}>{entry.name}{entry.research_only ? ' (archived)' : ''}</option>)}
      </select></label>
      <p className="model-line">{number(model.metrics.test_samples)} test images · Best epoch {model.metadata.best_epoch}{model.metadata.best_stage ? ` (${stageName(model.metadata.best_stage)})` : ''} · {model.metadata.runtime.device} ({model.metadata.runtime.precision})</p>
      {fineStart && <p>Frozen head through epoch {fineStart - 1}. Selected upper blocks were fine-tuned from epoch {fineStart}.</p>}
      <div className="chart-grid"><LearningCurve model={model} metric="accuracy" /><LearningCurve model={model} metric="loss" /></div>
      {research && <section className="card section-card research-card">
        <h2>Evaluation subsets</h2>
        <div className="table-scroll" tabIndex={0} aria-label="Evaluation subsets"><table>
          <thead><tr><th>Test subset</th><th>Images</th><th>Accuracy</th><th>Macro F1</th></tr></thead>
          <tbody>{([
            ['QUICK model on shared test', research.quick_shared_test],
            ['FULL model on shared test', research.shared_test],
            ['Independent documented leaf groups', research.independent_test],
          ] as const).map(([label, subset]) => <tr key={label}><th scope="row">{label}</th><td>{number(subset.test_samples)}</td>
            <td>{subset.status === 'measured' ? percent(subset.accuracy) : '—'}</td>
            <td>{subset.status === 'measured' ? percent(subset.macro_f1) : '—'}</td></tr>)}</tbody>
        </table></div>
        {research.independent_test.status === 'measured' && <p>Independent macro F1 covers the {research.independent_test.class_indices_scored.length} classes with documented test support. Both subsets are drawn from PlantVillage.</p>}
        {model.metrics.accuracy_ci && <p>Overall FULL accuracy {percent(model.metrics.accuracy)} with a 95% group-bootstrap interval of {percent(model.metrics.accuracy_ci.lower)} to {percent(model.metrics.accuracy_ci.upper)}.</p>}
      </section>}
      {matrix && <section className="card section-card research-card">
        <div className="section-heading"><div><h2>Confusion matrix</h2><p>Rows are true classes. Columns are predicted classes. Scroll to inspect all classes.</p></div></div>
        <div className="table-scroll matrix-wrap" tabIndex={0} aria-label="Scrollable confusion matrix"><table className="matrix"><thead><tr><th>True / predicted</th>{matrix.class_names.map((klass, index) => <th key={klass} scope="col" title={classLabel(klass)}>{index + 1}</th>)}</tr></thead>
          <tbody>{matrix.matrix.map((counts, i) => <tr key={matrix.class_names[i]}><th scope="row">{i + 1}. {classLabel(matrix.class_names[i])}</th>
            {counts.map((count, j) => <td key={matrix.class_names[j]} title={`${classLabel(matrix.class_names[i])} → ${classLabel(matrix.class_names[j])}`}
              style={{ background: count ? `rgba(62,207,142,${0.12 + 0.63 * (count / maxCell)})` : undefined }}>{count}</td>)}</tr>)}</tbody></table></div>
      </section>}
      {errors.length > 0 && <section className="card section-card research-card"><h2>Most frequent misclassifications</h2>
        <div className="table-scroll" tabIndex={0} aria-label="Most frequent errors"><table>
          <thead><tr><th>Actual class</th><th>Predicted class</th><th>Images</th></tr></thead>
          <tbody>{errors.map(({ from, to, count }) => <tr key={`${from}-${to}`}><th scope="row">{classLabel(from)}</th><td>{classLabel(to)}</td><td>{count}</td></tr>)}</tbody>
        </table></div>
      </section>}
      <section className="card section-card research-card"><h2>Per-class performance</h2><div className="table-scroll">
        <table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
          <tbody>{model.confusion_matrix.class_names.map((id) => {
            const row = model.classification_report[id]
            return typeof row === 'object' ? <tr key={id}><th scope="row">{classLabel(id)}</th><td>{percent(row.precision)}</td><td>{percent(row.recall)}</td><td>{percent(row['f1-score'])}</td><td>{row.support}</td></tr> : null
          })}</tbody></table></div></section>
    </>}
    {experiment && <section className="card section-card research-card">
      <div className="section-heading"><div><h2>Dataset distribution</h2><p>{experiment.provenance.provider} · {experiment.mode} · {number(experiment.selected_images)} selected images</p></div><Database size={20} /></div>
      <p>Experiment <code>{experiment.experiment_id}</code> · {number(experiment.selected_images_with_source_leaf_id)} images with a mapped source leaf.</p>
      <p className="checksum">Split SHA-256 <code>{experiment.split_sha256}</code></p>
      {distribution.length > 0 && <div className="chart-box compact" role="img" aria-label="Training, validation and test counts by class index">
        <ResponsiveContainer><BarChart data={distribution}>
          <CartesianGrid stroke="#293831" vertical={false} /><XAxis dataKey="index" stroke="#a3aca7" /><YAxis stroke="#a3aca7" width={48} />
          <Tooltip contentStyle={tooltipStyle} labelFormatter={(index) => classLabel(distribution[Number(index) - 1].class_id)} /><Legend />
          <Bar dataKey="train" name="Train" stackId="split" fill={chartColors[0]} isAnimationActive={false} />
          <Bar dataKey="validation" name="Validation" stackId="split" fill={chartColors[1]} isAnimationActive={false} />
          <Bar dataKey="test" name="Test" stackId="split" fill={chartColors[2]} isAnimationActive={false} />
        </BarChart></ResponsiveContainer>
      </div>}
      <div className="table-scroll"><table><thead><tr><th>Class</th><th>Raw</th><th>Train</th><th>Validation</th><th>Test</th></tr></thead><tbody>
        {dataset.data?.distribution.map((row) => <tr key={row.class_id}><th scope="row">{classLabel(row.class_id)}</th><td>{row.raw}</td><td>{row.train}</td><td>{row.validation}</td><td>{row.test}</td></tr>)}
      </tbody></table></div>
    </section>}
  </>
}
