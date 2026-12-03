import fs from 'node:fs/promises'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

const [evidencePath, screenshots, target, template = 'deliverables/AgroVision_AI_Presentation.pptx'] = process.argv.slice(2)
const { FileBlob, PresentationFile } = await import(pathToFileURL(process.env.AGROVISION_ARTIFACT_TOOL).href)
const evidence = JSON.parse(await fs.readFile(evidencePath, 'utf8'))
const { QUICK: quick, FULL: full } = evidence.experiments
const student = evidence.student
const models = Object.values(full.models)
const presentation = await PresentationFile.importPptx(await FileBlob.load(template))
for (const old of presentation.slides.items.slice(1).reverse()) old.delete()
const ink = '#12241B', green = '#117650', muted = '#4B6357', paper = '#F5F9F6', mint = '#DDF3E7', line = '#CCDDD3'
const paleBlue = '#667BA4'
const noLine = { fill: 'none', width: 0 }
const pct = (value) => `${(100 * value).toFixed(2)}%`
const pp = (value) => `+${(100 * value).toFixed(2)} pp`
const fmt = (value) => value.toLocaleString('en-US')
const bench = (value) => value.toFixed(2)
const panel = (slide, x, y, width, height, fill) => {
  return slide.shapes.add({ geometry: 'rect', position: { left: x, top: y, width, height }, fill, line: noLine })
}

function text(slide, content, x, y, width, height, size = 19, options = {}) {
  const box = slide.shapes.add({
    name: options.name ?? content.slice(0, 55),
    geometry: 'textbox', position: { left: x, top: y, width, height }, fill: 'none', line: noLine,
  })
  box.text = content
  box.text.style = {
    typeface: 'Calibri', fontSize: `${size}pt`, color: options.color ?? ink, bold: options.bold ?? false,
    wrap: 'square', verticalAlignment: 'top', alignment: options.align ?? 'left',
    insets: { left: 0, top: 0, right: 0, bottom: 0 },
  }
  return box
}

function frame(title, subtitle = '', notes = '') {
  const slide = presentation.slides.add()
  slide.background.fill = paper
  text(slide, title, 73, 49, 1134, 67, 32, { bold: true })
  panel(slide, 74, 128, 1132, 2, line)
  if (subtitle) text(slide, subtitle, 74, 153, 1120, 50, 18, { color: muted })
  text(slide, `AgroVision AI  /  ${student.course} ${student.project_type}  /  ${student.academic_session}`,
    74, 680, 970, 23, 9, { color: muted })
  text(slide, String(presentation.slides.items.length).padStart(2, '0'), 1140, 680, 64, 23, 9,
    { color: muted, align: 'right' })
  if (notes) slide.speakerNotes.text = notes
  return slide
}

function rows(slide, entries, top = 215) {
  entries.forEach(([label, body], i) => {
    const y = top + i * 95
    panel(slide, 79, y + 8, 8, 8, green)
    text(slide, label, 100, y, 290, 57, 21, { bold: true })
    text(slide, body, 421, y, 760, 72, 18, { color: muted })
    panel(slide, 100, y + 73, 1078, 1, line)
  })
}

function columns(slide, entries, y = 240) {
  const width = 1130 / entries.length
  entries.forEach(([label, body], i) => {
    const x = 74 + i * width
    panel(slide, x, y, 62, 5, green)
    text(slide, label, x, y + 32, width - 31, 86, 25, { bold: true })
    text(slide, body, x, y + 120, width - 42, 240, 19, { color: muted })
  })
}

function flow(slide, entries, y = 265) {
  entries.forEach(([label, detail], i) => {
    const x = 73 + i * 287
    panel(slide, x, y, 248, 78, mint)
    text(slide, label, x + 12, y + 22, 224, 44, 18, { bold: true, color: green, align: 'center' })
    if (i < entries.length - 1) text(slide, '→', x + 253, y + 23, 29, 38, 20, { color: green })
    text(slide, detail, x + 4, y + 102, 239, 172, 17, { color: muted })
  })
}

function table(slide, values, { x = 74, y = 219, width = 1130, rowHeight = 57, fractions, size = 17 } = {}) {
  const columns = values[0].length
  const native = slide.tables.add({
    rows: values.length, columns, left: x, top: y, width, height: values.length * rowHeight, values,
    columnTracks: (fractions ?? Array(columns).fill(1)).map((value) => ({ mode: 'fr', value })),
  })
  values.forEach((row, i) => {
    native.rows[i].height = rowHeight
    row.forEach((_, j) => {
      const cell = native.getCell(i, j)
      cell.fill = i === 0 ? '#16634A' : (i % 2 ? '#FFFFFF' : '#ECF5EF')
      cell.text.style = { typeface: 'Calibri', fontSize: `${size}pt`, color: i === 0 ? '#FFFFFF' : ink, bold: i === 0 || j === 0 }
    })
  })
  return native
}

async function screenshot(slide, filename, alt, x, y, width, height) {
  const image = await fs.readFile(path.join(screenshots, filename))
  slide.images.add({ blob: image.buffer.slice(image.byteOffset, image.byteOffset + image.byteLength),
    contentType: 'image/png', alt, fit: 'contain', position: { left: x, top: y, width, height } })
}

const datasetSource = 'Hughes and Salathé (2015), https://arxiv.org/abs/1511.08060\nMohanty et al. (2016), https://doi.org/10.3389/fpls.2016.01419\nPlantVillage split metadata, https://github.com/spMohanty/PlantVillage-Dataset\nKaggle source, https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset'
const mobileSource = 'Sandler et al. (2018), https://doi.org/10.1109/CVPR.2018.00474'
const resnetSource = 'He et al. (2016), https://doi.org/10.1109/CVPR.2016.90'
const kerasSource = 'Keras transfer learning guide, https://keras.io/guides/transfer_learning/'

columns(frame('Leaf images and plant health', 'AgroVision AI compares three classifiers and measures how they run on a Windows laptop.'), [
  ['Visual cues', 'Spots, discoloration and texture patterns can help characterize a crop condition.'],
  ['Academic benchmark', 'A shared dataset and known labels let us compare classification errors consistently.'],
  ['Local workflow', 'The browser and classifier run on the same computer after setup.'],
])

rows(frame('Research problem', 'The target is one of 38 crop and condition pairs.'), [
  ['A closed class set', 'The model returns a supported crop and condition label from one leaf image.'],
  ['Fair evaluation', 'Partition related images together and compare model versions on the same test photos.'],
  ['Laptop deployment', 'Measure speed, model size and accuracy before choosing a default.'],
  ['Field conditions', 'Unfamiliar plants, backgrounds and overlapping symptoms can change performance.'],
])

rows(frame('Research objectives and four phases'), [
  ['Phase 1', 'Build a reproducible MobileNetV2 training and deployment pipeline.'],
  ['Phase 2', 'Compare the original CNN, MobileNetV2 and ResNet50 on the frozen QUICK split.'],
  ['Phase 3', 'Select a stronger scratch CNN on validation and retain the original baseline.'],
  ['Phase 4', 'Expand to the eligible RGB corpus, run paired evaluation and benchmark all six models.'],
], 175)

rows(frame('Related research', 'The literature informed the dataset checks and architecture choices.', [datasetSource, mobileSource, resnetSource].join('\n')), [
  ['Hughes and Salathé', 'Open crop-leaf images for studying plant health classification.'],
  ['Mohanty and colleagues', 'PlantVillage benchmark and the gap between controlled and external images.'],
  ['Sandler and colleagues', 'Inverted residual blocks and narrow linear bottlenecks in MobileNetV2.'],
  ['He and colleagues', 'Residual learning with shortcut connections through deep block stacks.'],
])

columns(frame('PlantVillage image audit', 'Original RGB photos across 14 crop species and 38 categories.', datasetSource), [
  [fmt(full.dataset.benchmark_images), 'Published benchmark images. The source release contains original, grayscale and segmented variants.'],
  [fmt(full.dataset.raw_images), 'Downloaded original color images. One extra segmented grape Esca entry had no original RGB match.'],
  [fmt(full.dataset.selected_images), 'Unique eligible images after 21 exact decoded RGB duplicates were removed.'],
])

{
  const slide = frame('QUICK and FULL partitions', 'FULL preserves all 11,227 QUICK assignments.')
  table(slide, [['Experiment', 'Selected', 'Training', 'Validation', 'Test'], ...[quick, full].map(({ dataset: d }) =>
    [d.mode, fmt(d.selected_images), fmt(d.split_counts.train), fmt(d.split_counts.validation), fmt(d.split_counts.test)])])
  text(slide, 'Shared evaluation uses 1,686 original QUICK test images. The independent subset contains 1,743 test images from 355 documented groups absent from QUICK.', 75, 434, 1080, 102, 20, { color: muted })
}

flow(frame('Preprocessing and leakage prevention', 'Class-stratified assignment keeps known views of a leaf together.', datasetSource), [
  ['Decode RGB', 'Verify each file and hash its orientation-corrected pixels.'],
  ['Group leaves', 'Link exact duplicates and documented leaf IDs before splitting.'],
  ['Freeze partitions', 'Keep the same class order and preserve QUICK assignments.'],
  ['Prepare input', 'Resize to 224 × 224. Each Keras graph applies its own normalization.'],
], 240)

flow(frame('System architecture', 'Training and evaluation run in Colab. Inference and analytics run on Windows.'), [
  ['Colab training', 'Fit weights and select the best checkpoint using validation.'],
  ['Evaluated ZIP', 'Export the model, test predictions, metrics and dataset hashes.'],
  ['FastAPI and Keras', 'Verify artifacts and load the selected snapshot on CPU.'],
  ['React application', 'Switch experiments, send a leaf image and inspect the scores.'],
], 240)

{
  const slide = frame('Custom CNN optimization', 'Both CNN architectures learn from scratch.')
  table(slide, [['QUICK version', 'Convolution blocks', 'Accuracy', 'Macro F1'],
    ['Original', '32 · 64 · 128', pct(evidence.baseline.metrics.accuracy), pct(evidence.baseline.metrics.macro_f1)],
    ['Optimized', '32 · 64 · 128 · 256', pct(quick.models.custom_cnn.accuracy), pct(quick.models.custom_cnn.macro_f1)]],
  { fractions: [1.1, 1.45, 1, 1], y: 220 })
  text(slide, 'The optimized CNN uses two convolutions per block, batch normalization, pooling and a compact head with global average pooling and dropout. Training schedule and architecture both changed.', 74, 437, 1113, 132, 19, { color: muted })
}

columns(frame('MobileNetV2', 'FULL retains the efficient pretrained feature extractor and adapts upper blocks.', [mobileSource, kerasSource].join('\n')), [
  ['Feature extractor', 'Depthwise convolution filters channels independently. Pointwise convolution combines the results.'],
  ['ImageNet initialization', 'The frozen backbone feeds global pooling and a new 38-class classification head.'],
  ['Fine-tuning', 'Unfreeze from block 13 with a lower learning rate. Keep batch normalization in inference mode.'],
])

columns(frame('ResNet50', 'Residual blocks combine shortcut signals with learned transformations.', [resnetSource, kerasSource].join('\n')), [
  ['Residual connections', 'A shortcut carries the input through a block while the residual branch learns a transformation.'],
  ['Frozen head stage', 'The new classifier first learns to use ImageNet features while the backbone stays frozen.'],
  ['Upper-block adaptation', 'FULL fine-tunes the final residual stage. ResNet50 has the largest model file in this study.'],
])

{
  const slide = frame('FULL training and checkpoints', 'The three exports record Tesla T4 and mixed float16 training.', kerasSource)
  table(slide, [['Architecture', 'Completed epochs', 'Winning stage', 'Selected epoch', 'Fit time'], ...models.map((m) => {
    const meta = m.metadata
    const stages = meta.validation_selection.winner.stage
    return [m.name, String(m.history.length), stages === 'fine' ? 'Fine-tuning' : 'Scratch',
      String(meta.best_epoch), `${(m.training_seconds / 60).toFixed(1)} min`]
  })], { fractions: [1.25, 1.25, 1.18, 1.03, 0.85] })
  text(slide, 'Record the minimum validation loss in each stage. Select between stage checkpoints by validation macro F1, then evaluate the locked float32 export.', 75, 490, 1107, 105, 20, { color: muted })
}

{
  const slide = frame('FULL held-out results', 'All three models evaluated the same 8,497 FULL test images.')
  table(slide, [['Architecture', 'Accuracy', 'Macro F1', 'Weighted F1'], ...models.map((m) =>
    [m.name, pct(m.accuracy), pct(m.macro_f1), pct(m.weighted_f1)])], { fractions: [1.35, 1, 1, 1] })
  text(slide, 'The optimized FULL CNN has the highest measured accuracy and macro F1 on this partition.', 75, 499, 1107, 80, 22, { color: green, bold: true })
}

{
  const slide = frame('QUICK and FULL on shared test images', 'Paired scores on the same 1,686 images. QUICK had been examined in earlier phases.')
  slide.charts.add('bar', {
    name: 'Paired accuracy chart', title: 'Paired accuracy', position: { left: 76, top: 219, width: 650, height: 363 },
    categories: models.map((m) => m.name),
    series: [
      { name: 'QUICK', values: models.map((m) => Number(m.quick_shared_test.accuracy.toFixed(4))), fill: paleBlue, valuesFormatCode: '0.00%' },
      { name: 'FULL', values: models.map((m) => Number(m.shared_test.accuracy.toFixed(4))), fill: green, valuesFormatCode: '0.00%' },
    ], hasLegend: true,
    yAxis: { min: 0, max: 1, majorUnit: 0.25, numberFormatCode: '0%' },
  })
  table(slide, [['Model', 'Accuracy gain', 'FULL macro F1'], ...models.map((m) =>
    [m.name, pp(m.paired.accuracy_delta), pct(m.shared_test.macro_f1)])],
  { x: 758, y: 230, width: 445, rowHeight: 54, size: 14, fractions: [1.15, 1.1, 1.18] })
  text(slide, 'The experiment changed both the dataset size and training schedules.', 762, 482, 422, 92, 17, { color: muted })
}

{
  const slide = frame('Independent documented leaf groups', '1,743 images from 355 documented groups absent from QUICK.')
  table(slide, [['Architecture', 'Accuracy', 'Macro F1'], ...models.map((m) =>
    [m.name, pct(m.independent_test.accuracy), pct(m.independent_test.macro_f1)])], { fractions: [1.4, 1, 1] })
  text(slide, 'Macro F1 covers the 25 classes with samples in this subset. The photos remain part of the PlantVillage corpus.', 75, 493, 1080, 92, 20, { color: muted })
}

{
  const slide = frame('Local CPU efficiency', 'Batch size one. Five warm-ups and 30 timed calls per model with three identical JPEGs.')
  table(slide, [['Model', 'QUICK median', 'FULL median', 'FULL p95', 'FULL size'], ...models.map((m, i) =>
    [m.name, `${bench(Object.values(quick.models)[i].cpu.median_ms)} ms`, `${bench(m.cpu.median_ms)} ms`,
      `${bench(m.cpu.p95_ms)} ms`, `${m.model_size_mb.toFixed(2)} MB`])], { fractions: [1.23, 1.03, 1.04, 1, 1] })
  text(slide, 'Choose the optimized FULL CNN for the laptop demo. It combines the highest FULL accuracy with the lowest median CPU time and smallest FULL export.', 75, 493, 1080, 105, 20, { color: green, bold: true })
}

{
  const slide = frame('Working local application', 'The selected experiment sets the dataset counts, model choices and prediction context.')
  await screenshot(slide, 'dashboard.png', 'Overview showing the FULL image counts and three available models', 73, 212, 552, 344)
  await screenshot(slide, 'detection.png', 'A real held-out leaf prediction from the FULL optimized CNN', 655, 212, 552, 344)
  text(slide, 'FULL overview', 74, 576, 518, 35, 17, { color: green, bold: true })
  text(slide, 'Live FULL CNN prediction', 656, 576, 521, 35, 17, { color: green, bold: true })
}

{
  const slide = frame('Analytics and interpretation', 'Validation curves, confusion matrices and per-class metrics remain inspectable.')
  await screenshot(slide, 'analytics.png', 'MobileNetV2 accuracy and loss curves with the fine-tuning stage', 73, 212, 696, 435)
  text(slide, 'Limits of the results', 817, 236, 370, 50, 23, { bold: true })
  text(slide, 'PlantVillage has controlled backgrounds and incomplete leaf grouping. The independent subset is still from the same corpus. Confidence ranks the available labels, and a field photo can receive an incorrect high score.', 817, 304, 363, 304, 19, { color: muted })
}

columns(frame('Conclusion and future work'), [
  ['Working release', 'Six evaluated models are available offline after setup, with the archived CNN available for research.'],
  ['Best laptop model', 'The optimized FULL CNN leads the FULL test and has the best measured latency and file size among FULL models.'],
  ['Next experiment', 'Collect independent field photos and assess calibration under variable lighting, backgrounds and devices.'],
], 192)

rows(frame('References', '', [datasetSource, mobileSource, resnetSource, kerasSource].join('\n')), [
  ['PlantVillage archive', 'Hughes and Salathé (2015), arXiv:1511.08060. Dataset classes and leaf-group metadata accompany the PlantVillage archive.'],
  ['PlantVillage study', 'Mohanty, Hughes and Salathé (2016). Frontiers in Plant Science, 7, 1419. DOI 10.3389/fpls.2016.01419.'],
  ['Model architectures', 'He et al. (2016), CVPR, DOI 10.1109/CVPR.2016.90. Sandler et al. (2018), CVPR, DOI 10.1109/CVPR.2018.00474.'],
  ['Training reference', 'Keras, Transfer Learning and Fine-tuning. keras.io/guides/transfer_learning/.'],
], 172)

{
  const slide = frame('Thank you')
  text(slide, 'Questions and live demonstration', 75, 256, 1110, 92, 31, { color: green, bold: true })
  text(slide, `${student.name} · ${student.roll_number}\n${student.university}`, 76, 375, 1090, 155, 22, { color: muted })
}

if (presentation.slides.items.length !== 22) throw new Error('Expected 22 slides')
await (await PresentationFile.exportPptx(presentation)).save(target)
console.log(`Wrote ${presentation.slides.items.length} editable slides to ${target}`)
