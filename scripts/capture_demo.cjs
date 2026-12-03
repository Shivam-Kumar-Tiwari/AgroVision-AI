const assert = require('node:assert/strict')
const path = require('node:path')
const fs = require('node:fs/promises')
const { spawn, spawnSync } = require('node:child_process')
const { chromium } = require(process.env.AGROVISION_PLAYWRIGHT || 'playwright')

const workspace = path.resolve(__dirname, '..')
const root = process.env.AGROVISION_QA_ROOT || workspace
const out = process.env.AGROVISION_QA_OUTPUT || path.join(root, 'docs', 'screenshots')
const port = 8765
const address = process.env.AGROVISION_QA_URL || `http://127.0.0.1:${port}`
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function run() {
  await fs.mkdir(out, { recursive: true })
  const python = path.join(workspace, '.venv', 'Scripts', 'python.exe')
  const bootstrap = process.env.AGROVISION_QA_BOOTSTRAP === '1'
  const command = bootstrap ? 'powershell.exe' : python
  const args = bootstrap
    ? ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', path.join(root, 'scripts', 'start.ps1'), '-Bootstrap', '-Port', String(port)]
    : ['-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', String(port)]
  const server = process.env.AGROVISION_QA_URL ? null : spawn(command, args, {
    cwd: root, windowsHide: true, stdio: 'ignore',
    env: { ...process.env, TF_CPP_MIN_LOG_LEVEL: '3', TF_NUM_INTRAOP_THREADS: '4', TF_NUM_INTEROP_THREADS: '2' },
  })
  let browser
  try {
    let health
    for (let i = 0; i < 30 && !health; i++) {
      const response = await fetch(`${address}/api/health`).catch(() => null)
      if (response?.ok) health = await response.json()
      else await pause(500)
    }
    assert.equal(health?.status, 'ok')
    const inventory = await fetch(`${address}/api/experiments`).then((response) => response.json())
    browser = await chromium.launch({
      executablePath: process.env.AGROVISION_BROWSER,
      headless: true,
      args: ['--disable-background-networking', '--no-first-run'],
    })
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
    const runtimeErrors = []
    page.on('pageerror', (error) => runtimeErrors.push(error.stack || error.message))
    await page.context().route('**/*', (route) => {
      const url = route.request().url()
      return url.startsWith(address) || url.startsWith('blob:') ? route.continue() : route.abort()
    })
    await page.goto(address)
    await page.getByRole('heading', { name: 'Model availability' }).waitFor()
    await page.getByText('API online').waitFor()
    await page.getByText('MobileNetV2', { exact: true }).waitFor()
    const experiments = [...inventory.experiments].sort((a, b) => (b.id === inventory.default_id) - (a.id === inventory.default_id))
    if (experiments.length > 1) {
      assert.equal(inventory.default_id, experiments.find((item) => item.mode === 'FULL').id)
      await page.getByText('54,284', { exact: true }).waitFor()
    }
    await page.screenshot({ path: path.join(out, 'dashboard.png'), animations: 'disabled' })
    await page.getByRole('link', { name: 'Analyze a leaf' }).click()
    await page.getByRole('heading', { name: 'Leaf detection', exact: true }).waitFor()
    await page.getByRole('button', { name: 'Analyze leaf', exact: true }).waitFor()
    assert(await page.getByRole('button', { name: 'Analyze leaf', exact: true }).isDisabled())
    const verified = { experiment_id: health.experiment_id, browser: 'Chromium', offline_assets: true, model_prediction: null, predictions: [] }
    const experimentSelect = page.getByRole('combobox', { name: 'Experiment', exact: true })
    for (const experiment of experiments) {
      if (!experiment.installed_models) continue
      const filter = `?experiment_id=${encodeURIComponent(experiment.id)}`
      const models = await fetch(`${address}/api/models${filter}`).then((response) => response.json())
      const installed = models.filter((model) => ['installed', 'ready'].includes(model.status))
      await experimentSelect.selectOption(experiment.id)
      await page.getByText(`${experiment.mode} experiment.`, { exact: true }).waitFor()
      const sampleSelect = page.getByLabel('Held-out sample')
      await sampleSelect.waitFor()
      const evaluation = await fetch(`${address}/api/dataset${filter}`).then((response) => response.json())
      const sample = evaluation.samples.find((item) => item.class_id === 'Tomato___Early_blight') || evaluation.samples[0]
      await sampleSelect.selectOption(sample.filename)
      await page.getByAltText('Selected leaf for analysis').waitFor()
      const runButton = page.getByRole('button', { name: 'Analyze leaf', exact: true })
      const selector = page.getByLabel('Classification model')
      for (const model of installed) {
        await selector.selectOption(model.id, { timeout: 90000 })
        const responsePromise = page.waitForResponse((response) => response.url().endsWith('/api/predict'), { timeout: 90000 })
        await runButton.click()
        const response = await responsePromise
        assert(response.ok(), await response.text())
        const result = { expected: sample.class_id, ...await response.json() }
        assert.equal(result.model_id, model.id)
        assert.equal(result.experiment_id, experiment.id)
        assert.equal(result.top_predictions.length, 3)
        verified.predictions.push(result)
        await page.getByRole('heading', { name: 'Top predictions' }).waitFor()
        if ((!verified.model_prediction && experiments.length === 1)
            || (experiment.id === inventory.default_id && model.id === 'custom_cnn')) {
          verified.model_prediction = result
          await page.evaluate(() => window.scrollTo(0, 0))
          await page.screenshot({ path: path.join(out, 'detection.png'), animations: 'disabled' })
        }
      }
      if (experiment.mode === 'FULL') {
        await page.getByLabel('Choose leaf image').setInputFiles({
          name: 'damaged.png', mimeType: 'image/png', buffer: Buffer.from('damaged image'),
        })
        await runButton.click()
        await page.getByRole('alert').filter({ hasText: /unreadable, damaged/ }).waitFor()
      }
    }
    if (!health.installed_models) {
      await page.getByText('Import an evaluated model to enable analysis.', { exact: false }).waitFor()
      await page.screenshot({ path: path.join(out, 'detection.png'), animations: 'disabled' })
    }
    await page.getByRole('link', { name: 'Analytics' }).click()
    await page.getByRole('heading', { name: health.installed_models ? 'Confusion matrix' : 'Evaluation pending' }).waitFor()
    const quick = experiments.find((item) => item.mode === 'QUICK')
    const full = experiments.find((item) => item.mode === 'FULL')
    if (quick && health.installed_models === 3) {
      await experimentSelect.selectOption(quick.id)
      await page.getByLabel('Evaluated model').selectOption('custom_cnn_baseline')
      await page.getByText(/1,686 test images/).waitFor()
    }
    if (full) {
      await experimentSelect.selectOption(full.id)
      await page.getByLabel('Evaluated model').selectOption('mobilenetv2')
      await page.getByText('Frozen head through epoch 15.', { exact: false }).waitFor()
      await page.getByRole('heading', { name: 'Evaluation subsets' }).waitFor()
      await page.getByRole('heading', { name: 'Most frequent misclassifications' }).waitFor()
      await page.screenshot({ path: path.join(out, 'analytics.png'), animations: 'disabled' })
    }
    await page.getByRole('link', { name: 'Model comparison' }).click()
    await page.getByRole('heading', { name: /model scorecard/i }).first().waitFor()
    if (full) {
      await page.getByText('Highest FULL test accuracy', { exact: true }).waitFor()
      await page.getByRole('heading', { name: 'Original and optimized CNN' }).waitFor()
      await page.getByLabel('Chart metric').selectOption('macro_f1')
      const chart = page.getByRole('img', { name: 'Paired QUICK and FULL performance chart' })
      await chart.locator('.recharts-bar-rectangle path').first().waitFor()
      await page.locator('section').filter({ has: page.getByRole('heading', { name: 'Shared-test comparison' }) })
        .screenshot({ path: path.join(out, 'comparison.png'), animations: 'disabled' })
    }
    await page.getByRole('link', { name: 'Disease library' }).click()
    await page.getByText('38 categories', { exact: true }).waitFor()
    await page.getByRole('textbox', { name: 'Search conditions' }).fill('early blight')
    await page.getByText('2 categories', { exact: true }).waitFor()
    await page.getByRole('link', { name: 'About the project' }).click()
    await page.locator('.student').getByText('Shivam Kumar', { exact: true }).waitFor()
    await page.setViewportSize({ width: 390, height: 844 })
    assert(await page.locator('.student dd').evaluateAll((rows) => rows.every((row) => row.scrollWidth <= row.clientWidth + 1)))
    await page.getByRole('button', { name: 'Toggle navigation' }).click()
    await page.getByRole('link', { name: 'Overview' }).click()
    await page.getByRole('heading', { name: 'Smarter detection. Healthier plants.' }).waitFor()
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await page.screenshot({ path: path.join(out, 'mobile.png'), animations: 'disabled' })
    if (quick) {
      await experimentSelect.selectOption(quick.id)
      await page.getByText('11,227', { exact: true }).waitFor()
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    }
    if (full) {
      for (const [route, heading] of [['comparison', 'Shared-test comparison'], ['analytics', 'Confusion matrix']]) {
        await page.goto(`${address}/${route}`)
        await page.getByRole('heading', { name: heading, exact: true }).waitFor()
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${route} overflows on mobile`)
      }
    }
    assert.deepEqual(runtimeErrors, [])
    await fs.writeFile(path.join(process.env.AGROVISION_QA_OUTPUT || path.join(workspace, '.cache'), 'demo-verification.json'), JSON.stringify(verified, null, 2))
    console.log(`Browser verification passed (${verified.predictions.length} real predictions, external requests blocked).`)
  } finally {
    if (browser) await browser.close()
    if (bootstrap && server?.pid) spawnSync('taskkill.exe', ['/PID', String(server.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
    else server?.kill()
  }
}

run().catch((error) => { console.error(error); process.exitCode = 1 })
