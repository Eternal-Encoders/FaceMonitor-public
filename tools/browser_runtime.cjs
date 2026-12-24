// Локальная камера с меткой времени APP15. Изображения и URL в журнал не записываются.
// node tools/browser_runtime.cjs <новая папка> [ID моделей через пробел или --all]
const assert = require('node:assert/strict')
const { execFileSync, spawn } = require('node:child_process')
const { createHash } = require('node:crypto')
const path = require('node:path')
const { createInterface } = require('node:readline')
const { python, startServer, config, cleanup } = require('./browser_server.cjs')
const fs = require('node:fs')
const { setTimeout: delay } = require('node:timers/promises')
const { chromium } = require('playwright-core')

const result = { date: new Date(), config, loaded: [], rejections: [], recovery: [], errors: [], passed: false }
const combinedModel = 'afew-portrait-eyes'

// Сопоставляем три источника — паспорт проекта, ответ загруженного экземпляра и файлы на диске.
function expectedProfiles(ids) {
  const script = [
    'import json,sys',
    'from backend.runtime import expected_profile',
    'print(json.dumps({key: expected_profile(key, "cpu") for key in sys.argv[1:]}))',
  ].join('\n')
  return JSON.parse(execFileSync(python, ['-B', '-c', script, ...ids], { encoding: 'utf8', windowsHide: true }))
}

async function verifyLoad(response, expected) {
  const selection = { model: expected.model, device: 'cpu' }
  assert.equal(response.status(), 200)
  assert.deepEqual(response.request().postDataJSON(), selection)
  const loaded = await response.json()
  assert.equal(loaded.provider, result.runtime.cpuProvider)
  assert.deepEqual(loaded.profile, expected)
  const entries = Object.entries(expected.sha256)
  assert.ok(entries.length >= 2, 'Ожидались хеши детектора и классификатора')
  for (const [file, digest] of entries) {
    assert.equal(path.basename(file), file)
    const bytes = fs.readFileSync(path.join('backend', 'weights', file))
    assert.equal(createHash('sha256').update(bytes).digest('hex'), digest, 'Изменился файл ' + file)
  }
  return { ...selection, ...loaded, verifiedFiles: entries.length }
}

// Сопоставляем реально загруженные веса совместного варианта с двумя отдельными опытами.
function verifyCombinedProfile(baseline, loaded) {
  const profiles = new Map(loaded.map(entry => [entry.model, entry.profile]))
  const combined = profiles.get(combinedModel)
  const eyes = profiles.get('afew-eyes')
  const portrait = profiles.get('afew-portrait')
  const localizer = profiles.get('afew-localizer')
  if (!combined || !eyes || !portrait || !localizer) return
  const original = new Set(Object.values(baseline.sha256))
  const changed = profile => Object.values(profile.sha256).filter(hash => !original.has(hash))
  const detector = changed(localizer), classifier = changed(portrait)
  assert.deepEqual([detector.length, classifier.length], [1, 1], 'Ожидалось по одному изменённому файлу весов')
  assert.notEqual(detector[0], classifier[0])
  assert.deepEqual(Object.values(combined.sha256).sort(), [...detector, ...classifier].sort())
  assert.equal(combined.geometry, eyes.geometry)
  assert.notEqual(combined.geometry, baseline.geometry)
  return { detector: detector[0], classifier: classifier[0], geometry: combined.geometry }
}

// Смещение каждой монотонной шкалы относительно Node оцениваем по самому короткому обмену из 30.
async function exchange(read) {
  const samples = []
  for (let i = 0; i < 30; i++) {
    const before = Number(process.hrtime.bigint()) / 1e6
    const observed = await read()
    const after = Number(process.hrtime.bigint()) / 1e6
    assert.ok(Number.isFinite(observed), 'Не получена метка часов')
    samples.push({ before, observed, after, offset: (before + after) / 2 - observed, rtt: after - before })
  }
  return samples.sort((a, b) => a.rtt - b.rtt)[0]
}

async function calibrate(page) {
  const clock = spawn(python, ['-B', '-u', '-c',
    'import sys,time\nfor _ in sys.stdin: print(time.monotonic_ns())'], { windowsHide: true })
  const lines = createInterface({ input: clock.stdout })
  const reader = lines[Symbol.asyncIterator]()
  try {
    const server = await exchange(async () => {
      clock.stdin.write('now\n')
      return Number((await reader.next()).value) / 1e6
    })
    const browser = await exchange(() => page.evaluate(() => performance.now()))
    return { server, browser, offset: browser.offset - server.offset }
  } finally {
    lines.close()
    clock.stdin.end()
  }
}

function monitorCamera() {
  const sessions = window.observations = []
  const packets = new Map()
  const labels = {
    happiness: 'Радость', neutral: 'Нейтральное', surprise: 'Удивление', anger: 'Злость',
    contempt: 'Презрение', disgust: 'Отвращение', fear: 'Страх', sadness: 'Грусть',
  }
  function stamp(jpeg) {
    const bytes = Uint8Array.from(atob(jpeg.slice(0, 48)), c => c.charCodeAt(0))
    const view = new DataView(bytes.buffer)
    if (view.getUint16(2) !== 0xffef || view.getUint32(6) !== 0x464d3031) throw Error('Нет APP15 FM01')
    const connection = String(view.getBigUint64(10))
    const tick = Number(view.getBigUint64(18))
    const emit = Number(view.getBigUint64(26)) / 1e6
    return { connection, tick, emit, key: connection + '/' + tick }
  }
  const send = WebSocket.prototype.send
  WebSocket.prototype.send = function (body) {
    if (new URL(this.url).pathname === '/api/ws/mjpeg') {
      const { previewOnly, fps, device, model, limit_preview } = JSON.parse(body)
      const session = { previewOnly, fps, device, model, limit_preview, closed: false, frames: 0, repeated: 0,
        faces: 0, repeatedFaces: 0, counts: Object.fromEntries(Object.keys(labels).map(key => [key, 0])), samples: [] }
      sessions.push(session)
      this.addEventListener('close', () => { session.closed = true })
      let received
      this.addEventListener('message', () => { received = performance.now() }, true)
      this.addEventListener('message', event => {
        const message = JSON.parse(event.data)
        if (message.type !== 'live_frame') return
        session.frames++
        if (previewOnly) return
        if (!message.analyzed) {
          session.repeated++
          session.repeatedFaces += message.faces.length
          return
        }
        const { key, ...marker } = stamp(message.jpeg)
        session.faces += message.faces.length
        for (const { expression } of message.faces) {
          if (!Object.hasOwn(labels, expression)) throw Error('Неизвестный класс модели')
          session.counts[expression]++
        }
        const sample = { ...marker, ingested: message.receivedNs / 1e6, superseded: message.superseded,
          received, faces: message.faces.length, cumulative: session.faces }
        session.samples.push(sample)
        packets.set(key, { sample, faces: message.faces, expected: { ...session.counts } })
      })
    }
    return send.call(this, body)
  }
  document.addEventListener('load', event => {
    const img = event.target
    if (!(img instanceof HTMLImageElement) || !img.matches('img.mjpeg-preview') || !img.naturalWidth) return
    const src = img.currentSrc
    const { key } = stamp(src.slice(src.indexOf(',') + 1))
    const entry = packets.get(key)
    if (!entry || entry.sample.loaded !== undefined) return
    const { sample, faces, expected } = entry
    sample.loaded = performance.now()
    requestAnimationFrame(() => {
      if (img.currentSrc !== src || !img.isConnected) return
      sample.firstRaf = performance.now()
      requestAnimationFrame(() => {
        if (img.currentSrc !== src || !img.isConnected || document.visibilityState !== 'visible') return
        const time = performance.now()
        const rect = img.getBoundingClientRect()
        if (!rect.width || !rect.height || rect.bottom < 0 || rect.top >= innerHeight) return
        sample.secondRaf = time
        const tile = img.closest('article')
        const scale = Math.min(rect.width / img.naturalWidth, rect.height / img.naturalHeight)
        const width = img.naturalWidth * scale, height = img.naturalHeight * scale
        const elements = [...tile.querySelectorAll('.face-box')]
        const boxes = elements.map(element => {
          const box = element.getBoundingClientRect()
          return [box.x - rect.x - (rect.width - width) / 2, box.y - rect.y - (rect.height - height) / 2,
            box.width, box.height]
        })
        sample.boxes = boxes.length
        if (faces.length === boxes.length) {
          sample.labels = faces.every(({ expression }, i) =>
            elements[i].querySelector('.face-label')?.innerText === labels[expression])
          sample.maxErrorPx = Math.max(0, ...faces.flatMap(({ box }, i) => box.map((value, j) =>
            Math.abs(value * (j % 2 ? height : width) - boxes[i][j]))))
        }
        const segments = [...tile.querySelectorAll('.expression-distribution span')]
        sample.counted = segments.reduce((sum, segment) => sum + Number(segment.style.flexGrow), 0)
        sample.distribution = Object.entries(expected).every(([id, total]) =>
          Number(segments.find(s => s.dataset.expression === id)?.style.flexGrow || '0') === total)
      })
    })
  }, true)
}

function summary(values) {
  assert.ok(values.length > 0, 'Нет наблюдений задержки')
  const xs = [...values].sort((a, b) => a - b)
  function quantile(p) {
    const i = (xs.length - 1) * p
    return xs[Math.floor(i)] + (i % 1) * (xs[Math.ceil(i)] - xs[Math.floor(i)])
  }
  return { n: xs.length, min: xs[0], p50: quantile(0.5), p95: quantile(0.95), max: xs.at(-1) }
}

function evaluate(session, offset) {
  assert.ok(session.closed, 'Открытый сокет после остановки')
  assert.deepEqual([session.device, session.fps, session.limit_preview], ['cpu', 5, false])
  assert.equal(new Set(session.samples.map(row => row.connection)).size, 1)
  assert.ok(session.samples.every((row, i, rows) => i === 0 || row.tick > rows[i - 1].tick), 'Повтор кадра')
  // Считаем первые 30 ответов, затем ждём следующие два ответа для завершения отрисовки.
  const samples = session.samples.slice(0, 30)
  const visible = samples.filter(row => row.secondRaf !== undefined)
  assert.ok(samples.every(row => row.ingested >= row.emit && row.received + offset >= row.ingested),
    'Метка приёма сервером вне интервала от источника до браузера')
  const receive = summary(samples.map(row => row.received + offset - row.emit))
  const paint = summary(visible.map(row => row.secondRaf + offset - row.emit))
  assert.ok(receive.min >= 0 && paint.min >= 0, 'Проверьте привязку часов к генератору')
  assert.ok(visible.length >= 25 && visible.some(row => row.faces > 0), 'Недостаточно кадров с двумя rAF')
  assert.ok(visible.every(row => row.faces === row.boxes && row.maxErrorPx <= 3), 'Рамки расходятся с JPEG')
  assert.ok(visible.every(row => row.labels && row.distribution && row.counted === row.cumulative),
    'Подписи рамок или счётчик шкалы расходятся с анализом')
  assert.ok(session.repeatedFaces > 0 && session.repeated > 0, 'Нет кадров повторного предпросмотра')
  return {
    model: session.model, n: samples.length, visible: visible.length, maxErrorPx: Math.max(...visible.map(row => row.maxErrorPx)),
    receiveMs: receive, secondRafMs: paint, uiMs: summary(visible.map(row => row.secondRaf - row.received)),
  }
}

async function checkNarrowCatalog(page, model, dir) {
  const options = page.locator('.model-option[data-model-id]')
  const initialLabel = (await model.innerText()).trim()
  await model.click()
  await options.first().waitFor()
  const menu = await options.evaluateAll(items => items.map(item => {
    const rect = item.getBoundingClientRect()
    return {
      id: item.dataset.modelId, label: item.firstElementChild.innerText.trim(),
      note: item.querySelector('.model-option-note')?.innerText.trim() || '',
      fits: rect.left >= 0 && rect.right <= innerWidth && item.scrollWidth <= item.clientWidth + 1,
    }
  }))
  assert.deepEqual(menu.map(item => item.id), result.runtime.models, 'Список не совпал с каталогом сервера')
  assert.ok(menu.every(item => item.fits), 'Пункты меню выходят за границу экрана')
  await page.screenshot({ path: dir + '/models-narrow.png' })
  const experimental = new Set(['afew-adapted', 'afew-portrait', 'afew-localizer', combinedModel])
  let captured = false
  // Сверяем точный вариант AFEW, затем возвращаемся к нему без сохранения.
  const initial = menu.findIndex(row => row.id === result.plan[0])
  assert.equal(initialLabel, menu[initial].label, 'Выбрана другая модель по умолчанию')
  const order = menu.map((_, index) => index).filter(index => index !== initial)
  order.push(initial)
  for (const [step, index] of order.entries()) {
    const row = menu[index]
    if (step) await model.click()
    await options.nth(index).click()
    await options.first().waitFor({ state: 'hidden' })
    assert.equal((await model.innerText()).trim(), row.label)
    const note = page.locator('#model-note')
    if (experimental.has(row.id)) {
      assert.match(row.note, /Эксперимент/)
      assert.equal((await note.innerText()).trim(), row.note)
      if (row.id === combinedModel) {
        assert.match(row.label, /глаз/)
        assert.match(row.note, /EasyPortrait.*YuNet.*AFEW/)
        await page.screenshot({ path: dir + '/portrait-eyes-narrow.png' })
      }
      if (!captured) {
        await page.screenshot({ path: dir + '/experimental-narrow.png' })
        captured = true
      }
    } else {
      assert.equal(row.note, '')
      assert.equal(await note.count(), 0)
    }
    row.selectionFits = await model.evaluate(button => {
      const value = button.querySelector('.model-value')
      const rect = value.getBoundingClientRect()
      const form = button.closest('form')
      if (form.scrollWidth > form.clientWidth || document.documentElement.scrollWidth > innerWidth) return false
      for (let parent = value.parentElement; parent; parent = parent.parentElement) {
        if (parent === button || getComputedStyle(parent).overflowX !== 'visible') {
          const bounds = parent.getBoundingClientRect()
          if (rect.left < bounds.left - 1 || rect.right > bounds.right + 1) return false
        }
        if (parent === button) break
      }
      return rect.width > 0
    })
    assert.ok(row.selectionFits, 'Название выбранной модели обрезано: ' + row.id)
  }
  return menu
}

async function check(page, dir, base, extraModels) {
  page.on('pageerror', error => result.errors.push(error.message))
  await page.route('**/*', route => new URL(route.request().url()).origin === base ? route.continue() : route.abort())
  await page.addInitScript(monitorCamera)
  await page.goto(base, { waitUntil: 'domcontentloaded' })
  const button = name => page.getByRole('button', { name, exact: true })
  const model = page.locator('#settings-form [aria-labelledby="model-label"]')
  const device = page.locator('#settings-form [aria-labelledby="device-label"]')
  const settings = button('Настройки')
  const storage = () => page.evaluate(() => JSON.parse(localStorage.getItem('facemonitor.settings') || 'null'))
  const waitLoad = () => page.waitForResponse(r => r.url() === base + '/api/runtime/load')
  const openCamera = async () => {
    await button('Онлайн-поток').press('Enter')
    await page.locator('#stream-url').fill('http://127.0.0.1:8766/2.mjpg')
    await button('Подключить').press('Enter')
    await page.waitForFunction(() => document.querySelector('img.mjpeg-preview')?.naturalWidth > 0)
  }
  await page.locator('.runtime-load').waitFor()
  result.runtime = await page.evaluate(() => fetch('/api/runtime').then(r => r.json()))
  if (config.openvino) assert.equal(result.runtime.cpuProvider, 'OpenVINO-CPU')
  const all = extraModels.length === 1 && extraModels[0] === '--all'
  const requested = all ? result.runtime.models : extraModels
  const ids = new Set(['afew', 'vgaf', ...requested])
  // В полной серии сначала проверяем каждое из изменений по отдельности.
  if (all && ids.delete(combinedModel)) ids.add(combinedModel)
  const plan = [...ids]
  for (const id of plan) assert.ok(result.runtime.models.includes(id), 'Модель отсутствует в каталоге сервиса: ' + id)
  const profiles = expectedProfiles(plan)
  result.plan = plan
  await settings.press('Enter')
  await device.waitFor()
  const expected = result.runtime.cpuProvider === 'OpenVINO-CPU' ? 'CPU · OpenVINO' : 'CPU · ONNX Runtime'
  assert.equal((await device.innerText()).trim(), expected)
  await page.screenshot({ path: dir + '/settings.png' })
  await page.setViewportSize({ width: 390, height: 844 })
  await delay(250)
  result.narrow = await page.locator('#settings-form').evaluate(form => ({
    width: form.clientWidth, overflow: form.scrollWidth - form.clientWidth,
    pageOverflow: document.documentElement.scrollWidth - innerWidth,
  }))
  await page.screenshot({ path: dir + '/settings-narrow.png' })
  assert.equal(result.narrow.overflow, 0)
  assert.equal(result.narrow.pageOverflow, 0)
  result.narrow.models = await checkNarrowCatalog(page, model, dir)
  await page.keyboard.press('Escape')
  await model.waitFor({ state: 'detached' })
  assert.equal(await storage(), null, 'Просмотр списка изменил настройки')
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.mouse.move(0, 0)
  await openCamera()
  result.before = await calibrate(page)
  await button('Запустить анализ').press('Enter')
  const waitFrames = modelId => page.waitForFunction(id =>
    window.observations.some(session => !session.closed && session.model === id && session.samples.length >= 32), modelId)
  await waitFrames(plan[0])
  let selectedLabel
  for (let i = 1; i < plan.length; i++) {
    const target = plan[i], previous = plan[i - 1]
    await settings.press('Enter')
    const original = (await model.innerText()).trim()
    // В текущей конфигурации Контур UI пробел раскрывает меню без навигационного выделения.
    await model.press('Space')
    const index = result.runtime.models.indexOf(target)
    await page.locator('.model-option[data-model-id]').nth(index).waitFor()
    for (let n = 0; n <= index; n++) await page.keyboard.press('ArrowDown')
    await page.keyboard.press('Enter')
    selectedLabel = (await model.innerText()).trim()
    assert.ok(selectedLabel && selectedLabel !== original, 'Не удалось выбрать модель ' + target)
    assert.equal(selectedLabel, result.narrow.models[index].label)
    if (target === 'vgaf') assert.match(selectedLabel, /VGAF/)
    await page.getByText('Сохранение перезапустит анализ MP4 и MJPEG.').waitFor()
    const saved = await storage()
    const provider = result.runtime.cpuProvider
    const profile = profiles[target]
    const invalid = [
      ['provider', { provider: 'не тот обработчик', profile }, /не подтвердил выбранный обработчик/],
      ['model', { provider, profile: profiles[previous] }, /не подтвердил выбранную модель/],
      ['device', { provider, profile: { ...profile, device: 'gpu' } }, /не подтвердил выбранное устройство/],
      ['sha256', { provider, profile: { ...profile, sha256: {
        ...profile.sha256, [Object.keys(profile.sha256)[0]]: 'ошибка',
      } } }, /некорректные параметры модели/],
    ]
    for (const [field, json, error] of invalid) {
      await page.route('**/api/runtime/load', route => route.fulfill({ json }), { times: 1 })
      const request = waitLoad()
      await button('Сохранить').press('Enter')
      const response = await request
      assert.deepEqual(response.request().postDataJSON(), { model: target, device: 'cpu' })
      await page.getByText(error).waitFor()
      const frames = await page.evaluate(() => window.observations.at(-1).frames)
      await page.waitForFunction(([id, n]) => {
        const active = window.observations.at(-1)
        return active.model === id && !active.closed && active.frames > n
      }, [previous, frames])
      assert.deepEqual(await storage(), saved)
      result.rejections.push({ field, target, previous, provider: json.provider, returnedModel: json.profile.model,
        returnedDevice: json.profile.device, storagePreserved: true, streamContinued: true })
    }
    result.keptOnError = true
    const loaded = waitLoad()
    await button('Сохранить').press('Enter')
    const verified = await verifyLoad(await loaded, profile)
    result.loaded.push({ ...verified, label: selectedLabel })
    await model.waitFor({ state: 'detached' })
    assert.equal((await storage()).model, target)
    await waitFrames(target)
  }
  result.after = await calibrate(page)
  await button('Остановить').press('Enter')
  await page.waitForFunction(() => {
    const preview = window.observations.at(-1)
    return preview.previewOnly && !preview.closed && preview.frames >= 2 &&
      window.observations.slice(0, -1).every(s => s.closed)
  })
  result.connections = await page.evaluate(() => window.observations.map(({ previewOnly, model, closed, frames }) =>
    ({ previewOnly, model, closed, frames })))
  result.sessions = await page.evaluate(() => window.observations.filter(s => !s.previewOnly))
  assert.deepEqual(result.sessions.map(s => s.model), plan)
  result.combinedProfile = verifyCombinedProfile(profiles.afew, result.loaded)
  await page.reload({ waitUntil: 'domcontentloaded' })
  await page.locator('.runtime-load').waitFor()
  await settings.click()
  assert.equal((await model.innerText()).trim(), selectedLabel)
  await page.screenshot({ path: dir + '/selected-model.png' })
  result.restored = true
  // Сохранённая ранее модель больше недоступна на сервере. Лишние и неизвестные ID скрыты.
  await page.route('**/api/runtime', route => route.fulfill({
    json: { ...result.runtime, models: ['afew', 'afew', 'unknown', 123] },
  }))
  await page.getByText('Сохранённая модель недоступна.', { exact: false }).waitFor()
  assert.equal((await model.innerText()).trim(), 'Выберите модель')
  assert.equal(await page.locator('#model-note').count(), 0)
  assert.equal(await button('Сохранить').isDisabled(), true)
  await model.click()
  const fallback = page.getByText('EfficientNet-B0 · AFEW', { exact: true })
  await fallback.waitFor()
  assert.deepEqual(await page.locator('.model-option').evaluateAll(rows => rows.map(row => row.dataset.modelId)), ['afew'])
  assert.equal(await fallback.count(), 1)
  assert.equal(await page.getByText('unknown', { exact: true }).count(), 0)
  await fallback.click()
  assert.equal(await button('Сохранить').isEnabled(), true)
  await button('Отмена').click()
  await settings.click()
  assert.equal((await model.innerText()).trim(), 'Выберите модель')
  assert.equal((await storage()).model, plan.at(-1))
  result.reducedCatalog = true
  await button('Отмена').click()
  // Две причины недоступности при старте — исчезнувшая модель и устаревший ID в хранилище.
  for (const id of [plan.at(-1), 'retired-local-id']) {
    const saved = { model: id, device: 'cpu', fps: 7, limitPreview: true, extra: { preserve: true } }
    await page.evaluate(value => {
      localStorage.setItem('facemonitor.settings', JSON.stringify(value))
      localStorage.setItem('test-marker', 'keep')
    }, saved)
    await page.reload({ waitUntil: 'domcontentloaded' })
    await page.locator('.runtime-load').waitFor()
    const warning = page.locator('.workspace-status[role="alert"]').getByText('Модель недоступна.', { exact: false })
    await warning.waitFor()
    await settings.press('Enter')
    await page.getByText('Сохранённая модель недоступна.', { exact: false }).waitFor()
    assert.equal((await model.innerText()).trim(), 'Выберите модель')
    assert.equal(await button('Сохранить').isDisabled(), true)
    if (id === plan.at(-1)) await page.screenshot({ path: dir + '/missing-model.png' })
    await button('Отмена').press('Enter')
    await model.waitFor({ state: 'detached' })
    assert.deepEqual(await storage(), saved)
    await openCamera()
    assert.equal(await button('Запустить анализ').isDisabled(), true)
    await warning.waitFor()
    const onlyPreview = await page.evaluate(() => window.observations.length > 0 &&
      window.observations.every(s => s.previewOnly && s.fps === 7 && s.limit_preview))
    assert.ok(onlyPreview, 'Ожидался только предпросмотр с сохранённой частотой')
    await settings.click()
    await model.click()
    await fallback.click()
    const request = waitLoad()
    await button('Сохранить').click()
    const verified = await verifyLoad(await request, profiles.afew)
    await model.waitFor({ state: 'detached' })
    await warning.waitFor({ state: 'detached' })
    assert.deepEqual(await storage(), { ...saved, model: 'afew' })
    assert.equal(await page.evaluate(() => localStorage.getItem('test-marker')), 'keep')
    assert.equal(await page.evaluate(() => window.observations.every(s => s.previewOnly)), true)
    await button('Запустить анализ').press('Enter')
    await page.waitForFunction(() => window.observations.some(s =>
      s.model === 'afew' && s.device === 'cpu' && s.limit_preview && s.fps === 7 && s.samples.length >= 2))
    await button('Остановить').press('Enter')
    result.recovery.push({ missing: id, onlyPreview, storagePreserved: true, verified, started: true })
  }
  await settings.click()
  await page.route('**/api/runtime', route => route.fulfill({
    json: { ...result.runtime, cpuProvider: 'unknown', cpuLoad: -1 },
  }))
  await page.getByText('Не удалось получить сведения об обработчиках.').waitFor()
  assert.equal(await page.locator('.runtime-load').count(), 0)
  result.invalidRuntime = true
  result.summary = result.sessions.map(session => evaluate(session, (result.before.offset + result.after.offset) / 2))
  assert.deepEqual(result.errors, [])
}

async function run() {
  const dir = process.argv[2]
  if (!dir || fs.existsSync(dir) || fs.existsSync('.local-data/pause-first')) throw Error('Проверьте каталог и маркер паузы')
  fs.mkdirSync(dir, { recursive: true })
  let browser, page
  try {
    const base = await startServer(15175, 18005, 'tools.replay')
    browser = await chromium.launch({ channel: 'chrome' })
    result.chrome = browser.version()
    page = await browser.newPage({ viewport: { width: 1440, height: 900 }, serviceWorkers: 'block' })
    page.setDefaultTimeout(20000)
    page.setDefaultNavigationTimeout(60000)
    await check(page, dir, base, process.argv.slice(3))
    result.passed = true
  } catch (error) {
    result.errors.push(error.message)
    if (page && !result.sessions) result.sessions = await page.evaluate(() => window.observations).catch(() => undefined)
    throw error
  } finally {
    await browser?.close()
    fs.writeFileSync(dir + '/result.json', JSON.stringify(result, null, 2), { flag: 'wx' })
  }
}

run().catch(error => { console.error(error.message); process.exitCode = 1 }).finally(cleanup)
