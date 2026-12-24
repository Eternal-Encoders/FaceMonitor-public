// Из корня проекта с playwright-core и установленным Chrome запустите node tools/browser_platform.cjs .local-data/platform
// FM_BROWSER_MODEL задаёт явно сохранённую модель в отдельном профиле. Без переменной проверяется первый запуск.
const assert = require('node:assert/strict')
const { startServer, config, cleanup } = require('./browser_server.cjs')
const { randomUUID } = require('node:crypto')
const fs = require('node:fs')
const path = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const { chromium } = require('playwright-core')

const base = 'http://127.0.0.1:15174'
const pair = '.local-data/pair.mp4'
const model = process.env.FM_BROWSER_MODEL || 'afew'
const analyzed = new Map()
const result = {
  date: new Date(), config, model, savedChoice: Boolean(process.env.FM_BROWSER_MODEL),
  simulation: 'Внешние плееры заменены локальным HTML, выбор вкладки и её видео имитированы.',
  embeds: [], rejected: [], api: [], sessions: [], checks: [], screenshots: [], errors: [],
}

async function until(condition, message) {
  const deadline = Date.now() + 20000
  while (!await condition()) {
    if (result.errors.length) throw Error(result.errors[0])
    if (Date.now() >= deadline) throw Error(message)
    await delay(50)
  }
}

// Подмена доступна только в тестовой странице. Настоящая вкладка оператора не запрашивается.
function syntheticPicker() {
  if (window !== window.top) return
  const choices = ['cancel', 'window', 'browser', 'browser', 'browser', 'browser', 'browser', 'cancel']
  const tracks = []
  window.picker = { tracks, attempts: [], sockets: [] }
  // В Chrome событие Playwright framesent не всегда видит send(Blob).
  // Наблюдаем вызов на странице и передаём оригинальный объект без изменений.
  const send = WebSocket.prototype.send
  const calls = new WeakMap()
  WebSocket.prototype.send = function (body) {
    if (new URL(this.url).pathname === '/api/ws/capture') {
      if (!calls.has(this)) {
        const log = { sent: [], replies: 0, errors: [] }
        calls.set(this, log)
        window.picker.sockets.push(log)
        this.addEventListener('message', event => {
          const message = JSON.parse(event.data)
          if (message.type === 'frame') {
            log.replies++
            if (log.replies !== log.sent.length) log.errors.push('Нет соответствующего JPEG')
          }
        })
      }
      if (typeof body !== 'string') {
        const log = calls.get(this)
        if (log.replies !== log.sent.length) log.errors.push('Новый JPEG до ответа сервера')
        const packet = {}
        log.sent.push(packet)
        if (!(body instanceof Blob)) log.errors.push('Ожидался двоичный JPEG')
        else void body.arrayBuffer().then(async data => {
          const bytes = new DataView(data)
          if (body.type !== 'image/jpeg' || bytes.byteLength < 4 || bytes.getUint16(0) !== 0xffd8 ||
              bytes.getUint16(bytes.byteLength - 2) !== 0xffd9) log.errors.push('Некорректный JPEG')
          const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
          packet.sha256 = Array.from(hash, b => b.toString(16).padStart(2, '0')).join('')
        })
      }
    }
    return send.call(this, body)
  }
  navigator.mediaDevices.getDisplayMedia = async () => {
    const surface = choices.shift()
    window.picker.attempts.push(surface)
    if (surface === 'cancel') throw new DOMException('Выбор отменён', 'NotAllowedError')
    const source = window.picker.nextVideo
    window.picker.nextVideo = null
    const canvas = document.createElement('canvas')
    canvas.width = source ? 640 : 480
    canvas.height = source ? Math.round(640 * source.videoHeight / source.videoWidth) : 270
    const context = canvas.getContext('2d')
    const stream = canvas.captureStream(12)
    const [track] = stream.getVideoTracks()
    const settings = track.getSettings.bind(track)
    track.getSettings = () => ({ ...settings(), displaySurface: surface })
    tracks.push(track)
    let hue = 0
    const timer = setInterval(() => {
      if (track.readyState === 'ended') return clearInterval(timer)
      if (source) {
        if (source.readyState >= 2) context.drawImage(source, 0, 0, canvas.width, canvas.height)
        return
      }
      const gradient = context.createLinearGradient(0, 0, canvas.width, canvas.height)
      gradient.addColorStop(0, 'hsl(' + (hue += 7) + ' 80% 55%)')
      gradient.addColorStop(1, '#12233f')
      context.fillStyle = gradient
      context.fillRect(0, 0, canvas.width, canvas.height)
    }, 80)
    return stream
  }
}

async function observe(page) {
  await page.addInitScript(syntheticPicker)
  page.on('pageerror', error => result.errors.push(error.message))
  await page.route('**/*', route => {
    const request = route.request()
    const url = new URL(request.url())
    if (url.origin === base) {
      if (url.pathname.startsWith('/api/')) {
        result.api.push(request.method() + ' ' + url.pathname)
        if (result.file && request.method() === 'POST' && url.pathname === '/api/analysis/file' &&
            url.search === `?fps=5&model=${model}&device=cpu` && request.headers()['content-type']?.startsWith('multipart/form-data')) {
          result.file.requests++
          result.file.model = url.searchParams.get('model')
          const body = request.postDataBuffer()
          if (result.file.requests === 1 && !body?.includes('youtube.com') && !body?.includes('twitch.tv')) return route.continue()
        }
        if (request.method() !== 'GET' || url.pathname !== '/api/runtime' || url.search || request.postData()) {
          result.errors.push('Неожиданный HTTP-запрос к API')
          return route.abort()
        }
      }
      return route.continue()
    }
    if (request.resourceType() === 'document' && ['www.youtube.com', 'player.twitch.tv', 'clips.twitch.tv'].includes(url.hostname)) {
      const body = '<!doctype html><meta charset="utf-8"><style>body{display:grid;place-items:center;height:100vh;margin:0;background:#17212e;color:#b9c9de;font:18px system-ui}</style>' +
        '<body>Имитация плеера · ' + url.hostname + '</body>'
      return route.fulfill({ contentType: 'text/html; charset=utf-8', body })
    }
    if (url.href !== 'https://example.org/live') result.errors.push('Неожиданный внешний запрос к ' + url.hostname)
    return route.abort()
  })
  // Разрешены только служебный сокет Vite и прямое соединение с локальным обработчиком кадров.
  await page.routeWebSocket(/^wss?:\/\/(?!127\.0\.0\.1:15174\/(?:\?[^#]*|api\/ws\/capture)?$)/, socket => {
    result.errors.push('Неожиданный адрес WebSocket')
    return socket.close()
  })
  page.on('websocket', socket => {
    if (new URL(socket.url()).pathname === '/') return
    const session = { path: new URL(socket.url()).pathname, ready: false, jpeg: 0, frames: 0, closed: false }
    analyzed.set(session, new Map())
    result.sessions.push(session)
    if (socket.url() !== 'ws://127.0.0.1:15174/api/ws/capture') result.errors.push('Неверный путь WebSocket')
    socket.on('close', () => { session.closed = true })
    socket.on('framesent', ({ payload }) => {
      if (!session.settings) {
        try {
          assert.equal(typeof payload, 'string')
          const settings = JSON.parse(payload)
          assert.deepEqual(settings, { fps: 5, model, device: 'cpu' })
          session.settings = settings
        } catch { result.errors.push('Первое сообщение должно содержать только частоту, модель и устройство') }
        return
      }
      if (!session.ready || !Buffer.isBuffer(payload)) result.errors.push('Неверный тип сообщения')
    })
    socket.on('framereceived', ({ payload }) => {
      try {
        const event = JSON.parse(payload)
        if (event.type === 'ready' && session.settings && !session.ready) session.ready = true
        else if (event.type === 'frame' && session.ready && event.frameId === session.frames + 1 && Array.isArray(event.faces)) {
          session.frames++
          if (event.faces.length) analyzed.get(session).set(event.frameId, event)
        }
        else result.errors.push(event.message || 'Неожиданный ответ сервера захвата')
      } catch { result.errors.push('Ответ сервера захвата не является JSON') }
    })
  })
}

// Проверяем тот JPEG, который действительно отрисован. Во время чтения мог смениться кадр.
async function checkOverlay(tile, session) {
  const image = tile.locator('img.capture-frame')
  await until(async () => {
    const sample = await image.evaluate(async img => {
      const src = img.currentSrc
      if (!img.complete || !img.naturalWidth) return
      const data = await fetch(src).then(r => r.arrayBuffer()).catch(() => null)
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
      if (!data || src !== img.currentSrc) return
      const rect = img.getBoundingClientRect()
      const scale = Math.min(rect.width / img.naturalWidth, rect.height / img.naturalHeight)
      const width = img.naturalWidth * scale, height = img.naturalHeight * scale
      const boxes = Array.from(img.parentElement.querySelectorAll('.face-box'), box => {
        const b = box.getBoundingClientRect()
        return [b.x - rect.x - (rect.width - width) / 2, b.y - rect.y - (rect.height - height) / 2, b.width, b.height]
      })
      const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
      return { boxes, width, height, sha256: Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('') }
    })
    if (!sample?.boxes.length) return false
    const id = await tile.evaluate((_, { index, hash }) =>
      window.picker.sockets[index].sent.findIndex(item => item.sha256 === hash) + 1,
      { index: result.sessions.indexOf(session), hash: sample.sha256 })
    const reply = analyzed.get(session).get(id)
    if (!reply) return false
    const { frameId, faces } = reply
    assert.equal(sample.boxes.length, faces.length, 'Число рамок расходится с ответом на показанный JPEG')
    const delta = faces.flatMap(({ box }, i) => box.map((value, j) =>
      Math.abs(value * (j % 2 ? sample.height : sample.width) - sample.boxes[i][j])))
    // Учитываем толщину границ рамки и округление размеров при вёрстке.
    result.overlay = { frameId, sha256: sample.sha256, faces: faces.length, maxErrorPx: Math.max(...delta), tolerancePx: 3 }
    assert.ok(result.overlay.maxErrorPx <= result.overlay.tolerancePx, 'Рамки смещены относительно изображения')
    return true
  }, 'Не удалось сопоставить показанный JPEG с ответом сервера и рамками')
}

async function check(page, dir) {
  await observe(page)
  await page.goto(base, { waitUntil: 'domcontentloaded', timeout: 45000 })
  async function snapshot(file, caption) {
    await page.mouse.move(0, 0)
    // В журнале остаются измерения рамок и хеш. Лица с локального MP4 не сохраняем.
    const mask = file === 'parallel.png' ? [page.locator('video, img.capture-frame')] : []
    await page.screenshot({ path: path.join(dir, file), mask, maskColor: '#182736' })
    result.screenshots.push({ file, caption: 'Имитация. ' + caption })
  }
  const button = (parent, name) => parent.getByRole('button', { name, exact: true })
  const tiles = page.locator('article[data-source-id]')
  const input = page.locator('#stream-url')
  async function add(url) {
    const index = await tiles.count()
    await button(page, index ? 'Добавить поток' : 'Онлайн-поток').click()
    await input.fill(url)
    await button(page, 'Подключить').click()
    await input.waitFor({ state: 'detached' })
    const tile = tiles.nth(index)
    await tile.waitFor()
    return tile
  }
  await button(page, 'Онлайн-поток').click()
  for (const address of ['youtube.com/@name', 'twitch.tv/directory', 'youtube.com.example.org/watch?v=M7lc1UVf-VE', 'twitch.tv.example.org/test']) {
    await input.fill('https://' + address)
    await button(page, 'Подключить').click()
    const error = page.locator('#source-error')
    await error.waitFor()
    assert.equal(await tiles.count(), 0, 'Добавлена неподдерживаемая ссылка')
    result.rejected.push({ address, message: await error.innerText() })
  }
  await button(page, 'Отмена').click()
  await input.waitFor({ state: 'detached' })
  const start = tile => button(tile, 'Анализ вкладки')
  const confirm = tile => button(tile, 'Начать передачу')
  const disconnect = tile => button(tile, 'Отключить вкладку')
  const embed = tile => tile.locator('.platform-embed iframe')
  const youtube = 'https://www.youtube.com/watch?v=M7lc1UVf-VE'
  const twitch = 'https://www.twitch.tv/twitchdev'
  const yt = await add(youtube)
  const tv = await add(twitch + '?parent=example.org')
  for (const [tile, canonical, player] of [
    [yt, youtube, 'https://www.youtube.com/embed/M7lc1UVf-VE?autoplay=0&playsinline=1'],
    [tv, twitch, 'https://player.twitch.tv/?channel=twitchdev&parent=127.0.0.1&autoplay=false'],
  ]) {
    await start(tile).waitFor()
    const link = tile.getByRole('link', { name: 'Открыть на сайте' })
    assert.equal(await link.getAttribute('href'), canonical, 'Неверная ссылка на площадку')
    assert.equal(await embed(tile).getAttribute('src'), player, 'Неверный адрес плеера или parent')
    await until(() => page.frames().some(frame => frame.url() === player), 'Плеер не открыл локальный ответ')
    result.embeds.push({ canonical, player })
  }
  await snapshot('links.png', 'Адреса плееров проверены, обе страницы заменены локальным HTML.')
  async function stopped(tile, count) {
    await page.waitForFunction(n => window.picker.tracks.length === n &&
      window.picker.tracks.every(track => track.readyState === 'ended'), count)
    await embed(tile).waitFor()
    await start(tile).waitFor()
    assert.equal(await confirm(tile).count(), 0, 'После остановки осталось подтверждение передачи')
  }
  await start(yt).click()
  await yt.getByText(/Выбор вкладки отменён/).waitFor()
  await stopped(yt, 0)
  await start(yt).click()
  await yt.getByText(/Окно и экран целиком не принимаются/).waitFor()
  await stopped(yt, 1)
  async function pick(tile, action, tracks, stop, parallel = false) {
    const prior = result.sessions.length
    const actionName = await action.innerText()
    await action.click()
    await confirm(tile).waitFor()
    await until(() => confirm(tile).isEnabled(), 'Не готово подтверждение передачи')
    await delay(600)
    const check = { source: tile === yt ? 'YouTube' : 'Twitch', start: actionName,
      sessionsBeforeConfirm: result.sessions.length - prior, confirmed: parallel || Boolean(stop) }
    result.checks.push(check)
    assert.equal(check.sessionsBeforeConfirm, 0, 'Обнаружено соединение до подтверждения')
    if (tracks === 2) await snapshot('preview.png', 'Предпросмотр градиента до разрешения передачи.')
    if (check.confirmed) {
      await confirm(tile).click()
      await until(() => result.sessions[prior]?.frames >= 3, 'Нет трёх ответов анализа вкладки')
      const image = tile.locator('img.capture-frame')
      await image.waitFor()
      await until(() => image.evaluate(node => node.naturalWidth > 0), 'Браузер не показал проанализированный JPEG')
      if (parallel) return result.sessions[prior]
      if (tracks === 3) await snapshot('analysis.png', 'Локальный сервер анализирует синтетическую вкладку с градиентом.')
      check.stop = await stop.innerText()
      await stop.click()
      await until(() => result.sessions[prior].closed, 'Соединение захвата не закрылось')
    } else await disconnect(tile).click()
    await stopped(tile, tracks)
  }
  assert.equal(result.sessions.length, 0, 'Отмена или выбор окна открыли соединение')
  await pick(yt, start(yt), 2)
  await pick(yt, button(page, 'Запустить анализ'), 3, button(page, 'Остановить'))
  await pick(tv, start(tv), 4, disconnect(tv))
  // Общая кнопка в предыдущем сценарии выбрала YouTube. Очередь продолжается с Twitch.
  await button(page, 'Добавить поток').click()
  await page.getByText('Локальное видео', { exact: true }).click()
  await page.locator('input[type=file]').setInputFiles(pair)
  const file = page.locator('article[aria-label="pair.mp4"]')
  await until(() => file.locator('video').evaluate(video => video.readyState >= 2), 'Chrome не декодировал pair.mp4')
  await file.locator('video').evaluate(video => {
    video.loop = true
    window.picker.nextVideo = video
    return video.play()
  })
  result.file = { path: pair, requests: 0 }
  const globalStart = button(page, 'Запустить анализ')
  const first = await pick(tv, globalStart, 5, null, true)
  assert.equal(result.file.requests, 1, 'Общий запуск не передал файл одновременно с первой вкладкой')
  const before = first.frames
  const second = await pick(yt, globalStart, 6, null, true)
  assert.equal(result.sessions.length, 4, 'Повторный общий запуск создал лишнее соединение')
  const simultaneous = [first.frames, second.frames]
  await until(() => first.frames > simultaneous[0] && second.frames > simultaneous[1] &&
    !first.closed && !second.closed, 'Обе вкладки не работали одновременно')
  result.parallel = { beforeSecondStart: before, simultaneous, following: [first.frames, second.frames] }
  await file.locator('.expression-distribution').waitFor()
  assert.equal(result.file.requests, 1, 'Общий запуск должен анализировать файл только один раз')
  await checkOverlay(tv, first)
  result.parallel.hiddenHeight = await page.locator('.grid-viewport').evaluate(node => node.scrollHeight - node.clientHeight)
  assert.ok(result.parallel.hiddenHeight <= 1, 'Смешанная сетка из трёх источников не поместилась в окне 1680 × 1000')
  await snapshot('parallel.png', 'Вместо Twitch выбран локальный pair.mp4, вместо YouTube — градиент. MP4 также анализируется как файл.')
  await yt.getByRole('button', { name: /^Удалить источник YouTube/ }).click()
  await page.locator('article[data-provider=youtube]').waitFor({ state: 'detached' })
  await until(() => second.closed, 'Сокет удалённой плитки остался открыт')
  await page.waitForFunction(() => window.picker.tracks[5].readyState === 'ended' && window.picker.tracks[4].readyState === 'live')
  const afterRemoval = first.frames
  await until(() => first.frames >= afterRemoval + 3, 'После удаления второй вкладки остановилась первая')
  result.parallel.afterRemoval = afterRemoval
  result.parallel.beforeEnded = first.frames
  await page.evaluate(() => {
    const active = window.picker.tracks[4]
    active.stop()
    active.dispatchEvent(new Event('ended'))
  })
  await until(() => first.closed, 'Завершение захвата браузером не закрыло сокет')
  const remaining = page.locator('article[data-provider=twitch]')
  await stopped(remaining, 6)
  const distribution = remaining.locator('.expression-distribution')
  const summary = await distribution.getAttribute('aria-label')
  const repeat = file.locator('[aria-label="Повторить анализ pair.mp4"]')
  await repeat.waitFor({ state: 'attached', timeout: 60000 })
  const fileSummary = await file.locator('.expression-distribution').getAttribute('aria-label')
  await globalStart.click()
  await remaining.getByText(/Выбор вкладки отменён/).waitFor()
  await stopped(remaining, 6)
  assert.equal(await distribution.getAttribute('aria-label'), summary, 'Отмена повторного выбора сбросила доли')
  assert.equal(result.file.requests, 1, 'Повторный выбор запустил MP4 заново')
  assert.equal(await repeat.count(), 1, 'Повторный выбор сбросил завершённый анализ MP4')
  assert.equal(await file.locator('.expression-distribution').getAttribute('aria-label'), fileSummary, 'Доли MP4 изменились')
  result.file.completedAndPreserved = true
  result.parallel.distributionPreserved = true
  const unknown = await add('https://example.org/live')
  await unknown.locator('video').waitFor({ state: 'attached' })
  assert.equal(await unknown.locator('iframe').count() + await start(unknown).count(), 0, 'Неизвестный домен принят за платформу')
  result.unknown = 'Обычный видеоплеер'
  result.picker = await page.evaluate(() => ({
    attempts: window.picker.attempts, tracks: window.picker.tracks.map(track => track.readyState),
  }))
  assert.deepEqual(result.picker.attempts, ['cancel', 'window', ...Array(5).fill('browser'), 'cancel'], 'Лишний запрос на захват')
  assert.equal(result.sessions.length, 4, 'Ожидалось четыре подтверждённых сеанса')
  const logs = await page.evaluate(() => window.picker.sockets)
  assert.equal(logs.length, result.sessions.length)
  logs.forEach((log, index) => {
    const session = result.sessions[index]
    session.jpeg = log.sent.length
    assert.deepEqual(log.errors, [])
    assert.equal(log.replies, session.frames)
    assert.ok(log.sent.every(packet => packet.sha256))
    assert.ok(session.jpeg >= session.frames && session.jpeg <= session.frames + 1)
  })
  assert.deepEqual(result.errors, [], 'При проверке обнаружены ошибки')
}

function observeNativeSettings(page) {
  result.nativeRequests = []
  page.on('websocket', socket => {
    const endpoint = new URL(socket.url()).pathname
    if (!['/api/ws/capture', '/api/ws/mjpeg'].includes(endpoint)) return
    socket.once('framesent', ({ payload }) => {
      try {
        assert.equal(typeof payload, 'string')
        const settings = JSON.parse(payload)
        if (endpoint === '/api/ws/mjpeg' && settings.previewOnly) return
        assert.deepEqual([settings.fps, settings.model, settings.device], [5, model, 'cpu'])
        result.nativeRequests.push({ endpoint, fps: settings.fps, model: settings.model, device: settings.device })
      } catch {
        result.errors.push('Не подтверждены параметры анализа ' + endpoint)
      }
    })
  })
}

async function run() {
  const dir = process.argv[2]
  const native = process.argv[3] === '--native-tab'
  if (!dir || fs.existsSync(dir)) throw Error('Укажите новый каталог для результата')
  fs.mkdirSync(dir, { recursive: true })
  let browser
  try {
    await startServer(15174, 18004, native ? 'tools.cameras' : null)
    const status = await fetch(base + '/api/runtime').then(response => response.json())
    assert.ok(status.models.includes(model), 'Модель отсутствует в каталоге сервиса: ' + model)
    result.cpuProvider = status.cpuProvider
    if (config.openvino) assert.equal(result.cpuProvider, 'OpenVINO-CPU')
    // В отдельном пустом профиле Chrome разрешается только специально созданная тестовая вкладка.
    const title = 'FaceMonitor-test-' + randomUUID()
    if (native) {
      result.simulation = 'Штатный захват Chrome. Выбор автоматизирован для уникальной локальной тестовой страницы. Камера и плеер имитированы.'
    }
    browser = await chromium.launch({ channel: 'chrome', args: native ? ['--auto-select-tab-capture-source-by-title=' + title] : [] })
    result.chrome = browser.version()
    const context = await browser.newContext({ viewport: { width: 1680, height: 1000 }, serviceWorkers: 'block' })
    const page = await context.newPage()
    page.setDefaultTimeout(15000)
    if (result.savedChoice) await page.addInitScript(({ origin, model }) => {
      if (window === window.top && location.origin === origin) {
        localStorage.setItem('facemonitor.settings', JSON.stringify({ fps: 5, model, device: 'cpu', limitPreview: false }))
      }
    }, { origin: base, model })
    if (native) {
      const { checkNativeTab } = require('./native_tab.cjs')
      observeNativeSettings(page)
      await checkNativeTab({ page, title, base, result, until, dir })
      assert.deepEqual(result.nativeRequests.map(request => request.endpoint).sort(), ['/api/ws/capture', '/api/ws/mjpeg'])
    } else await check(page, dir)
    result.passed = true
  } catch (error) {
    result.passed = false
    result.errors.push(error.message)
    throw error
  } finally {
    await browser?.close()
    fs.writeFileSync(path.join(dir, 'result.json'), JSON.stringify(result, null, 2), { flag: 'wx' })
  }
}

run().catch(error => { console.error('Ошибка проверки платформ.', error.message); process.exitCode = 1 }).finally(cleanup)
