// В отдельном профиле Chrome вместо физического устройства используем кадры pair.mp4.
const assert = require('node:assert/strict')
const { execFileSync } = require('node:child_process')
const fs = require('node:fs')
const path = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const { chromium } = require('playwright-core')
const { python, startServer, config, cleanup } = require('./browser_server.cjs')

function prepareVideo(file) {
  execFileSync(python, ['-B', '-c', `
import cv2, sys
video = cv2.VideoCapture('.local-data/pair.mp4')
with open(sys.argv[1], 'xb') as out:
    out.write(b'YUV4MPEG2 W768 H432 F12:1 Ip A1:1 C420jpeg\\n')
    for _ in range(24):
        ok, frame = video.read()
        if not ok or frame.shape[:2] != (432, 768):
            raise ValueError('Нужен файл .local-data/pair.mp4 размером 768 на 432')
        out.write(b'FRAME\\n')
        out.write(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes())
video.release()
`, file], { windowsHide: true })
}

async function run() {
  const dir = process.argv[2]
  if (!dir || fs.existsSync(dir)) throw Error('Укажите новый каталог для проверки веб-камеры')
  fs.mkdirSync(dir, { recursive: true })
  const file = path.resolve(dir, 'camera.y4m')
  const result = { date: new Date(), config, source: 'pair.mp4, виртуальная камера Chrome', sessions: [], errors: [], passed: false }
  let browser, page
  try {
    prepareVideo(file)
    const base = await startServer(15176, 18006)
    browser = await chromium.launch({ channel: 'chrome', args: [
      '--use-fake-device-for-media-stream', '--use-file-for-fake-video-capture=' + file,
    ] })
    result.chrome = browser.version()
    const context = await browser.newContext({ viewport: { width: 320, height: 720 }, serviceWorkers: 'block' })
    await context.grantPermissions([], { origin: base })
    page = await context.newPage()
    page.setDefaultTimeout(15000)
    // Устанавливаем соответствие отправленного JPEG и видимого изображения даже при смене кадра.
    await page.addInitScript(() => {
      const sent = new WeakMap()
      window.frameIds = new Map()
      const send = WebSocket.prototype.send
      WebSocket.prototype.send = function (data) {
        if (data instanceof Blob && new URL(this.url).pathname === '/api/ws/capture') {
          this.sequence = (this.sequence ?? 0) + 1
          sent.set(data, this.sequence)
        }
        return send.call(this, data)
      }
      const create = URL.createObjectURL
      URL.createObjectURL = blob => {
        const url = create(blob)
        if (sent.has(blob)) window.frameIds.set(url, sent.get(blob))
        return url
      }
    })
    page.on('pageerror', error => result.errors.push(error.message))
    page.on('websocket', socket => {
      if (new URL(socket.url()).pathname !== '/api/ws/capture') return
      const session = { frames: 0, closed: false, expressions: [] }
      result.sessions.push(session)
      socket.once('framesent', ({ payload }) => { session.settings = JSON.parse(payload) })
      socket.on('framereceived', ({ payload }) => {
        const reply = JSON.parse(payload)
        if (reply.type === 'frame') {
          session.frames++
          session.expressions.push(reply.faces.map(face => face.expression))
        }
        if (reply.type === 'error') result.errors.push(reply.message)
      })
      socket.on('close', () => { session.closed = true })
    })
    const button = name => page.getByRole('button', { name, exact: true })
    const tile = page.locator('article[data-provider=webcam]')
    await page.goto(base)
    await button('Добавить поток').click()
    const webcam = page.getByRole('dialog').getByText('Веб-камера', { exact: true })
    result.visibleOnMobile = await webcam.evaluate(node => new Promise(resolve => {
      const observer = new IntersectionObserver(([entry]) => {
        observer.disconnect()
        resolve(entry.intersectionRatio)
      })
      observer.observe(node)
    }))
    assert.ok(result.visibleOnMobile > 0.99, 'На экране шириной 320 px скрыт выбор веб-камеры')
    await webcam.click()
    await button('Подключить').click()
    await tile.getByRole('alert').filter({ hasText: /Разрешите доступ/ }).waitFor()
    result.denied = true
    await page.setViewportSize({ width: 1280, height: 800 })
    await context.grantPermissions(['camera'], { origin: base })
    for (const action of ['Остановить', 'Удалить']) {
      await button('Подключить камеру').click()
      await page.waitForFunction(() => document.querySelector('.capture-preview')?.currentTime > 0.3)
      const track = await tile.locator('video').evaluateHandle(video => {
        if (video.srcObject.getAudioTracks().length) throw Error('Включён микрофон')
        return video.srcObject.getVideoTracks()[0]
      })
      const index = action === 'Остановить' ? 0 : 1
      assert.equal(result.sessions.length, index, 'Кадры передаются до запуска анализа')
      await button('Запустить анализ').click()
      await page.waitForFunction(() => Array.from(document.querySelectorAll('.expression-distribution span'))
        .reduce((n, segment) => n + Number(segment.style.flexGrow), 0) >= 20)
      await tile.locator('.face-label').nth(1).waitFor()
      const sample = await tile.evaluate(async element => {
        const image = element.querySelector('.capture-frame')
        await image.decode()
        return { id: window.frameIds.get(image.currentSrc), labels: Array.from(element.querySelectorAll('.face-box'), box => {
          const label = box.querySelector('.face-label')
          const rect = label.getBoundingClientRect()
          const face = box.getBoundingClientRect()
          return { expression: box.dataset.expression, text: label.innerText,
            below: rect.top >= face.bottom && rect.left < face.right && rect.right > face.left }
        }) }
      })
      const session = result.sessions[index]
      session.sample = sample
      assert.ok(session.frames >= 5, 'Недостаточно кадров для проверки потока')
      assert.ok(sample.labels.length >= 2 && sample.labels.every(label => label.below && /^[А-ЯЁ][а-яё]+$/.test(label.text)))
      assert.deepEqual(sample.labels.map(label => label.expression), session.expressions[sample.id - 1])
      assert.deepEqual(session.settings, { fps: 5, model: 'afew', device: 'cpu' })
      await tile.locator('.expression-distribution').waitFor()
      assert.equal(await tile.locator('.face-mood, [data-tone]').count(), 0)
      if (index === 0) {
        await button(action).click()
        await button('Подключить камеру').waitFor()
        session.counts = await tile.locator('.expression-distribution span').evaluateAll(segments =>
          Object.fromEntries(segments.map(segment => [segment.dataset.expression, Number(segment.style.flexGrow)])))
        const totals = {}
        for (const id of session.expressions.flat()) totals[id] = (totals[id] ?? 0) + 1
        assert.deepEqual(session.counts, totals)
      } else {
        await tile.getByRole('button', { name: /^Удалить источник/ }).click()
        await tile.waitFor({ state: 'detached' })
      }
      session.action = action
      session.track = await track.evaluate(t => t.readyState)
      assert.equal(session.track, 'ended')
      await track.dispose()
      for (let i = 0; !session.closed && i < 50; i++) await delay(50)
      assert.ok(session.closed, 'Соединение с сервисом осталось открытым')
    }
    assert.ok(result.sessions.length === 2 && result.sessions.every(s => s.closed && s.frames > 0))
    assert.deepEqual(result.errors, [])
    result.passed = true
  } catch (error) {
    result.errors.push(error.message)
    throw error
  } finally {
    await browser?.close()
    fs.rmSync(file, { force: true })
    fs.writeFileSync(path.join(dir, 'result.json'), JSON.stringify(result, null, 2), { flag: 'wx' })
  }
}

run().catch(error => { console.error('Ошибка проверки веб-камеры.', error.message); process.exitCode = 1 }).finally(cleanup)
