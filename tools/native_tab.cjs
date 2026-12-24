// Дополнительный локальный сценарий команды node tools/browser_platform.cjs <каталог> --native-tab.
const assert = require('node:assert/strict')
const path = require('node:path')

async function checkNativeTab({ page, title, base, result, until, dir }) {
  // У тестового источника меняется счётчик. Цветные половины позволяют проверить, что показана именно эта вкладка.
  const source = await page.context().newPage()
  await source.setViewportSize({ width: 1440, height: 900 })
  await source.setContent(`<!doctype html><title>${title}</title>
    <body style="margin:0;background:linear-gradient(to right,#db1640 50%,#15ce57 50%);color:white;font:50px system-ui">
    <div>Локальная проверка вкладки</div><output></output>
    <script>let tick=0;setInterval(()=>document.querySelector("output").textContent=String(++tick),80)</script>`)
  await page.bringToFront()
  await page.route('**/*', route => {
    const url = new URL(route.request().url())
    if (url.origin === base) return route.continue()
    if (url.hostname === 'www.youtube.com' && route.request().resourceType() === 'document') {
      return route.fulfill({ contentType: 'text/html; charset=utf-8', body: 'Локальная проверка плеера' })
    }
    return route.abort()
  })
  page.on('pageerror', error => result.errors.push(error.message))
  let camera = 0
  let preview = 0
  let analyzed = 0
  let captureClosed = false
  let captures = 0
  page.on('websocket', socket => {
    const endpoint = new URL(socket.url()).pathname
    if (endpoint === '/api/ws/capture') {
      captures++
      socket.on('close', () => { captureClosed = true })
      socket.on('framereceived', ({ payload }) => {
        const event = JSON.parse(payload)
        if (event.type === 'frame') analyzed++
        if (event.type === 'error') result.errors.push(event.message)
      })
    } else if (endpoint === '/api/ws/mjpeg') {
      socket.on('framereceived', ({ payload }) => {
        const event = JSON.parse(payload)
        if (event.type === 'live_frame') {
          if (event.analyzed) camera++
          else preview++
        }
      })
    }
  })
  await page.goto(base, { waitUntil: 'domcontentloaded', timeout: 60000 })
  const button = name => page.getByRole('button', { name, exact: true })
  async function add(name, url) {
    await button(name).click()
    await page.locator('#stream-url').fill(url)
    await button('Подключить').click()
    await page.locator('#stream-url').waitFor({ state: 'detached' })
  }
  await add('Онлайн-поток', 'https://youtu.be/M7lc1UVf-VE')
  await add('Добавить поток', 'http://127.0.0.1:8765/2.mjpg')
  await until(() => preview > 0, 'Нет предпросмотра имитатора MJPEG')
  await button('Запустить анализ').click()
  const player = page.locator('.capture-preview')
  await player.waitFor()
  await page.waitForFunction(() => {
    const video = document.querySelector('.capture-preview')
    return video?.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0
  })
  await until(() => button('Начать передачу').isEnabled() && camera > 0, 'Нет локального предпросмотра или анализа камеры')
  result.native = await player.evaluate(element => {
    const stream = element.srcObject
    const [track] = stream.getVideoTracks()
    return { surface: track.getSettings().displaySurface, audio: stream.getAudioTracks().length,
      width: element.videoWidth, height: element.videoHeight }
  })
  assert.equal(result.native.surface, 'browser')
  assert.equal(result.native.audio, 0)
  assert.equal(captures, 0, 'Вкладка начала передачу без подтверждения')
  const before = camera
  await button('Начать передачу').click()
  await until(() => analyzed >= 5 && camera > before, 'Нет результатов анализа вкладки и камеры одновременно')
  const image = page.locator('img.capture-frame')
  await image.waitFor()
  result.image = await image.evaluate(img => {
    const canvas = document.createElement('canvas')
    canvas.width = 4
    canvas.height = 2
    const context = canvas.getContext('2d')
    context.drawImage(img, 0, 0, 4, 2)
    return { width: img.naturalWidth, height: img.naturalHeight,
      left: Array.from(context.getImageData(0, 1, 1, 1).data), right: Array.from(context.getImageData(3, 1, 1, 1).data) }
  })
  const { width, height, left, right } = result.image
  assert.ok(Math.max(width, height) <= 1280 && width > 0 && height > 0)
  assert.ok(Math.abs(width / height - result.native.width / result.native.height) < 0.01)
  assert.ok(left[0] - left[1] > 100 && right[1] - right[0] > 100, 'Цвета тестовой вкладки не совпали')
  await page.mouse.move(0, 0)
  await page.screenshot({ path: path.join(dir, 'native.png') })
  result.screenshots.push({ file: 'native.png', caption: 'Штатный захват локальной страницы и анализ имитатора MJPEG.' })
  await source.close()
  await until(() => captureClosed, 'При закрытии тестовой вкладки соединение осталось открытым')
  const after = camera
  await until(() => camera >= after + 3, 'Закрытие вкладки прервало анализ камеры')
  result.sessions.push({ captures, analyzed, cameraBefore: before, cameraAtClose: after, cameraAfter: camera })
  assert.equal(captures, 1)
  await button('Остановить').click()
  await until(() => button('Остановить').isDisabled(), 'Общая остановка не завершила анализ')
  assert.deepEqual(result.errors, [])
}

module.exports = { checkNativeTab }
