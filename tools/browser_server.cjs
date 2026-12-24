// Локальный стенд браузерных проверок. Каждый процесс обслуживает один сценарий.
const { spawn } = require('node:child_process')
const { once } = require('node:events')
const { setTimeout: delay } = require('node:timers/promises')

const python = process.env.FM_PYTHON || '.venv/Scripts/python.exe'
const children = []
const config = {
  vite: process.env.FM_BROWSER_PREVIEW === '1' ? 'preview' : 'dev',
  opencvThreads: Number(process.env.FM_OPENCV_THREADS || 0),
  openvino: process.env.FM_OPENVINO === '1',
  profile: process.env.FM_PROFILE === '1',
  cpuSlots: Number(process.env.FM_CPU_SLOTS || 2),
  detectors: Number(process.env.FM_DETECTORS || 1),
}

function start(program, args, env = process.env) {
  const child = spawn(program, args, { windowsHide: true, stdio: ['ignore', 'ignore', 'inherit'], env })
  child.on('error', () => { child.failed = true })
  children.push(child)
}

async function untilReady(test, message) {
  const deadline = Date.now() + 30000
  for (;;) {
    if (children.some(p => p.failed || p.exitCode !== null || p.signalCode !== null))
      throw Error('Процесс не запустился. Проверьте окружение Python и доступность портов.')
    if (await test()) return
    if (Date.now() >= deadline) throw Error(message)
    await delay(100)
  }
}

async function startServer(frontPort, apiPort, camera) {
  const base = 'http://127.0.0.1:' + frontPort
  const count = config.opencvThreads
  if (!Number.isInteger(count) || count < 0 || count > 64) throw Error('Проверьте FM_OPENCV_THREADS')
  if (camera) start(python, ['-B', '-m', camera])
  if (count) start(python, ['-B', '-c', `import cv2,uvicorn;cv2.setNumThreads(${count});uvicorn.run('backend.app:app',host='127.0.0.1',port=${apiPort},log_level='warning')`])
  else start(python, ['-B', '-m', 'uvicorn', 'backend.app:app', '--port', String(apiPort), '--log-level', 'warning'])
  const mode = config.vite === 'preview' ? ['preview'] : []
  start(process.execPath, ['node_modules/vite/bin/vite.js', ...mode, '--host', '127.0.0.1', '--port', String(frontPort), '--strictPort'],
    { ...process.env, FACEMONITOR_API: 'http://127.0.0.1:' + apiPort })
  await untilReady(() => fetch(base + '/api/health', { signal: AbortSignal.timeout(1000) })
    .then(async r => r.ok && (await r.json()).status === 'ready').catch(() => false), 'Сервер не запустился')
  if (camera) {
    const port = camera === 'tools.replay' ? 8766 : 8765
    await untilReady(() => fetch('http://127.0.0.1:' + port + '/2.mjpg', { signal: AbortSignal.timeout(1000) })
      .then(async r => { await r.body?.cancel(); return r.ok }).catch(() => false), 'Имитатор камеры не готов')
  }
  return base
}

async function cleanup() {
  await Promise.all(children.filter(p => p.pid && p.exitCode === null && !p.signalCode && !p.killed).map(p => {
    const closed = once(p, 'close')
    p.kill()
    return closed
  }))
}

process.once('SIGINT', cleanup)
process.once('SIGTERM', cleanup)
module.exports = { python, startServer, config, cleanup }
