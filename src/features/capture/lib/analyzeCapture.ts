import { isFace } from '../../../entities'
import { MAX_DIMENSION, REPLY_TIMEOUT_MS, STALE_FRAME_MS } from '../model'
import type { CaptureFrame, CaptureKind, CaptureSettings } from '../model'

export function isCaptureLive(kind: CaptureKind, stream: MediaStream) {
  const tracks = stream.getVideoTracks()
  if (tracks.length !== 1 || tracks[0].readyState !== 'live') return false
  const surface = tracks[0].getSettings().displaySurface
  return kind === 'tab' ? surface === 'browser' : surface === undefined
}

export function analyzeCapture(kind: CaptureKind, stream: MediaStream, settings: CaptureSettings, signal: AbortSignal,
  onFrame: (frame?: CaptureFrame) => void, fail: (message: string) => void) {
  const video = document.createElement('video')
  video.muted = true
  video.playsInline = true
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d')
  if (!context || !video.requestVideoFrameCallback) {
    fail('Браузер не поддерживает чтение видеокадров.')
    return
  }
  const url = new URL('/api/ws/capture', location.href)
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
  const socket = new WebSocket(url)
  let pending: Blob | undefined
  let ready = false
  let frameId = 0
  let nextTime = 0
  let callbackId: number | undefined
  let timeout: number | undefined
  let stale: number | undefined
  const waitForReply = () => {
    timeout = window.setTimeout(() => fail('Сервис не ответил на запрос анализа.'), REPLY_TIMEOUT_MS)
  }
  signal.addEventListener('abort', () => {
    clearTimeout(timeout)
    clearTimeout(stale)
    if (callbackId !== undefined) video.cancelVideoFrameCallback(callbackId)
    socket.onopen = socket.onmessage = socket.onerror = socket.onclose = null
    socket.close()
    video.pause()
    video.srcObject = null
    pending = undefined
  }, { once: true })

  // Запрашиваем свежий кадр только после ответа на предыдущий. Очереди изображений нет.
  const sample: VideoFrameRequestCallback = (now) => {
    if (signal.aborted) return
    if (now < nextTime || !video.videoWidth || !video.videoHeight) {
      callbackId = video.requestVideoFrameCallback(sample)
      return
    }
    if (!isCaptureLive(kind, stream)) return fail('Источник видео отключён.')
    nextTime = now + 1000 / settings.fps
    const scale = Math.min(1, MAX_DIMENSION / Math.max(video.videoWidth, video.videoHeight))
    const width = Math.max(1, Math.round(video.videoWidth * scale))
    const height = Math.max(1, Math.round(video.videoHeight * scale))
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    try {
      context.drawImage(video, 0, 0, width, height)
      canvas.toBlob((jpeg) => {
        if (signal.aborted) return
        if (!jpeg || socket.readyState !== WebSocket.OPEN || !isCaptureLive(kind, stream)) {
          fail('Не удалось передать кадр на анализ.')
          return
        }
        pending = jpeg
        frameId++
        socket.send(jpeg)
        waitForReply()
      }, 'image/jpeg', 0.85)
    } catch {
      fail('Браузер не разрешил прочитать кадр.')
    }
  }
  waitForReply()
  socket.onopen = () => socket.send(JSON.stringify({ fps: settings.fps, model: settings.model, device: settings.device }))
  socket.onerror = socket.onclose = () => fail('Соединение с сервисом анализа прервано.')
  socket.onmessage = (event: MessageEvent<unknown>) => {
    clearTimeout(timeout)
    const invalid = 'Некорректный ответ сервиса анализа.'
    if (typeof event.data !== 'string') return fail(invalid)
    let data: unknown
    try {
      data = JSON.parse(event.data)
    } catch {
      return fail(invalid)
    }
    if (!data || typeof data !== 'object' || !('type' in data)) return fail(invalid)
    if (data.type === 'error') {
      return fail('message' in data && typeof data.message === 'string' ? data.message : invalid)
    }
    if (!ready && data.type === 'ready') {
      ready = true
      video.srcObject = stream
      void video.play().catch(() => {
        if (!signal.aborted) fail('Не удалось запустить видео для анализа.')
      })
    } else if (pending && data.type === 'frame' && 'frameId' in data && data.frameId === frameId
      && 'faces' in data && Array.isArray(data.faces) && data.faces.every(isFace)) {
      onFrame({ jpeg: pending, faces: data.faces })
      // На паузе дорожка может оставаться активной без новых кадров.
      clearTimeout(stale)
      stale = window.setTimeout(() => onFrame(), STALE_FRAME_MS)
      pending = undefined
    } else {
      return fail(invalid)
    }
    callbackId = video.requestVideoFrameCallback(sample)
  }
}
