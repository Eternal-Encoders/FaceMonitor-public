import { useEffect, useRef, useState } from 'react'
import { DEFAULT_ANALYSIS_FPS, DEFAULT_RUNTIME, emptyExpressionCounts, parseEvent } from './entities'
import type { AnalysisFrame, AnalysisInput, ExpressionCounts, LiveFrame, Settings } from './entities'

export type Analysis = {
  controller: AbortController
  status: 'running' | 'done' | 'stopped' | 'error'
  fps: number
  sourceFps?: number | null
  effectiveFps?: number
  frames: AnalysisFrame[]
  liveFrame?: LiveFrame
  reconnecting?: boolean
  hasFaces: boolean
  counts: ExpressionCounts
  message?: string
}

async function analyze(input: AnalysisInput, settings: Settings, signal: AbortSignal,
  onUpdate: (frames: AnalysisFrame[], latest: LiveFrame | undefined, counts: ExpressionCounts, reconnecting?: boolean) => void,
  previewOnly = false) {
  const counts = emptyExpressionCounts()
  function consume(lines: unknown[]) {
    const batch: AnalysisFrame[] = []
    let latest: LiveFrame | undefined
    let reconnecting: boolean | undefined
    try {
      for (const line of lines) {
        if (line === '') continue
        const event = parseEvent(line, input.kind)
        if (event.type === 'skipped_frame') continue
        if (event.type === 'reconnecting') {
          reconnecting = true
          continue
        }
        if (event.type === 'error') throw new Error(event.message)
        if (event.type === 'done') return true
        if (event.type === 'live_frame') {
          latest = event
          reconnecting = false
        } else batch.push(event)
        if (event.type === 'frame' || event.analyzed) {
          for (const { expression } of event.faces) counts[expression]++
        }
      }
      return false
    } finally {
      // Сохраняем корректные события, пришедшие в одной порции данных до ошибки.
      if (batch.length || reconnecting !== undefined) onUpdate(batch, latest, { ...counts }, reconnecting)
    }
  }

  if (input.kind === 'mjpeg') {
    const request = JSON.stringify({ url: input.url, fps: settings.fps, limit_preview: settings.limitPreview,
      previewOnly, ...(!previewOnly && { model: settings.model, device: settings.device }) })
    return new Promise<void>((resolve, reject) => {
      if (signal.aborted) return resolve()
      const url = new URL('/api/ws/mjpeg', location.href)
      url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
      const socket = new WebSocket(url)
      const abort = () => finish()
      function finish(error?: unknown) {
        signal.removeEventListener('abort', abort)
        socket.onopen = socket.onmessage = socket.onclose = socket.onerror = null
        socket.close()
        if (error) reject(error)
        else resolve()
      }
      signal.addEventListener('abort', abort, { once: true })
      socket.onopen = () => socket.send(request)
      socket.onmessage = ({ data }: MessageEvent<unknown>) => {
        try {
          if (consume([data])) finish()
        } catch (error) {
          finish(error)
        }
      }
      socket.onerror = () => finish(new Error('Сервис MJPEG недоступен. Проверьте запуск бэкенда.'))
      socket.onclose = () => finish(new Error('Соединение с сервисом MJPEG прервалось.'))
    })
  }

  const form = new FormData()
  form.append('video', input.file)
  const endpoint = `/api/analysis/file?fps=${settings.fps}&model=${settings.model}&device=${settings.device}`
  let response: Response
  try {
    response = await fetch(endpoint, { method: 'POST', signal, body: form })
  } catch {
    throw new Error('Сервис анализа недоступен. Проверьте запуск бэкенда.')
  }
  if (!response.ok || !response.body || !response.headers.get('content-type')?.includes('application/x-ndjson')) {
    const error: unknown = await response.json().catch(() => null)
    if (error && typeof error === 'object' && 'detail' in error && typeof error.detail === 'string') throw new Error(error.detail)
    if (response.status === 422) throw new Error('Выберите непустой MP4-файл.')
    throw new Error('Сервис анализа недоступен. Проверьте запуск бэкенда.')
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let pending = ''
  let completed = false
  try {
    while (!completed) {
      const { value, done } = await reader.read()
      if (done) break
      pending += value
      const lines = pending.split('\n')
      pending = lines.pop() ?? ''
      completed = consume(lines)
    }
  } finally {
    if (!signal.aborted) await reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }

  if (!completed) throw new Error('Соединение прервалось до завершения анализа.')
}

export function useMjpegPreview(url: string, enabled: boolean, fps: number | null) {
  const [preview, setPreview] = useState<{ fps: number | null; frame?: LiveFrame; reconnecting?: boolean; error?: string }>()

  useEffect(() => {
    setPreview(undefined)
    if (!enabled) return
    const controller = new AbortController()
    const settings = { fps: fps ?? DEFAULT_ANALYSIS_FPS, limitPreview: fps !== null, ...DEFAULT_RUNTIME }
    void analyze({ kind: 'mjpeg', url }, settings, controller.signal, (_frames, frame, _counts, reconnecting) => {
      if (!controller.signal.aborted) setPreview((current) => ({ fps, frame: frame ?? current?.frame, reconnecting }))
    }, true).catch((error: unknown) => {
      if (controller.signal.aborted) return
      setPreview({ fps, error: error instanceof Error ? error.message : 'Не удалось открыть предпросмотр MJPEG.' })
    })
    return () => controller.abort()
  }, [enabled, fps, url])

  return enabled && preview?.fps === fps ? preview : undefined
}

export function useAnalyses() {
  const [analyses, setAnalyses] = useState<Record<string, Analysis>>({})
  const active = useRef(new Map<string, AbortController>())

  useEffect(() => {
    const jobs = active.current
    return () => jobs.forEach((controller) => controller.abort())
  }, [])

  function start(id: string, input: AnalysisInput, settings: Settings, replace = false) {
    const previous = active.current.get(id)
    if (previous && !replace) return
    previous?.abort()
    const controller = new AbortController()
    active.current.set(id, controller)
    setAnalyses((current) => ({ ...current, [id]: {
      controller, status: 'running', fps: settings.fps, frames: [], hasFaces: false, counts: emptyExpressionCounts(),
    } }))

    function update(transform: (run: Analysis) => Analysis) {
      setAnalyses((current) => {
        const run = current[id]
        if (run?.controller !== controller || controller.signal.aborted) return current
        return { ...current, [id]: transform(run) }
      })
    }

    void analyze(input, settings, controller.signal, (batch, latest, counts, reconnecting) => update((run) => ({
      ...run,
      frames: batch.length ? [...run.frames, ...batch] : run.frames,
      liveFrame: latest ?? run.liveFrame,
      reconnecting: reconnecting ?? run.reconnecting,
      sourceFps: latest ? latest.sourceFps : batch.at(-1)?.sourceFps ?? run.sourceFps,
      effectiveFps: (latest ?? batch.at(-1))?.analysisFps ?? run.effectiveFps,
      hasFaces: run.hasFaces || batch.some((frame) => frame.faces.length > 0),
      counts,
    }))).then(() => update((run) => ({ ...run, status: 'done' })))
      .catch((error: unknown) => update((run) => ({
        ...run,
        status: 'error',
        frames: [],
        liveFrame: undefined,
        message: error instanceof Error ? error.message : 'Не удалось завершить анализ.',
      })))
      .finally(() => {
        if (active.current.get(id) === controller) active.current.delete(id)
      })
  }

  function remove(id: string) {
    active.current.get(id)?.abort()
    active.current.delete(id)
    setAnalyses((current) => {
      if (!current[id]) return current
      const remaining = { ...current }
      delete remaining[id]
      return remaining
    })
  }

  function stop() {
    const ids = new Set(active.current.keys())
    active.current.forEach((controller) => controller.abort())
    active.current.clear()
    setAnalyses((current) => Object.fromEntries(Object.entries(current).map(([id, run]) => [
      id, ids.has(id) ? { ...run, status: 'stopped', frames: [], liveFrame: undefined, hasFaces: false } : run,
    ])))
  }

  return { analyses, start, stop, remove }
}
