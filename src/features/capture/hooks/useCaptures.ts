import { useEffect, useRef, useState } from 'react'
import { emptyExpressionCounts } from '../../../entities'
import { analyzeCapture, isCaptureLive } from '../lib'
import { TAB_OPTIONS } from '../model'
import type { CaptureKind, CaptureSettings, CaptureState, Session } from '../model'

function release(session: Session) {
  session.controller.abort()
  session.stream?.getTracks().forEach((track) => track.stop())
}

function webcamError(reason: unknown) {
  if (reason instanceof DOMException) {
    switch (reason.name) {
      case 'NotAllowedError':
      case 'SecurityError':
        return 'Разрешите доступ к веб-камере в настройках браузера и системы.'
      case 'NotFoundError':
      case 'OverconstrainedError':
        return 'Веб-камера не найдена. Проверьте подключение или выберите другую камеру.'
      case 'NotReadableError':
        return 'Веб-камера недоступна. Проверьте, не занята ли она другим приложением.'
    }
  }
  return 'Не удалось включить веб-камеру. Проверьте подключение и повторите попытку.'
}

export function useCaptures() {
  const [states, setStates] = useState<Partial<Record<string, CaptureState>>>({})
  const sessions = useRef(new Map<string, Session>())

  function update(id: string, state: CaptureState) {
    setStates((previous) => ({ ...previous, [id]: state }))
  }

  function stop(id: string, message?: string, error = false) {
    const session = sessions.current.get(id)
    if (!session) return
    sessions.current.delete(id)
    release(session)
    const stopped = session.kind === 'webcam' ? 'Веб-камера отключена.' : 'Захват вкладки остановлен.'
    update(id, { phase: 'closed', message: message ?? stopped, error, counts: session.previousCounts ?? session.counts })
  }

  function stopAll(message?: string) {
    for (const id of sessions.current.keys()) stop(id, message)
  }

  function remove(id: string) {
    const session = sessions.current.get(id)
    if (session) {
      sessions.current.delete(id)
      release(session)
    }
    setStates((current) => {
      if (!current[id]) return current
      const next = { ...current }
      delete next[id]
      return next
    })
  }

  useEffect(() => {
    const active = sessions.current
    const close = () => {
      active.forEach(release)
      active.clear()
    }
    const leave = () => {
      close()
      setStates({})
    }
    window.addEventListener('pagehide', leave)
    return () => {
      window.removeEventListener('pagehide', leave)
      close()
    }
  }, [])

  async function select(id: string, kind: CaptureKind = 'tab', deviceId?: string) {
    if (sessions.current.has(id)) return
    if (kind === 'tab' && [...sessions.current.values()].some((session) => session.kind === 'tab' && !session.counts)) return
    const previous = states[id]
    const previousCounts = previous?.phase === 'closed' ? previous.counts : undefined
    const devices = navigator.mediaDevices
    if (!window.isSecureContext || !(kind === 'tab' ? devices?.getDisplayMedia : devices?.getUserMedia)) {
      const message = kind === 'webcam'
        ? 'Для доступа к веб-камере откройте FaceMonitor по HTTPS или на localhost в браузере с поддержкой камеры.'
        : 'Откройте FaceMonitor по HTTPS или локально в браузере с захватом вкладок.'
      update(id, { phase: 'closed', counts: previousCounts, error: true, message })
      return
    }
    const session: Session = { kind, controller: new AbortController(), previousCounts }
    const { signal } = session.controller
    sessions.current.set(id, session)
    update(id, { phase: 'selecting', kind })
    try {
      // Диалог браузера должен открыться непосредственно в обработчике нажатия.
      const stream = kind === 'tab'
        ? await devices.getDisplayMedia(TAB_OPTIONS)
        : await devices.getUserMedia({ audio: false, video: deviceId ? { deviceId: { exact: deviceId } } : true })
      // Диалог разрешения может завершиться уже после удаления плитки.
      if (signal.aborted) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      session.stream = stream
      stream.getAudioTracks().forEach((track) => track.stop())
      if (!isCaptureLive(kind, stream)) {
        stop(id, kind === 'webcam' ? 'Нет изображения с веб-камеры.'
          : 'Выберите вкладку браузера с трансляцией. Окно и экран целиком не принимаются.', true)
        return
      }
      stream.getVideoTracks()[0].addEventListener('ended', () => {
        if (kind === 'webcam') stop(id, 'Связь с веб-камерой прервалась. Проверьте подключение.', true)
        else stop(id)
      }, { once: true, signal })
      update(id, { phase: 'preview', kind, stream })
    } catch (reason) {
      if (signal.aborted) return
      if (kind === 'webcam') return stop(id, webcamError(reason), true)
      const denied = reason instanceof DOMException && ['NotAllowedError', 'AbortError'].includes(reason.name)
      stop(id, denied ? 'Выбор вкладки отменён или доступ не разрешён.' : 'Браузер не смог открыть вкладку для анализа.', !denied)
    }
  }

  function confirm(id: string, settings: CaptureSettings) {
    const session = sessions.current.get(id)
    if (!session?.stream || session.counts) return
    if (!isCaptureLive(session.kind, session.stream)) return stop(id)
    const { signal } = session.controller
    const fail = (message: string) => {
      if (!signal.aborted) stop(id, message, true)
    }
    session.counts = emptyExpressionCounts()
    update(id, { phase: 'running', counts: session.counts })
    try {
      analyzeCapture(session.kind, session.stream, settings, signal, (frame) => {
        if (signal.aborted || !session.counts) return
        if (!frame) {
          update(id, { phase: 'running', counts: session.counts })
          return
        }
        session.previousCounts = undefined
        const counts = { ...session.counts }
        for (const face of frame.faces) counts[face.expression]++
        session.counts = counts
        update(id, { phase: 'running', frame, counts })
      }, fail)
    } catch {
      fail('Не удалось подключиться к сервису анализа.')
    }
  }

  const all = Object.values(states)
  const transmitting = all.filter((state) => state?.phase === 'running').length
  return {
    states, select, confirm, stop, stopAll, remove,
    selecting: all.some((state) => (state?.phase === 'selecting' || state?.phase === 'preview') && state.kind === 'tab'),
    active: all.some((state) => state && state.phase !== 'closed'),
    transmitting,
    running: transmitting > 0,
    failed: all.some((state) => state?.phase === 'closed' && state.error),
  }
}
