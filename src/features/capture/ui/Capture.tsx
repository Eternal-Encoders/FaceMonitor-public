import { useEffect, useRef, useState } from 'react'
import { Button } from '@skbkontur/react-ui/components/Button'
import { ExpressionDistribution, FaceBoxes } from '../../../FaceOverlay'
import { Status } from '../../../MonitorUI'
import type { CapturedResultProps, CaptureFrame, CaptureProps, PreviewProps } from '../model'

function Preview({ kind, stream, onConfirm }: PreviewProps) {
  const video = useRef<HTMLVideoElement>(null)
  const [ready, setReady] = useState(false)
  useEffect(() => {
    const element = video.current
    if (!element) return
    element.srcObject = stream
    element.closest('.stream-tile')?.scrollIntoView({ block: 'nearest' })
    return () => { element.srcObject = null }
  }, [stream])
  return <>
    <video ref={video} className="capture-preview" muted playsInline autoPlay onLoadedData={() => setReady(true)} />
    {kind === 'tab' && <div className="capture-notice">
      <p>Проверьте вкладку. На сервер анализа будет передаваться всё её изображение без звука, включая чат и другие открытые на ней данные.</p>
      <Button use="accent" disabled={!ready || !onConfirm} onClick={onConfirm}>Начать передачу</Button>
    </div>}
  </>
}

function CapturedResult({ kind, frame }: CapturedResultProps) {
  const image = useRef<HTMLImageElement>(null)
  const [shown, setShown] = useState<CaptureFrame>()
  useEffect(() => {
    const element = image.current
    if (!element) return
    const url = URL.createObjectURL(frame.jpeg)
    element.onload = () => { if (element.currentSrc === url) setShown(frame) }
    element.src = url
    return () => {
      element.onload = null
      URL.revokeObjectURL(url)
    }
  }, [frame])
  return <div className="capture-result">
    <img ref={image} className="capture-frame" draggable={false}
      alt={kind === 'webcam' ? 'Проанализированный кадр с веб-камеры' : 'Проанализированный кадр вкладки'} />
    {shown && <FaceBoxes media={image} faces={shown.faces} />}
  </div>
}

function captureMessage({ kind, state }: Pick<CaptureProps, 'kind' | 'state'>) {
  const webcam = kind === 'webcam'
  switch (state.phase) {
    case 'closed': return state.message
    case 'selecting': return webcam ? 'Разрешите доступ к веб-камере' : 'Выберите вкладку трансляции'
    case 'preview': return webcam ? 'Предпросмотр без звука. Для передачи кадров нажмите «Запустить анализ».'
      : 'Предпросмотр только на этом устройстве'
    case 'running':
      if (state.frame) return webcam ? 'Идёт анализ веб-камеры' : 'Идёт передача изображения вкладки'
      return webcam ? 'Ждём кадр с веб-камеры…' : 'Захват включён. Ждём новый кадр вкладки…'
  }
}

export function Capture({ kind, state, onConfirm, onStop }: CaptureProps) {
  const message = captureMessage({ kind, state })
  const counts = state.phase === 'running' || state.phase === 'closed' ? state.counts : undefined
  return <>
    {state.phase === 'closed' ? <Status className="capture-notice" error={state.error}>{message}</Status>
      : <div className="capture-actions">
        <Status busy={state.phase === 'selecting' || (state.phase === 'running' && !state.frame)}>{message}</Status>
        <Button use="outline" onClick={onStop}>{kind === 'webcam' ? 'Отключить камеру' : 'Отключить вкладку'}</Button>
      </div>}
    {state.phase === 'preview' && <Preview kind={kind} stream={state.stream} onConfirm={onConfirm} />}
    {state.phase === 'running' && state.frame && <CapturedResult kind={kind} frame={state.frame} />}
    {counts && <div className="capture-summary"><ExpressionDistribution counts={counts} /></div>}
  </>
}
