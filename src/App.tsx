import { Hint } from '@skbkontur/react-ui/components/Hint'
import { IconButton, Metric, Status } from './MonitorUI'
import { PlayerControls } from './PlayerControls'
import { Button } from '@skbkontur/react-ui/components/Button'
import { Input } from '@skbkontur/react-ui/components/Input'
import { Checkbox } from '@skbkontur/react-ui/components/Checkbox'
import { FileUploader } from '@skbkontur/react-ui/components/FileUploader'
import { Modal } from '@skbkontur/react-ui/components/Modal'
import { Select } from '@skbkontur/react-ui/components/Select'
import { Switcher } from '@skbkontur/react-ui/components/Switcher'
import { Tooltip } from '@skbkontur/react-ui/components/Tooltip'
import { IconTechCamVideoRegular16 as Video } from '@skbkontur/icons/IconTechCamVideoRegular16'
import { IconFolderRegular16 as Film } from '@skbkontur/icons/IconFolderRegular16'
import { IconPlusRegular16 as Plus } from '@skbkontur/icons/IconPlusRegular16'
import { IconXRegular16 as X } from '@skbkontur/icons/IconXRegular16'
import { IconAttachLinkRegular16 as Link2 } from '@skbkontur/icons/IconAttachLinkRegular16'
import { IconMediaUiAPlayRegular16 as Play } from '@skbkontur/icons/IconMediaUiAPlayRegular16'
import { IconMediaUiAStopRegular16 as Square } from '@skbkontur/icons/IconMediaUiAStopRegular16'
import { IconTrashCanRegular16 as Trash2 } from '@skbkontur/icons/IconTrashCanRegular16'
import { IconArrowCDownRegular16 as ChevronDown } from '@skbkontur/icons/IconArrowCDownRegular16'
import { IconArrowCollapseCHClosedRegular16 as Group } from '@skbkontur/icons/IconArrowCollapseCHClosedRegular16'
import { IconArrowCollapseCHOpenRegular16 as Ungroup } from '@skbkontur/icons/IconArrowCollapseCHOpenRegular16'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { CSSProperties, DragEvent, FormEvent } from 'react'
import { useAnalyses, useMjpegPreview } from './analysis'
import type { Analysis } from './analysis'
import { ExpressionDistribution, FaceBoxes, FaceOverlay } from './FaceOverlay'
import { loadSettings, missingModel, parsePlatform, parseRuntime, PlatformEmbed, saveSettings, WebcamForm } from './entities'
import type { AnalysisInput, LiveFrame, PlatformSource, RuntimeStatus, Settings } from './entities'
import { Capture, useCaptures } from './features'
import { SampledVideo } from './SampledVideo'
import { SettingsControl } from './SettingsControl'
import { useVideoFps } from './useVideoFps'
import { SOURCE_CONTROLS, useSourceSelection } from './useSourceSelection'

const MAX_SOURCES = 20
const SOURCE_DRAG_TYPE = 'application/x-facemonitor-source'
const TILE_GAP = 16
const PLATFORM_CONTROLS_HEIGHT = 104
const FILE_EXTENSION = /\.(mp4|m4v|mov|webm|ogv|ogg|mkv|avi)$/i
const fpsFormat = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 })
const cameraFpsFormat = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 1 })
type OnlineFormat = 'video' | 'mjpeg'
type FormatSelection = 'auto' | OnlineFormat
type DropTarget = { 
  id: string; side: 'before' | 'after' 
}

type Source = {
  id: string
  name: string
  group?: number
} & (
  | { kind: 'online'; url: string; format: OnlineFormat }
  | { kind: 'online'; url: string; format: 'platform'; platform: PlatformSource }
  | { kind: 'file'; url: string; file: File }
  | { kind: 'webcam'; deviceId?: string }
)
type SourceKind = Source['kind']

function analysisInput(source: Source): AnalysisInput | null {
  if (source.kind === 'file' && (source.file.type === 'video/mp4' || /\.mp4$/i.test(source.name))) {
    return { kind: 'file', file: source.file }
  }
  return source.kind === 'online' && source.format === 'mjpeg' ? { kind: 'mjpeg', url: source.url } : null
}

function tileWidth(width: number, height: number, sources: Source[]) {
  const count = sources.length
  if (!width || !height || !count) return 0

  const minimum = Math.min(width, width < 600 ? 148 : 186)
  const maxColumns = Math.min(count, Math.floor((width + TILE_GAP) / (minimum + TILE_GAP)))
  const minColumns = count === 2 && width >= 600 ? 2 : 1
  const captureTiles = sources.flatMap((source, i) =>
    source.kind === 'webcam' || (source.kind === 'online' && source.format === 'platform') ? [i] : [])
  let bestWidth = 0

  for (let columns = minColumns; columns <= maxColumns; columns++) {
    const rows = Math.ceil(count / columns)
    const horizontalLimit = (width - (columns - 1) * TILE_GAP) / columns
    // У плиток захвата заголовок и кнопки находятся вне видео. Учитываем их один раз на строку.
    const withControls = new Set(captureTiles.map((index) => Math.floor(index / columns))).size
    const available = height - (rows - 1) * TILE_GAP - withControls * PLATFORM_CONTROLS_HEIGHT
    const verticalLimit = available / rows * (16 / 9)
    bestWidth = Math.max(bestWidth, Math.min(horizontalLimit, verticalLimit))
  }

  return Math.floor(Math.max(minimum, bestWidth))
}

function streamName(url: URL) {
  const segment = url.pathname.split('/').filter(Boolean).at(-1)
  if (!segment || /^(index|master|playlist)\.m3u8$/i.test(segment)) return url.hostname

  try {
    return decodeURIComponent(segment)
  } catch {
    return segment
  }
}

function onlineFormat(url: URL, selection: FormatSelection): OnlineFormat | 'snapshot' {
  if (selection !== 'auto') return selection
  if (/\/cam_\d+\.cgi\/?$/i.test(url.pathname)) return 'mjpeg'
  if (/\/faststream\.jpg\/?$/i.test(url.pathname)) return 'mjpeg'
  if (/\/(?:snapshotjpeg|oneshotimage)\/?$/i.test(url.pathname)) return 'snapshot'
  if (/\/getoneshot\/?$/i.test(url.pathname)) {
    const count = url.searchParams.get('frame_count')?.trim()
    if (count?.toLowerCase() === 'no_limit' || (count && /^\d+$/.test(count) && Number(count) > 1)) return 'mjpeg'
    if (!count || Number(count) === 1) return 'snapshot'
  }
  if (/(?:^|\/)m(?:p)?jpe?g(?:\/|$)|\.m(?:p)?jpe?g$/i.test(url.pathname)) return 'mjpeg'
  if (/^m(?:p)?jpe?g$/i.test(url.searchParams.get('format') ?? '')) return 'mjpeg'
  if (/\.m3u8$/i.test(url.pathname) || FILE_EXTENSION.test(url.pathname)) return 'video'
  return url.searchParams.get('action') === 'stream' ? 'mjpeg' : 'video'
}

function MjpegAnalysisPreview({ name, frame, reconnecting }: { name: string; frame?: LiveFrame; reconnecting?: boolean }) {
  const image = useRef<HTMLImageElement>(null)
  const [loaded, setLoaded] = useState<LiveFrame>()
  const src = frame ? `data:image/jpeg;base64,${frame.jpeg}` : undefined
  const shown = frame && (loaded?.jpeg === frame.jpeg ? frame : loaded)

  return <>
    <img ref={image} className="mjpeg-preview" src={src} alt={frame ? name : ''} draggable={false}
      onLoad={(event) => { if (event.currentTarget.currentSrc === src) setLoaded(frame) }} />
    {shown && !reconnecting && <FaceBoxes media={image} faces={shown.faces} />}
  </>
}

function Player({ source, analysis, captures, settings, activeSettings, selected, dropSide, onRepeat, onRemove, onSelect, onGroupSelect, onDragStart, onDragEnd, onDragOver, onDrop }: {
  captures: ReturnType<typeof useCaptures>
  onRepeat: () => void
  settings: Pick<Settings, 'fps' | 'limitPreview'>; activeSettings: Settings | null;
  source: Source; analysis?: Analysis; selected: boolean; dropSide?: 'before' | 'after';
  onRemove: () => void; onSelect: () => void; onGroupSelect: () => void;
  onDragStart: (event: DragEvent) => void; onDragEnd: () => void;
  onDragOver: (event: DragEvent<HTMLElement>) => void; onDrop: (event: DragEvent<HTMLElement>) => void;
}) {
  const video = useRef<HTMLVideoElement>(null)
  const image = useRef<HTMLImageElement>(null)
  const [failed, setFailed] = useState(false)
  const [sampledTime, setSampledTime] = useState<number | null>(null)
  const nativeFps = useVideoFps(video)
  const isMjpeg = source.kind === 'online' && source.format === 'mjpeg'
  const liveAnalysis = isMjpeg && analysis?.status === 'running'
  const url = source.kind === 'webcam' ? undefined : source.url
  const preview = useMjpegPreview(isMjpeg ? source.url : '', isMjpeg && !liveAnalysis, settings.limitPreview ? settings.fps : null)
  const nativeMjpeg = isMjpeg && !liveAnalysis && !settings.limitPreview && Boolean(preview?.error)
  const serverPreview = isMjpeg && !nativeMjpeg
  const sampledVideo = !isMjpeg && settings.limitPreview
  const jpegFrame = liveAnalysis ? analysis.liveFrame : preview?.frame
  const reconnecting = isMjpeg && (liveAnalysis ? analysis.reconnecting : preview?.reconnecting)
  const sourceFps = isMjpeg ? (reconnecting ? null : jpegFrame?.sourceFps) : analysis?.sourceFps ?? nativeFps
  const activeRun = analysis?.status === 'running' || analysis?.status === 'done'
  const analysisLimit = activeRun ? analysis.effectiveFps ?? analysis.fps : settings.fps
  const effectiveFps = sourceFps && analysisInput(source) ? Math.min(sourceFps, analysisLimit) : null
  const displayFps = (value: number | null | undefined) => value == null ? '—' : (isMjpeg ? cameraFpsFormat : fpsFormat).format(value)

  useLayoutEffect(() => {
    const preview = image.current
    if (!preview || !url) return
    const fail = () => setFailed(true)
    const loaded = () => setFailed(false)
    preview.addEventListener('error', fail)
    preview.addEventListener('load', loaded)
    preview.src = url
    return () => {
      preview.removeEventListener('error', fail)
      preview.removeEventListener('load', loaded)
      preview.removeAttribute('src')
    }
  }, [url, serverPreview])

  useEffect(() => {
    const element = video.current
    if (!element || !url) return
    let active = true
    let disposeHls: (() => void) | undefined
    const play = () => { void element.play().catch(() => undefined) }
    const fail = () => { if (active) setFailed(true) }

    if (source.kind === 'online' && /\.m3u8$/i.test(new URL(url).pathname)
      && !element.canPlayType('application/vnd.apple.mpegurl')) {
      void import('hls.js').then(({ default: Hls }) => {
        if (!active) return
        if (!Hls.isSupported()) {
          fail()
          return
        }

        const hls = new Hls()
        disposeHls = () => hls.destroy()
        hls.on(Hls.Events.ERROR, (_event, data) => { if (data.fatal) fail() })
        hls.on(Hls.Events.MANIFEST_PARSED, play)
        hls.loadSource(url)
        hls.attachMedia(element)
      }).catch(fail)
    } else {
      element.src = url
      play()
    }

    element.addEventListener('error', fail)
    return () => {
      active = false
      disposeHls?.()
      element.removeEventListener('error', fail)
      element.removeAttribute('src')
      element.load()
    }
  }, [source.kind, url])

  const Icon = source.kind === 'file' ? Film : Video
  const label = <Hint text={source.name}>
    <Button use="text" icon={<Icon />} onClick={onSelect} aria-pressed={selected} aria-label={`Выделить источник ${source.name}`}>
      <span className="source-name">{source.name}</span>
    </Button>
  </Hint>
  const remove = <IconButton use="fill" icon={<X />} onClick={onRemove} label={`Удалить источник ${source.name}`} />
  const group = source.group !== undefined && <Button use="fill" onClick={onGroupSelect}>Группа {source.group}</Button>

  if (source.kind === 'webcam' || (source.kind === 'online' && source.format === 'platform')) {
    const state = captures.states[source.id]
    const idle = !state || state.phase === 'closed'
    return <article className="stream-tile player-tile platform-tile" aria-label={source.name} data-source-id={source.id}
      data-group={source.group} data-selected={selected} data-drop-side={dropSide}
      data-provider={source.kind === 'webcam' ? 'webcam' : source.platform.provider}
      onDragOver={onDragOver} onDrop={onDrop} onDragEnd={onDragEnd}>
      <div className="platform-header">
        <div className="player-label" draggable onDragStart={(event) => {
          if (event.shiftKey || event.ctrlKey || event.metaKey) event.preventDefault()
          else onDragStart(event)
        }}>{label}</div>
        {group}
        {source.kind === 'online' && <a href={source.url} target="_blank" rel="noopener" referrerPolicy="strict-origin-when-cross-origin">Открыть на сайте</a>}
        {remove}
      </div>
      {source.kind === 'online' && (idle || state.phase === 'selecting') && <PlatformEmbed source={source.platform} />}
      {state && <Capture kind={source.kind === 'webcam' ? 'webcam' : 'tab'} state={state}
        onConfirm={activeSettings ? () => captures.confirm(source.id, activeSettings) : undefined}
        onStop={() => captures.stop(source.id)} />}
      {idle && <div className="capture-actions">
        {source.kind === 'webcam'
          ? <Button use="outline" icon={<Video />} onClick={() => void captures.select(source.id, 'webcam', source.deviceId)}>Подключить камеру</Button>
          : <>
            <p>Для анализа откройте видео на сайте в отдельной вкладке и запустите воспроизведение.</p>
            <Button use="outline" disabled={captures.selecting || !activeSettings} onClick={() => void captures.select(source.id)}>Анализ вкладки</Button>
          </>}
      </div>}
    </article>
  }
  const previewError = nativeMjpeg ? undefined : preview?.error
  const tileMessage = reconnecting ? 'Переподключение к камере…' : previewError ?? (analysis?.status === 'running'
    ? isMjpeg ? (analysis.liveFrame ? null : 'Подключение к камере…') : 'Идёт анализ видео'
    : analysis?.status === 'error' ? analysis.message
    : analysis?.status === 'done' && !analysis.hasFaces ? 'Лица не обнаружены'
    : serverPreview && !jpegFrame ? 'Подключение к камере…' : null)
  const tileError = Boolean(previewError) || analysis?.status === 'error'
  const hasAnalysisFrames = Boolean(analysis?.frames.length)

  return (
    <article className="stream-tile player-tile" aria-label={source.name} data-source-id={source.id} data-selected={selected} data-drop-side={dropSide}
      draggable data-group={source.group} onDragOver={onDragOver} onDrop={onDrop} onDragEnd={onDragEnd}
      onDragStart={(event) => {
        const target = event.target
        if (!(target instanceof Element)) return
        const selectionGesture = event.shiftKey || event.ctrlKey || event.metaKey
        if (selectionGesture || (target.closest('button') && !target.closest('.player-label'))) event.preventDefault()
        else onDragStart(event)
      }}>
      {serverPreview ? <MjpegAnalysisPreview name={source.name} frame={jpegFrame} reconnecting={reconnecting} /> : isMjpeg
        ? <img ref={image} className="mjpeg-preview" alt={source.name} draggable={false} />
        : <video ref={video} className={sampledVideo ? 'capped-player' : undefined} muted playsInline preload="metadata" aria-label={source.name} />}
      {sampledVideo && <SampledVideo video={video} fps={settings.fps} onFrame={hasAnalysisFrames ? setSampledTime : undefined} />}
      {analysis && hasAnalysisFrames && <FaceOverlay video={video} frames={analysis.frames} fps={analysis.effectiveFps ?? analysis.fps}
        sampled={sampledVideo} sampledTime={sampledTime} />}
      {analysis && <ExpressionDistribution counts={analysis.counts} />}
      <PlayerControls video={video} mjpeg={isMjpeg} />
      <div className="player-top">
        <div className="player-info">
          <div className="player-label" draggable>
            {label}
            {isMjpeg && <Metric>MJPEG</Metric>}
            {settings.limitPreview && <Metric>до {displayFps(Math.min(settings.fps, sourceFps ?? settings.fps))} FPS</Metric>}
          </div>
          <div className="source-rates">
            <Metric hint={isMjpeg ? 'Оценка по входящим кадрам' : undefined}>FPS источника {displayFps(sourceFps)}</Metric>
            <Metric>Лимит анализа {displayFps(effectiveFps)} FPS</Metric>
          </div>
          {(!failed || serverPreview || tileError) && tileMessage && (
            <Status className="tile-analysis-status" error={tileError} busy={reconnecting || liveAnalysis || analysis?.status === 'running' || (serverPreview && !jpegFrame)}>{tileMessage}</Status>
          )}
        </div>
        <div className="player-actions">
          <div className="remove-button">{remove}</div>
          {analysis?.status === 'done' && source.kind === 'file' && <div className="remove-button">
            <IconButton use="fill" icon={<Play />} disabled={!activeSettings} onClick={onRepeat} label={`Повторить анализ ${source.name}`} />
          </div>}
          {group && <div className="source-group-tag">{group}</div>}
        </div>
      </div>
      {failed && !serverPreview && (
        <Status className="player-error" error>
          {isMjpeg ? 'Не удалось открыть MJPEG-поток' : 'Не удалось воспроизвести видео'}
        </Status>
      )}
    </article>
  )
}

export function App() {
  const [sources, setSources] = useState<Source[]>([])
  const { selected, setSelected, toggle, box, begin, move, finish } = useSourceSelection()
  const [dropTarget, setDropTarget] = useState<DropTarget>()
  const dragged = useRef<string[]>([])
  const nextGroup = useRef(0)
  const [settings, setSettings] = useState(loadSettings)
  const [runtime, setRuntime] = useState<RuntimeStatus | null>()
  const { analyses, start: startAnalysis, stop: stopAnalyses, remove: removeAnalysis } = useAnalyses()
  const captures = useCaptures()
  const [lastPlatform, setLastPlatform] = useState<string>()
  const [mode, setMode] = useState<SourceKind>('online')
  const [formatSelection, setFormatSelection] = useState<FormatSelection>('auto')
  const [url, setUrl] = useState('')
  const [error, setError] = useState('')
  const [dropActive, setDropActive] = useState(false)
  const [area, setArea] = useState({ width: 0, height: 0 })
  const viewport = useRef<HTMLDivElement>(null)
  const [dialogOpen, setDialogOpen] = useState(false)
  const addButton = useRef<Button>(null)
  const capacity = useRef<HTMLDivElement>(null)
  const urls = useRef(new Set<string>())
  const nextId = useRef(0)
  const full = sources.length >= MAX_SOURCES
  const empty = sources.length === 0
  const width = tileWidth(area.width, area.height, sources)
  const narrowDialog = area.width < 480
  const selectedGroups = new Set(sources.filter(({ id }) => selected.has(id)).flatMap(({ group }) => group === undefined ? [] : [group]))
  const analysisInputs = sources.flatMap((source) => {
    const input = analysisInput(source)
    return input ? [{ id: source.id, input }] : []
  })
  const analysisRuns = Object.values(analyses)
  const nativeRunning = analysisRuns.some(({ status }) => status === 'running')
  const analyzing = nativeRunning || captures.running
  const hasErrors = captures.failed || analysisRuns.some(({ status }) => status === 'error')
  const unavailableModel = missingModel(settings.model, runtime)
  const unavailableGpu = runtime && settings.device === 'gpu' && !runtime.gpu
  const activeSettings = runtime && settings.model && !unavailableModel && !unavailableGpu
    ? { ...settings, model: settings.model } : null
  const runtimeProblem = unavailableModel ? 'Модель недоступна. Выберите другую в настройках.'
    : unavailableGpu ? 'GPU недоступен. Выберите CPU в настройках.'
    : runtime === null && !empty ? 'Для запуска анализа требуется связь с сервисом.' : ''
  const afterLast = sources.findIndex(({ id }) => id === lastPlatform) + 1
  const nextPlatform = captures.selecting ? undefined : [...sources.slice(afterLast), ...sources.slice(0, afterLast)].find((source) => {
    const state = captures.states[source.id]
    return source.kind === 'online' && source.format === 'platform' && (!state || state.phase === 'closed')
  })
  const webcams = sources.filter((source) => source.kind === 'webcam')
  const readyWebcams = webcams.filter(({ id }) => captures.states[id]?.phase === 'preview')
  const requestingCamera = webcams.some(({ id }) => captures.states[id]?.phase === 'selecting')
  const readyInputs = analyzing || captures.selecting || nextPlatform || readyWebcams.length ? analysisInputs.filter(({ id }) => {
    const current = analyses[id]?.status
    return current !== 'running' && current !== 'done'
  }) : analysisInputs
  const status = empty ? 'Ожидание источников'
    : captures.selecting ? 'Выберите вкладку и проверьте предпросмотр'
    : nextPlatform ? `${analyzing ? 'Идёт анализ. Далее' : 'Выберите вкладку для'} ${nextPlatform.name}`
    : requestingCamera ? 'Ожидание доступа к веб-камере'
    : readyWebcams.length ? 'Веб-камера готова к анализу'
    : analyzing ? 'Анализ видео'
    : hasErrors ? 'Ошибка анализа'
    : analysisRuns.some(({ status }) => status === 'stopped') ? 'Анализ остановлен'
    : analysisInputs.length && analysisInputs.every(({ id }) => analyses[id]?.status === 'done') ? 'Анализ завершён'
    : analysisInputs.length ? 'Видео готово к анализу'
    : webcams.length ? 'Для продолжения подключите веб-камеру' : 'Для анализа добавьте MP4, MJPEG, веб-камеру, YouTube или Twitch'

  function startAll() {
    if (!activeSettings) return
    if (nextPlatform) {
      setLastPlatform(nextPlatform.id)
      void captures.select(nextPlatform.id)
    }
    readyWebcams.forEach(({ id }) => captures.confirm(id, activeSettings))
    readyInputs.forEach(({ id, input }) => startAnalysis(id, input, activeSettings))
  }

  function stopAll() {
    stopAnalyses()
    captures.stopAll()
  }

  useEffect(() => {
    const clearSelection = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || document.fullscreenElement) return
      if (document.querySelector('[role="dialog"], .source-menu-list')) return
      setSelected(new Set())
    }
    window.addEventListener('keydown', clearSelection)
    return () => window.removeEventListener('keydown', clearSelection)
  }, [setSelected])

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setArea({ width: entry.contentRect.width, height: entry.contentRect.height })
    })
    observer.observe(viewport.current!)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const localUrls = urls.current
    return () => localUrls.forEach((value) => URL.revokeObjectURL(value))
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    let pending = false
    async function check() {
      if (pending) return
      pending = true
      try {
        const result = await fetch('/api/runtime', { signal: controller.signal, cache: 'no-store' })
        if (!result.ok) throw new Error('Сервис анализа недоступен.')
        const status = parseRuntime(await result.json())
        if (!controller.signal.aborted) setRuntime(status)
      } catch {
        if (!controller.signal.aborted) setRuntime(null)
      } finally {
        pending = false
      }
    }
    void check()
    const timer = setInterval(check, 3000)
    return () => { clearInterval(timer); controller.abort() }
  }, [])

  function applySettings(next: Settings) {
    const fpsChanged = next.fps !== settings.fps
    const previewChanged = next.limitPreview !== settings.limitPreview
    const runtimeChanged = next.model !== settings.model || next.device !== settings.device
    if (!fpsChanged && !previewChanged && !runtimeChanged) return

    setSettings(next)
    saveSettings(next)
    if (fpsChanged || runtimeChanged) captures.stopAll('Настройки изменились. Подключите источник заново.')
    for (const { id, input } of analysisInputs) {
      if (analyses[id]?.status === 'running' && (fpsChanged || runtimeChanged || input.kind === 'mjpeg')) {
        startAnalysis(id, input, next, true)
      }
    }
  }

  function openDialog(kind: SourceKind = 'online', message = '') {
    if (full) return
    setMode(kind)
    setFormatSelection('auto')
    setUrl('')
    setError(message)
    setDialogOpen(true)
  }

  function closeDialog() {
    setDialogOpen(false)
    requestAnimationFrame(() => (addButton.current ?? capacity.current)?.focus())
  }

  function selectMode(kind: SourceKind) {
    setMode(kind)
    setError('')
  }

  function addFiles(files: FileList | File[]) {
    const supported = Array.from(files).filter((file) => file.type.startsWith('video/') || FILE_EXTENSION.test(file.name))
    if (!supported.length) {
      const message = 'Выберите видеофайл, например MP4 или WebM.'
      if (dialogOpen) setError(message)
      else openDialog('file', message)
      return
    }

    const additions = supported.slice(0, MAX_SOURCES - sources.length).map((file): Source => {
      const objectUrl = URL.createObjectURL(file)
      urls.current.add(objectUrl)
      return { id: String(++nextId.current), name: file.name, url: objectUrl, kind: 'file', file }
    })
    setSources((current) => [...current, ...additions].slice(0, MAX_SOURCES))
    closeDialog()
  }

  function addWebcam(device?: MediaDeviceInfo) {
    if (full) return
    const id = String(++nextId.current)
    const source: Source = { id, kind: 'webcam', deviceId: device?.deviceId, name: device?.label || `Веб-камера ${id}` }
    setSources((current) => [...current, source])
    closeDialog()
    void captures.select(id, 'webcam', device?.deviceId)
  }

  function addOnline(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (full) return
    let parsed: URL

    try {
      parsed = new URL(url.trim())
    } catch {
      setError('Введите полный адрес, начиная с https:// или http://.')
      return
    }

    if (parsed.protocol === 'rtsp:' || parsed.protocol === 'rtsps:') {
      setError('Для RTSP нужен медиасервер. Вставьте ссылку на его HLS-поток (.m3u8).')
      return
    }
    if (!['http:', 'https:'].includes(parsed.protocol)) {
      setError('Используйте ссылку по HTTP или HTTPS.')
      return
    }
    if (parsed.username || parsed.password) {
      setError('Введите адрес без имени пользователя и пароля.')
      return
    }

    const platform = parsePlatform(parsed)
    if (platform && 'error' in platform) {
      setError(platform.error)
      return
    }
    if (platform && formatSelection === 'mjpeg') {
      setError('Для YouTube и Twitch выберите «Определить по ссылке».')
      return
    }
    const format = onlineFormat(parsed, formatSelection)
    if (format === 'snapshot') {
      setError('Этот адрес отдаёт одиночный JPEG. Используйте адрес MJPEG-потока камеры.')
      return
    }

    const id = String(++nextId.current)
    const source: Source = platform
      ? { id, kind: 'online', format: 'platform', name: platform.name, url: platform.url, platform }
      : { id, kind: 'online', format, name: streamName(parsed), url: parsed.href }
    setSources((current) => [...current, source].slice(0, MAX_SOURCES))
    closeDialog()
  }

  function removeSources(ids: Set<string>) {
    for (const source of sources) {
      if (!ids.has(source.id)) continue
      removeAnalysis(source.id)
      if (source.kind === 'webcam' || (source.kind === 'online' && source.format === 'platform')) captures.remove(source.id)
      if (source.kind === 'file' && urls.current.delete(source.url)) URL.revokeObjectURL(source.url)
    }
    setSources((current) => current.filter(({ id }) => !ids.has(id)))
    setSelected((previous) => new Set([...previous].filter((id) => !ids.has(id))))
    requestAnimationFrame(() => addButton.current?.focus())
  }

  function selectGroup(group: number) {
    setSelected(new Set(sources.filter((source) => source.group === group).map(({ id }) => id)))
  }

  function groupSelected() {
    if (selected.size < 2) return
    const group = ++nextGroup.current
    setSources((current) => {
      const first = current.findIndex(({ id }) => selected.has(id))
      if (first < 0) return current
      const members = current.filter(({ id }) => selected.has(id)).map((source) => ({ ...source, group }))
      return [...current.slice(0, first), ...members, ...current.slice(first).filter(({ id }) => !selected.has(id))]
    })
  }

  function ungroupSelected() {
    setSources((current) => current.map((source) => source.group !== undefined && selectedGroups.has(source.group)
      ? { ...source, group: undefined } : source))
  }

  function startDrag(event: DragEvent, source: Source) {
    const ids = selected.has(source.id) ? selected : new Set([source.id])
    const groups = new Set(sources.filter(({ id }) => ids.has(id)).flatMap(({ group }) => group === undefined ? [] : [group]))
    dragged.current = sources.filter(({ id, group }) => ids.has(id) || (group !== undefined && groups.has(group))).map(({ id }) => id)
    event.dataTransfer.setData(SOURCE_DRAG_TYPE, source.id)
    event.dataTransfer.effectAllowed = 'move'
    const tile = event.currentTarget.closest('.player-tile')
    if (tile) event.dataTransfer.setDragImage(tile, 24, 24)
  }

  function stopDrag() {
    dragged.current = []
    setDropTarget(undefined)
  }

  function groupDropTarget(source: Source, side: DropTarget['side']): DropTarget | undefined {
    const group = source.group === undefined ? [source] : sources.filter((item) => item.group === source.group)
    if (group.some(({ id }) => dragged.current.includes(id))) return
    return { side, id: (side === 'before' ? group[0] : group.at(-1)!).id }
  }

  function sourceDropTarget(event: DragEvent<HTMLElement>, source: Source) {
    if (!event.dataTransfer.types.includes(SOURCE_DRAG_TYPE)) return
    const bounds = event.currentTarget.getBoundingClientRect()
    return groupDropTarget(source, event.clientX < bounds.left + bounds.width / 2 ? 'before' : 'after')
  }

  function pageDropTarget(event: DragEvent<HTMLElement>) {
    if (!event.dataTransfer.types.includes(SOURCE_DRAG_TYPE) || !(event.target instanceof Element)
      || event.target.closest(`${SOURCE_CONTROLS}, [data-source-id]`)) return
    const clip = viewport.current?.getBoundingClientRect()
    if (!clip) return

    const { clientX: x, clientY: y } = event
    let nearest: DropTarget | undefined
    let nearestDistance = Infinity
    for (const tile of event.currentTarget.querySelectorAll<HTMLElement>('[data-source-id]')) {
      const bounds = tile.getBoundingClientRect()
      if (bounds.bottom <= clip.top || bounds.top >= clip.bottom) continue
      const source = sources.find(({ id }) => id === tile.dataset.sourceId)
      if (!source) continue
      const side = y < bounds.top || (y <= bounds.bottom && x < bounds.left + bounds.width / 2) ? 'before' : 'after'
      const target = groupDropTarget(source, side)
      if (!target) continue
      const edgeX = Math.max(bounds.left, Math.min(x, bounds.right))
      const edgeY = Math.max(bounds.top, Math.min(y, bounds.bottom))
      const distance = Math.hypot(x - edgeX, y - edgeY)
      if (distance < nearestDistance) {
        nearest = target
        nearestDistance = distance
      }
    }
    return nearest
  }

  function showDropTarget(event: DragEvent<HTMLElement>, target?: DropTarget) {
    if (!target) {
      if (dragged.current.length) setDropTarget(undefined)
      return
    }
    event.preventDefault()
    event.dataTransfer.dropEffect = 'move'
    setDropTarget((previous) => previous?.id === target.id && previous.side === target.side ? previous : target)
  }

  function moveSources(event: DragEvent<HTMLElement>, target?: DropTarget) {
    if (!target) return
    event.preventDefault()
    const ids = new Set(dragged.current)
    setSources((current) => {
      const remaining = current.filter(({ id }) => !ids.has(id))
      const anchor = remaining.findIndex(({ id }) => id === target.id)
      if (anchor < 0) return current
      const position = anchor + Number(target.side === 'after')
      return [...remaining.slice(0, position), ...current.filter(({ id }) => ids.has(id)), ...remaining.slice(position)]
    })
    stopDrag()
  }

  function acceptDrop(event: DragEvent) {
    if (!event.dataTransfer.types.includes('Files') || full) return
    event.preventDefault()
    event.dataTransfer.dropEffect = 'copy'
    setDropActive(true)
  }

  function leaveDrop(event: DragEvent) {
    if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDropActive(false)
  }

  function receiveDrop(event: DragEvent) {
    if (!event.dataTransfer.types.includes('Files')) return
    event.preventDefault()
    setDropActive(false)
    if (!full) addFiles(event.dataTransfer.files)
  }

  const shellStyle: CSSProperties & { '--tile-gap': string } = { '--tile-gap': `${TILE_GAP}px` }
  const gridStyle: CSSProperties & { '--tile-width': string } = { '--tile-width': `${width}px` }
  return (
    <>
    <div className="app-shell" style={shellStyle} onPointerDown={begin} onPointerMove={move} onPointerUp={finish} onPointerCancel={finish} onLostPointerCapture={finish}
      onDragOver={(event) => {
        if (event.dataTransfer.types.includes(SOURCE_DRAG_TYPE)) {
          if (!event.defaultPrevented) showDropTarget(event, pageDropTarget(event))
        } else acceptDrop(event)
      }}
      onDragLeave={leaveDrop} onDrop={(event) => {
        if (event.dataTransfer.types.includes(SOURCE_DRAG_TYPE)) {
          if (!event.defaultPrevented) moveSources(event, pageDropTarget(event))
        } else receiveDrop(event)
      }}>
      <main className="workspace">
        <div className="source-toolbar" role="group" aria-label="Управление источниками">
          <div className="source-tools">
            <Tooltip trigger="click" pos="bottom left" closeButton={false} render={() => (
              <div className="source-menu-list" role="group" aria-label="Выбор источников">
                {empty ? 'Источники ещё не добавлены' : <>
                  <Checkbox checked={selected.size === sources.length}
                    onValueChange={(all) => setSelected(new Set(all ? sources.map(({ id }) => id) : []))}>Выбрать все</Checkbox>
                  {sources.map(({ id, name }) => (
                    <Checkbox key={id} checked={selected.has(id)} onValueChange={() => toggle(id)}>
                      <Hint text={name}><span className="source-name">{name}</span></Hint>
                    </Checkbox>
                  ))}
                </>}
              </div>
            )}>
              <Button use="outline" icon={<Video />} rightIcon={<ChevronDown />}>Источники</Button>
            </Tooltip>
            <Button use="outline" disabled={selected.size < 2} onClick={groupSelected} icon={<Group />}>Сгруппировать</Button>
            <IconButton disabled={!selectedGroups.size} onClick={ungroupSelected} label="Разгруппировать" icon={<Ungroup />} />
            <IconButton disabled={!selected.size} onClick={() => removeSources(selected)} label="Удалить выбранные источники" icon={<Trash2 />} />
            {selected.size > 0 && <Button use="text" rightIcon={<X />} onClick={() => setSelected(new Set())} aria-label={`Снять выделение с ${selected.size} источников`}>Выбрано {selected.size}</Button>}
          </div>
          <div className="source-toolbar-end">
            <div className="capacity" ref={capacity} tabIndex={-1} role="status" aria-label={`Источников ${sources.length} из ${MAX_SOURCES}`}>
              <Metric hint="Количество подключённых источников и лимит">{sources.length} / {MAX_SOURCES}</Metric>
              <div className="capacity-meter" aria-hidden="true">
                {Array.from({ length: MAX_SOURCES }, (_, index) => <span key={index} data-filled={index < sources.length} />)}
              </div>
            </div>
            {!empty && !full && <Button ref={addButton} use="accent" icon={<Plus />} onClick={() => openDialog()} aria-label="Добавить поток">Добавить</Button>}
          </div>
        </div>

        <div className={`grid-viewport${empty ? ' is-empty' : ''}${dropActive ? ' is-dragging' : ''}`} ref={viewport}>
          <div className="stream-grid" style={gridStyle}>
            {sources.map((source) => <Player source={source} captures={captures} analysis={analyses[source.id]} settings={settings}
              key={source.id} activeSettings={activeSettings}
              selected={selected.has(source.id)} dropSide={dropTarget?.id === source.id ? dropTarget.side : undefined}
              onRepeat={() => {
                const input = analysisInput(source)
                if (input && activeSettings) startAnalysis(source.id, input, activeSettings)
              }}
              onRemove={() => removeSources(new Set([source.id]))} onSelect={() => toggle(source.id)} onGroupSelect={() => selectGroup(source.group!)}
              onDragStart={(event) => startDrag(event, source)} onDragEnd={stopDrag}
              onDragOver={(event) => showDropTarget(event, sourceDropTarget(event, source))}
              onDrop={(event) => moveSources(event, sourceDropTarget(event, source))} />)}
            {empty && (
              <div className="stream-tile add-tile" onClick={(event) => { if (event.target instanceof Element && !event.target.closest('button')) openDialog() }}>
                <div className="add-content">
                  <Button ref={addButton} use="accent" size="large" icon={<Plus />} onClick={() => openDialog()} aria-label="Добавить поток">
                    {dropActive ? 'Отпустите видеофайл' : 'Добавить поток'}
                  </Button>
                  <p className="add-description">Вставьте ссылку, перетащите видеофайл или подключите камеру</p>
                  <div className="source-shortcuts">
                    <Button use="outline" icon={<Link2 />} onClick={() => openDialog('online')}>Онлайн-поток</Button>
                    <Button use="outline" icon={<Film />} onClick={() => openDialog('file')}>Локальное видео</Button>
                    <Button use="outline" icon={<Video />} onClick={() => openDialog('webcam')}>Веб-камера</Button>
                  </div>
                </div>
              </div>
            )}
          </div>
          {box && <div className="marquee-box" style={box} aria-hidden="true" />}
        </div>
      </main>

      <footer className="control-bar">
        <div className="controls-inner">
          <div className="footer-status">
            <Status className="workspace-status" busy={analyzing || (runtime === undefined && !empty)} error={hasErrors || Boolean(runtimeProblem)}>
              {runtimeProblem || (runtime === undefined && !empty ? 'Проверяем доступность модели…' : status)}
              {hasErrors && status !== 'Ошибка анализа' && ' · Проверьте ошибки в плитках'}
            </Status>
            {captures.running && <Metric active>Передача из браузера · {captures.transmitting}</Metric>}
            {runtime && <div className="runtime-load" aria-label="Системная загрузка обработчиков">
              <Metric hint="Загрузка процессора" active={settings.device === 'cpu'}>CPU {Math.round(runtime.cpuLoad)}%</Metric>
              <Metric hint="Загрузка видеокарты" active={settings.device === 'gpu'}>GPU {runtime.gpuLoad === null ? '—' : `${Math.round(runtime.gpuLoad)}%`}</Metric>
            </div>}
          </div>
          <div className="control-buttons" role="group" aria-label="Управление анализом">
            <Button use="accent" icon={<Play />} disabled={!activeSettings || (!readyInputs.length && !readyWebcams.length && !nextPlatform)} onClick={startAll}>Запустить анализ</Button>
            <Button use="outline" icon={<Square />} disabled={!nativeRunning && !captures.active} onClick={stopAll}>Остановить</Button>
            <SettingsControl settings={settings} analyzing={nativeRunning} capturing={captures.active} runtime={runtime} onSave={applySettings} />
          </div>
        </div>
      </footer>

    </div>
    {dialogOpen && <Modal width={480} aria-label="Добавить поток" onClose={closeDialog}>
      <Modal.Header>Добавить поток</Modal.Header>
      <Modal.Body>
        <div className="form-stack">
          <Switcher width="100%" size="small" value={mode} onValueChange={(value) => {
            if (value === 'online' || value === 'file' || value === 'webcam') selectMode(value)
          }} items={[
            { value: 'online', label: narrowDialog ? 'Ссылка' : 'Онлайн-поток', 'aria-label': 'Онлайн-поток' },
            { value: 'file', label: narrowDialog ? 'Файл' : 'Локальное видео', 'aria-label': 'Локальное видео' },
            { value: 'webcam', label: 'Веб-камера' },
          ]} />
          {mode === 'online' ? (
            <form id="source-form" className="form-stack" onSubmit={addOnline}>
              <div className="field">
                <span id="format-label">Формат потока</span>
                <Select<FormatSelection, string> aria-labelledby="format-label" width="100%" value={formatSelection}
                  items={[['auto', 'Определить по ссылке'], ['mjpeg', 'MJPEG'], ['video', 'Видео или HLS']]}
                  onValueChange={(value) => { setFormatSelection(value); setError('') }} />
              </div>
              <div className="field">
                <label htmlFor="stream-url">{formatSelection === 'mjpeg' ? 'Ссылка на MJPEG-поток' : 'Ссылка на поток или видео'}</label>
                <Input id="stream-url" autoFocus inputMode="url" autoComplete="off" width="100%"
                  placeholder={formatSelection === 'mjpeg' ? 'http://192.168.1.10/video.mjpg' : 'https://example.com/stream.m3u8'} value={url}
                  onValueChange={(value) => { setUrl(value); setError('') }} error={Boolean(error)} aria-describedby={error ? 'source-error' : undefined} />
                {formatSelection !== 'mjpeg' && <p className="form-note">Подойдут ссылки YouTube и Twitch. Для анализа браузер попросит выбрать вкладку с видео.</p>}
              </div>
            </form>
          ) : mode === 'webcam' ? <WebcamForm id="source-form" onConnect={addWebcam} /> : (
            <div className="field">
              <FileUploader multiple hideFiles width="100%" accept="video/*,.mkv,.avi,.ogv,.mov,.m4v"
                uploaderText="Выбрать видеофайл" error={Boolean(error)}
                onAttach={(files) => addFiles(files.map(({ originalFile }) => originalFile))} />
              <p className="form-note">Осталось мест: {MAX_SOURCES - sources.length}</p>
            </div>
          )}
          {error && <Status error id="source-error">{error}</Status>}
        </div>
      </Modal.Body>
      <Modal.Footer gap={8}>
        {mode !== 'file' && <Button form="source-form" type="submit" use="accent">Подключить</Button>}
        <Button use="outline" onClick={closeDialog}>Отмена</Button>
      </Modal.Footer>
    </Modal>}
    </>
  )
}
