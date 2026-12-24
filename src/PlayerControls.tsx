import { useEffect, useRef, useState } from 'react'
import type { CSSProperties, RefObject } from 'react'
import { Button } from '@skbkontur/react-ui/components/Button'
import { Hint } from '@skbkontur/react-ui/components/Hint'
import { IconMediaUiAPlayRegular16 as Play } from '@skbkontur/icons/IconMediaUiAPlayRegular16'
import { IconMediaUiAPauseRegular16 as Pause } from '@skbkontur/icons/IconMediaUiAPauseRegular16'
import { IconMediaAudioVolumeARegular16 as Sound } from '@skbkontur/icons/IconMediaAudioVolumeARegular16'
import { IconMediaAudioVolumeAOffRegular16 as Mute } from '@skbkontur/icons/IconMediaAudioVolumeAOffRegular16'
import { IconArrowDim4DiagMaxRegular16 as Expand } from '@skbkontur/icons/IconArrowDim4DiagMaxRegular16'
import { IconArrowDim4DiagMinRegular16 as Collapse } from '@skbkontur/icons/IconArrowDim4DiagMinRegular16'
import { IconButton, Status } from './MonitorUI'

function clock(seconds: number) {
  const parts = [Math.floor(seconds / 60) % 60, Math.floor(seconds % 60)]
  if (seconds >= 3600) parts.unshift(Math.floor(seconds / 3600))
  return parts.map((value, i) => i ? String(value).padStart(2, '0') : value).join(':')
}

function Range({ label, min = 0, max, value, step, description, change }: {
  label: string; min?: number; max: number; value: number; step: number; description: string; change: (value: number) => void
}) {
  const fraction = Math.min(1, Math.max(0, (value - min) / (max - min)))
  return <input type="range" className="media-range" aria-label={label} aria-valuetext={description}
    style={{ '--progress': `${fraction * 100}%` } as CSSProperties}
    min={min} max={max} step={step} value={value} onChange={(event) => change(event.currentTarget.valueAsNumber)} />
}

const rates = [0.5, 0.75, 1, 1.25, 1.5, 2]

export function PlayerControls({ video, mjpeg }: { video: RefObject<HTMLVideoElement | null>; mjpeg: boolean }) {
  const bar = useRef<HTMLDivElement>(null)
  const [fullscreen, setFullscreen] = useState(false)
  const [error, setError] = useState('')
  const [media, setMedia] = useState({ playing: false, time: 0, start: 0, end: 0, live: false, volume: 0, rate: 1 })

  useEffect(() => {
    const tile = bar.current!.closest('article')
    const update = () => setFullscreen(document.fullscreenElement === tile)
    document.addEventListener('fullscreenchange', update)
    return () => document.removeEventListener('fullscreenchange', update)
  }, [])

  useEffect(() => {
    const player = video.current
    if (!player) return
    const sync = () => {
      const live = player.duration === Infinity
      const last = player.seekable.length - 1
      setMedia({
        playing: !player.paused && !player.ended,
        time: player.currentTime,
        start: live && last >= 0 ? player.seekable.start(last) : 0,
        end: live ? (last >= 0 ? player.seekable.end(last) : 0) : player.duration || 0,
        live,
        volume: player.muted ? 0 : player.volume,
        rate: player.playbackRate,
      })
    }
    const events = ['play', 'pause', 'ended', 'timeupdate', 'durationchange', 'volumechange', 'ratechange', 'seeking', 'loadedmetadata']
    events.forEach((name) => player.addEventListener(name, sync))
    sync()
    return () => events.forEach((name) => player.removeEventListener(name, sync))
  }, [video])

  async function toggleFullscreen() {
    setError('')
    try {
      if (fullscreen) await document.exitFullscreen()
      else await bar.current!.closest('article')!.requestFullscreen()
    } catch { setError('Не удалось изменить режим экрана') }
  }

  function togglePlay() {
    const player = video.current!
    setError('')
    if (player.paused) void player.play().catch((reason) => {
      if (reason.name !== 'AbortError') setError('Не удалось начать воспроизведение')
    })
    else player.pause()
  }

  function setVolume(value: number) {
    const player = video.current!
    if (value) player.volume = value
    player.muted = !value
    setMedia((current) => ({ ...current, volume: value }))
  }

  function setPosition(time: number) {
    video.current!.currentTime = time
    // До события seeking браузер может уже обработать следующую клавишу ползунка.
    setMedia((current) => ({ ...current, time }))
  }

  function beginControl(event: React.PointerEvent<HTMLDivElement>) {
    event.stopPropagation()
    const tile = event.currentTarget.closest('article')!
    // Native dragging on the parent would cancel the range input's pointer sequence.
    tile.draggable = false
    const release = () => {
      tile.draggable = true
      window.removeEventListener('pointerup', release)
      window.removeEventListener('pointercancel', release)
      window.removeEventListener('blur', release)
    }
    window.addEventListener('pointerup', release)
    window.addEventListener('pointercancel', release)
    window.addEventListener('blur', release)
  }

  return <div className="media-controls" ref={bar} role="group" aria-label="Управление воспроизведением"
    onPointerDown={beginControl} onDragStart={(event) => event.preventDefault()}>
    {error && <Status error>{error}</Status>}
    {!mjpeg && media.end > media.start && <Range label="Позиция видео" min={media.start} max={media.end}
      value={media.time} step={0.01} description={clock(media.time)} change={setPosition} />}
    <div className="media-buttons">
      {!mjpeg && <>
        <IconButton use="text" label={media.playing ? 'Пауза' : 'Воспроизвести'} icon={media.playing ? <Pause /> : <Play />} onClick={togglePlay} />
        <span className="media-time">{media.live ? 'В эфире' : `${clock(media.time)} / ${clock(media.end)}`}</span>
        <IconButton use="text" label={media.volume ? 'Выключить звук' : 'Включить звук'} icon={media.volume ? <Sound /> : <Mute />}
          onClick={() => setVolume(media.volume ? 0 : video.current!.volume || 1)} />
        <div className="media-volume">
          <Range label="Громкость" max={1} step={0.01} value={media.volume} description={`${Math.round(media.volume * 100)}%`} change={setVolume} />
        </div>
        <div className="media-speed">
          <Hint text="Скорость воспроизведения">
            <Button use="text" aria-label="Скорость воспроизведения"
              onClick={() => { video.current!.playbackRate = rates[(rates.indexOf(media.rate) + 1) % rates.length] }}>
              {media.rate}×
            </Button>
          </Hint>
        </div>
      </>}
      {document.fullscreenEnabled && <IconButton use="text" label={fullscreen ? 'Выйти из полноэкранного режима' : 'На весь экран'}
        icon={fullscreen ? <Collapse /> : <Expand />} onClick={toggleFullscreen} />}
    </div>
  </div>
}
