import { Hint } from '@skbkontur/react-ui/components/Hint'
import { ReactUIFeatureFlagsContext } from '@skbkontur/react-ui/lib/featureFlagsContext/ReactUIFeatureFlagsContext'
import { useEffect, useState } from 'react'
import type { RefObject } from 'react'
import { expressionColors, expressionIds, expressions } from './entities'
import type { AnalysisFrame, ExpressionCounts, Face } from './entities'

const percent = new Intl.NumberFormat('ru-RU', { style: 'percent', maximumFractionDigits: 1 })

export function ExpressionDistribution({ counts }: { counts: ExpressionCounts }) {
  const total = Object.values(counts).reduce((sum, count) => sum + count, 0)
  if (!total) return null
  const entries = expressionIds.filter(id => counts[id] > 0).map(id => ({
    id, color: expressionColors[id], label: `${expressions[id]} ${percent.format(counts[id] / total)}`,
  }))
  const summary = entries.map(({ label }) => label).join(', ')
  const legend = entries.map(({ id, color, label }) => <div key={id} className="expression-legend">
    <span style={{ backgroundColor: color }} />{label}
  </div>)
  return <ReactUIFeatureFlagsContext.Provider value={{ enableDropdownsA11y: true }}>
    <Hint text={legend}>
      <div className="expression-distribution" tabIndex={0} role="img" aria-label={`Выражения лиц за сеанс. ${summary}`}>
        {entries.map(({ id, color }) => <span key={id} data-expression={id} style={{ flexGrow: counts[id], backgroundColor: color }} />)}
      </div>
    </Hint>
  </ReactUIFeatureFlagsContext.Provider>
}

function frameAt(frames: AnalysisFrame[], time: number, fps: number) {
  let start = 0
  let end = frames.length
  while (start < end) {
    const mid = Math.floor((start + end) / 2)
    if (frames[mid].time <= time + 0.0001) start = mid + 1
    else end = mid
  }
  const frame = frames[start - 1]
  return frame && time - frame.time <= Math.max(0.4, 1 / fps + 0.1) ? frame : null
}

export function FaceBoxes({ media, faces }: { media: RefObject<HTMLVideoElement | HTMLImageElement | null>; faces: Face[] }) {
  const [area, setArea] = useState<{ left: number; top: number; width: number; height: number } | null>(null)

  useEffect(() => {
    const element = media.current!
    const isVideo = element instanceof HTMLVideoElement
    function measure() {
      const mediaWidth = isVideo ? element.videoWidth : element.naturalWidth
      const mediaHeight = isVideo ? element.videoHeight : element.naturalHeight
      if (!mediaWidth || !mediaHeight) {
        setArea(null)
        return
      }
      const scale = Math.min(element.clientWidth / mediaWidth, element.clientHeight / mediaHeight)
      const width = mediaWidth * scale
      const height = mediaHeight * scale
      setArea({ width, height, left: (element.clientWidth - width) / 2, top: (element.clientHeight - height) / 2 })
    }
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    const updateEvent = isVideo ? 'resize' : 'load'
    element.addEventListener(updateEvent, measure)
    measure()
    return () => {
      observer.disconnect()
      element.removeEventListener(updateEvent, measure)
    }
  }, [media])

  if (!area || !faces.length) return null
  return <div className="face-overlay" style={area}>
    {faces.map(({ trackId, expression, box: [left, top, width, height] }) => {
      // Центрируем подпись под рамкой. У края кадра сдвигаем только подпись.
      const center = (left + width / 2) * area.width
      const below = (1 - top - height) * area.height
      const x = `clamp(${-center}px, -50%, calc(${area.width - center}px - 100%))`
      const y = `min(var(--space-1), calc(${below}px - 100% - var(--space-1)))`
      return <div className="face-box" data-expression={expression} key={trackId} style={{
        left: `${left * 100}%`, top: `${top * 100}%`, width: `${width * 100}%`, height: `${height * 100}%`,
      }}>
        <span className="face-label" style={{ maxWidth: area.width, transform: `translate(${x}, ${y})` }}>
          {expressions[expression]}
        </span>
      </div>
    })}
  </div>
}

export function FaceOverlay({ video, frames, fps, sampled, sampledTime }: {
  video: RefObject<HTMLVideoElement | null>; frames: AnalysisFrame[]; fps: number; sampled: boolean; sampledTime: number | null
}) {
  const [frame, setFrame] = useState<AnalysisFrame | null>(null)

  useEffect(() => {
    const element = video.current!
    if (sampled) return
    if (!frames.length) {
      setFrame(null)
      return
    }
    let callbackId: number | undefined
    const update = () => setFrame(element.seeking ? null : frameAt(frames, element.currentTime, fps))
    if (element.requestVideoFrameCallback) {
      const present: VideoFrameRequestCallback = (_now, metadata) => {
        if (!element.seeking) setFrame(frameAt(frames, metadata.mediaTime, fps))
        callbackId = element.requestVideoFrameCallback(present)
      }
      callbackId = element.requestVideoFrameCallback(present)
    } else {
      element.addEventListener('timeupdate', update)
    }
    element.addEventListener('seeking', update)
    element.addEventListener('seeked', update)
    update()
    return () => {
      if (callbackId !== undefined) element.cancelVideoFrameCallback(callbackId)
      element.removeEventListener('timeupdate', update)
      element.removeEventListener('seeking', update)
      element.removeEventListener('seeked', update)
    }
  }, [video, frames, fps, sampled])

  const drawn = sampled ? (sampledTime === null ? null : frameAt(frames, sampledTime, fps)) : frame
  return <FaceBoxes media={video} faces={drawn?.faces ?? []} />
}
