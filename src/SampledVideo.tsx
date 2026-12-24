import { useEffect, useRef } from 'react'
import type { RefObject } from 'react'

export function SampledVideo({ video, fps, onFrame }: {
  video: RefObject<HTMLVideoElement | null>; fps: number; onFrame?: (time: number | null) => void
}) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const element = video.current!
    const surface = canvas.current!
    const context = surface.getContext('2d')
    if (!context) return

    const interval = 1000 / fps
    let deadline = 0
    let lastTime = -1
    let callback: number | undefined
    const hasVideoCallback = typeof element.requestVideoFrameCallback === 'function'

    function draw(now: number, time: number, force = false) {
      if (element.readyState < 2 || !element.videoWidth || element.seeking) return
      if (!force && (element.paused || element.ended || now < deadline || time === lastTime)) return

      const scale = Math.min(element.clientWidth / element.videoWidth, element.clientHeight / element.videoHeight, 1)
      const width = Math.max(1, Math.round(element.videoWidth * scale))
      const height = Math.max(1, Math.round(element.videoHeight * scale))
      if (surface.width !== width || surface.height !== height) {
        surface.width = width
        surface.height = height
      }
      context!.drawImage(element, 0, 0, width, height)
      lastTime = time
      deadline = force || now >= deadline + interval ? now + interval : deadline + interval
      onFrame?.(time)
    }

    const redraw = () => draw(performance.now(), element.currentTime, true)
    const seeking = () => onFrame?.(null)
    if (hasVideoCallback) {
      const present: VideoFrameRequestCallback = (now, frame) => {
        draw(now, frame.mediaTime)
        callback = element.requestVideoFrameCallback(present)
      }
      callback = element.requestVideoFrameCallback(present)
    } else {
      const present = (now: number) => {
        draw(now, element.currentTime)
        callback = requestAnimationFrame(present)
      }
      callback = requestAnimationFrame(present)
    }
    const observer = new ResizeObserver(redraw)
    observer.observe(element)
    element.addEventListener('loadeddata', redraw)
    element.addEventListener('pause', redraw)
    element.addEventListener('ended', redraw)
    element.addEventListener('resize', redraw)
    element.addEventListener('seeked', redraw)
    element.addEventListener('seeking', seeking)
    redraw()

    return () => {
      if (callback !== undefined) {
        if (hasVideoCallback) element.cancelVideoFrameCallback(callback)
        else cancelAnimationFrame(callback)
      }
      observer.disconnect()
      element.removeEventListener('loadeddata', redraw)
      element.removeEventListener('pause', redraw)
      element.removeEventListener('ended', redraw)
      element.removeEventListener('resize', redraw)
      element.removeEventListener('seeked', redraw)
      element.removeEventListener('seeking', seeking)
    }
  }, [video, fps, onFrame])

  return <canvas className="sampled-video" ref={canvas} aria-hidden="true" />
}
