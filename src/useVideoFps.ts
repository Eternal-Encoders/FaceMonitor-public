import { useEffect, useState } from 'react'
import type { RefObject } from 'react'

export function useVideoFps(video: RefObject<HTMLVideoElement | null>) {
  const [fps, setFps] = useState<number | null>(null)

  useEffect(() => {
    const element = video.current
    if (!element) return
    let first: { time: number; count: number } | undefined
    let callback: number | undefined

    const reset = () => { first = undefined }
    function measure(time: number, count: number) {
      if (!first || time < first.time || count < first.count) {
        first = { time, count }
        return
      }
      const elapsed = time - first.time
      const frames = count - first.count
      if (elapsed < 0.35 || frames <= 0) return
      setFps(Math.round(frames / elapsed * 100) / 100)
      first = { time, count }
    }

    const fallback = () => {
      const quality = element.getVideoPlaybackQuality?.()
      if (quality) measure(element.currentTime, quality.totalVideoFrames - quality.droppedVideoFrames)
    }
    element.addEventListener('seeking', reset)
    if (typeof element.requestVideoFrameCallback === 'function') {
      const sample: VideoFrameRequestCallback = (_now, frame) => {
        if (!element.seeking) measure(frame.mediaTime, frame.presentedFrames)
        callback = element.requestVideoFrameCallback(sample)
      }
      callback = element.requestVideoFrameCallback(sample)
    } else {
      element.addEventListener('timeupdate', fallback)
    }

    return () => {
      if (callback !== undefined) element.cancelVideoFrameCallback(callback)
      element.removeEventListener('timeupdate', fallback)
      element.removeEventListener('seeking', reset)
    }
  }, [video])

  return fps
}
