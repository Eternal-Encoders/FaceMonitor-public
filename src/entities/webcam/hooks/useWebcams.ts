import { useEffect, useState } from 'react'

export function useWebcams() {
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])

  useEffect(() => {
    const media = navigator.mediaDevices
    if (!media?.enumerateDevices) return
    let active = true
    async function refresh() {
      // До первого разрешения браузер может скрыть имена и идентификаторы.
      const inputs = await media.enumerateDevices().catch(() => [])
      if (active) setDevices(inputs.filter(({ kind, deviceId }) => kind === 'videoinput' && deviceId))
    }
    void refresh()
    media.addEventListener('devicechange', refresh)
    return () => {
      active = false
      media.removeEventListener('devicechange', refresh)
    }
  }, [])

  return devices
}
