import { usePlayerWidth } from '../hooks'
import { playerMinimum } from '../model'
import type { PlatformEmbedProps } from '../model'
import './platform.css'

export function PlatformEmbed({ source }: PlatformEmbedProps) {
  const minimum = playerMinimum[source.provider]
  const { container, fits } = usePlayerWidth(minimum.width)
  const local = /^(localhost|127(?:\.\d+){3}|\[::1\])$/.test(location.hostname)
  const requiresHttps = source.provider === 'twitch' && location.protocol !== 'https:' && !local

  return <div ref={container} className="platform-embed">
    {requiresHttps
      ? <p role="status">Для плеера Twitch нужен HTTPS. Откройте трансляцию на сайте.</p>
      : fits === false
      ? <p role="status">Для плеера нужно от {minimum.width} пикселей по ширине. Расширьте окно или откройте видео на сайте.</p>
      : fits && <iframe
          title={source.name}
          src={source.embedUrl}
          style={{ minHeight: minimum.height }}
          referrerPolicy="strict-origin-when-cross-origin"
          allow="encrypted-media; picture-in-picture"
          allowFullScreen
        />}
  </div>
}
