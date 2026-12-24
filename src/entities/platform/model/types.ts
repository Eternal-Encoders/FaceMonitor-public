export type PlatformSource = {
  provider: 'youtube' | 'twitch'
  name: string
  url: string
  embedUrl: string
}

export type PlatformEmbedProps = { source: PlatformSource }
export type PlatformResult = PlatformSource | { error: string }
export type TwitchContent = 'channel' | 'video' | 'clip'
