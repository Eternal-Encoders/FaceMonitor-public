import { twitchHosts, twitchPages, youtubeHosts } from '../model'
import type { PlatformResult, PlatformSource, TwitchContent } from '../model'

function singleParameter(url: URL, name: string) {
  const values = url.searchParams.getAll(name)
  return values.length === 1 ? values[0] : ''
}

function youtube(url: URL, path: string): PlatformResult {
  let id: string | undefined
  if (url.hostname === 'youtu.be' || url.hostname === 'www.youtu.be') {
    id = path.slice(1)
  } else if (path === '/watch') {
    id = singleParameter(url, 'v')
  } else {
    id = /^\/(?:live|short|shorts|embed)\/([^/]+)$/.exec(path)?.[1]
  }
  if (!id || !/^[a-zA-Z0-9_-]{11}$/.test(id)) {
    return { error: 'Откройте трансляцию или видео на YouTube и скопируйте ссылку через «Поделиться». Нужен адрес с идентификатором видео.' }
  }
  return {
    provider: 'youtube',
    name: `YouTube · ${id}`,
    url: `https://www.youtube.com/watch?v=${id}`,
    embedUrl: `https://www.youtube.com/embed/${id}?autoplay=0&playsinline=1`,
  }
}

function twitchSource(kind: TwitchContent, id: string): PlatformSource {
  const clip = kind === 'clip'
  const embed = new URL(clip ? 'https://clips.twitch.tv/embed' : 'https://player.twitch.tv/')
  embed.searchParams.set(kind, kind === 'video' ? `v${id}` : id)
  embed.searchParams.set('parent', globalThis.location?.hostname || 'localhost')
  embed.searchParams.set('autoplay', 'false')
  const url = clip ? `https://clips.twitch.tv/${id}`
    : kind === 'video' ? `https://www.twitch.tv/videos/${id}` : `https://www.twitch.tv/${id}`
  return { provider: 'twitch', name: `Twitch · ${id}`, url, embedUrl: embed.href }
}

function twitch(url: URL, path: string): PlatformResult {
  let channel: string | undefined
  let video: string | undefined
  let clip: string | undefined
  if (url.hostname === 'clips.twitch.tv') {
    clip = path === '/embed' ? singleParameter(url, 'clip') : path.slice(1)
  } else if (url.hostname === 'player.twitch.tv') {
    if (!path && !url.searchParams.has('video')) channel = singleParameter(url, 'channel')
    if (!path && !url.searchParams.has('channel')) video = singleParameter(url, 'video').replace(/^v/, '')
  } else {
    channel = path.slice(1)
    video = /^\/videos\/(\d+)$/.exec(path)?.[1]
    clip = /^\/(?:[a-zA-Z0-9_]{1,25}\/)?clip\/([^/]+)$/.exec(path)?.[1]
  }
  if (clip && /^[a-zA-Z0-9_-]+$/.test(clip)) return twitchSource('clip', clip)
  if (video && /^\d+$/.test(video)) return twitchSource('video', video)
  if (channel && /^[a-zA-Z0-9_]{1,25}$/.test(channel) && !twitchPages.has(channel.toLowerCase())) {
    return twitchSource('channel', channel.toLowerCase())
  }
  return { error: 'Вставьте ссылку на канал, запись трансляции или клип Twitch.' }
}

export function parsePlatform(url: URL): PlatformResult | null {
  const host = url.hostname
  if (!youtubeHosts.has(host) && !twitchHosts.has(host)) {
    if (/youtube\.com|youtube-nocookie\.com|youtu\.be|twitch\.tv/.test(host)) {
      return { error: 'Проверьте домен ссылки. Скопируйте адрес с сайта YouTube или Twitch.' }
    }
    return null
  }
  if ((url.protocol !== 'http:' && url.protocol !== 'https:') || url.port || url.username || url.password) {
    return { error: 'Используйте обычную ссылку YouTube или Twitch без логина, пароля и нестандартного порта.' }
  }
  const path = url.pathname.replace(/\/$/, '')
  return youtubeHosts.has(host) ? youtube(url, path) : twitch(url, path)
}
