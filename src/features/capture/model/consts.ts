export const MAX_DIMENSION = 1280
export const REPLY_TIMEOUT_MS = 15000
export const STALE_FRAME_MS = 2500
export const TAB_OPTIONS = {
  video: { displaySurface: 'browser' },
  audio: false,
  selfBrowserSurface: 'exclude',
  surfaceSwitching: 'exclude',
  monitorTypeSurfaces: 'exclude',
} satisfies DisplayMediaStreamOptions & {
  selfBrowserSurface: 'exclude'
  surfaceSwitching: 'exclude'
  monitorTypeSurfaces: 'exclude'
}
