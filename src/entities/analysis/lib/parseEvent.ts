import { expressions } from '../model'
import type { AnalysisEvent, AnalysisInput, Face } from '../model'

function isBox(box: unknown): box is Face['box'] {
  if (!Array.isArray(box) || box.length !== 4
    || !box.every((v: unknown) => typeof v === 'number' && v >= 0 && v <= 1)) return false
  const [x, y, width, height] = box
  // Координаты нормированы раздельно, при сложении возможна погрешность округления.
  return width > 0 && height > 0 && x + width <= 1 + 1e-9 && y + height <= 1 + 1e-9
}

export function isFace(value: unknown): value is Face {
  return typeof value === 'object' && value !== null
    && 'trackId' in value && typeof value.trackId === 'number' && Number.isSafeInteger(value.trackId)
    && 'expression' in value && typeof value.expression === 'string' && Object.hasOwn(expressions, value.expression)
    && 'box' in value && isBox(value.box)
}

function isRate(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
}

function isEvent(data: unknown, source: AnalysisInput['kind']): data is AnalysisEvent {
  if (!data || typeof data !== 'object' || !('type' in data)) return false
  if (data.type === 'error') return 'message' in data && typeof data.message === 'string'
  if (data.type === 'done') return true
  if (data.type === 'skipped_frame' || data.type === 'reconnecting') return source === 'mjpeg'
  if (!('time' in data) || typeof data.time !== 'number' || !Number.isFinite(data.time) || data.time < 0
    || !('analysisFps' in data) || !isRate(data.analysisFps)
    || !('sourceFps' in data) || (data.sourceFps !== null && !isRate(data.sourceFps))
    || !('faces' in data) || !Array.isArray(data.faces) || !data.faces.every(isFace)) return false
  if (source === 'file') return data.type === 'frame'
  return data.type === 'live_frame'
    && 'analyzed' in data && typeof data.analyzed === 'boolean'
    && 'jpeg' in data && typeof data.jpeg === 'string' && data.jpeg.length > 0
}

export function parseEvent(line: unknown, source: AnalysisInput['kind']): AnalysisEvent {
  const message = source === 'mjpeg' ? 'Некорректный ответ сервиса MJPEG.' : 'Некорректный ответ сервиса анализа MP4.'
  if (typeof line !== 'string') throw new Error(message)
  let data: unknown
  try { data = JSON.parse(line) } catch { throw new Error(message) }
  if (!isEvent(data, source)) throw new Error(message)
  return data
}
