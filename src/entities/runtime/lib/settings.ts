import { DEFAULT_ANALYSIS_FPS, DEFAULT_RUNTIME, MAX_ANALYSIS_FPS, STORAGE_KEY } from '../model'
import type { ModelId, RuntimeStatus, SavedSettings, Settings } from '../model'
import { isModelId } from './parseRuntime'

export function validFps(fps: unknown): fps is number {
  return typeof fps === 'number' && Number.isInteger(fps) && fps >= 1 && fps <= MAX_ANALYSIS_FPS
}

function readSettings(): object {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null')
    if (saved && typeof saved === 'object' && !Array.isArray(saved)) return saved
  } catch { /* Хранилище может быть недоступно в приватном режиме. */ }
  return {}
}

export function loadSettings(): SavedSettings {
  const saved = readSettings()
  return {
    fps: 'fps' in saved && validFps(saved.fps) ? saved.fps : DEFAULT_ANALYSIS_FPS,
    limitPreview: 'limitPreview' in saved && saved.limitPreview === true,
    model: !('model' in saved) ? DEFAULT_RUNTIME.model : isModelId(saved.model) ? saved.model : null,
    device: 'device' in saved && saved.device === 'gpu' ? 'gpu' : 'cpu',
  }
}

export function saveSettings(settings: Settings) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...readSettings(), ...settings }))
  } catch { /* Настройки действуют до конца сеанса. */ }
}

export function missingModel(model: ModelId | null, runtime: RuntimeStatus | null | undefined) {
  return model === null || Boolean(runtime && !runtime.models.includes(model))
}
