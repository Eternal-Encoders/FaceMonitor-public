import { modelLabels } from '../model'
import type { ModelId, RuntimeSelection, RuntimeStatus } from '../model'

export function isModelId(value: unknown): value is ModelId {
  return typeof value === 'string' && Object.hasOwn(modelLabels, value)
}

function isPercentage(value: unknown): value is number {
  return typeof value === 'number' && value >= 0 && value <= 100
}

function validHashes(hashes: unknown): boolean {
  if (!hashes || typeof hashes !== 'object' || Array.isArray(hashes)) return false
  const entries: [string, unknown][] = Object.entries(hashes)
  return entries.length >= 2 && entries.every(([name, hash]) =>
    name.length > 0 && typeof hash === 'string' && /^[a-f0-9]{64}$/i.test(hash))
}

export function confirmRuntime(data: unknown, expected: RuntimeSelection) {
  if (!data || typeof data !== 'object' || !('provider' in data) || data.provider !== expected.provider)
    throw new Error('Сервис не подтвердил выбранный обработчик. Проверьте настройки.')
  const profile = 'profile' in data ? data.profile : null
  if (!profile || typeof profile !== 'object' || !('model' in profile) || profile.model !== expected.model)
    throw new Error('Сервис не подтвердил выбранную модель. Проверьте настройки.')
  if (!('device' in profile) || profile.device !== expected.device)
    throw new Error('Сервис не подтвердил выбранное устройство. Проверьте настройки.')
  if (!('geometry' in profile) || typeof profile.geometry !== 'string' || !profile.geometry.trim()
    || !('windowSeconds' in profile) || typeof profile.windowSeconds !== 'number'
    || !Number.isFinite(profile.windowSeconds) || profile.windowSeconds < 0
    || !('detectorThreshold' in profile) || typeof profile.detectorThreshold !== 'number'
    || !(profile.detectorThreshold >= 0 && profile.detectorThreshold <= 1)
    || !('sha256' in profile) || !validHashes(profile.sha256))
    throw new Error('Сервис вернул некорректные параметры модели. Повторите попытку.')
}

export function parseRuntime(data: unknown): RuntimeStatus | null {
  if (!data || typeof data !== 'object'
    || !('cpu' in data) || data.cpu !== true
    || !('cpuProvider' in data) || (data.cpuProvider !== 'CPUExecutionProvider' && data.cpuProvider !== 'OpenVINO-CPU')
    || !('gpu' in data) || (data.gpu !== null && data.gpu !== 'DmlExecutionProvider' && data.gpu !== 'CUDAExecutionProvider')
    || !('cpuLoad' in data) || !isPercentage(data.cpuLoad)
    || !('gpuLoad' in data) || (data.gpuLoad !== null && !isPercentage(data.gpuLoad))
    || !('models' in data) || !Array.isArray(data.models)) return null

  const models = [...new Set(data.models.filter(isModelId))]
  if (!models.length) return null
  return {
    cpu: data.cpu, cpuProvider: data.cpuProvider, gpu: data.gpu,
    cpuLoad: data.cpuLoad, gpuLoad: data.gpuLoad, models,
  }
}
