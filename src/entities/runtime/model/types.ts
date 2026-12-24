import type { modelLabels, providerLabels } from './consts'

export type ModelId = keyof typeof modelLabels
export type Device = 'cpu' | 'gpu'
export type RuntimeSelection = { model: ModelId; device: Device; provider: keyof typeof providerLabels }
export type Settings = Pick<RuntimeSelection, 'model' | 'device'> & { fps: number; limitPreview: boolean }
// null сохраняет необходимость явного выбора, если в хранилище оказался устаревший идентификатор.
export type SavedSettings = Omit<Settings, 'model'> & { model: ModelId | null }

export type RuntimeStatus = {
  cpu: true
  cpuProvider: 'CPUExecutionProvider' | 'OpenVINO-CPU'
  gpu: 'DmlExecutionProvider' | 'CUDAExecutionProvider' | null
  cpuLoad: number
  gpuLoad: number | null
  models: ModelId[]
}
