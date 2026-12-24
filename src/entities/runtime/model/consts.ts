import type { Settings } from './types'

export const MAX_ANALYSIS_FPS = 30
export const DEFAULT_ANALYSIS_FPS = 5
export const DEFAULT_RUNTIME = { model: 'afew', device: 'cpu' } satisfies Pick<Settings, 'model' | 'device'>
export const STORAGE_KEY = 'facemonitor.settings'

export const modelLabels = {
  afew: 'EfficientNet-B0 · AFEW',
  vgaf: 'EfficientNet-B0 · VGAF',
  'afew-eyes': 'AFEW · выравнивание по глазам',
  'afew-adapted': 'AFEW · дообучение на RAVDESS',
  'afew-portrait': 'AFEW · обучение на портретах',
  'afew-localizer': 'AFEW · дообученный детектор YuNet',
  'afew-portrait-eyes': 'YuNet + AFEW · по линии глаз',
}

export const experimentalNotes: Partial<Record<keyof typeof modelLabels, string>> = {
  'afew-adapted': 'Эксперимент. Дообучены последний свёрточный и выходной слои.',
  'afew-portrait': 'Эксперимент. Классификатор обучен на автоматической разметке портретов.',
  'afew-localizer': 'Эксперимент. На EasyPortrait дообучен только детектор лиц.',
  'afew-portrait-eyes': 'Эксперимент. На EasyPortrait дообучены детектор YuNet и классификатор AFEW. Лицо выравнивается по глазам.',
}

export const providerLabels = {
  CPUExecutionProvider: 'CPU · ONNX Runtime',
  'OpenVINO-CPU': 'CPU · OpenVINO',
  DmlExecutionProvider: 'GPU · DirectML',
  CUDAExecutionProvider: 'GPU · CUDA',
}
