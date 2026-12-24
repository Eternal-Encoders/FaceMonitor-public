import type { ExpressionCounts, Face, Settings } from '../../../entities'

export type CaptureKind = 'tab' | 'webcam'
export type CaptureSettings = Pick<Settings, 'fps' | 'device' | 'model'>
export type CaptureFrame = { jpeg: Blob; faces: Face[] }
export type CaptureState =
  | { phase: 'selecting'; kind: CaptureKind }
  | { phase: 'preview'; kind: CaptureKind; stream: MediaStream }
  | { phase: 'running'; counts: ExpressionCounts; frame?: CaptureFrame }
  | { phase: 'closed'; message: string; error: boolean; counts?: ExpressionCounts }

export type Session = {
  kind: CaptureKind
  controller: AbortController
  stream?: MediaStream
  counts?: ExpressionCounts
  previousCounts?: ExpressionCounts
}
export type CaptureProps = {
  kind: CaptureKind
  state: CaptureState
  onConfirm?: () => void
  onStop: () => void
}

export type PreviewProps = Pick<CaptureProps, 'kind' | 'onConfirm'> & { stream: MediaStream }
export type CapturedResultProps = { kind: CaptureKind; frame: CaptureFrame }
