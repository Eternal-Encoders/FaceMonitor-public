import type { expressions } from './consts'

export type ExpressionCounts = Record<keyof typeof expressions, number>
export type Face = {
  trackId: number
  expression: keyof typeof expressions
  box: [number, number, number, number]
}

type Frame = { time: number; faces: Face[]; sourceFps: number | null; analysisFps: number }
export type AnalysisFrame = Frame & { type: 'frame' }
export type LiveFrame = Frame & { type: 'live_frame'; jpeg: string; analyzed: boolean }
export type AnalysisInput = { kind: 'file'; file: File } | { kind: 'mjpeg'; url: string }

export type AnalysisEvent = AnalysisFrame | LiveFrame | { type: 'skipped_frame' } | { type: 'reconnecting' }
  | { type: 'done' } | { type: 'error'; message: string }
