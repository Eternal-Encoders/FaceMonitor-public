import type { ExpressionCounts } from '../model'

export function emptyExpressionCounts(): ExpressionCounts {
  return { anger: 0, contempt: 0, disgust: 0, fear: 0, happiness: 0, neutral: 0, sadness: 0, surprise: 0 }
}
