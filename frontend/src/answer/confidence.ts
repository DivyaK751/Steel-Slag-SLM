export type ConfidenceLevel = 'high' | 'medium' | 'low'

export interface AnswerParts {
  body: string // the answer without its confidence line
  confidence: { level: ConfidenceLevel; reason: string } | null
}

// The answer prompt ends every slag answer with "Confidence: <high|medium|low> - <reason>";
// the model sometimes bolds the label or uses a dash of another width
const CONFIDENCE_LINE = /^\s*\**confidence:?\**:?\s*\**(high|medium|low)\**\s*(?:[-–—:]\s*(.*))?$/i

/** Split the answer's closing confidence line from the rest, so it can show as a badge. */
export function splitConfidence(answer: string): AnswerParts {
  const lines = answer.trimEnd().split('\n')
  const match = lines.at(-1)?.match(CONFIDENCE_LINE)
  if (!match) return { body: answer, confidence: null }
  return {
    body: lines.slice(0, -1).join('\n').trimEnd(),
    confidence: { level: match[1].toLowerCase() as ConfidenceLevel, reason: (match[2] ?? '').trim() },
  }
}
