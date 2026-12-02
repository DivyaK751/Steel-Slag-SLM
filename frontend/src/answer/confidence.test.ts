import { describe, expect, it } from 'vitest'

import { splitConfidence } from './confidence'

describe('splitConfidence', () => {
  it('takes the closing confidence line off the answer', () => {
    const parts = splitConfidence('Strength was 42 MPa [S1].\n\nConfidence: medium - one paper reports this value.')

    expect(parts.body).toBe('Strength was 42 MPa [S1].')
    expect(parts.confidence).toEqual({ level: 'medium', reason: 'one paper reports this value.' })
  })

  it('reads a bold label, a capital level and a long dash', () => {
    expect(splitConfidence('A.\n**Confidence:** High — three papers agree.').confidence).toEqual({
      level: 'high',
      reason: 'three papers agree.',
    })
  })

  it('leaves an answer without the line, or mentioning confidence elsewhere, as it is', () => {
    expect(splitConfidence('Hello! Ask me about steel slag.')).toEqual({
      body: 'Hello! Ask me about steel slag.',
      confidence: null,
    })
    const middle = 'Confidence: low - x\nMore text after it.'
    expect(splitConfidence(middle).confidence).toBeNull()
  })
})
