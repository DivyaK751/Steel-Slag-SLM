import { describe, expect, it } from 'vitest'

import { followUpFor, missingDetail } from './clarify'

describe('missingDetail', () => {
  it('turns a column name into words without its unit', () => {
    expect(missingDetail('concrete_performance.scm_replacement_pct')).toBe('scm replacement')
    expect(missingDetail('concrete_performance.compressive_strength_28d_mpa')).toBe('compressive strength 28d')
  })

  it('keeps a phrase as the reader wrote it', () => {
    expect(missingDetail('curing age')).toBe('curing age')
  })
})

describe('followUpFor', () => {
  it('starts a follow-up the user finishes with the value', () => {
    expect(followUpFor('curing age')).toBe('Same question, but with curing age of ')
  })
})
