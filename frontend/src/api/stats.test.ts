import { describe, expect, it } from 'vitest'

import { statsLabel } from './stats'

describe('statsLabel', () => {
  it('counts papers and tables with thousands separators', () => {
    expect(statsLabel({ papers: 1963, passages: 80000, tables: 7 })).toBe('1,963 papers · 7 tables indexed')
  })

  it('uses the singular for one', () => {
    expect(statsLabel({ papers: 1, passages: 3, tables: 1 })).toBe('1 paper · 1 table indexed')
  })
})
