import { describe, expect, it } from 'vitest'

import { lastModified, pageLabel } from './sources'
import type { SourceTable } from './types'

const table = (table_id: string, modified: string | null): SourceTable => ({
  name: table_id,
  table_id,
  sheet: '2 Feedstock Chemistry',
  description: null,
  row_count: 0,
  modified,
  columns: [],
})

describe('lastModified', () => {
  it('picks the latest change', () => {
    const tables = [table('a.b.c', '2026-11-01T00:00:00Z'), table('a.b.d', '2026-11-30T00:00:00Z'), table('a.b.e', null)]
    expect(lastModified(tables)?.toISOString()).toBe('2026-11-30T00:00:00.000Z')
  })

  it('is null when no table says', () => {
    expect(lastModified([table('a.b.c', null)])).toBeNull()
  })
})

describe('pageLabel', () => {
  it('counts from one with thousands separators', () => {
    expect(pageLabel(25, 25, 1963)).toBe('26–50 of 1,963')
  })

  it('reads a short last page and an empty search', () => {
    expect(pageLabel(950, 13, 963)).toBe('951–963 of 963')
    expect(pageLabel(0, 0, 0)).toBe('0 of 0')
  })
})
