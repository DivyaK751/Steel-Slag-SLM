import type { SourcePaperPage, SourceRowPage, SourceTable } from './types'

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path)
  if (!response.ok) {
    // 404: the API runs without its index; anything else: BigQuery or the API failed
    throw new Error(response.status === 404 ? 'The assistant was started without its sources.' : `Could not load ${path} (${response.status}).`)
  }
  return (await response.json()) as T
}

/** The extraction tables the assistant reads, in workbook order. */
export const fetchSourceTables = () => getJson<SourceTable[]>('/sources/tables')

/** One page of a table's rows, in the table's stored order. */
export function fetchTableRows(name: string, offset: number, limit: number): Promise<SourceRowPage> {
  const params = new URLSearchParams({ offset: String(offset), limit: String(limit) })
  return getJson<SourceRowPage>(`/sources/tables/${encodeURIComponent(name)}/rows?${params}`)
}

/** One page of the indexed papers matching the query (every paper when blank), newest first. */
export function fetchPaperPage(query: string, offset: number, limit: number): Promise<SourcePaperPage> {
  const params = new URLSearchParams({ q: query.trim(), offset: String(offset), limit: String(limit) })
  return getJson<SourcePaperPage>(`/sources/papers?${params}`)
}

/** "26–50 of 963" for the page starting at offset. */
export function pageLabel(offset: number, shown: number, total: number): string {
  if (total === 0) return '0 of 0'
  return `${(offset + 1).toLocaleString('en-US')}–${(offset + shown).toLocaleString('en-US')} of ${total.toLocaleString('en-US')}`
}

/** The latest time any table changed, or null when none says. */
export function lastModified(tables: SourceTable[]): Date | null {
  const times = tables.flatMap((table) => (table.modified ? [Date.parse(table.modified)] : []))
  return times.length > 0 ? new Date(Math.max(...times)) : null
}
