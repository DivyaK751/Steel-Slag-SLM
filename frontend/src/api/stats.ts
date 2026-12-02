import type { KnowledgeStats } from './types'

/** The papers and tables the assistant searches; null when the API has no counts. */
export async function fetchStats(): Promise<KnowledgeStats | null> {
  const response = await fetch('/stats')
  if (!response.ok) return null
  return (await response.json()) as KnowledgeStats
}

/** "963 papers · 7 tables indexed" */
export function statsLabel(stats: KnowledgeStats): string {
  const count = (value: number, noun: string) => `${value.toLocaleString('en-US')} ${noun}${value === 1 ? '' : 's'}`
  return `${count(stats.papers, 'paper')} · ${count(stats.tables, 'table')} indexed`
}
