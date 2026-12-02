import { useCallback, useEffect, useState } from 'react'

import { fetchPaperPage, fetchSourceTables, fetchTableRows } from '../api/sources'
import type { SourcePaperPage, SourceRowPage, SourceTable } from '../api/types'

export const PAPERS_PER_PAGE = 25
export const ROWS_PER_PAGE = 10
const SEARCH_DELAY_MS = 300 // wait for a pause in typing before searching

/** One request's result: still loading, loaded, or why it failed. */
export interface Loaded<T> {
  value: T | null
  isLoading: boolean
  error: string | null
}

/** Run load whenever it changes, keeping the last result on screen while the next one loads. */
function useLoaded<T>(load: () => Promise<T>): Loaded<T> {
  const [state, setState] = useState<Loaded<T>>({ value: null, isLoading: true, error: null })
  useEffect(() => {
    let isActive = true
    setState((previous) => ({ ...previous, isLoading: true }))
    load()
      .then((value) => isActive && setState({ value, isLoading: false, error: null }))
      .catch((error: Error) => isActive && setState({ value: null, isLoading: false, error: error.message }))
    return () => {
      isActive = false
    }
  }, [load])
  return state
}

/** The extraction tables the assistant reads (seven, so all at once). */
export function useSourceTables(): Loaded<SourceTable[]> {
  return useLoaded(fetchSourceTables)
}

/** One page of the papers matching query; page counts from 0. */
export function usePaperPage(query: string, page: number): Loaded<SourcePaperPage> {
  const [searched, setSearched] = useState(query)
  useEffect(() => {
    const timer = setTimeout(() => setSearched(query), SEARCH_DELAY_MS)
    return () => clearTimeout(timer)
  }, [query])
  const load = useCallback(() => fetchPaperPage(searched, page * PAPERS_PER_PAGE, PAPERS_PER_PAGE), [searched, page])
  return useLoaded(load)
}

/** One page of a table's rows; page counts from 0. */
export function useTableRows(name: string, page: number): Loaded<SourceRowPage> {
  const load = useCallback(() => fetchTableRows(name, page * ROWS_PER_PAGE, ROWS_PER_PAGE), [name, page])
  return useLoaded(load)
}
