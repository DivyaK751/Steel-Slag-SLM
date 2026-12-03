import { useEffect, useState } from 'react'

import { lastModified, pageLabel } from '../api/sources'
import { fetchStats } from '../api/stats'
import type { KnowledgeStats, SourcePaper, SourcePaperPage, SourceTable } from '../api/types'
import { doiLink } from '../citations/doiLink'
import { PAPERS_PER_PAGE, usePaperPage, useSourceTables, useTableRows, type Loaded } from '../hooks/useKnowledgeSources'
import { CloseIcon, DatabaseIcon, FileIcon, ListIcon, SearchIcon, TableIcon, UploadIcon } from './Icons'

type Tab = 'tables' | 'papers'

// The papers' card list and detail panel, hidden for now in favour of the papers table
const SHOW_PAPER_DETAILS = false
const MAX_LISTED_AUTHORS = 3

const formatCount = (count: number) => count.toLocaleString('en-US')
const formatDate = (date: Date) => date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
const paperTitle = (paper: SourcePaper) => paper.title ?? paper.paper_id
const byline = (paper: SourcePaper) => [paper.authors[0] ?? 'Unknown author', paper.year ?? 'n.d.'].join(' · ')

function matchesTable(table: SourceTable, query: string): boolean {
  return table.sheet.toLowerCase().includes(query.trim().toLowerCase())
}

/** Previous and next buttons, with which papers this page shows. */
function Pager({ label, offset, shown, total, isLoading, onPage }: { label: string; offset: number; shown: number; total: number; isLoading: boolean; onPage: (step: -1 | 1) => void }) {
  return (
    <nav className="pager" aria-label={label}>
      <button type="button" disabled={isLoading || offset === 0} onClick={() => onPage(-1)}>
        Previous
      </button>
      <span className="muted">{pageLabel(offset, shown, total)}</span>
      <button type="button" disabled={isLoading || offset + shown >= total} onClick={() => onPage(1)}>
        Next
      </button>
    </nav>
  )
}

function StatCard({ label, value, detail }: { label: string; value: string | number; detail: string }) {
  return (
    <div className="stat-card">
      <span>{label}</span>
      <strong>{value}</strong>
      <span>{detail}</span>
    </div>
  )
}

function SchemaTable({ table }: { table: SourceTable }) {
  return (
    <div className="preview-scroll">
      <table className="preview-table schema-table">
        <thead>
          <tr>
            <th>Column</th>
            <th>Type</th>
            <th>Description</th>
          </tr>
        </thead>
        <tbody>
          {table.columns.map((column) => (
            <tr key={column.name}>
              <td>{column.name}</td>
              <td className="muted">{column.type}</td>
              <td>{column.description ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** The table's rows, ROWS_PER_PAGE at a time, read from BigQuery page by page. */
function RowPreview({ table }: { table: SourceTable }) {
  const [page, setPage] = useState(0)
  const loaded = useTableRows(table.name, page)
  const rows = loaded.value?.rows ?? []
  return (
    <>
      <div className="preview-scroll">
        <table className="preview-table">
          <thead>
            <tr>
              {table.columns.map((column) => (
                <th key={column.name}>
                  {column.name}
                  <span>{column.type}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rowIndex) => (
              // Rows have no key of their own: several share a source_id
              <tr key={rowIndex}>
                {row.map((cell, index) => (
                  <td key={table.columns[index]?.name ?? index}>{cell === null ? '—' : String(cell)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <footer>
        {loaded.error && <p className="form-error">{loaded.error}</p>}
        {!loaded.value && !loaded.error && <span>Loading rows…</span>}
        {loaded.value && (
          <Pager
            label="Row pages"
            offset={loaded.value.offset}
            shown={rows.length}
            total={loaded.value.total}
            isLoading={loaded.isLoading}
            onPage={(step) => setPage((current) => current + step)}
          />
        )}
      </footer>
    </>
  )
}

function TableDetail({ table }: { table: SourceTable }) {
  const [view, setView] = useState<'schema' | 'preview'>('schema')
  return (
    <section className="source-detail">
      <header>
        <h3>{table.sheet}</h3>
        <div className="tabs detail-tabs" role="tablist">
          <button type="button" role="tab" aria-selected={view === 'schema'} onClick={() => setView('schema')}>
            <ListIcon /> Schema
          </button>
          <button type="button" role="tab" aria-selected={view === 'preview'} onClick={() => setView('preview')}>
            <TableIcon /> Preview
          </button>
        </div>
      </header>
      {view === 'schema' ? <SchemaTable table={table} /> : <RowPreview table={table} />}
    </section>
  )
}

function PaperDetail({ paper, onClose }: { paper: SourcePaper; onClose?: () => void }) {
  const doi = paper.doi ? doiLink(paper.doi) : null
  return (
    <section className="source-detail">
      <header className={onClose ? 'closable-header' : undefined}>
        {onClose && (
          <button type="button" className="panel-close" aria-label="Close paper details" onClick={onClose}>
            <CloseIcon />
          </button>
        )}
        <h3>{paperTitle(paper)}</h3>
        <p>
          {paper.authors.join(', ') || 'Unknown authors'} · {paper.year ?? 'n.d.'}
        </p>
      </header>
      <dl className="paper-facts">
        <dt className="full-row">Abstract</dt>
        <dd className="full-row abstract">{paper.abstract ?? 'No abstract on record.'}</dd>
        <dt>Indexed passages</dt>
        <dd>{formatCount(paper.passages)}</dd>
        {doi && (
          <>
            <dt>DOI</dt>
            <dd>
              <a href={doi.href} target="_blank" rel="noreferrer">
                {doi.text}
              </a>
            </dd>
          </>
        )}
        {paper.drive_link && (
          <>
            <dt>Drive file</dt>
            <dd>
              <a href={paper.drive_link} target="_blank" rel="noreferrer">
                Open PDF
              </a>
            </dd>
          </>
        )}
        <dt>OpenAlex ID</dt>
        <dd className="mono">{paper.paper_id}</dd>
        {paper.added_at && (
          <>
            <dt>Added</dt>
            <dd>{formatDate(new Date(paper.added_at))}</dd>
          </>
        )}
      </dl>
    </section>
  )
}

/** "A, B, C et al." for a long author list; the full list shows on hover. */
function authorList(authors: string[]): string {
  if (authors.length === 0) return '—'
  const listed = authors.slice(0, MAX_LISTED_AUTHORS).join(', ')
  return authors.length > MAX_LISTED_AUTHORS ? `${listed} et al.` : listed
}

/** One page of the matching papers as a table, with the pager under it. */
interface PapersTableProps {
  loaded: Loaded<SourcePaperPage>
  query: string
  openId: string | null // the paper whose details are open, highlighted in the table
  onOpen: (paper: SourcePaper) => void
  onPage: (step: -1 | 1) => void
}

function PapersTable({ loaded, query, openId, onOpen, onPage }: PapersTableProps) {
  const papers = loaded.value?.papers ?? []
  return (
    <section className="source-detail">
      <div className="preview-scroll">
        <table className="preview-table papers-table">
          <thead>
            <tr>
              <th>OpenAlex ID</th>
              <th>Title</th>
              <th>Authors</th>
              <th>Keywords</th>
              <th>Year</th>
            </tr>
          </thead>
          <tbody>
            {papers.map((paper) => (
              <tr
                key={paper.paper_id}
                className={paper.paper_id === openId ? 'is-open' : undefined}
                tabIndex={0}
                aria-selected={paper.paper_id === openId}
                onClick={() => onOpen(paper)}
                onKeyDown={(event) => event.key === 'Enter' && onOpen(paper)}
              >
                <td className="mono">{paper.paper_id}</td>
                <td>{paper.title ?? '—'}</td>
                <td title={paper.authors.join(', ')}>{authorList(paper.authors)}</td>
                <td>{paper.keywords.join(', ') || '—'}</td>
                <td>{paper.year ?? '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <footer>
        <ListNote loaded={loaded} shown={papers.length} query={query} noun="papers" />
        {loaded.value && loaded.value.total > 0 && (
          <Pager
            label="Paper pages"
            offset={loaded.value.offset}
            shown={papers.length}
            total={loaded.value.total}
            isLoading={loaded.isLoading}
            onPage={onPage}
          />
        )}
      </footer>
    </section>
  )
}

/** What a list shows while it loads, when it failed, or when the search hides everything. */
function ListNote({ loaded, shown, query, noun }: { loaded: Loaded<unknown>; shown: number; query: string; noun: string }) {
  if (loaded.isLoading && shown === 0) return <p className="muted">Loading {noun}…</p>
  if (loaded.error) return <p className="form-error">{loaded.error}</p>
  if (shown === 0) return <p className="muted">{query ? `No ${noun} match “${query}”.` : `No ${noun} yet.`}</p>
  return null
}

/** The BigQuery tables and indexed papers the assistant searches, with a preview of each. */
export function KnowledgeSources() {
  const [tab, setTab] = useState<Tab>('tables')
  const [query, setQuery] = useState('')
  const [paperPage, setPaperPage] = useState(0)
  const [selectedTable, setSelectedTable] = useState<string | null>(null)
  const [selectedPaper, setSelectedPaper] = useState<string | null>(null)
  // The paper opened from the table; kept as a whole so it stays open on other pages
  const [openPaper, setOpenPaper] = useState<SourcePaper | null>(null)

  useEffect(() => {
    if (!openPaper) return
    const closeOnEscape = (event: KeyboardEvent) => event.key === 'Escape' && setOpenPaper(null)
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [openPaper])
  const [stats, setStats] = useState<KnowledgeStats | null>(null) // every paper, not one page
  const tablesLoaded = useSourceTables()
  const papersLoaded = usePaperPage(query, paperPage)

  useEffect(() => {
    let isActive = true
    fetchStats()
      .then((loaded) => isActive && setStats(loaded))
      .catch(() => isActive && setStats(null))
    return () => {
      isActive = false
    }
  }, [])

  const allTables = tablesLoaded.value ?? []
  const tables = allTables.filter((item) => matchesTable(item, query))
  const papers = papersLoaded.value?.papers ?? [] // the server searches and pages these
  // Keep the detail pane on a visible item when the search hides the selected one
  const table = tables.find((item) => item.table_id === selectedTable) ?? tables[0]
  const paper = papers.find((item) => item.paper_id === selectedPaper) ?? papers[0]

  const totalRows = allTables.reduce((sum, item) => sum + item.row_count, 0)
  const updated = lastModified(allTables)
  const pending = (loaded: Loaded<unknown>) => (loaded.isLoading ? '…' : '—')

  return (
    <main className="page">
      <header className="page-header">
        <div>
          <h1>Knowledge sources</h1>
          <p>The data and literature the assistant searches and cites.</p>
        </div>
        <button type="button" className="button-primary" disabled title="Coming soon">
          <UploadIcon /> Add source
        </button>
      </header>

      <div className="stat-row">
        <StatCard
          label="Research papers"
          value={stats ? formatCount(stats.papers) : pending(papersLoaded)}
          detail={stats ? `${formatCount(stats.passages)} passages` : 'passages'}
        />
        <StatCard
          label="BigQuery tables"
          value={allTables.length || pending(tablesLoaded)}
          detail={`${formatCount(totalRows)} rows`}
        />
        <StatCard label="Tables last updated" value={updated ? formatDate(updated) : pending(tablesLoaded)} detail="extraction tables" />
      </div>

      <div className="sources-toolbar">
        <div className="tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === 'tables'} onClick={() => setTab('tables')}>
            <DatabaseIcon /> BigQuery tables
          </button>
          <button type="button" role="tab" aria-selected={tab === 'papers'} onClick={() => setTab('papers')}>
            <FileIcon /> Research papers
          </button>
        </div>
        <label className="search-box">
          <SearchIcon />
          <input placeholder="Search sources" value={query} onChange={(event) => {
              setQuery(event.target.value)
              setPaperPage(0) // a new search starts on its first page
            }} />
        </label>
      </div>

      {tab === 'papers' && !SHOW_PAPER_DETAILS ? (
        <div className="papers-view">
          {openPaper && (
            // Keyed by paper so the drawer slides in again for each one
            <aside key={openPaper.paper_id} className="paper-drawer" aria-label="Paper details">
              <PaperDetail paper={openPaper} onClose={() => setOpenPaper(null)} />
            </aside>
          )}
          <PapersTable
            loaded={papersLoaded}
            query={query}
            openId={openPaper?.paper_id ?? null}
            // Clicking the open paper again closes it
            onOpen={(clicked) => setOpenPaper((open) => (open?.paper_id === clicked.paper_id ? null : clicked))}
            onPage={(step) => setPaperPage((page) => page + step)}
          />
        </div>
      ) : (
        <div className="sources-body">
          <div className="source-list">
            {tab === 'tables' &&
              tables.map((item) => (
                <button
                  key={item.table_id}
                  type="button"
                  className={item === table ? 'source-card is-active' : 'source-card'}
                  onClick={() => setSelectedTable(item.table_id)}
                >
                  <strong>{item.sheet}</strong>
                  <span className="muted">
                    {formatCount(item.row_count)} rows{item.modified && ` · ${formatDate(new Date(item.modified))}`}
                  </span>
                </button>
              ))}
            {tab === 'papers' &&
              papers.map((item) => (
                <button
                  key={item.paper_id}
                  type="button"
                  className={item === paper ? 'source-card is-active' : 'source-card'}
                  onClick={() => setSelectedPaper(item.paper_id)}
                >
                  <span className="muted">{byline(item)}</span>
                  <strong>{paperTitle(item)}</strong>
                  <span className="muted">{formatCount(item.passages)} passages</span>
                </button>
              ))}
            {tab === 'tables' && <ListNote loaded={tablesLoaded} shown={tables.length} query={query} noun="tables" />}
            {tab === 'papers' && <ListNote loaded={papersLoaded} shown={papers.length} query={query} noun="papers" />}
            {tab === 'papers' && papersLoaded.value && papersLoaded.value.total > PAPERS_PER_PAGE && (
              <Pager
                label="Paper pages"
                offset={papersLoaded.value.offset}
                shown={papers.length}
                total={papersLoaded.value.total}
                isLoading={papersLoaded.isLoading}
                onPage={(step) => setPaperPage((page) => page + step)}
              />
            )}
          </div>
          {/* keyed by table so its view and page start fresh on each table */}
          {tab === 'tables' && table && <TableDetail key={table.name} table={table} />}
          {tab === 'papers' && paper && <PaperDetail paper={paper} />}
        </div>
      )}
    </main>
  )
}
