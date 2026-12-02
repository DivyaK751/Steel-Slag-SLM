import type { ReactNode } from 'react'

import type { ColumnTrace, ProcessTrace, ReadTrace, ToolName } from '../api/types'

const TOOL_NAMES: Record<ToolName, string> = {
  similar_slags: 'Similar slags',
  lookup: 'Table lookup',
  paper_search: 'Paper search',
}
const MESSAGE_TYPES: Record<string, string> = {
  question: 'Question',
  follow_up: 'Follow-up',
  chat: 'Small talk',
  off_topic: 'Off-topic',
}

const count = (value: number) => value.toLocaleString('en-US')
const seconds = (value: number) => `${value.toFixed(1)} s`

/** "concrete_performance.compressive_strength_28d_mpa" → its column, then its sheet. */
function ColumnName({ name }: { name: string }) {
  const [sheet, column] = name.includes('.') ? name.split('.', 2) : ['', name]
  return (
    <span className="process-chip mono" title={name}>
      {column}
      {sheet && <span className="muted"> · {sheet.replaceAll('_', ' ')}</span>}
    </span>
  )
}

function Step({ number, title, aside, children }: { number: number; title: string; aside?: string; children: ReactNode }) {
  return (
    <section className="process-step">
      <span className="process-dot">{number}</span>
      <header>
        <h4>{title}</h4>
        {aside && <span className="muted">{aside}</span>}
      </header>
      {children}
    </section>
  )
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </>
  )
}

function ReadStep({ read }: { read: ReadTrace }) {
  const chemistry = Object.entries(read.chemistry)
  return (
    <Step number={1} title="Read the question" aside={seconds(read.seconds)}>
      {!read.is_read && <p className="process-note">The reader gave no valid form, so the papers were searched with the message as typed.</p>}
      <div className="process-badges">
        <span className="process-badge">{MESSAGE_TYPES[read.message_type] ?? read.message_type}</span>
        <span className="process-badge">{read.values_only ? 'Values only' : 'Needs reasoning'}</span>
        {read.about_my_slag && <span className="process-badge">About my slag</span>}
      </div>
      <dl className="process-fields">
        {read.properties.length > 0 && (
          <Field label="Asked for">
            {read.properties.map((name) => <ColumnName key={name} name={name} />)}
          </Field>
        )}
        {read.filters.length > 0 && (
          <Field label="Filters">
            {read.filters.map((filter) => <span key={filter} className="process-chip mono">{filter}</span>)}
          </Field>
        )}
        {chemistry.length > 0 && (
          <Field label="Chemistry">
            {chemistry.map(([oxide, pct]) => <span key={oxide} className="process-chip mono">{`${oxide} = ${pct}`}</span>)}
          </Field>
        )}
        {read.search_query && <Field label="Search query"><span className="mono">{read.search_query}</span></Field>}
        {read.missing_fields.length > 0 && <Field label="Not given">{read.missing_fields.join(', ')}</Field>}
      </dl>
    </Step>
  )
}

const ROLE_TAGS: Record<ColumnTrace['role'], string> = { asked: 'asked for', filter: 'filter', other: '' }

/** Each column's range, values and papers; asked-for and filtered columns are tagged. */
function ColumnTable({ columns }: { columns: ColumnTrace[] }) {
  return (
    <table className="process-table">
      <thead>
        <tr><th>Column</th><th>Range</th><th>Values</th><th>Papers</th></tr>
      </thead>
      <tbody>
        {columns.map((column) => (
          <tr key={`${column.sheet}.${column.column}`} className={column.role === 'asked' ? 'is-asked' : ''}>
            <td className="mono" title={column.sheet}>
              {column.column}
              {ROLE_TAGS[column.role] && <span className="process-role">{ROLE_TAGS[column.role]}</span>}
            </td>
            <td>{column.low === column.high ? column.low : `${column.low} – ${column.high}`} {column.unit}</td>
            <td>{column.values}</td>
            <td>{column.studies}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

type ToolState = 'done' | 'running' | 'waiting'

/** Every tool in run order with its state: finished ones, the running one, then the rest. */
function routeTools(process: ProcessTrace): { tool: ToolName; state: ToolState; took?: number }[] {
  const done = process.tools.map(({ tool, seconds: took }) => ({ tool, state: 'done' as const, took }))
  const started = new Set<ToolName>(process.tools.map(({ tool }) => tool))
  const running = process.running && !started.has(process.running) ? [{ tool: process.running, state: 'running' as const }] : []
  if (process.running) started.add(process.running)
  const waiting = process.planned.filter((tool) => !started.has(tool)).map((tool) => ({ tool, state: 'waiting' as const }))
  return [...done, ...running, ...waiting]
}

/** Each step from the message to the evidence, numbered in the order it ran. */
export function ProcessPanel({ process, isStopped = false }: { process: ProcessTrace; isStopped?: boolean }) {
  const { similar, lookup, search } = process
  const named = lookup?.columns.filter((column) => column.role !== 'other') ?? []
  const others = lookup?.columns.filter((column) => column.role === 'other') ?? []
  let step = 2
  const route = routeTools(process)
  const total = process.read.seconds + process.tools.reduce((sum, tool) => sum + tool.seconds, 0)
  return (
    <div className="process">
      <ReadStep read={process.read} />

      <Step number={step++} title="Route to tools">
        {route.length === 0 ? (
          <p className="muted">No tools: the assistant replies without evidence.</p>
        ) : (
          <div className="process-route">
            {route.map(({ tool, state, took }, index) => (
              <span key={tool}>
                {index > 0 && <span className="muted"> → </span>}
                <span className={`process-tool is-${state}`}>
                  {state === 'running' && <span className="process-spinner" aria-hidden="true" />}
                  {TOOL_NAMES[tool] ?? tool}{' '}
                  <span className="muted">{state === 'done' && took !== undefined ? seconds(took) : state}</span>
                </span>
              </span>
            ))}
          </div>
        )}
        {process.notes.map((note) => <p key={note} className="process-note">{note}</p>)}
      </Step>

      {similar && (
        <Step number={step++} title="Similar slags" aside={`${similar.matches.length} matched`}>
          <p className="muted">
            Matched a {similar.steel_slag_type} slag on {similar.oxide_coverage_pct.toFixed(0)}% of its oxides
            {similar.flags.length > 0 && ` · ${similar.flags.join('; ')}`}
          </p>
          {similar.matches.length > 0 && (
            <table className="process-table">
              <thead>
                <tr><th>Slag</th><th>Paper · material</th><th>Type</th><th>Oxide distance</th><th>Shared phases</th><th>Match</th></tr>
              </thead>
              <tbody>
                {similar.matches.map((match) => (
                  <tr key={match.label}>
                    <td className="mono">{match.label}</td>
                    <td className="mono">{match.paper_id} · {match.material_id}</td>
                    <td>{match.steel_slag_type ?? '–'}</td>
                    <td>{match.distance === null ? 'not measurable' : match.distance.toFixed(2)}</td>
                    <td>{match.shared_phases.join(', ') || '–'}</td>
                    <td>{match.match}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Step>
      )}

      {lookup && (
        <Step number={step++} title="Extraction tables (BigQuery)">
          <div className="process-funnel">
            <div><strong>{count(lookup.rows_read)}</strong><span>rows {lookup.is_cached ? 'taken from the cached tables' : 'read'}{lookup.paper_count !== null && `, for ${lookup.paper_count} papers`}</span></div>
            <div><strong>{count(lookup.rows_considered)}</strong><span>rows on {count(lookup.slags_considered)} slags</span></div>
            <div className="is-kept"><strong>{count(lookup.rows_kept)}</strong><span>rows kept · {lookup.slags_kept} slags · {lookup.papers_kept} papers</span></div>
          </div>
          <p className="muted">The rows were then narrowed by the question's filters and asked-for columns.</p>
          {named.length > 0 && <ColumnTable columns={named} />}
          {others.length > 0 && (
            <details className="process-more" open={named.length === 0}>
              <summary>{others.length} other columns in these rows, passed on as context</summary>
              <ColumnTable columns={others} />
            </details>
          )}
          {lookup.sheets_without_data.length > 0 && (
            <p className="muted">No rows from: {lookup.sheets_without_data.join(', ')}</p>
          )}
          <details className="process-more">
            <summary>{lookup.queries.length} SQL queries{lookup.is_cached ? ', run once when the assistant started' : ' run'}</summary>
            <pre className="process-sql">{lookup.queries.join(';\n')}</pre>
          </details>
        </Step>
      )}

      {search && (
        <Step number={step++} title="Paper search" aside={`${search.passages.length} passages`}>
          <p><span className="muted">Query: </span><span className="mono">{search.query}</span></p>
          <ol className="process-passages">
            {search.passages.map((passage) => (
              <li key={passage.label} className={passage.is_in_evidence ? '' : 'is-cut'}>
                <div className="process-passage-head">
                  <span className="process-chip mono">{passage.label}</span>
                  <strong>{passage.title}</strong>
                  <span className="muted">score {passage.score.toFixed(2)}</span>
                </div>
                <span className="muted">
                  {[passage.section, passage.kind, passage.pages.length ? `p. ${passage.pages.join(', ')}` : ''].filter(Boolean).join(' · ')}
                  {!passage.is_in_evidence && ' · not sent to the answer model (length limit)'}
                </span>
                <p>{passage.preview}</p>
              </li>
            ))}
          </ol>
        </Step>
      )}

      {process.is_done ? (
        <Step number={step} title="Write the answer">
          <p className="muted">
            The answer model read {count(process.evidence_chars)} characters of evidence. Reading and tools took {seconds(total)}.
          </p>
        </Step>
      ) : isStopped ? (
        <Step number={step} title="Stopped">
          <p className="muted">The answer stopped before the tools finished.</p>
        </Step>
      ) : (
        <Step number={step} title={process.running ? `${TOOL_NAMES[process.running]}…` : 'Running tools…'}>
          <p className="muted process-waiting">
            <span className="process-spinner" aria-hidden="true" /> Results appear here when it finishes.
          </p>
        </Step>
      )}
    </div>
  )
}
