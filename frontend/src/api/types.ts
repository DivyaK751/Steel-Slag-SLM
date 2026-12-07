// Mirrors Citation and ChatEvent in src/steel_slag_slm/schemas.py and SlagProfile in
// rag/similar_slags.py (contract: docs/adr/005)

export interface Citation {
  label: string // as written in the answer, without brackets, e.g. "P3"
  paper_id: string
  title: string | null
  authors: string[]
  year: number | null
  doi: string | null
  pages: number[]
}

export type ChatEventType = 'status' | 'process' | 'thinking' | 'token' | 'citations' | 'done' | 'error'

export interface ChatEvent {
  type: ChatEventType
  text: string
  citations: Citation[]
  process?: ProcessTrace | null // only on a "process" event
}

// Mirrors ProcessTrace in schemas.py: how one message was read, routed and looked up
export interface ReadTrace {
  seconds: number
  is_read: boolean // false: no valid form came back, so the message was searched as typed
  message_type: string
  values_only: boolean
  properties: string[] // "<sheet>.<column>"
  filters: string[] // e.g. "concrete_performance.scm_replacement_pct = 20"
  chemistry: Record<string, number>
  about_my_slag: boolean
  missing_fields: string[]
  search_query: string
}

export type ToolName = 'similar_slags' | 'lookup' | 'paper_search'

export interface SimilarMatchTrace {
  label: string
  paper_id: string
  material_id: string
  steel_slag_type: string | null
  distance: number | null
  shared_phases: string[]
  match: string
}

export interface ColumnTrace {
  sheet: string
  column: string
  unit: string
  low: number
  high: number
  values: number
  studies: number
  role: 'asked' | 'filter' | 'other' // asked for by the question, filtered on, or context only
}

export interface PassageTrace {
  label: string
  paper_id: string
  title: string
  section: string
  kind: string
  pages: number[]
  score: number
  preview: string
  is_in_evidence: boolean
}

export interface ProcessTrace {
  read: ReadTrace
  planned: ToolName[] // the tools the router chose; a fallback search adds one
  tools: { tool: ToolName; seconds: number }[] // finished so far, in the order they ran
  running: ToolName | null // the tool running now
  is_done: boolean // false while tools are still running
  notes: string[]
  similar: {
    steel_slag_type: string
    oxide_coverage_pct: number
    flags: string[]
    matches: SimilarMatchTrace[]
  } | null
  lookup: {
    queries: string[]
    is_cached: boolean // the rows came from the tables read once at startup
    paper_count: number | null // papers the queries were limited to; null: every paper
    rows_read: number
    slags_considered: number
    rows_considered: number
    slags_kept: number
    rows_kept: number
    papers_kept: number
    columns: ColumnTrace[]
    sheets_without_data: string[]
  } | null
  search: { query: string; passages: PassageTrace[] } | null
  evidence_chars: number
  form?: Record<string, unknown> | null // the question's form; sent back as `previous`, never read here
}

export interface SlagProfile {
  steel_slag_type: string
  oxides: Record<string, number> // wt% by catalogue column, e.g. { cao_pct: 38 }
  mineral_phases: string[]
  cooling: string | null
}

// GET /profile/options: the lists the backend validates a profile against
export interface ProfileOptions {
  slag_types: string[]
  oxides: { column: string; label: string }[]
}

// GET /stats: what the assistant searches, for the chat header
export interface KnowledgeStats {
  papers: number
  passages: number
  tables: number
}

// GET /sources/tables: one extraction table the assistant reads
export interface SourceTable {
  name: string // the table's name in its dataset, used in the rows URL
  table_id: string // project.dataset.table
  sheet: string // workbook tab, e.g. "6 Concrete Performance"
  description: string | null
  row_count: number
  modified: string | null // ISO timestamp
  columns: { name: string; type: string; description: string | null }[]
}

// GET /sources/tables/{name}/rows?offset=&limit=: one page of a table's rows, in column order
export interface SourceRowPage {
  rows: (string | number | boolean | null)[][]
  total: number // rows in the table
  offset: number
}

// GET /sources/papers: one paper in the search index
export interface SourcePaper {
  paper_id: string // OpenAlex id
  title: string | null // null when the paper has no registry row
  authors: string[]
  keywords: string[]
  year: number | null
  doi: string | null
  abstract: string | null
  drive_link: string | null
  added_at: string | null // ISO timestamp
  passages: number
}

// GET /sources/papers?q=&offset=&limit=: one page of the papers matching a search
export interface SourcePaperPage {
  papers: SourcePaper[]
  total: number // papers matching the search, across every page
  offset: number
}

// GET /models: what the Reader and Writer pickers offer
export interface ModelInfo {
  id: string // the gateway's name, sent back in the chat request
  label: string
  supports_thinking: boolean
}

// GET /models/health: whether each health-checked model (the Qwens) answered, by its id
export type ModelHealth = Record<string, boolean>

export interface ModelOptions {
  models: ModelInfo[]
  reader_default: string
  answer_default: string
}

// The model fields of POST /chat; left out, the backend uses its config defaults
export interface ModelChoice {
  reader_model: string
  answer_model: string
  thinking: boolean
}
