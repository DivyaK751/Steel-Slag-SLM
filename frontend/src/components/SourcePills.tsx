import { useState } from 'react'

import type { Citation } from '../api/types'
import { doiLink } from '../citations/doiLink'

/** "Huijgen 2005 · Title": first author's surname, year and title. */
function pillLabel(citation: Citation): string {
  const surname = citation.authors[0]?.split(' ').at(-1)
  const lead = [surname, citation.year].filter(Boolean).join(' ')
  const title = citation.title ?? citation.paper_id
  return lead ? `${lead} · ${title}` : title
}

const SHOWN = 5 // papers shown before "+N more"

/** The papers an answer cited, one pill each, below the answer; the first five, then "+N more". */
export function SourcePills({ citations }: { citations: Citation[] }) {
  const [isExpanded, setIsExpanded] = useState(false)
  // The same paper can be cited under several labels; show it once, in order of first use
  const papers = [...new Map(citations.map((citation) => [citation.paper_id, citation])).values()]
  if (papers.length === 0) return null
  const hidden = papers.length - SHOWN
  const shown = isExpanded || hidden <= 0 ? papers : papers.slice(0, SHOWN)
  return (
    <div className="source-pills">
      {shown.map((citation) =>
        citation.doi ? (
          <a
            key={citation.paper_id}
            className="source-pill"
            href={doiLink(citation.doi).href}
            target="_blank"
            rel="noreferrer"
            title={pillLabel(citation)}
          >
            {pillLabel(citation)}
          </a>
        ) : (
          <span key={citation.paper_id} className="source-pill" title={pillLabel(citation)}>
            {pillLabel(citation)}
          </span>
        ),
      )}
      {hidden > 0 && (
        <button type="button" className="source-pill source-more" onClick={() => setIsExpanded(!isExpanded)}>
          {isExpanded ? 'Show fewer' : `+${hidden} more`}
        </button>
      )}
    </div>
  )
}
