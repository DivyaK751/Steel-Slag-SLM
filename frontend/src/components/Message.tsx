import { useState } from 'react'
import Markdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { followUpFor, missingDetail } from '../answer/clarify'
import { splitConfidence, type AnswerParts } from '../answer/confidence'
import { CITATION_HREF_PREFIX, linkCitations } from '../citations/linkCitations'
import type { ChatMessage } from '../chats/messages'
import { CitationChip } from './CitationChip'
import { ProcessPanel } from './ProcessPanel'
import { SourcePills } from './SourcePills'

// remark-gfm renders the small tables the answer prompt asks for when comparing values
const MARKDOWN_PLUGINS = [remarkGfm]

/** Markdown links become citation chips when linkCitations made them, else open in a new tab. */
function answerComponents(message: ChatMessage): Components {
  const citations = new Map(message.citations.map((citation) => [citation.label, citation]))
  return {
    // A wide table scrolls sideways on its own, so the answer around it never does
    table: ({ children }) => (
      <div className="answer-table">
        <table>{children}</table>
      </div>
    ),
    a: ({ href, children }) => {
      if (href?.startsWith(CITATION_HREF_PREFIX)) {
        const label = href.slice(CITATION_HREF_PREFIX.length)
        return <CitationChip label={label} citation={citations.get(label)} isAnswerDone={message.isDone} />
      }
      return (
        <a href={href} target="_blank" rel="noreferrer">
          {children}
        </a>
      )
    },
  }
}

/** The writer's reasoning, open while it streams and folded away once the answer starts. */
function ThinkingBlock({ thinking, isAnswering }: { thinking: string; isAnswering: boolean }) {
  return (
    <details className="thinking-block" open={!isAnswering}>
      <summary>{isAnswering ? 'Thoughts' : 'Thinking…'}</summary>
      <p>{thinking}</p>
    </details>
  )
}

const CONFIDENCE_LABELS = { high: 'High confidence', medium: 'Medium confidence', low: 'Low confidence' }

/** The answer's confidence as a coloured badge; its reason shows on hover or focus. */
function ConfidenceBadge({ confidence }: { confidence: NonNullable<AnswerParts['confidence']> }) {
  return (
    <span className={`confidence confidence--${confidence.level}`} tabIndex={0} title={confidence.reason}>
      {CONFIDENCE_LABELS[confidence.level]}
      {confidence.reason && <span className="confidence-reason" role="tooltip">{confidence.reason}</span>}
    </span>
  )
}

/** Details the question left out, as suggestions that start a follow-up in the message box. */
function FollowUps({ fields, onFollowUp }: { fields: string[]; onFollowUp: (text: string) => void }) {
  return (
    <div className="follow-ups">
      <span className="muted">Sharpen the answer:</span>
      {fields.map((field) => (
        <button key={field} type="button" className="follow-up" onClick={() => onFollowUp(followUpFor(field))}>
          + Add {missingDetail(field)}
        </button>
      ))}
    </div>
  )
}

interface MessageProps {
  message: ChatMessage
  onFollowUp?: (text: string) => void // given for the latest answer only
}

/** One chat message: the user's text as typed, the assistant's answer as markdown with its sources. */
export function Message({ message, onFollowUp }: MessageProps) {
  if (message.role === 'user') {
    return (
      <div className="message message--user">
        <p>{message.text}</p>
      </div>
    )
  }
  return <AssistantMessage message={message} onFollowUp={onFollowUp} />
}

/** The answer, and once the tools have run, a Process tab showing how it was found. */
function AssistantMessage({ message, onFollowUp }: MessageProps) {
  const [tab, setTab] = useState<'answer' | 'process'>('answer')
  // The Process tab appears once the answer is finished; until then the status line shows the step
  const hasProcess = message.isDone && message.process
  const showProcess = tab === 'process' && hasProcess
  const { body, confidence } = splitConfidence(message.text)
  const missing = message.isDone && !message.isError ? (message.process?.read.missing_fields ?? []) : []
  return (
    <div className={message.isError ? 'message message--assistant message--error' : 'message message--assistant'}>
      <div className="message-head">
        <span className="message-author">
          {message.modelLabel ?? 'Assistant'}
          {message.stopped && <span className="message-stopped"> · Stopped</span>}
        </span>
        {hasProcess && (
          <div className="tabs answer-tabs" role="tablist">
            <button type="button" role="tab" aria-selected={tab === 'answer'} onClick={() => setTab('answer')}>
              Answer
            </button>
            <button type="button" role="tab" aria-selected={tab === 'process'} onClick={() => setTab('process')}>
              Process
            </button>
          </div>
        )}
      </div>
      {showProcess ? (
        <ProcessPanel process={message.process!} isStopped={message.isDone} />
      ) : (
        <>
          {message.thinking.trim() && (
            <ThinkingBlock thinking={message.thinking.trim()} isAnswering={message.text !== '' || message.isDone} />
          )}
          <Markdown remarkPlugins={MARKDOWN_PLUGINS} components={answerComponents(message)}>
            {linkCitations(body)}
          </Markdown>
          {confidence && <ConfidenceBadge confidence={confidence} />}
          {message.isDone && <SourcePills citations={message.citations} />}
          {onFollowUp && missing.length > 0 && <FollowUps fields={missing} onFollowUp={onFollowUp} />}
        </>
      )}
    </div>
  )
}
