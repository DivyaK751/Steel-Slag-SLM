import type { ChatEvent, Citation, ProcessTrace } from '../api/types'

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  text: string
  thinking: string // the writer's reasoning, when thinking is on; never cited
  modelLabel?: string // the writer that answered, kept so the label survives a new pick
  citations: Citation[]
  process?: ProcessTrace // how the question was read and which tools ran
  isError: boolean
  isDone: boolean // the stream ended ("done" or "error"), so its citations are final
  stopped?: boolean // the user pressed Stop before the answer finished
}

export function newMessage(role: ChatMessage['role'], text = ''): ChatMessage {
  return { id: crypto.randomUUID(), role, text, thinking: '', citations: [], isError: false, isDone: role === 'user' }
}

/** A finished question-and-answer pair, e.g. a saved chat being reopened. */
export function conversationFrom(question: string, answer: string, citations: Citation[]): ChatMessage[] {
  return [newMessage('user', question), { ...newMessage('assistant', answer), citations, isDone: true }]
}

/** Return the assistant message with one streamed event applied; status events don't change it. */
export function applyEvent(message: ChatMessage, event: ChatEvent): ChatMessage {
  switch (event.type) {
    case 'thinking':
      return { ...message, thinking: message.thinking + event.text }
    case 'token':
      return { ...message, text: message.text + event.text }
    case 'process':
      return event.process ? { ...message, process: event.process } : message
    case 'citations':
      return { ...message, citations: event.citations }
    case 'done':
      return { ...message, isDone: true }
    case 'error': {
      // Keep any answer text already shown, and add the error after it
      const text = [message.text, event.text].filter(Boolean).join('\n\n')
      return { ...message, text, isError: true, isDone: true }
    }
    default:
      return message
  }
}
