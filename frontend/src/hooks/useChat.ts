import { useRef, useState } from 'react'

import { streamChat } from '../api/chatStream'
import type { ChatEvent, ModelChoice } from '../api/types'
import { applyEvent, newMessage, type ChatMessage } from '../chats/messages'

/** One chat with the backend: its messages, the current status step, and send/new chat.
 * initial, if given, continues a saved chat in its own session. */
export function useChat(initial: { sessionId: string; messages: ChatMessage[] } | null = null) {
  const [sessionId, setSessionId] = useState(() => initial?.sessionId ?? crypto.randomUUID())
  const [messages, setMessages] = useState<ChatMessage[]>(() => initial?.messages ?? [])
  const [status, setStatus] = useState<string | null>(null)
  const [isStreaming, setIsStreaming] = useState(false)
  const controller = useRef<AbortController | null>(null)

  function updateMessage(id: string, update: (message: ChatMessage) => ChatMessage) {
    setMessages((current) => current.map((message) => (message.id === id ? update(message) : message)))
  }

  function handleEvent(answerId: string, event: ChatEvent) {
    // The status line shows until the first piece of the answer arrives
    setStatus(event.type === 'status' ? event.text : null)
    updateMessage(answerId, (message) => applyEvent(message, event))
  }

  /** Send a message with the picked models (null: the backend's defaults). */
  async function send(text: string, choice: ModelChoice | null, modelLabel: string) {
    const answer = { ...newMessage('assistant'), modelLabel }
    setMessages((current) => [...current, newMessage('user', text), answer])
    setIsStreaming(true)
    const thisRequest = new AbortController()
    controller.current = thisRequest
    try {
      await streamChat(sessionId, text, choice, (event) => handleEvent(answer.id, event), thisRequest.signal)
    } catch (error) {
      if (thisRequest.signal.aborted) return // the user started a new chat
      const text = error instanceof Error ? error.message : String(error)
      updateMessage(answer.id, (message) => applyEvent(message, { type: 'error', text, citations: [] }))
    } finally {
      if (controller.current === thisRequest) {
        setStatus(null)
        setIsStreaming(false)
      }
    }
  }

  /** Stop any answer in progress and show these messages, in sessionId or a fresh session. */
  function openChat(initialMessages: ChatMessage[], chatSessionId: string = crypto.randomUUID()) {
    controller.current?.abort()
    controller.current = null
    setSessionId(chatSessionId)
    setMessages(initialMessages)
    setStatus(null)
    setIsStreaming(false)
  }

  const newChat = () => openChat([])

  return { sessionId, messages, status, isStreaming, send, newChat, openChat }
}
