import { useEffect, useRef } from 'react'

import type { ChatMessage } from '../chats/messages'
import { Message } from './Message'
import { StatusLine } from './StatusLine'

interface MessageListProps {
  messages: ChatMessage[]
  status: string | null
  onFollowUp: (text: string) => void // a clicked suggestion under the latest answer
}

/** The conversation so far, kept scrolled to the newest text. */
export function MessageList({ messages, status, onFollowUp }: MessageListProps) {
  const end = useRef<HTMLDivElement>(null)

  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' })
  }, [messages, status])

  return (
    // The list spans the chat's full width, so its scrollbar sits at the window's edge;
    // the messages sit in a centred column inside it
    <div className="message-list">
      <div className="message-column">
        {messages
          // The answer appears once its first reasoning or answer text arrives, or when it is stopped
          .filter((message) => message.text || message.thinking.trim() || message.stopped)
          .map((message) => (
            <Message
              key={message.id}
              message={message}
              // Suggestions are about the latest answer only; older ones would be out of date
              onFollowUp={message.id === messages.at(-1)?.id ? onFollowUp : undefined}
            />
          ))}
        {status && <StatusLine text={status} />}
        <div ref={end} />
      </div>
    </div>
  )
}
