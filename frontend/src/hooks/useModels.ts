import { useEffect, useState } from 'react'

import { ApiStartingError, fetchModelHealth, fetchModels, keepUsable } from '../api/models'
import type { ModelChoice, ModelHealth, ModelInfo } from '../api/types'

const RETRY_MS = 3000
const MAX_TRIES = 60 // about 3 minutes

/** The Reader and Writer pickers: the gateway's models, which are down, the picks, and the
 * Thinking switch. The Qwen models are health-checked once per page load. */
export function useModels() {
  const [models, setModels] = useState<ModelInfo[]>([])
  const [health, setHealth] = useState<ModelHealth>({})
  const [readerId, setReaderId] = useState('')
  const [writerId, setWriterId] = useState('')
  const [isThinking, setIsThinking] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [isStarting, setIsStarting] = useState(false)

  useEffect(() => {
    let isActive = true
    let retry: ReturnType<typeof setTimeout> | undefined
    let tries = 0
    // The API takes about a minute to start, so keep asking until it answers
    function load() {
      fetchModels()
        .then((options) => {
          if (!isActive) return
          setIsStarting(false)
          setModels(options.models)
          setReaderId(options.reader_default)
          setWriterId(options.answer_default)
          // Asked once the API answers; a pick on a model that is down moves to one that is up
          void fetchModelHealth().then((checked) => {
            if (!isActive) return
            setHealth(checked)
            setReaderId((id) => keepUsable(id, options.models, checked))
            setWriterId((id) => keepUsable(id, options.models, checked))
          })
        })
        .catch((error: Error) => {
          if (!isActive) return
          tries += 1
          if (error instanceof ApiStartingError && tries < MAX_TRIES) {
            setIsStarting(true)
            retry = setTimeout(load, RETRY_MS)
            return
          }
          setIsStarting(false)
          setLoadError(error instanceof ApiStartingError ? 'The assistant did not start. Is the chat API running?' : error.message)
        })
    }
    load()
    return () => {
      isActive = false
      clearTimeout(retry)
    }
  }, [])

  const reader = models.find((model) => model.id === readerId)
  const writer = models.find((model) => model.id === writerId)
  // Only some models (Qwen) can switch thinking; Gemini always reasons internally
  const canThink = Boolean(reader?.supports_thinking || writer?.supports_thinking)
  // Until the models load, send no choice, so the backend uses its defaults
  const choice: ModelChoice | null =
    reader && writer ? { reader_model: reader.id, answer_model: writer.id, thinking: isThinking && canThink } : null

  return {
    models,
    health,
    readerId,
    writerId,
    writerLabel: writer?.label ?? 'Assistant',
    isThinking: isThinking && canThink,
    canThink,
    choice,
    loadError,
    isStarting,
    setReaderId,
    setWriterId,
    setIsThinking,
  }
}
