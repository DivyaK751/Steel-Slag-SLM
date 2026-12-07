import type { ModelHealth, ModelInfo, ModelOptions } from './types'

/** The chat API can't be reached yet (the dev server answers 502/503/504 while it starts). */
export class ApiStartingError extends Error {}

const STARTING_STATUSES = [502, 503, 504]

/** Fetch the models the Reader and Writer pickers offer, and each job's default.
 * Throws ApiStartingError while the API is not up yet, so the caller can try again. */
export async function fetchModels(): Promise<ModelOptions> {
  let response: Response
  try {
    response = await fetch('/models')
  } catch {
    throw new ApiStartingError('The assistant is not reachable yet.')
  }
  if (STARTING_STATUSES.includes(response.status)) throw new ApiStartingError('The assistant is starting.')
  if (!response.ok) throw new Error(`Could not load the models (${response.status}).`)
  return (await response.json()) as ModelOptions
}

/** Ping the health-checked models (the Qwens) through the API; false for each that is down.
 * If the check itself fails, every model is left usable ({}), so a hiccup greys out nothing. */
export async function fetchModelHealth(): Promise<ModelHealth> {
  try {
    const response = await fetch('/models/health')
    return response.ok ? ((await response.json()) as ModelHealth) : {}
  } catch {
    return {}
  }
}

/** The pick, or the first model that is not down if the pick is (the pick still, if all are). */
export function keepUsable(pickId: string, models: ModelInfo[], health: ModelHealth): string {
  if (health[pickId] !== false) return pickId
  return models.find((model) => health[model.id] !== false)?.id ?? pickId
}
