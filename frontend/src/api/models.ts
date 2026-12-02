import type { ModelOptions } from './types'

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
