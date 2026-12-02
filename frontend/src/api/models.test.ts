import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiStartingError, fetchModels } from './models'

function answer(status: number, body: unknown = {}) {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body), { status })))
}

afterEach(() => vi.unstubAllGlobals())

describe('fetchModels', () => {
  it('returns the options once the API answers', async () => {
    const options = { models: [], reader_default: 'gemini-3.8-flash', answer_default: 'gemini-3.8-flash' }
    answer(200, options)

    await expect(fetchModels()).resolves.toEqual(options)
  })

  it('says the API is starting while the dev server cannot reach it', async () => {
    answer(502)
    await expect(fetchModels()).rejects.toBeInstanceOf(ApiStartingError)

    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))))
    await expect(fetchModels()).rejects.toBeInstanceOf(ApiStartingError)
  })

  it('reports any other failure as an error', async () => {
    answer(500)
    const error = await fetchModels().catch((caught: Error) => caught)

    expect(error).not.toBeInstanceOf(ApiStartingError)
    expect((error as Error).message).toBe('Could not load the models (500).')
  })
})
