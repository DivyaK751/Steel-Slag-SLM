import { describe, expect, it } from 'vitest'

import { doiLink } from './doiLink'

describe('doiLink', () => {
  it('links a bare DOI through doi.org', () => {
    expect(doiLink('10.1155/2018/1426037')).toEqual({
      href: 'https://doi.org/10.1155/2018/1426037',
      text: 'doi:10.1155/2018/1426037',
    })
  })

  it('does not add doi.org twice to a DOI stored as a link', () => {
    expect(doiLink('https://doi.org/10.13168/cs.2018.0046')).toEqual({
      href: 'https://doi.org/10.13168/cs.2018.0046',
      text: 'doi:10.13168/cs.2018.0046',
    })
    expect(doiLink('http://dx.doi.org/10.1/x').href).toBe('https://doi.org/10.1/x')
  })

  it('keeps a "doi:" prefix out of the link', () => {
    expect(doiLink('doi: 10.1/x').href).toBe('https://doi.org/10.1/x')
  })

  it('links any other URL as it is', () => {
    expect(doiLink('https://www.jstage.jst.go.jp/article/x')).toEqual({
      href: 'https://www.jstage.jst.go.jp/article/x',
      text: 'https://www.jstage.jst.go.jp/article/x',
    })
  })
})
