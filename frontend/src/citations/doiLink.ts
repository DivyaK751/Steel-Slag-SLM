const DOI_HOST = /^https?:\/\/(dx\.)?doi\.org\//i

/**
 * Where a citation's DOI links to and how it reads. The papers' sheets store either a bare DOI
 * ("10.1155/2018/1426037") or a full link ("https://doi.org/10.1155/…"), and some store another
 * URL; each becomes one working link.
 */
export function doiLink(doi: string): { href: string; text: string } {
  const value = doi.trim()
  if (DOI_HOST.test(value)) {
    const bare = value.replace(DOI_HOST, '')
    return { href: `https://doi.org/${bare}`, text: `doi:${bare}` }
  }
  if (/^https?:\/\//i.test(value)) return { href: value, text: value }
  const bare = value.replace(/^doi:\s*/i, '')
  return { href: `https://doi.org/${bare}`, text: `doi:${bare}` }
}
