/** The question a citation's F-tag links to: the Regulations page with it filled in, not yet asked. */
export const tagQuestion = (ftag: string) => `What does ${ftag} require?`

export const tagSearch = (ftag: string) => `/regulations?q=${encodeURIComponent(tagQuestion(ftag))}`

/** A passage's tag and the month its wording came into force, from its ID (passage:cms_tag:F0689:2021-01). */
export function passageOf(id: string) {
  const [, , tag = id, month] = id.split(":")
  return { tag, month }
}
