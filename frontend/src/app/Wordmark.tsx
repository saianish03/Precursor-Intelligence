/** The logo on navy, its short line in coral, the on-navy form of the brand sheet's oxblood (DESIGN.md, Brand):
 * stacked in the 232px rail and sign-in column, side by side in the phone's top bar. The mark is 26px tall so each
 * unit of its grid is a whole pixel. */
export function Wordmark() {
  return (
    <div className="flex items-center gap-3 leading-tight md:flex-col md:items-start">
      <LogoMark className="text-on-navy" accent />
      <div>
        <div className="text-base text-on-navy">
          <span className="font-bold">Precursor</span> <span className="md:block">Intelligence</span>
        </div>
        <div className="mt-0.5 text-sm text-rail-text md:mt-1">Nursing-home risk, monthly</div>
      </div>
    </div>
  )
}

/**
 * The register mark alone, in the current colour (decorative: the name beside it is the text). `accent` draws its
 * short line in coral, the brand sheet's oxblood as it reads on navy.
 */
export function LogoMark({ className, accent }: { className?: string; accent?: boolean }) {
  return (
    <svg viewBox="0 0 45 26" fill="currentColor" aria-hidden className={`h-[26px] w-[45px] shrink-0 ${className ?? ""}`}>
      <rect width="3" height="26" />
      <rect x="7" width="38" height="2" />
      <rect x="7" y="7" width="13" height="2" className={accent ? "fill-accent-coral" : undefined} />
      <rect x="23" y="7" width="22" height="2" />
      <rect x="7" y="14" width="38" height="2" />
      <rect x="7" y="21" width="38" height="2" />
    </svg>
  )
}
