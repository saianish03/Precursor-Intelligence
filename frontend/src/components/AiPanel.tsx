import { useId, type ReactNode } from "react"
import { cn } from "@/lib/format"

/**
 * What an agent wrote, in the blue panel (DESIGN.md, The AI panel): an "AI" badge before the title, a pulsing dot
 * before the source line ("AI, from this page's records"), and the panel's actions on the right. Only for text an
 * agent wrote: text the code builds from the records goes in a white panel. The panel's look is `.ai-panel` in
 * styles/index.css, which also re-sets the tokens inside it so chips, links and muted text read on the blue.
 */
export function AiPanel({
  title,
  source,
  actions,
  children,
  className,
  id,
}: {
  title: string
  source: string
  actions?: ReactNode
  children: ReactNode
  className?: string
  id?: string
}) {
  const titleId = useId()
  return (
    <section id={id} aria-labelledby={titleId} className={cn("ai-panel p-5", className)}>
      <header className="flex flex-wrap items-start justify-between gap-3 border-b border-rule-soft pb-3">
        <div className="min-w-0">
          <h2 id={titleId} className="flex items-center gap-2 text-base font-bold text-ai-ink">
            <span aria-hidden className="ai-badge">
              AI
            </span>
            {title}
          </h2>
          <p className="mt-1.5 flex items-center gap-1.5 text-sm text-ai-chip">
            <span aria-hidden className="ai-dot" />
            {source}
          </p>
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </header>
      <div className="mt-4">{children}</div>
    </section>
  )
}
