import { Link } from "react-router"
import { PageHead, Panel, td, th } from "@/components/ui"

const link = "font-semibold text-link hover:underline"

/** The four agents in production: what each does, where the reader meets it, and what it does when it can't answer. */
const AGENTS = [
  {
    name: "Facility Investigation",
    does: "Writes the cited brief for one facility: overview, recent citations or penalties",
    where: { to: "/facilities", label: "Facility page" },
    answers: "Summary and sections, every claim tied to a record",
    fallback: "Falls back to a fixed template from the same records",
  },
  {
    name: "Regulatory Evidence Retriever",
    does: "Quotes CMS's requirement text, word for word",
    where: { to: "/regulations", label: "Regulations" },
    answers: "Exact quotes with their F-tag",
    fallback: "Says the requirements don't answer it",
  },
  {
    name: "Model Ops Analyst",
    does: "Explains model health in plain words",
    where: { to: "/model", label: "Model health" },
    answers: "Report citing status, gates, model card, drift",
    fallback: "Marks what wasn't checked",
  },
  {
    name: "Portfolio Briefing",
    does: "Sums up a pasted book of CCNs",
    where: { to: "/facilities", label: "Facilities · book" },
    answers: "Book brief with risk mix, riskiest, chains",
    fallback: "Falls back to a fixed template",
  },
]

export function AgentsPage() {
  return (
    <>
      <PageHead
        title="AI agents"
        sub="The four agents in production, what each one does, and where you meet it in the app."
      />
      <Panel>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse">
            <caption className="sr-only">The AI agents in production</caption>
            <thead>
              <tr>
                <th className={th}>Agent</th>
                <th className={th}>Where it shows up</th>
                {/* on a phone these two read under each agent, so the table keeps two columns that fit */}
                <th className={`${th} max-sm:hidden`}>Answers with</th>
                <th className={`${th} max-sm:hidden`}>If it can't answer</th>
              </tr>
            </thead>
            <tbody>
              {AGENTS.map((a) => (
                <tr key={a.name}>
                  <td className={td}>
                    <b>{a.name}</b>
                    <br />
                    <span className="text-muted">{a.does}</span>
                    <dl className="mt-2 grid gap-y-0.5 text-sm sm:hidden">
                      <dt className="font-semibold">Answers with</dt>
                      <dd>{a.answers}</dd>
                      <dt className="mt-1 font-semibold">If it can't answer</dt>
                      <dd>{a.fallback}</dd>
                    </dl>
                  </td>
                  <td className={td}>
                    <Link to={a.where.to} className={link}>
                      {a.where.label}
                    </Link>
                  </td>
                  <td className={`${td} max-sm:hidden`}>{a.answers}</td>
                  <td className={`${td} max-sm:hidden`}>{a.fallback}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-[0.8125rem] text-muted">
          Each agent answers only when asked, keeps decisions with a person, and has a daily cap; at the cap the app
          says when it resets and the records stay usable.
        </p>
      </Panel>
    </>
  )
}
