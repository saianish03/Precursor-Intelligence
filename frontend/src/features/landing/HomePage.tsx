import { Link } from "react-router"
import { useDocumentTitle } from "@/components/ui"

/** The landing for a signed-in reader, outside the shell (PR 3 fills it in). */
export function HomePage() {
  useDocumentTitle("Home page")
  return (
    <main className="grid min-h-dvh place-content-center gap-3 bg-night p-8 text-center text-on-navy">
      <h1 className="text-3xl font-bold">Home page</h1>
      <p>Coming in PR 3.</p>
      <Link to="/" className="font-semibold underline">
        Open dashboard
      </Link>
    </main>
  )
}
