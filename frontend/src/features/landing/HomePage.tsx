import { useNavigate } from "react-router"
import { useDocumentTitle } from "@/components/ui"
import { Landing } from "./Landing"

/**
 * The landing for a reader already signed in (the rail's "Home page"), outside the shell: no opening animation, and
 * every sign-in button reads "Open dashboard" and goes to `/`.
 */
export function HomePage() {
  useDocumentTitle("Home page")
  const navigate = useNavigate()
  return <Landing signedIn onSignIn={() => navigate("/")} />
}
