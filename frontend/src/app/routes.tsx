import { createBrowserRouter, isRouteErrorResponse, Link, useRouteError } from "react-router"
import { Empty } from "@/components/states"
import { AccessRequestsPage } from "@/features/admin/AccessRequestsPage"
import { button } from "@/components/ui"
import { FacilitiesPage } from "@/features/facilities/FacilitiesPage"
import { AgentsPage } from "@/features/agents/AgentsPage"
import { FacilityPage } from "@/features/facility/FacilityPage"
import { HomePage } from "@/features/landing/HomePage"
import { MethodPage } from "@/features/method/MethodPage"
import { ModelPage } from "@/features/model/ModelPage"
import { OverviewPage } from "@/features/overview/OverviewPage"
import { RegulationsPage } from "@/features/regulations/RegulationsPage"
import { WatchlistPage } from "@/features/watchlist/WatchlistPage"
import { Shell } from "./Shell"

export const routes = [
  // the landing for a signed-in reader: no rail, no top bar
  { path: "/home", element: <HomePage />, errorElement: <RouteError /> },
  {
    element: <Shell />,
    errorElement: <RouteError />,
    children: [
      { path: "/", element: <OverviewPage /> },
      { path: "/facilities", element: <FacilitiesPage /> },
      { path: "/facilities/:ccn", element: <FacilityPage /> },
      { path: "/model", element: <ModelPage /> },
      { path: "/regulations", element: <RegulationsPage /> },
      { path: "/watchlist", element: <WatchlistPage /> },
      { path: "/agents", element: <AgentsPage /> },
      { path: "/method", element: <MethodPage /> },
      { path: "/admin/access-requests", element: <AccessRequestsPage /> },
      { path: "*", element: <NotFound /> },
    ],
  },
]

export const router = () => createBrowserRouter(routes)

function NotFound() {
  return (
    <Empty title="There's no page here">
      <Link to="/" className={button("text")}>
        Go to the portfolio overview
      </Link>
    </Empty>
  )
}

function RouteError() {
  const error = useRouteError()
  return (
    <main className="p-8">
      <Empty title="This page failed to load">
        {isRouteErrorResponse(error) ? `${error.status} ${error.statusText}` : "An unexpected error stopped the page."}{" "}
        <a href="/" className={button("text")}>
          Reload the app
        </a>
      </Empty>
    </main>
  )
}
