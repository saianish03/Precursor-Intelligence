import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { api, ApiError, call, type Schemas } from "@/api/client"
import { Empty, ErrorPanel, TableSkeleton } from "@/components/states"
import { button, PageHead, Pill, td, th } from "@/components/ui"
import { fmtTimestamp } from "@/lib/format"

const TITLE = "Access requests"
const SUB =
  "Who asked for access from the sign-in screen, newest first. Approve lets that email sign in right away and emails them a welcome. Only the Precursor team can see this page."

type Item = Schemas["AccessRequestItem"]
type List = Schemas["AccessRequestList"]

const KEY = ["admin", "access-requests"]

/** A ready-made "you're approved" email to ``email``, from the approver's own mail app: the fallback when the
 * welcome email the API sends on Approve didn't go (backend/app/welcome.py). */
export function approvedEmail(email: string, site = window.location.origin): string {
  const subject = "Your access to Precursor Intelligence is approved"
  const body = `Hi,

Your request for access to Precursor Intelligence is approved. Sign in at ${site} with this Google account (${email}).

The Precursor Intelligence team`
  // the request form lets ?, & or # into the address, which would add headers (a bcc) to the email
  const to = encodeURIComponent(email).replace("%40", "@")
  return `mailto:${to}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`
}

/** The team's page for access requests (GET /api/v1/admin/access-requests); the alert email links here. */
export function AccessRequestsPage() {
  const list = useQuery({
    queryKey: KEY,
    queryFn: () => call(api.GET("/api/v1/admin/access-requests")),
    retry: false,
  })
  if (list.isPending)
    return (
      <>
        <PageHead title={TITLE} sub={SUB} />
        <TableSkeleton rows={4} />
      </>
    )
  if (list.isError) {
    const teamOnly = list.error instanceof ApiError && list.error.code === "team_only"
    return (
      <>
        <PageHead title={TITLE} sub={SUB} />
        {teamOnly ? (
          <Empty title="Only the Precursor team can open this page" />
        ) : (
          <ErrorPanel error={list.error} onRetry={() => void list.refetch()} what="the access requests" />
        )}
      </>
    )
  }
  const items = list.data.requests
  return (
    <>
      <PageHead title={TITLE} sub={SUB} />
      {items.length ? (
        <table aria-label="Access requests" className="w-full border-collapse bg-paper">
          <thead>
            <tr>
              <th className={th}>Email</th>
              <th className={th}>Company</th>
              <th className={th}>Asked</th>
              <th className={th}>Access</th>
            </tr>
          </thead>
          <tbody>
            {items.map((item) => (
              <Row key={item.id} item={item} />
            ))}
          </tbody>
        </table>
      ) : (
        <Empty title="No access requests">
          <p>Requests from the sign-in screen show here. The bucket keeps each one 45 days.</p>
        </Empty>
      )}
    </>
  )
}

function Row({ item }: { item: Item }) {
  const queryClient = useQueryClient()
  const approve = useMutation({
    mutationFn: () =>
      call(
        api.POST("/api/v1/admin/access-requests/{request_id}/approve", { params: { path: { request_id: item.id } } }),
      ),
    onSuccess: (approved) => {
      // every request from the same email is now approved too
      queryClient.setQueryData<List>(KEY, (old) =>
        old && {
          requests: old.requests.map((r) => (r.email === approved.email ? { ...r, approved: true } : r)),
        },
      )
    },
  })
  return (
    <tr>
      <td className={td}>{item.email}</td>
      <td className={td}>{item.company}</td>
      <td className={td}>{fmtTimestamp(item.received_at)}</td>
      <td className={td}>
        {item.approved ? (
          <div className="grid gap-1">
            <div className="flex items-center gap-3">
              <Pill tone="low">Approved</Pill>
              <a href={approvedEmail(item.email)} className={button("text")}>
                Email them
              </a>
            </div>
            {approve.data?.welcome_sent === true && <p className="text-sm text-muted">Welcome email sent.</p>}
            {approve.data?.welcome_sent === false && (
              <p role="alert" className="text-sm text-attn">
                The welcome email didn't go out. Use Email them.
              </p>
            )}
          </div>
        ) : (
          <div className="grid gap-1">
            <button
              type="button"
              onClick={() => approve.mutate()}
              disabled={approve.isPending}
              className={button("primary")}
            >
              {approve.isPending ? "Approving…" : "Approve"}
            </button>
            {approve.isError && (
              <p role="alert" className="text-sm text-attn">
                {approve.error instanceof ApiError ? approve.error.message : "Couldn't approve. Try again."}
              </p>
            )}
          </div>
        )}
      </td>
    </tr>
  )
}
