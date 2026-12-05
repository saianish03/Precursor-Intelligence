import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { api, ApiError, call, type Schemas } from "./client"

// The data changes once a month, so a fetched answer stays fresh for the session.
const monthly = { staleTime: 30 * 60 * 1000 }
// Client errors don't change on a retry; sign-in being unavailable gets its own screen with a "Try again" button.
const retry = (count: number, error: unknown) =>
  count < 2 &&
  !(error instanceof ApiError && ((error.status >= 400 && error.status < 500) || error.code === "sign_in_unavailable"))

export const useStatus = () =>
  useQuery({ queryKey: ["status"], queryFn: () => call(api.GET("/api/v1/status")), ...monthly, retry })

export const useOverview = () =>
  useQuery({ queryKey: ["overview"], queryFn: () => call(api.GET("/api/v1/overview")), ...monthly, retry })

export type FacilityQuery = {
  q?: string
  state?: string
  decile?: number
  /** a book: comma-separated CCNs */
  ccns?: string
  chain?: string
  sort?: "p_desc" | "p_asc" | "name_asc"
  offset?: number
  limit?: number
}

export const useFacilities = (query: FacilityQuery) =>
  useQuery({
    queryKey: ["facilities", query],
    queryFn: () => call(api.GET("/api/v1/facilities", { params: { query } })),
    placeholderData: keepPreviousData,
    ...monthly,
    retry,
  })

export const useFacility = (ccn: string, enabled = true) =>
  useQuery({
    queryKey: ["facility", ccn],
    queryFn: () => call(api.GET("/api/v1/facilities/{ccn}", { params: { path: { ccn } } })),
    enabled,
    ...monthly,
    retry,
  })

export type QuestionType = NonNullable<Schemas["BriefRequest"]["question_type"]>

/**
 * Agent 1's brief of one facility: fetched only once the reader asks (`question` set), since a brief that isn't
 * pre-built is a live AI run against the daily cap. Never retried by itself: trying again is the reader's choice.
 */
export const useBrief = (ccn: string, question: QuestionType | null) =>
  useQuery({
    queryKey: ["brief", ccn, question],
    queryFn: ({ signal }) =>
      call(
        api.POST("/api/v1/facilities/{ccn}/brief", {
          params: { path: { ccn } },
          body: { question_type: question ?? "overview" },
          signal,
        }),
      ),
    enabled: question !== null,
    ...monthly,
    retry: false,
  })

/** The month's aggregates for the signed-out page: open, so it works before any token exists. */
export const usePublicSummary = () =>
  useQuery({
    queryKey: ["public-summary"],
    queryFn: () => call(api.GET("/api/v1/public/summary")),
    ...monthly,
    retry,
  })

export const useOps = () =>
  useQuery({ queryKey: ["ops"], queryFn: () => call(api.GET("/api/v1/ops")), ...monthly, retry })

/** Agent 3's report on the scoring model: fetched only once the reader asks, since one not cached is a live run. */
export const useOpsReport = (asked: boolean) =>
  useQuery({
    queryKey: ["ops-report"],
    queryFn: ({ signal }) => call(api.GET("/api/v1/ops/report", { signal })),
    enabled: asked,
    ...monthly,
    retry: false,
  })

/** Agent 4's brief of a book (`ccns`, comma-separated as in the page's URL): fetched only once the reader asks, since
 * a book that isn't cached is a live run. */
export const usePortfolioBrief = (ccns: string, asked: boolean) =>
  useQuery({
    queryKey: ["portfolio-brief", ccns],
    queryFn: ({ signal }) =>
      call(api.POST("/api/v1/portfolio/brief", { body: { ccns: ccns.split(",") }, signal })),
    enabled: asked,
    ...monthly,
    retry: false,
  })

/** Agent 2's answer to one question about the CMS requirements: fetched only for a question the reader submits
 * (null: none yet), since one not cached is a live run. */
export const useEvidenceSearch = (question: string | null) =>
  useQuery({
    queryKey: ["evidence-search", question],
    queryFn: ({ signal }) => call(api.POST("/api/v1/evidence/search", { body: { question: question ?? "" }, signal })),
    enabled: question !== null,
    ...monthly,
    retry: false,
  })
