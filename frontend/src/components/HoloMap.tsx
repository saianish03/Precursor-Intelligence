import { Minus, Plus, RotateCcw } from "lucide-react"
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { feature } from "topojson-client"
import type { GeometryCollection, Topology } from "topojson-specification"
import { cn, fmtPct } from "@/lib/format"
import { onMap, stateCode, stateName } from "@/lib/states"
import { useTheme } from "@/lib/theme"

/** A state's column on the map: `value` from 0 to 1 sets its height, `label` is the tooltip's second line. */
export type StateValue = { state: string; value: number; label: string }

type HoloMapProps = {
  states: StateValue[]
  onPickState?: (state: string) => void
  selected?: string | null
  autoSway?: boolean
  ctrlZoom?: boolean
  /** A picture only (the landing's illustration): a state's name on hover, no figures, zoom, drag or state list, and
   * hidden from screen readers. */
  decorative?: boolean
  className?: string
}

// ----------------------------------------------------------------------------- the map's shapes

type Pt = [number, number]
type Shape = { code: string; rings: Pt[][]; centre: Pt }
type Geo = { shapes: Shape[]; dots: Pt[] }

/** Longitude and latitude on the map's plane: the contiguous U.S. spans about -1 to 1 across. */
const toPlane = (lon: number, lat: number): Pt => [(lon + 95.5) / 29.5, (lat - 37.5) / 23]

function inside(ring: Pt[], x: number, y: number) {
  let hit = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i]!
    const [xj, yj] = ring[j]!
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit
  }
  return hit
}

/** How far the point p is from the segment a to b. */
function toSegment([x, y]: Pt, [ax, ay]: Pt, [bx, by]: Pt) {
  const dx = bx - ax
  const dy = by - ay
  const len = dx * dx + dy * dy
  const t = len ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / len)) : 0
  return Math.hypot(x - (ax + t * dx), y - (ay + t * dy))
}

/** The centre of a ring's area, and the area (the largest ring of a state holds its column). */
function centroid(ring: Pt[]): { c: Pt; area: number } {
  let a = 0
  let cx = 0
  let cy = 0
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i]!
    const [xj, yj] = ring[j]!
    const f = xj * yi - xi * yj
    a += f
    cx += (xj + xi) * f
    cy += (yj + yi) * f
  }
  return a === 0 ? { c: ring[0] ?? [0, 0], area: 0 } : { c: [cx / (3 * a), cy / (3 * a)], area: Math.abs(a / 2) }
}

const seeded = (n: number) => {
  const x = Math.sin(n * 9301 + 49297) * 233280
  return x - Math.floor(x)
}

function build(topo: Topology): Geo {
  const states = feature(topo, topo.objects.states as GeometryCollection<{ name: string }>)
  const lonLat: { code: string; rings: Pt[][] }[] = []
  for (const f of states.features) {
    const code = stateCode(f.properties.name)
    if (!code || !onMap(code)) continue
    const g = f.geometry
    const polygons = g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : []
    lonLat.push({ code, rings: polygons.map((p) => p[0] as Pt[]) }) // outer rings: no state here has a hole worth drawing
  }
  const shapes = lonLat.map(({ code, rings }) => {
    const largest = rings.map(centroid).reduce((a, b) => (b.area > a.area ? b : a))
    return { code, rings: rings.map((r) => r.map(([lon, lat]) => toPlane(lon, lat))), centre: toPlane(...largest.c) }
  })
  // the dotted fill: a jittered grid of points, each kept when it falls inside a state
  const dots: Pt[] = []
  for (let lon = -125; lon <= -66.5; lon += 0.85) {
    for (let lat = 24.4; lat <= 49.4; lat += 0.66) {
      const x = lon + (seeded(lon * 7 + lat * 3) - 0.5) * 0.2
      const y = lat + (seeded(lon * 5 - lat * 11) - 0.5) * 0.16
      if (lonLat.some((s) => s.rings.some((r) => inside(r, x, y)))) dots.push(toPlane(x, y))
    }
  }
  return { shapes, dots }
}

let geoOnce: Promise<Geo> | null = null

/** The 48 contiguous states and DC, from us-atlas's states-10m (U.S. Census Bureau boundaries, ISC licence), fetched once. */
function loadGeo(): Promise<Geo> {
  // a Request with a full URL, as the API client sends (tests that stub fetch read request.url)
  geoOnce ??= fetch(new Request(new URL(`${import.meta.env.BASE_URL}us-states-10m.json`, document.baseURI)))
    .then((r) => {
      if (!r.ok) throw new Error(`the map's shapes: HTTP ${r.status}`)
      return r.json() as Promise<Topology>
    })
    .then(build)
    .catch((err: unknown) => {
      console.warn("HoloMap: the map's shapes didn't load; it shows the plane only.", err)
      geoOnce = null // try again on the next map
      return { shapes: [], dots: [] }
    })
  return geoOnce
}

// ----------------------------------------------------------------------------- colours

type Rgb = [number, number, number]
type Colours = { teal: Rgb; coral: Rgb; text: Rgb; white: Rgb }

function rgbOf(token: string, fallback: Rgb): Rgb {
  const v = getComputedStyle(document.documentElement).getPropertyValue(token).trim()
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(v) // the production CSS shortens #ffffff to #fff
  if (!m) return fallback
  const hex = m[1]!.length === 3 ? [...m[1]!].map((c) => c + c).join("") : m[1]!
  const n = parseInt(hex, 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

// rule 2: no raw colours; the canvas reads the tokens (the fallbacks only cover a stylesheet that didn't load)
const readColours = (): Colours => ({
  teal: rgbOf("--color-accent-teal", [20, 184, 166]),
  coral: rgbOf("--color-accent-coral", [255, 107, 74]),
  text: rgbOf("--color-rail-text", [211, 220, 235]),
  white: rgbOf("--color-on-navy", [255, 255, 255]),
})

const rgba = ([r, g, b]: Rgb, a: number) => `rgba(${r},${g},${b},${a})`

// ----------------------------------------------------------------------------- the view

const PITCH = 0.98
const YAW = -0.14
const SWAY = 0.2 // the auto-sway's reach either side of YAW, at the most
const PLANE_U = 1.15 // the grid's half-width and half-depth on the plane
const PLANE_V = 0.72
const PAD = 16 // the fitted view's margin inside the box, in px
const CONTROLS = 58 // the side margin that keeps the grid clear of the zoom buttons (14px in, 30px wide, a gap)

type View = {
  W: number
  H: number
  fit: number // the scale at which the whole grid fits the box (fitView)
  open: number // how much closer than that the map opens: OPEN_SCALE, or 1 for the landing's picture
  cy: number // where the plane's centre sits, in px from the top
  dpr: number
  yaw: number
  off: number
  pitch: number
  zoom: number
  panX: number
  panY: number
}

const scaleOf = (v: View) => v.fit * v.open * v.zoom

/** A point's offset from the plane's centre on screen at scale 1 (down is positive), and its perspective factor. The
 * camera's distance grows with the scale, so the factor doesn't change with it and an offset is just scaled. */
function unitOffset(yaw: number, pitch: number, u: number, w: number, y: number): [number, number, number] {
  const x = u * Math.cos(yaw) - w * Math.sin(yaw)
  const z = u * Math.sin(yaw) + w * Math.cos(yaw)
  const yy = y * Math.cos(pitch) + z * Math.sin(pitch)
  const zz = z * Math.cos(pitch) - y * Math.sin(pitch)
  const k = 3.2 / (3.2 + zz)
  return [x * k, -yy * k, k]
}

function project(v: View, u: number, w: number, y: number): [number, number, number] {
  const sc = scaleOf(v)
  const [ox, oy, k] = unitOffset(v.yaw, v.pitch, u, w, y)
  return [v.W / 2 + v.panX + ox * sc, v.cy + v.panY + oy * sc, k]
}

// What must stay in the box: the grid's corners, and columns of a usual height (0.6) over the middle of the U.S. The
// rare taller one may reach into the top margin, where its tip fades out anyway.
const REACH: [number, number, number][] = [
  [-PLANE_U, -PLANE_V, 0],
  [PLANE_U, -PLANE_V, 0],
  [PLANE_U, PLANE_V, 0],
  [-PLANE_U, PLANE_V, 0],
  ...[-1, 1].flatMap((u) => [-0.3, 0.3].map((w): [number, number, number] => [u, w, 0.6])),
]

/** The scale and centre at which the whole grid and its columns fit the box, through the sway, at the opening zoom;
 * `side` is the margin left and right (wider beside the zoom buttons). */
export function fitView(W: number, H: number, side = PAD) {
  let [l, r, t, b] = [0, 0, 0, 0]
  for (const yaw of [YAW - SWAY, YAW, YAW + SWAY]) {
    for (const [u, w, y] of REACH) {
      const [ox, oy] = unitOffset(yaw, PITCH, u, w, y)
      ;[l, r, t, b] = [Math.min(l, ox), Math.max(r, ox), Math.min(t, oy), Math.max(b, oy)]
    }
  }
  const fit = Math.max(1, Math.min((W / 2 - side) / Math.max(-l, r), (H - 2 * PAD) / (b - t)))
  // centred up and down: the room left over is shared above and below
  const cy = PAD + -t * fit + Math.max(0, H - 2 * PAD - (b - t) * fit) / 2
  return { fit, cy, box: { l, r, t, b } }
}

/** Where the fitted view puts the grid and its columns in a W by H box, in px (for the tests). */
export function planeBox(W: number, H: number, side = PAD) {
  const { fit, cy, box } = fitView(W, H, side)
  return { left: W / 2 + box.l * fit, right: W / 2 + box.r * fit, top: cy + box.t * fit, bottom: cy + box.b * fit }
}

// The map opens at 100%, which is 1.58 times the view where the whole grid fits (the view the product owner chose; the
// grid's front edge and the tallest columns' tips run off the box there). It zooms from 60%, where the whole grid
// fits again, to 150%; the buttons move 10% a click. The landing's picture stays at the fitted view.
export const OPEN_SCALE = 1.9 / 1.2
const HOME_ZOOM = 1
export const MIN_ZOOM = 0.6
const MAX_ZOOM = 1.5
const clampZoom = (z: number) => Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, z))

/** The scale on screen as #242 numbered it (the fitted view was 1.2), which the dots' size and the sway were tuned for:
 * the zoom's label changed, the look at a given scale doesn't. */
export const lookZoom = (v: { open: number; zoom: number }) => v.open * v.zoom * 1.2

/** The next 10% step up or down; a zoom between steps (a wheel's) snaps to the step on that side. */
export function stepZoom(z: number, dir: 1 | -1) {
  const t = z * 10
  const near = Math.abs(t - Math.round(t)) < 1e-6 ? Math.round(t) : t
  return clampZoom((dir > 0 ? Math.floor(near) + 1 : Math.ceil(near) - 1) / 10)
}

/** The zoom after one wheel event: smooth for a pinch's small deltas, but never more than a 10% step, so one mouse
 * notch (deltaY 60 to 100, often with Ctrl) moves one step instead of across the whole range. */
export function wheelZoom(z: number, deltaY: number, ctrl: boolean) {
  const to = z * Math.exp(-deltaY * (ctrl ? 0.01 : 0.0018))
  return clampZoom(Math.min(z + 0.1, Math.max(z - 0.1, to)))
}

/**
 * The risk map (TASKS.md 5.1): the contiguous states on a tilted plane, each state with a value as a column of light
 * (coral at 0.5 and over, teal under). Hover for the state and its label, click to pick it, drag to rotate (pan when
 * zoomed in, or with Shift), wheel or pinch to zoom. It draws nothing while it is off screen or hidden.
 */
export function HoloMap({
  states,
  onPickState,
  selected = null,
  autoSway = false,
  ctrlZoom = false,
  decorative = false,
  className,
}: HoloMapProps) {
  const host = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const tip = useRef<HTMLDivElement>(null)
  const [geo, setGeo] = useState<Geo | null>(null)
  const [zoomPct, setZoomPct] = useState(HOME_ZOOM * 100)
  const [hint, setHint] = useState(false)
  const { theme } = useTheme()

  useEffect(() => {
    let active = true
    void loadGeo().then((g) => active && setGeo(g))
    return () => {
      active = false
    }
  }, [])

  const byCode = useMemo(() => new Map(states.map((s) => [s.state, s])), [states])
  const ranked = useMemo(() => [...states].sort((a, b) => b.value - a.value), [states])
  const top5 = ranked
    .slice(0, 5)
    .map((s) => `${stateName(s.state)} ${fmtPct(s.value)}`)
    .join(", ")
  const label = `Map of the U.S. states${states.length ? `, highest first: ${top5}` : ""}`

  // everything the frame loop reads lives in refs, so a hover or a drag never re-renders React
  const live = useRef({ byCode, selected, onPickState, autoSway, ctrlZoom, decorative })
  useLayoutEffect(() => {
    live.current = { byCode, selected, onPickState, autoSway, ctrlZoom, decorative }
  })
  // a theme change re-reads the colours only, so the reader's zoom and rotation stay
  const colours = useRef<Colours | null>(null)
  useEffect(() => {
    colours.current = readColours()
  }, [theme])
  const growFrom = useRef(0)
  const statesKey = states.map((s) => `${s.state}:${s.value}`).join(",")
  useEffect(() => {
    growFrom.current = performance.now() // the columns grow up again when the data changes
  }, [statesKey])

  useEffect(() => {
    const cv = canvas.current
    const box = host.current
    if (!cv || !box || !geo) return
    const g = cv.getContext("2d")
    if (!g) return // no canvas (jsdom in tests): the hidden list still serves
    const motion = window.matchMedia?.("(prefers-reduced-motion: reduce)")
    let reduce = motion?.matches ?? false
    const onMotion = () => {
      reduce = motion?.matches ?? false
    }
    motion?.addEventListener?.("change", onMotion)

    const open = live.current.decorative ? 1 : OPEN_SCALE
    const v: View = { W: 0, H: 0, fit: 1, open, cy: 0, dpr: 1, yaw: YAW, off: 0, pitch: PITCH, zoom: HOME_ZOOM, panX: 0, panY: 0 }
    const t0 = performance.now()
    let hover: string | null = null // a state, from its column or its shape
    let screen = new Map<string, Pt[][]>() // each state's rings on screen, for the hover test
    let bases = new Map<string, [Pt, Pt]>() // each column's foot and top on screen
    const ptrs = new Map<number, Pt>()
    let drag: Pt | null = null
    let rotate = true
    let moved = false
    let pinch = 0
    let visible = true

    const size = () => {
      const r = box.getBoundingClientRect()
      v.dpr = Math.min(2, window.devicePixelRatio || 1)
      v.W = r.width
      v.H = r.height
      ;({ fit: v.fit, cy: v.cy } = fitView(v.W, v.H, live.current.decorative ? PAD : CONTROLS))
      cv.width = Math.round(r.width * v.dpr)
      cv.height = Math.round(r.height * v.dpr)
    }
    size()
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(size) : null
    ro?.observe(box)
    const io =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver((es) => {
            visible = es[0]?.isIntersecting ?? true
          })
        : null
    io?.observe(box)

    const P = (u: number, w: number, y: number) => project(v, u, w, y)
    const seg = (a: number[], b: number[]) => {
      g.moveTo(a[0]!, a[1]!)
      g.lineTo(b[0]!, b[1]!)
    }

    const draw = (now: number) => {
      const t = (now - t0) / 1000
      const { teal, coral, text, white } = colours.current ?? readColours()
      const { byCode: values, selected: sel } = live.current
      const f = Math.max(0.5, Math.min(1, scaleOf(v) / 220)) // marks shrink with a small map, so they don't merge
      g.setTransform(v.dpr, 0, 0, v.dpr, 0, 0)
      g.clearRect(0, 0, v.W, v.H)
      // the plane: a faint grid, its points, and a glowing frame with a brighter far edge
      const U = PLANE_U
      const V = PLANE_V
      g.lineWidth = 1
      g.strokeStyle = rgba(teal, 0.09)
      g.beginPath()
      for (let i = -12; i <= 12; i++) seg(P((i / 12) * U, -V, 0), P((i / 12) * U, V, 0))
      for (let j = -8; j <= 8; j++) seg(P(-U, (j / 8) * V, 0), P(U, (j / 8) * V, 0))
      g.stroke()
      g.fillStyle = rgba(teal, 0.22)
      for (let i = -12; i <= 12; i += 2) {
        for (let j = -8; j <= 8; j += 2) {
          const q = P((i / 12) * U, (j / 8) * V, 0)
          g.fillRect(q[0] - 0.7, q[1] - 0.7, 1.4, 1.4)
        }
      }
      const c1 = P(-U, -V, 0)
      const c2 = P(U, -V, 0)
      const c3 = P(U, V, 0)
      const c4 = P(-U, V, 0)
      g.save()
      g.shadowColor = rgba(teal, 0.9)
      g.shadowBlur = 12
      g.strokeStyle = rgba(teal, 0.45)
      g.lineWidth = 1.2
      g.beginPath()
      g.moveTo(c1[0], c1[1])
      g.lineTo(c2[0], c2[1])
      g.lineTo(c3[0], c3[1])
      g.lineTo(c4[0], c4[1])
      g.closePath()
      g.stroke()
      g.strokeStyle = rgba(teal, 0.9)
      g.lineWidth = 2
      g.beginPath()
      seg(c1, c2)
      g.stroke()
      g.restore()

      // the states: filled by their value, the hovered or selected one outlined
      screen = new Map()
      const outline = new Path2D()
      for (const st of geo.shapes) {
        const path = new Path2D()
        const rings = st.rings.map((r) => {
          const ring = r.map(([u, w]): Pt => {
            const q = P(u, w, 0)
            return [q[0], q[1]]
          })
          ring.forEach(([x, y], n) => (n ? path.lineTo(x, y) : path.moveTo(x, y)))
          path.closePath()
          return ring
        })
        screen.set(st.code, rings)
        outline.addPath(path)
        const d = values.get(st.code)
        const on = hover === st.code || sel === st.code
        if (d) {
          const hot = d.value >= 0.5
          g.fillStyle = hot ? rgba(coral, on ? 0.34 : 0.07 + d.value * 0.32) : rgba(teal, on ? 0.3 : 0.05 + d.value * 0.45)
        } else g.fillStyle = on ? rgba(text, 0.16) : rgba(teal, 0.035)
        g.fill(path)
        if (on) {
          g.save()
          g.strokeStyle = rgba(white, 0.85)
          g.lineWidth = 1.6
          g.stroke(path)
          g.restore()
        }
      }
      g.save()
      g.strokeStyle = rgba(teal, 0.28)
      g.lineWidth = 0.8
      g.lineJoin = "round"
      g.stroke(outline)
      g.shadowColor = rgba(teal, 0.8)
      g.shadowBlur = 8
      g.strokeStyle = rgba(teal, 0.22)
      g.lineWidth = 1.2
      g.stroke(outline)
      g.restore()

      // the dotted fill
      g.fillStyle = rgba(text, 0.5)
      const dz = Math.min(1.8, Math.sqrt(lookZoom(v)))
      for (const [u, w] of geo.dots) {
        const q = P(u, w, 0)
        const r = 1.15 * q[2] * dz * f
        g.fillRect(q[0] - r, q[1] - r, r * 2, r * 2)
      }

      // the columns, far ones first, in additive light
      const cols = geo.shapes
        .filter((s) => values.has(s.code))
        .map((s) => ({ s, k: P(s.centre[0], s.centre[1], 0)[2] }))
        .sort((a, b) => a.k - b.k)
      bases = new Map()
      g.globalCompositeOperation = "lighter"
      cols.forEach(({ s }, n) => {
        const d = values.get(s.code)!
        let grow = reduce ? 1 : Math.max(0, Math.min(1, (now - growFrom.current) / 900 - n * 0.03))
        grow = 1 - (1 - grow) ** 3
        const col = d.value >= 0.5 ? coral : teal
        const on = hover === s.code || sel === s.code
        const [u, w] = s.centre
        const b = P(u, w, 0)
        const top = P(u, w, Math.max(0.02, d.value * 0.95) * grow)
        bases.set(s.code, [
          [b[0], b[1]],
          [top[0], top[1]],
        ])
        const ring = (r: number, a: number) => {
          g.strokeStyle = rgba(col, a)
          g.beginPath()
          for (let i = 0; i <= 24; i++) {
            const an = (i / 24) * Math.PI * 2
            const q = P(u + Math.cos(an) * r, w + Math.sin(an) * r, 0)
            if (i) g.lineTo(q[0], q[1])
            else g.moveTo(q[0], q[1])
          }
          g.stroke()
        }
        g.lineWidth = 1.2
        ring(0.028, on ? 0.9 : 0.5)
        if (!reduce) {
          const ph = (t * 0.6 + n * 0.37) % 1
          ring(0.028 * (1 + ph * 2.2), 0.45 * (1 - ph))
        }
        const grad = g.createLinearGradient(b[0], b[1], top[0], top[1])
        grad.addColorStop(0, rgba(col, on ? 1 : 0.85))
        grad.addColorStop(0.7, rgba(col, 0.35))
        grad.addColorStop(1, rgba(col, 0.02))
        g.strokeStyle = grad
        g.lineCap = "round"
        g.lineWidth = (on ? 11 : 8) * b[2] * f
        g.globalAlpha = 0.45
        g.beginPath()
        seg(b, top)
        g.stroke()
        g.lineWidth = (on ? 4 : 3) * b[2] * f
        g.globalAlpha = 1
        g.beginPath()
        seg(b, top)
        g.stroke()
        const core = g.createLinearGradient(b[0], b[1], top[0], top[1])
        core.addColorStop(0, rgba(white, 0.9))
        core.addColorStop(1, rgba(white, 0))
        g.strokeStyle = core
        g.lineWidth = 1.1 * b[2] * f
        g.beginPath()
        seg(b, top)
        g.stroke()
        const glowR = 16 * b[2] * f
        const glow = g.createRadialGradient(b[0], b[1], 0, b[0], b[1], glowR)
        glow.addColorStop(0, rgba(col, 0.55))
        glow.addColorStop(1, rgba(col, 0))
        g.fillStyle = glow
        g.beginPath()
        g.arc(b[0], b[1], glowR, 0, Math.PI * 2)
        g.fill()
      })
      g.globalCompositeOperation = "source-over"
      // each column's state code above it: the hovered or selected one first, then the highest; a code that would
      // overlap one already drawn is left out (its tooltip still names it)
      g.font = "600 11px 'Public Sans Variable', 'Public Sans', sans-serif"
      g.textAlign = "center"
      g.fillStyle = rgba(white, 0.85)
      const rank = (code: string) => (code === hover || code === sel ? 2 : values.get(code)!.value)
      const placed: [number, number, number][] = [] // each drawn code's left, top and width (all 13px tall)
      // a decorative map names no state
      for (const { s } of live.current.decorative ? [] : [...cols].sort((a, b) => rank(b.s.code) - rank(a.s.code))) {
        const q = P(s.centre[0], s.centre[1], values.get(s.code)!.value * 0.95 + 0.05)
        const w = g.measureText(s.code).width + 4
        const x = q[0] - w / 2
        const y = q[1] - 11
        if (placed.some(([px, py, pw]) => x < px + pw && px < x + w && y < py + 13 && py < y + 13)) continue
        placed.push([x, y, w])
        g.fillText(s.code, q[0], q[1])
      }
    }

    let raf = 0
    let warned = false
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop)
      if (!visible || document.hidden || box.offsetParent === null) return
      if (v.W < 10 || v.H < 10) {
        size()
        if (v.W < 10 || v.H < 10) return
      }
      if (!drag && !reduce && v.zoom <= HOME_ZOOM + 0.05) v.off *= 0.97 // eases back to its angle; under reduced motion it stays
      const sway = live.current.autoSway && !reduce ? (SWAY / lookZoom(v)) * Math.sin(((now - t0) / 1000) * 0.35) : 0
      v.yaw = YAW + v.off + sway
      try {
        draw(now)
      } catch (err) {
        // skip this frame; say so once
        if (!warned) console.warn("HoloMap: a frame failed to draw.", err)
        warned = true
      }
    }
    raf = requestAnimationFrame(loop)

    // ------------------------------------------------------------------- interaction
    const local = (e: { clientX: number; clientY: number }): Pt => {
      const r = cv.getBoundingClientRect()
      return [e.clientX - r.left, e.clientY - r.top]
    }
    const columnAt = (p: Pt) => {
      let best: string | null = null
      let bd = 1
      for (const [code, [foot, top]] of bases) {
        // within 26px of the foot (its ring and glow) or 12px of the column, up to its top
        const d = Math.min(Math.hypot(foot[0] - p[0], foot[1] - p[1]) / 26, toSegment(p, foot, top) / 12)
        if (d < bd) {
          bd = d
          best = code
        }
      }
      return best
    }
    const stateAt = ([x, y]: Pt) => {
      for (const [code, rings] of screen) if (rings.some((r) => inside(r, x, y))) return code
      return null
    }
    const zoomAt = (p: Pt, f: number) => {
      const z = clampZoom(v.zoom * f)
      const k = z / v.zoom
      if (k === 1) return
      const cx = v.W / 2 + v.panX
      const cy = v.cy + v.panY
      v.panX = p[0] - (p[0] - cx) * k - v.W / 2
      v.panY = p[1] - (p[1] - cy) * k - v.cy
      v.zoom = z
      if (v.zoom <= HOME_ZOOM + 0.001) {
        v.panX = 0
        v.panY = 0
      }
      setZoomPct(Math.round(v.zoom * 100))
    }
    const showTip = (code: string | null, p: Pt) => {
      const el = tip.current
      if (!el) return
      if (!code) {
        el.hidden = true
        return
      }
      const d = live.current.byCode.get(code)
      el.replaceChildren()
      const b = document.createElement("b")
      b.className = "block text-base text-on-navy"
      b.textContent = stateName(code)
      el.append(b)
      if (!live.current.decorative) el.append(d ? d.label : "No figure for this state this month")
      el.hidden = false
      // above the pointer, kept inside the box
      const half = el.offsetWidth / 2 + 6
      el.style.left = `${Math.min(Math.max(p[0], half), v.W - half)}px`
      el.style.top = `${Math.max(p[1], el.offsetHeight + 20)}px`
    }

    let hintTimer = 0
    const onWheel = (e: WheelEvent) => {
      if (live.current.decorative) return // the page scrolls on
      if (live.current.ctrlZoom && !(e.ctrlKey || e.metaKey)) {
        setHint(true)
        window.clearTimeout(hintTimer)
        hintTimer = window.setTimeout(() => setHint(false), 1200)
        return
      }
      e.preventDefault()
      zoomAt(local(e), wheelZoom(v.zoom, e.deltaY, e.ctrlKey) / v.zoom)
    }
    const onDown = (e: PointerEvent) => {
      if (live.current.decorative) return
      const p = local(e)
      ptrs.set(e.pointerId, p)
      drag = p
      moved = false
      rotate = e.shiftKey || v.zoom <= HOME_ZOOM + 0.05
      cv.setPointerCapture?.(e.pointerId)
      if (ptrs.size === 2) {
        const [a, b] = [...ptrs.values()]
        pinch = Math.hypot(a![0] - b![0], a![1] - b![1])
      }
    }
    const onMove = (e: PointerEvent) => {
      const p = local(e)
      if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, p)
      if (ptrs.size === 2 && pinch) {
        const [a, b] = [...ptrs.values()]
        const d = Math.hypot(a![0] - b![0], a![1] - b![1])
        zoomAt([(a![0] + b![0]) / 2, (a![1] + b![1]) / 2], d / pinch)
        pinch = d
        moved = true
        return
      }
      if (drag) {
        const dx = p[0] - drag[0]
        const dy = p[1] - drag[1]
        if (Math.abs(dx) + Math.abs(dy) > 3) moved = true
        if (rotate) {
          v.off += dx * 0.006
          v.pitch = Math.max(0.55, Math.min(1.3, v.pitch + dy * 0.004))
        } else {
          v.panX += dx
          v.panY += dy
        }
        drag = p
        return
      }
      hover = live.current.decorative ? stateAt(p) : (columnAt(p) ?? stateAt(p))
      if (live.current.decorative) cv.style.cursor = "default"
      else cv.style.cursor = hover ? "pointer" : v.zoom > HOME_ZOOM + 0.05 ? "move" : "grab"
      showTip(hover, p)
    }
    const onUp = (e: PointerEvent) => {
      const p = local(e)
      ptrs.delete(e.pointerId)
      if (ptrs.size < 2) pinch = 0
      if (ptrs.size) return
      drag = null
      if (moved) return
      const code = columnAt(p) ?? stateAt(p)
      if (code && !live.current.decorative && live.current.byCode.has(code)) live.current.onPickState?.(code)
    }
    const onLeave = () => {
      hover = null
      showTip(null, [0, 0])
    }
    const onCancel = (e: PointerEvent) => {
      ptrs.delete(e.pointerId)
      pinch = 0
      drag = null
    }
    const onDbl = (e: MouseEvent) => !live.current.decorative && zoomAt(local(e), stepZoom(v.zoom, 1) / v.zoom)
    const zoomButtons = (e: Event) => {
      const z = (e.target as HTMLElement).closest("button")?.dataset.zoom
      if (!z) return
      const c: Pt = [v.W / 2, v.cy]
      if (z === "in") zoomAt(c, stepZoom(v.zoom, 1) / v.zoom)
      else if (z === "out") zoomAt(c, stepZoom(v.zoom, -1) / v.zoom)
      else {
        v.zoom = HOME_ZOOM
        v.panX = 0
        v.panY = 0
        v.off = 0
        v.pitch = PITCH
        setZoomPct(HOME_ZOOM * 100)
      }
    }
    const controls = box.querySelector("[data-zoom-controls]")
    cv.addEventListener("wheel", onWheel, { passive: false })
    cv.addEventListener("pointerdown", onDown)
    cv.addEventListener("pointermove", onMove)
    cv.addEventListener("pointerup", onUp)
    cv.addEventListener("pointerleave", onLeave)
    cv.addEventListener("pointercancel", onCancel)
    cv.addEventListener("dblclick", onDbl)
    controls?.addEventListener("click", zoomButtons)
    return () => {
      cancelAnimationFrame(raf)
      window.clearTimeout(hintTimer)
      ro?.disconnect()
      io?.disconnect()
      motion?.removeEventListener?.("change", onMotion)
      cv.removeEventListener("wheel", onWheel)
      cv.removeEventListener("pointerdown", onDown)
      cv.removeEventListener("pointermove", onMove)
      cv.removeEventListener("pointerup", onUp)
      cv.removeEventListener("pointerleave", onLeave)
      cv.removeEventListener("pointercancel", onCancel)
      cv.removeEventListener("dblclick", onDbl)
      controls?.removeEventListener("click", zoomButtons)
    }
  }, [geo])

  const button = "grid size-[30px] place-items-center rounded-md text-on-navy hover:bg-accent-teal/15"
  return (
    <div ref={host} className={cn("relative h-[420px] overflow-hidden rounded-panel bg-night", className)}>
      {decorative ? (
        <canvas ref={canvas} aria-hidden className="block size-full" />
      ) : (
        <canvas ref={canvas} role="img" aria-label={label} className="block size-full cursor-grab touch-pan-y" />
      )}
      <div
        ref={tip}
        hidden
        aria-hidden={decorative || undefined}
        className="pointer-events-none absolute z-10 -translate-x-1/2 whitespace-nowrap -translate-y-[calc(100%+14px)] rounded-lg border border-accent-teal/35 bg-night/95 px-3 py-2 text-sm text-rail-text shadow-overlay"
      />
      {!decorative && (
        <>
          <div
            data-zoom-controls
            className="absolute right-3.5 bottom-3.5 z-10 flex flex-col items-center gap-1 rounded-lg border border-accent-teal/25 bg-night/80 p-1 backdrop-blur-sm"
          >
            <button type="button" data-zoom="in" aria-label="Zoom in" className={button}>
              <Plus className="size-4" aria-hidden />
            </button>
            <span className="font-mono text-[10px] text-rail-text" aria-live="polite">
              {zoomPct}%
            </span>
            <button type="button" data-zoom="out" aria-label="Zoom out" className={button}>
              <Minus className="size-4" aria-hidden />
            </button>
            <button type="button" data-zoom="reset" aria-label="Reset view" title="Reset view" className={button}>
              <RotateCcw className="size-4" aria-hidden />
            </button>
          </div>
          <div
            aria-hidden
            className={cn(
              "pointer-events-none absolute top-1/2 left-1/2 z-10 -translate-1/2 rounded-lg border border-accent-teal/30 bg-night/90 px-4 py-2.5 text-base text-on-navy transition-opacity",
              hint ? "opacity-100" : "opacity-0",
            )}
          >
            Hold Ctrl and scroll to zoom
          </div>
          {/* every state for screen readers and the keyboard: a focused button shows at the top left */}
          <ul className="absolute top-3 left-3 z-20">
            {ranked.map((s) => (
              <li key={s.state}>
                {onPickState ? (
                  <button
                    type="button"
                    onClick={() => onPickState(s.state)}
                    className="sr-only rounded-md bg-night text-sm text-on-navy focus-visible:not-sr-only focus-visible:block focus-visible:px-3 focus-visible:py-2"
                  >
                    {stateName(s.state)}: {s.label}
                  </button>
                ) : (
                  <span className="sr-only">
                    {stateName(s.state)}: {s.label}
                  </span>
                )}
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  )
}
