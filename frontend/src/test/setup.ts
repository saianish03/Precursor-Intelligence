import "@testing-library/jest-dom/vitest"
import { configure } from "@testing-library/react"

// jsdom has no layout, so it has no scrollIntoView; the evidence mark calls it.
Element.prototype.scrollIntoView = () => {}

// findBy* and waitFor give up after 1 s by default; a full parallel run on a busy machine can take longer to render a
// page from its fixtures. They still return as soon as the element is there.
configure({ asyncUtilTimeout: 5000 })
