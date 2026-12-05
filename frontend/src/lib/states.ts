// USPS codes of the states and territories CMS certifies nursing homes in.
const STATES: Record<string, string> = {
  AL: "Alabama", AK: "Alaska", AZ: "Arizona", AR: "Arkansas", CA: "California", CO: "Colorado", CT: "Connecticut",
  DE: "Delaware", DC: "District of Columbia", FL: "Florida", GA: "Georgia", HI: "Hawaii", ID: "Idaho", IL: "Illinois",
  IN: "Indiana", IA: "Iowa", KS: "Kansas", KY: "Kentucky", LA: "Louisiana", ME: "Maine", MD: "Maryland",
  MA: "Massachusetts", MI: "Michigan", MN: "Minnesota", MS: "Mississippi", MO: "Missouri", MT: "Montana",
  NE: "Nebraska", NV: "Nevada", NH: "New Hampshire", NJ: "New Jersey", NM: "New Mexico", NY: "New York",
  NC: "North Carolina", ND: "North Dakota", OH: "Ohio", OK: "Oklahoma", OR: "Oregon", PA: "Pennsylvania",
  RI: "Rhode Island", SC: "South Carolina", SD: "South Dakota", TN: "Tennessee", TX: "Texas", UT: "Utah",
  VT: "Vermont", VA: "Virginia", WA: "Washington", WV: "West Virginia", WI: "Wisconsin", WY: "Wyoming",
  PR: "Puerto Rico", GU: "Guam", VI: "U.S. Virgin Islands", AS: "American Samoa", MP: "Northern Mariana Islands",
}

/** "IL" as "Illinois"; an unknown code stays as it is. */
export const stateName = (code: string) => STATES[code] ?? code

const CODES: Record<string, string> = Object.fromEntries(Object.entries(STATES).map(([code, name]) => [name, code]))

/** "Illinois" as "IL"; undefined for a name that isn't a state or territory here. */
export const stateCode = (name: string): string | undefined => CODES[name]

// Alaska, Hawaii and the territories sit outside the contiguous map: no column, though their rows stay in the tables.
const OFF_MAP = new Set(["AK", "HI", "PR", "GU", "VI", "AS", "MP"])

/** Whether the risk map draws the state: the 48 contiguous states and DC. */
export const onMap = (code: string) => code in STATES && !OFF_MAP.has(code)
