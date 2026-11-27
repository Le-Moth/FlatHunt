// Single client-side application state. The server is the source of truth:
// after every change we store the project returned by the API and re-render.

const listeners = new Set();

export const state = {
  project: null,        // full project state from GET /api/projects/{id}
  step: 1,              // 1 listings, 2 places & budget, 3 analysis, 4 compare
  selectedListingId: null,
  rankExplanation: null,
  drafts: [],           // step 1 cards not yet saved: {key, raw_text, title, address, file, error}
  busy: false,
};

export function subscribe(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function setState(patch) {
  Object.assign(state, patch);
  listeners.forEach((listener) => listener(state));
}

export function setProject(project) {
  state.project = project;
  rememberProject(project ? project.id : null);
  if (project && state.selectedListingId && !project.listings.some((l) => l.id === state.selectedListingId)) {
    state.selectedListingId = null;
  }
  listeners.forEach((listener) => listener(state));
}

// The project id lives in the URL hash (#project-12) and in localStorage, so a
// reload restores the comparison. Storage may be unavailable: never required.
export function rememberProject(id) {
  try {
    if (id) localStorage.setItem("flathunt.projectId", String(id));
    else localStorage.removeItem("flathunt.projectId");
  } catch {
    /* storage blocked: the hash still works */
  }
  const hash = id ? `#project-${id}` : "";
  if (location.hash !== hash) history.replaceState(null, "", location.pathname + location.search + hash);
}

export function rememberedProjectId() {
  const match = location.hash.match(/^#project-(\d+)$/);
  if (match) return Number(match[1]);
  try {
    const stored = localStorage.getItem("flathunt.projectId");
    return stored ? Number(stored) : null;
  } catch {
    return null;
  }
}

export function parsedListings() {
  return (state.project ? state.project.listings : []).filter((l) => l.status === "parsed");
}

export function rankedListings() {
  const listings = parsedListings();
  return listings.slice().sort((a, b) => (a.ranking?.rank ?? 99) - (b.ranking?.rank ?? 99));
}

export function listingById(id) {
  return state.project ? state.project.listings.find((l) => l.id === id) : null;
}

// ------------------------------------------------------------- formatting

export function money(value, currency, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return null;
  const text = Number(value).toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
  return currency ? `${text} ${currency}` : text;
}

export function maxSeverity(listing) {
  const open = (listing.red_flags || []).filter((f) => !f.is_resolved);
  if (open.some((f) => f.severity === "high")) return "high";
  if (open.some((f) => f.severity === "medium")) return "medium";
  return open.length ? "low" : "none";
}

export const SEVERITY_COLORS = {
  high: "#b42318",
  medium: "#a85a09",
  low: "#0f766e",
  none: "#15803d",
};
