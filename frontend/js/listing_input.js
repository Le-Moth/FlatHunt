// Step 1 (add 3–6 listings) and Step 3 (analysis with per-listing progress).
// Functions 24 and 25 of the spec.

import { api, ApiError } from "./api_client.js";
import { hideErrorBanner, showErrorBanner } from "./error_banner.js";
import { setProject, setState, state } from "./state.js";

const MAX_LISTINGS = 6;

// Written for this demo; not real offers.
export const DEMO_LISTINGS = [
  {
    title: "Vake 2-bedroom",
    address: "Chavchavadze Avenue 37, Vake",
    raw_text:
      "Bright 2-bedroom apartment for rent in Vake, 1400 GEL per month. Utilities paid separately. " +
      "Deposit 1 month. Balcony, new kitchen, near Vake Park. No contract, cash only payment. " +
      "Agent fee 50% of monthly rent.",
  },
  {
    title: "Saburtalo studio",
    address: "Pekini Avenue 12, Saburtalo",
    raw_text:
      "Quiet studio for rent in Saburtalo, 900 GEL per month. Utilities included in the rent. " +
      "Refundable deposit 900 GEL. Written lease for 12 months, payment by bank transfer. " +
      "Area 38 m2, 5 minutes to Medical University metro.",
  },
  {
    title: "Old Tbilisi 1-bedroom",
    address: "",
    raw_text:
      "ALL INCLUSIVE! Cozy 1-bedroom in Old Tbilisi near Liberty Square, 1100 GEL per month. " +
      "Electricity and gas are paid separately by the tenant. Pay first and last month instead of a deposit. " +
      "Viewing fee 20 GEL, paid before the visit.",
  },
];

let draftCounter = 0;

export function newDraft(values = {}) {
  draftCounter += 1;
  return { key: `d${draftCounter}`, raw_text: "", title: "", address: "", file: null, error: null, ...values };
}

function savedCount() {
  return state.project ? state.project.listings.length : 0;
}

// ---------------------------------------------------------- Function 24

export function renderListingInputs(listings) {
  const saved = document.getElementById("saved-listings");
  const drafts = document.getElementById("draft-listings");
  saved.replaceChildren();
  drafts.replaceChildren();

  listings.forEach((listing) => saved.appendChild(savedCard(listing)));
  state.drafts.forEach((draft, index) => drafts.appendChild(draftCard(draft, index)));

  const total = listings.length + state.drafts.length;
  document.getElementById("listing-count").textContent =
    `${listings.length} saved · ${state.drafts.length} not saved yet · max ${MAX_LISTINGS}`;
  document.getElementById("add-draft").disabled = total >= MAX_LISTINGS;
  document.getElementById("load-demo").disabled = savedCount() > 0;
  document.getElementById("save-listings").disabled = state.drafts.length === 0 || state.busy;
  document.getElementById("to-step-2").disabled = state.busy;
  document.getElementById("step1-hint").textContent =
    listings.length < 3 ? "Add at least 3 listings for a useful comparison (1–2 also work)." : "";
}

function savedCard(listing) {
  const card = document.createElement("article");
  card.className = "listing-card is-saved";
  const head = document.createElement("div");
  head.className = "listing-card-head";
  const title = document.createElement("strong");
  title.textContent = listing.title;
  const badge = document.createElement("span");
  const labels = { parsed: ["analysed", "badge-confirmed"], pending: ["saved", "badge-muted"], error: ["needs retry", "badge-conflict"] };
  const [text, cls] = labels[listing.status] || [listing.status, "badge-muted"];
  badge.className = "badge " + cls;
  badge.textContent = listing.source_type === "image" ? text + " · photo" : text;
  head.append(title, badge);

  const preview = document.createElement("p");
  preview.className = "listing-preview";
  preview.textContent = listing.raw_text.length > 170 ? listing.raw_text.slice(0, 170) + "…" : listing.raw_text;

  const meta = document.createElement("p");
  meta.className = "listing-meta muted";
  meta.textContent = listing.address
    ? `Address: ${listing.address}${listing.geocode_status === "ok" ? "" : " (not found on the map)"}`
    : "No address: commute will be unknown. You can add it later in the table.";

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "button button-quiet button-small";
  remove.textContent = "Remove";
  remove.addEventListener("click", async () => {
    remove.disabled = true;
    try {
      setProject(await api.deleteListing(listing.id));
    } catch {
      remove.disabled = false;
    }
  });
  card.append(head, preview, meta, remove);
  return card;
}

function draftCard(draft, index) {
  const card = document.createElement("article");
  card.className = "listing-card" + (draft.error ? " has-error" : "");
  card.dataset.key = draft.key;

  const head = document.createElement("div");
  head.className = "listing-card-head";
  const label = document.createElement("strong");
  label.textContent = `New listing ${index + 1}`;
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "button button-quiet button-small";
  remove.textContent = "Remove";
  remove.addEventListener("click", () => {
    setState({ drafts: state.drafts.filter((d) => d.key !== draft.key) });
  });
  head.append(label, remove);

  const text = document.createElement("textarea");
  text.rows = 5;
  text.placeholder = "Paste the whole listing: rent, utilities, deposit, agent fee, lease terms…";
  text.value = draft.raw_text;
  text.setAttribute("aria-label", `Listing ${index + 1} text`);
  text.addEventListener("input", () => {
    draft.raw_text = text.value;
    draft.error = null;
    card.classList.remove("has-error");
  });

  const row = document.createElement("div");
  row.className = "field-row";
  row.append(
    inputField("Name (optional)", draft.title, (v) => (draft.title = v), "e.g. Vake 2-bedroom"),
    inputField("Flat address (for commute)", draft.address, (v) => (draft.address = v), "e.g. Chavchavadze Ave 37"),
  );

  const photo = document.createElement("label");
  photo.className = "file-picker";
  const file = document.createElement("input");
  file.type = "file";
  file.accept = "image/png,image/jpeg,image/webp";
  const fileText = document.createElement("span");
  fileText.textContent = draft.file ? `Photo: ${draft.file.name} (read by the vision model)` : "…or a photo / screenshot of the listing";
  file.addEventListener("change", () => {
    draft.file = file.files && file.files[0] ? file.files[0] : null;
    fileText.textContent = draft.file ? `Photo: ${draft.file.name} (read by the vision model)` : "…or a photo / screenshot of the listing";
    text.disabled = Boolean(draft.file);
  });
  text.disabled = Boolean(draft.file);
  photo.append(file, fileText);

  card.append(head, text, row, photo);
  if (draft.error) {
    const error = document.createElement("p");
    error.className = "card-error";
    error.setAttribute("role", "alert");
    error.textContent = draft.error;
    card.appendChild(error);
  }
  return card;
}

function inputField(labelText, value, onInput, placeholder) {
  const label = document.createElement("label");
  label.className = "mini-field";
  const span = document.createElement("span");
  span.textContent = labelText;
  const input = document.createElement("input");
  input.type = "text";
  input.value = value || "";
  input.placeholder = placeholder || "";
  input.maxLength = 120;
  input.addEventListener("input", () => onInput(input.value));
  label.append(span, input);
  return label;
}

// --------------------------------------------------------- saving drafts

export async function ensureProject() {
  if (state.project) return state.project;
  const project = await api.createProject({ budget_monthly: 0, hour_value: 0 });
  setProject(project);
  return project;
}

/** Save drafts; a broken one keeps its card with an error, others are saved (R3.1). */
export async function submitListings() {
  if (!state.drafts.length) return;
  setState({ busy: true });
  hideErrorBanner();
  try {
    const project = await ensureProject();
    const textDrafts = state.drafts.filter((d) => !d.file);
    const photoDrafts = state.drafts.filter((d) => d.file);
    const keep = [];

    if (textDrafts.length) {
      const result = await api.addListings(
        project.id,
        textDrafts.map((d) => ({ raw_text: d.raw_text, title: d.title || null, address: d.address || null })),
      );
      result.results.forEach((item, i) => {
        if (item.status === "rejected") {
          keep.push({ ...textDrafts[i], error: item.error_message + (item.suggestion ? " " + item.suggestion : "") });
        }
      });
      setProject(result.project);
    }

    for (const draft of photoDrafts) {
      try {
        const result = await api.addImageListing(project.id, draft.file, draft.title, draft.address);
        const item = result.results[0];
        if (item.status === "rejected") {
          keep.push({ ...draft, file: null, raw_text: result.text, error: "Text read from the photo is not usable: " + item.error_message });
        }
        setProject(result.project);
      } catch (error) {
        keep.push({ ...draft, error: error instanceof ApiError ? `${error.message} ${error.suggestion || ""}` : String(error) });
      }
    }

    setState({ drafts: keep });
    if (!keep.length) showErrorBanner("info", "Listings saved.");
  } finally {
    setState({ busy: false });
  }
}

// ---------------------------------------------------------- Function 25

/** Save any drafts, then analyse listings one at a time with progress. */
export async function submitListingsAndAnalyze() {
  if (state.drafts.length) await submitListings();
  if (!state.project) return;
  const todo = state.project.listings.filter((l) => l.status !== "parsed").map((l) => l.id);
  if (!todo.length) {
    renderProgress();
    return true;
  }

  setState({ busy: true });
  hideErrorBanner();
  const progress = new Map(todo.map((id) => [id, "waiting"]));
  renderProgress(progress);
  let stopped = false;

  for (const id of todo) {
    progress.set(id, "working");
    renderProgress(progress);
    try {
      const result = await api.analyze(state.project.id, [id], { quiet: true });
      setProject(result.project);
      const listing = result.project.listings.find((l) => l.id === id);
      progress.set(id, listing && listing.status === "parsed" ? "done" : "failed");
      const failure = result.failed.find((f) => f.listing_id === id);
      if (failure && failure.error_code === "AI_SERVICE_UNAVAILABLE") {
        showErrorBanner("ai", new ApiError(503, failure), retryFailedOnly);
        stopped = true;
      }
    } catch (error) {
      progress.set(id, "failed");
      showErrorBanner(error.code === "NETWORK_ERROR" ? "network" : "ai", error, retryFailedOnly);
      stopped = true;
    }
    renderProgress(progress);
    if (stopped) break;
  }
  setState({ busy: false });
  renderProgress(progress);
  return !stopped && state.project.listings.every((l) => l.status === "parsed");
}

export function retryFailedOnly() {
  return submitListingsAndAnalyze();
}

export function renderProgress(progress = new Map()) {
  const list = document.getElementById("analysis-progress");
  if (!list || !state.project) return;
  list.replaceChildren();
  const labels = {
    waiting: ["waiting", "badge-muted"],
    working: ["analysing…", "badge-user"],
    done: ["done", "badge-confirmed"],
    failed: ["failed", "badge-conflict"],
  };
  state.project.listings.forEach((listing) => {
    const status =
      progress.get(listing.id) ||
      (listing.status === "parsed" ? "done" : listing.status === "error" ? "failed" : "waiting");
    const item = document.createElement("li");
    item.className = "progress-row is-" + status;
    const name = document.createElement("span");
    name.textContent = listing.title;
    const badge = document.createElement("span");
    badge.className = "badge " + labels[status][1];
    badge.textContent = labels[status][0];
    item.append(name, badge);
    if (status === "failed" && listing.error_message) {
      const why = document.createElement("small");
      why.textContent = listing.error_message;
      item.appendChild(why);
    }
    list.appendChild(item);
  });
  const failed = state.project.listings.some((l) => l.status !== "parsed");
  const parsed = state.project.listings.some((l) => l.status === "parsed");
  document.getElementById("retry-failed").hidden = !failed || state.busy;
  document.getElementById("run-analysis").disabled = state.busy || !failed;
  document.getElementById("to-step-4").disabled = !parsed || state.busy;
}
