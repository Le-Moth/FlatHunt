// View 3, Functions 29 and 30: side-by-side comparison table with the same
// row order for every flat. Unknown or disputed values open an inline editor;
// a saved correction is marked "Confirmed by you" and everything recomputes.

import { api } from "./api_client.js";
import { money, setProject, state } from "./state.js";

const EDITORS = {
  rent: { field: "rent", key: "amount", extra: { period: "month" }, label: "Monthly rent" },
  utilities: { field: "utilities", key: "amount", label: "Utilities per month" },
  deposit: { field: "deposit", key: "amount", extra: { type: "refundable_deposit" }, label: "Refundable deposit" },
  agency_fee: { field: "agency_fee", key: "amount", label: "Agent fee (0 if none)" },
  address: { field: "address", key: "address", text: true, label: "Flat address" },
};

let onSelect = null;

function badge(text, cls) {
  const span = document.createElement("span");
  span.className = "badge " + cls;
  span.textContent = text;
  return span;
}

function fieldState(block) {
  if (!block) return "unknown";
  if (block.user_verified) return "user";
  if (block.status === "conflict") return "conflict";
  return "known";
}

function cell(listing, row) {
  const td = document.createElement("td");
  const value = row.value(listing);
  const editable = row.editor && value.unknown;

  const text = document.createElement("span");
  text.className = "cell-value";
  text.textContent = value.text;
  td.appendChild(text);

  if (value.state === "user") td.appendChild(badge("Confirmed by you", "badge-user"));
  else if (value.state === "conflict") td.appendChild(badge("Conflict", "badge-conflict"));
  if (value.sub) {
    const sub = document.createElement("small");
    sub.textContent = value.sub;
    td.appendChild(sub);
  }

  if (editable || (row.editor && value.state === "conflict")) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "badge badge-unknown cell-edit";
    button.textContent = value.unknown ? "Unknown - ask, then fill in" : "Fix the real value";
    button.addEventListener("click", () => openInlineFieldEditor(listing.id, row.editor, td));
    td.appendChild(button);
  } else if (row.editor && value.state === "user") {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "linkish cell-edit";
    button.textContent = "Change";
    button.addEventListener("click", () => openInlineFieldEditor(listing.id, row.editor, td));
    td.appendChild(button);
  }
  return td;
}

const ROWS = [
  {
    label: "Rent",
    editor: "rent",
    value: (l) => {
      const rent = l.extraction.rent || {};
      const monthly = l.true_cost.c_monthly.breakdown.rent;
      return {
        text: monthly !== null ? `${money(monthly, l.true_cost.currency)} / month` : "Unknown",
        unknown: monthly === null,
        state: fieldState(rent),
        sub: rent.period && rent.period !== "month" && monthly !== null ? `stated per ${rent.period}` : null,
      };
    },
  },
  {
    label: "Utilities",
    editor: "utilities",
    value: (l) => {
      const u = l.extraction.utilities || {};
      const amount = l.true_cost.c_monthly.breakdown.utilities;
      return {
        text: u.status === "included" ? "Included in rent" : amount !== null ? `${money(amount, l.true_cost.currency)} / month` : "Paid separately, amount unknown",
        unknown: amount === null,
        state: fieldState(u),
      };
    },
  },
  {
    label: "Deposit",
    editor: "deposit",
    value: (l) => {
      const m = l.true_cost.c_move;
      const unknown = m.unknown_items.includes("deposit");
      const parts = [];
      if (m.refundable_deposit) parts.push(`${money(m.refundable_deposit, l.true_cost.currency)} refundable`);
      if (m.last_month_prepaid) parts.push(`${money(m.last_month_prepaid, l.true_cost.currency)} last month prepaid`);
      return {
        text: unknown ? "Unclear" : parts.join(" + ") || "None",
        unknown,
        state: fieldState(l.extraction.deposit),
        sub: m.last_month_prepaid ? "Last month instead of a deposit: not returned, it is rent" : null,
      };
    },
  },
  {
    label: "Agent fee",
    editor: "agency_fee",
    value: (l) => {
      const fee = l.true_cost.c_move.agency_fee;
      return {
        text: fee === null ? "Unknown" : fee ? `${money(fee, l.true_cost.currency)} (not returned)` : "None",
        unknown: fee === null,
        state: fieldState(l.extraction.agency_fee),
      };
    },
  },
  { label: "Cash to move in", strong: true, value: (l) => total(l, l.true_cost.c_move.total_cash_needed, l.true_cost.c_move.has_unknowns) },
  { label: "Monthly cost", strong: true, value: (l) => total(l, l.true_cost.c_monthly.known_total, l.true_cost.c_monthly.has_unknowns) },
  { label: "First year", value: (l) => total(l, l.true_cost.c_annual.known_total, l.true_cost.c_annual.has_unknowns) },
  {
    label: "Commute",
    editor: "address",
    value: (l) => {
      const c = l.commute || {};
      if (c.route_confidence === "no_destinations") return { text: "No places added (step 2)", unknown: false };
      if (c.avg_one_way_minutes === null || c.avg_one_way_minutes === undefined) {
        if (l.geocode_status === "ok" && (c.unknown_points || []).length) {
          return { text: `Place not found on the map: ${c.unknown_points.join(", ")} (edit in step 2)`, unknown: true };
        }
        return { text: "Flat address unknown", unknown: true };
      }
      return {
        text: `${Math.round(c.avg_one_way_minutes)} min one way`,
        unknown: false,
        sub: `${c.monthly_commute_hours} h/month · ${c.route_confidence === "exact_api" ? "route" : "estimate"}`,
      };
    },
  },
  {
    label: "Economic cost / month",
    strong: true,
    value: (l) => ({
      ...total(l, l.true_cost.c_economic, l.true_cost.c_monthly.has_unknowns),
      sub: l.true_cost.c_time ? `incl. ${money(l.true_cost.c_time, l.true_cost.currency)} of your time` : null,
    }),
  },
  {
    label: "Deal Score",
    score: true,
    value: (l) => ({ text: l.deal_score === null ? "-" : `${Math.round(l.deal_score)} / 100`, score: l.deal_score }),
  },
  {
    label: "Data Confidence",
    score: true,
    value: (l) => ({ text: `${l.data_confidence} / 100`, score: l.data_confidence }),
  },
  {
    label: "Unknown terms",
    value: (l) => {
      const items = [...new Set([...l.true_cost.c_monthly.unknown_items, ...l.true_cost.c_move.unknown_items])];
      return { text: items.length ? items.map((i) => i.replace(/_/g, " ")).join(", ") : "None", unknown: false };
    },
  },
];

function total(l, value, hasUnknowns) {
  return {
    text: value === null ? "Unknown" : money(value, l.true_cost.currency) + (hasUnknowns ? " + ?" : ""),
    unknown: false,
    sub: hasUnknowns ? "some costs still unknown" : null,
  };
}

// Function 29
export function renderComparisonTable(listingsData, onSelectListing) {
  onSelect = onSelectListing;
  const table = document.getElementById("comparison-table");
  table.replaceChildren();
  if (!listingsData.length) return;

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.scope = "col";
  corner.textContent = "Ranked by Deal Score";
  headRow.appendChild(corner);
  listingsData.forEach((listing) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.className = listing.id === state.selectedListingId ? "is-selected" : "";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "column-title";
    button.textContent = `${listing.ranking.rank}. ${listing.title}`;
    button.addEventListener("click", () => onSelect(listing.id));
    th.appendChild(button);
    headRow.appendChild(th);
  });
  thead.appendChild(headRow);

  const tbody = document.createElement("tbody");
  ROWS.forEach((row) => {
    const tr = document.createElement("tr");
    if (row.strong) tr.className = "is-strong";
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = row.label;
    tr.appendChild(th);
    listingsData.forEach((listing) => {
      const td = row.score ? scoreCell(row.value(listing)) : cell(listing, row);
      if (listing.id === state.selectedListingId) td.classList.add("is-selected");
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.append(thead, tbody);
}

function scoreCell(value) {
  const td = document.createElement("td");
  td.className = "score-cell";
  const text = document.createElement("strong");
  text.textContent = value.text;
  const bar = document.createElement("span");
  bar.className = "mini-meter";
  const fill = document.createElement("span");
  const score = value.score ?? 0;
  fill.style.width = `${score}%`;
  fill.className = score >= 70 ? "is-high" : score >= 45 ? "is-mid" : "is-low";
  bar.appendChild(fill);
  td.append(text, bar);
  return td;
}

// Function 30
export function openInlineFieldEditor(listingId, fieldName, cellElement) {
  const spec = EDITORS[fieldName];
  if (!spec || !cellElement) return;
  const form = document.createElement("form");
  form.className = "inline-editor";
  const label = document.createElement("label");
  const span = document.createElement("span");
  span.textContent = spec.label + (spec.text ? "" : ` (${state.project.currency})`);
  const input = document.createElement("input");
  input.type = spec.text ? "text" : "number";
  if (!spec.text) {
    input.min = "0";
    input.step = "any";
    input.inputMode = "decimal";
  }
  input.required = true;
  label.append(span, input);
  const save = document.createElement("button");
  save.type = "submit";
  save.className = "button button-primary button-small";
  save.textContent = "Save";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "button button-quiet button-small";
  cancel.textContent = "Cancel";
  const error = document.createElement("p");
  error.className = "card-error";
  error.hidden = true;
  form.append(label, save, cancel, error);

  const original = Array.from(cellElement.childNodes);
  cellElement.replaceChildren(form);
  input.focus();
  cancel.addEventListener("click", () => cellElement.replaceChildren(...original));

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    let value;
    if (spec.text) {
      value = { [spec.key]: input.value.trim() };
    } else {
      const number = Number(input.value);
      if (!Number.isFinite(number) || number < 0) {
        error.textContent = "Enter a number of 0 or more.";
        error.hidden = false;
        return;
      }
      value = { [spec.key]: number, ...(spec.extra || {}) };
      if (fieldName === "agency_fee") value.status = number === 0 ? "none" : "excluded";
      if (fieldName === "utilities") value.status = number === 0 ? "included" : "excluded";
    }
    save.disabled = true;
    try {
      setProject(await api.updateField(listingId, spec.field, value));
    } catch (err) {
      error.textContent = err.message;
      error.hidden = false;
      save.disabled = false;
    }
  });
}
