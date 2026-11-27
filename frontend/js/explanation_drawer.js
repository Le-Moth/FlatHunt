// View 4, Functions 31–33: why the leader leads, the Red Flag Radar of the
// selected flat, and highlighting of the exact quote in the original text.

import { api } from "./api_client.js";
import { listingById, maxSeverity, money, setProject, state } from "./state.js";

const CATEGORY_ORDER = ["Financial", "Contract", "Information", "Lifestyle", "Verification", "Realtor & Mentality"];
const CATEGORY_TITLE = { "Realtor & Mentality": "Realtors & local mentality (RAG)" };
const SIGN = { "+": "plus", "-": "minus", "?": "unknown" };

// Function 31
export function renderExplanationPanel(leaderListing, rankExplanationText) {
  const box = document.getElementById("explanation");
  box.replaceChildren();
  if (!leaderListing) return;

  const head = document.createElement("h3");
  head.textContent = `Why ${leaderListing.title} leads`;
  const scores = document.createElement("p");
  scores.className = "lead-scores";
  scores.textContent =
    `Deal Score ${Math.round(leaderListing.deal_score)} · Data Confidence ${leaderListing.data_confidence}` +
    (leaderListing.data_confidence < 60 ? " - many costs are not confirmed yet, check before deciding." : "");
  box.append(head, scores);

  if (rankExplanationText) {
    const change = document.createElement("p");
    change.className = "rank-change";
    change.setAttribute("role", "status");
    change.textContent = rankExplanationText;
    box.appendChild(change);
  }

  const list = document.createElement("ul");
  list.className = "factor-list";
  const contributions = leaderListing.ranking.factor_contributions || [];
  contributions.forEach((item) => {
    const li = document.createElement("li");
    li.className = "factor is-" + SIGN[item.sign];
    const sign = document.createElement("span");
    sign.className = "factor-sign";
    sign.setAttribute("aria-label", SIGN[item.sign]);
    sign.textContent = item.sign;
    li.append(sign, document.createTextNode(item.text));
    list.appendChild(li);
  });
  if (!contributions.length) {
    const li = document.createElement("li");
    li.className = "factor is-plus";
    li.textContent = "Balanced across all five priorities.";
    list.appendChild(li);
  }
  box.appendChild(list);

  const c = leaderListing.true_cost;
  const facts = document.createElement("p");
  facts.className = "muted";
  facts.textContent =
    `${money(c.c_monthly.known_total, c.currency)} per month${c.c_monthly.has_unknowns ? " + unknown" : ""}, ` +
    `${money(c.c_move.total_cash_needed, c.currency)} to move in` +
    (leaderListing.commute?.avg_one_way_minutes != null ? `, ${Math.round(leaderListing.commute.avg_one_way_minutes)} min one way.` : ".");
  box.appendChild(facts);
}

// Function 32
export function renderRedFlagRadar(listing) {
  const box = document.getElementById("drawer");
  box.replaceChildren();
  if (!listing) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Click a flat on the chart, in the table, or in the list to see its risks and original text.";
    box.appendChild(empty);
    return;
  }

  const head = document.createElement("div");
  head.className = "drawer-head";
  const title = document.createElement("h3");
  title.textContent = listing.title;
  const sev = maxSeverity(listing);
  const sevBadge = document.createElement("span");
  sevBadge.className = "badge " + (sev === "high" ? "badge-conflict" : sev === "medium" ? "badge-unknown" : "badge-confirmed");
  sevBadge.textContent = sev === "none" ? "no open risks" : `${sev} risk`;
  head.append(title, sevBadge);
  box.appendChild(head);

  const flags = listing.red_flags || [];
  const open = flags.filter((f) => !f.is_resolved).length;
  const summary = document.createElement("p");
  summary.className = "muted";
  summary.textContent = `${flags.length} flags, ${open} still open. Tick a flag once you have checked it with the landlord.`;
  box.appendChild(summary);

  CATEGORY_ORDER.forEach((category) => {
    const group = flags.filter((f) => f.category === category);
    if (!group.length) return;
    const section = document.createElement("section");
    section.className = "radar-group" + (category === "Realtor & Mentality" ? " is-rag" : "");
    const h4 = document.createElement("h4");
    h4.textContent = `${CATEGORY_TITLE[category] || category} (${group.length})`;
    section.appendChild(h4);
    group.forEach((flag) => section.appendChild(flagCard(listing, flag)));
    box.appendChild(section);
  });

  const questions = [...new Set(flags.filter((f) => !f.is_resolved).flatMap((f) => f.questions_to_ask || []))];
  if (questions.length) {
    const details = document.createElement("details");
    details.className = "questions";
    details.open = true;
    const summaryEl = document.createElement("summary");
    summaryEl.textContent = `Questions to ask (${questions.length})`;
    const ol = document.createElement("ol");
    questions.forEach((q) => {
      const li = document.createElement("li");
      li.textContent = q;
      ol.appendChild(li);
    });
    details.append(summaryEl, ol);
    box.appendChild(details);
  }

  const rawHead = document.createElement("h4");
  rawHead.textContent = "Original listing text";
  const raw = document.createElement("div");
  raw.id = "raw-view";
  raw.className = "raw-view";
  raw.tabIndex = 0;
  raw.textContent = listing.raw_text;
  box.append(rawHead, raw);

  const note = document.createElement("p");
  note.className = "muted small-note";
  note.textContent = "Local-practice notes describe common market risks; they are not legal advice.";
  box.appendChild(note);
}

function flagCard(listing, flag) {
  const card = document.createElement("article");
  card.className = `flag-card risk-${flag.severity}` + (flag.is_resolved ? " is-resolved" : "");

  const top = document.createElement("div");
  top.className = "flag-top";
  const check = document.createElement("input");
  check.type = "checkbox";
  check.checked = flag.is_resolved;
  check.id = `flag-${flag.id}`;
  check.setAttribute("aria-label", `Checked with landlord: ${flag.title}`);
  check.addEventListener("change", async () => {
    check.disabled = true;
    try {
      await api.resolveRisk(flag.id, check.checked);
      setProject(await api.getProject(state.project.id));
    } catch {
      check.checked = !check.checked;
      check.disabled = false;
    }
  });
  const title = document.createElement("label");
  title.htmlFor = check.id;
  title.textContent = flag.title + (flag.status === "needs_clarification" ? " (ask)" : "");
  top.append(check, title);
  card.appendChild(top);

  if (flag.explanation) {
    const p = document.createElement("p");
    p.textContent = flag.explanation;
    card.appendChild(p);
  }
  if (flag.impact) {
    const p = document.createElement("p");
    p.className = "flag-impact";
    p.textContent = flag.impact;
    card.appendChild(p);
  }
  if (flag.evidence_quote && flag.evidence_start_idx !== null && flag.evidence_start_idx !== undefined) {
    const quote = document.createElement("button");
    quote.type = "button";
    quote.className = "quote-button";
    quote.textContent = `“${flag.evidence_quote}” - show in text`;
    quote.addEventListener("click", () =>
      highlightQuoteInRawText(listing.raw_text, flag.evidence_start_idx, flag.evidence_end_idx),
    );
    card.appendChild(quote);
  }
  const source = document.createElement("small");
  source.className = "flag-source";
  source.textContent =
    { python_rule: "Rule on verified data", qwen: "Found by Qwen, quote verified", rag_mentality: "Local knowledge base" }[flag.source] +
    (flag.kb_doc_id ? ` · ${flag.kb_doc_id}` : "");
  card.appendChild(source);
  return card;
}

// Function 33: build the text with a <mark> from text nodes (never innerHTML),
// then scroll to it.
export function highlightQuoteInRawText(rawText, startIdx, endIdx) {
  const view = document.getElementById("raw-view");
  if (!view || startIdx == null || endIdx == null || endIdx <= startIdx) return;
  const mark = document.createElement("mark");
  mark.textContent = rawText.slice(startIdx, endIdx);
  view.replaceChildren(document.createTextNode(rawText.slice(0, startIdx)), mark, document.createTextNode(rawText.slice(endIdx)));
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  view.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "center" });
  mark.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "nearest" });
  mark.classList.add("is-flash");
}

export function renderSelected() {
  renderRedFlagRadar(state.selectedListingId ? listingById(state.selectedListingId) : null);
}
