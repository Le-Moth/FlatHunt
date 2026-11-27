// Wires the four steps and four linked views together.

import { api } from "./api_client.js";
import { hideErrorBanner, showErrorBanner } from "./error_banner.js";
import { renderTradeoffChart } from "./chart_view.js";
import { renderExplanationPanel, renderSelected } from "./explanation_drawer.js";
import {
  DEMO_LISTINGS,
  newDraft,
  renderListingInputs,
  renderProgress,
  retryFailedOnly,
  submitListings,
  submitListingsAndAnalyze,
} from "./listing_input.js";
import { initPreferences, loadPreferences, savePreferences } from "./preferences_form.js";
import { initPrioritySliders, setSliderWeights } from "./sliders_view.js";
import {
  parsedListings,
  rankedListings,
  rememberProject,
  rememberedProjectId,
  setProject,
  setState,
  state,
  subscribe,
} from "./state.js";
import { renderComparisonTable } from "./table_view.js";

const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------- navigation

function canOpen(step) {
  const listings = state.project ? state.project.listings : [];
  if (step === 1) return true;
  if (step === 2 || step === 3) return listings.length > 0;
  return parsedListings().length > 0;
}

function goTo(step) {
  if (!canOpen(step)) return;
  setState({ step });
  [1, 2, 3, 4].forEach((n) => ($(`step-${n}`).hidden = n !== step));
  if (step === 2) loadPreferences(state.project);
  if (step === 3) renderProgress();
  if (step === 4) renderCompare();
  window.scrollTo({ top: 0, behavior: "auto" });
}

function renderStepper() {
  document.querySelectorAll(".stepper .step").forEach((button) => {
    const step = Number(button.dataset.step);
    button.classList.toggle("is-active", step === state.step);
    button.classList.toggle("is-done", step < state.step && canOpen(step));
    button.disabled = !canOpen(step);
    button.setAttribute("aria-current", step === state.step ? "step" : "false");
  });
}

// ---------------------------------------------------------------- step 4

function selectListing(id) {
  setState({ selectedListingId: id });
  renderCompare();
  if (window.innerWidth < 900) $("drawer").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderCompare() {
  const ranked = rankedListings();
  if (!ranked.length) return;
  if (!state.selectedListingId) state.selectedListingId = ranked[0].id;
  renderTradeoffChart(ranked, selectListing);
  renderComparisonTable(ranked, selectListing);
  renderExplanationPanel(ranked[0], state.rankExplanation);
  renderSelected();
}

async function onWeightsChanged(weights, changedSlider) {
  try {
    const result = await api.recalculate(state.project.id, weights, changedSlider);
    state.rankExplanation = result.rank_change_explanation;
    setProject(result.project);
  } catch {
    setSliderWeights(state.project.weights); // banner already shown; restore the saved weights
  }
}

// ------------------------------------------------------------- rendering

let lastProjectJson = "";

subscribe(() => {
  renderStepper();
  if (state.step === 1) renderListingInputs(state.project ? state.project.listings : []);
  if (state.step === 3) renderProgress();
  const json = state.project ? JSON.stringify(state.project) : "";
  if (json !== lastProjectJson) {
    lastProjectJson = json;
    if (state.project) setSliderWeights(state.project.weights);
    if (state.step === 4) renderCompare();
  }
});

// --------------------------------------------------------------- startup

async function checkServer() {
  const pill = $("server-status");
  try {
    const health = await api.health();
    pill.className = "status-pill is-" + (health.status === "ok" ? "ok" : "warn");
    pill.lastChild.textContent = health.status === "ok" ? `online · v${health.version}` : "degraded";
  } catch {
    pill.className = "status-pill is-error";
    pill.lastChild.textContent = "server offline";
  }
}

async function restore() {
  const id = rememberedProjectId();
  if (!id) return false;
  try {
    const project = await api.getProject(id, { quiet: true });
    setProject(project);
    return true;
  } catch {
    rememberProject(null);
    return false;
  }
}

function bind() {
  document.querySelectorAll(".stepper .step").forEach((b) => b.addEventListener("click", () => goTo(Number(b.dataset.step))));
  document.querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => goTo(Number(b.dataset.go))));

  $("add-draft").addEventListener("click", () => setState({ drafts: [...state.drafts, newDraft()] }));
  $("load-demo").addEventListener("click", () => {
    $("demo-note").hidden = false;
    setState({ drafts: DEMO_LISTINGS.map((d) => newDraft({ ...d })) });
  });
  $("save-listings").addEventListener("click", () => submitListings().catch(() => {}));
  $("new-comparison").addEventListener("click", () => {
    rememberProject(null);
    state.rankExplanation = null;
    setState({ selectedListingId: null, drafts: [newDraft(), newDraft(), newDraft()] });
    setProject(null);
    $("demo-note").hidden = true;
    goTo(1);
  });
  $("to-step-2").addEventListener("click", async () => {
    try {
      // Empty cards are simply dropped; filled ones are saved first.
      setState({ drafts: state.drafts.filter((d) => d.raw_text.trim() || d.file) });
      if (state.drafts.length) await submitListings();
      if (state.drafts.length) return; // a card has an error: stay and show it
      if (!state.project || !state.project.listings.length) {
        setState({ drafts: [newDraft()] });
        showErrorBanner("input", "Add at least one listing: paste its text or upload a photo.");
        return;
      }
      goTo(2);
    } catch {
      /* banner shown */
    }
  });

  initPreferences();
  $("to-step-3").addEventListener("click", async () => {
    try {
      if (await savePreferences()) {
        goTo(3);
        if (state.project.listings.some((l) => l.status !== "parsed")) {
          const done = await submitListingsAndAnalyze();
          if (done) goTo(4);
        }
      }
    } catch {
      /* banner shown */
    }
  });

  $("run-analysis").addEventListener("click", async () => {
    if (await submitListingsAndAnalyze()) goTo(4);
  });
  $("retry-failed").addEventListener("click", async () => {
    if (await retryFailedOnly()) goTo(4);
  });
  $("to-step-4").addEventListener("click", () => goTo(4));

  initPrioritySliders({ price: 20, commute: 20, quietness: 20, flexibility: 20, space: 20 }, onWeightsChanged);
}

async function start() {
  bind();
  checkServer();
  const restored = await restore();
  if (!restored || !state.project.listings.length) {
    state.drafts = [newDraft(), newDraft(), newDraft()];
    goTo(1);
  } else if (parsedListings().length) {
    goTo(4);
  } else {
    goTo(2);
  }
  renderStepper();
  if (restored) showErrorBanner("info", "Your comparison was restored.");
  else hideErrorBanner();
}

start();
