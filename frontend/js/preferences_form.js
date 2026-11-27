// Step 2: personal places, monthly budget, value of an hour.

import { api } from "./api_client.js";
import { showErrorBanner } from "./error_banner.js";
import { setProject, state } from "./state.js";

const MODES = [
  ["transit", "Public transport"],
  ["walk", "Walking"],
  ["car", "Car"],
  ["bike", "Bike"],
];

let rows = [];

export function initPreferences() {
  document.getElementById("add-place").addEventListener("click", () => {
    rows.push({ label: "", address: "", trips_per_week: 5, transport_mode: "transit" });
    renderPlaces();
  });
}

/** Fill the form from the saved project (after a reload or a save). */
export function loadPreferences(project) {
  if (!project) return;
  document.getElementById("budget").value = project.budget_monthly || "";
  document.getElementById("hour-value").value = project.hour_value || "";
  document.getElementById("budget-currency").textContent = project.currency;
  document.getElementById("hour-currency").textContent = project.currency;
  rows = project.points.map((p) => ({
    label: p.label,
    address: p.address,
    trips_per_week: p.trips_per_week,
    transport_mode: p.transport_mode,
    located: p.located,
  }));
  if (!rows.length) rows.push({ label: "Work or university", address: "", trips_per_week: 5, transport_mode: "transit" });
  renderPlaces();
}

function renderPlaces() {
  const list = document.getElementById("places");
  list.replaceChildren();
  rows.forEach((row, index) => {
    const item = document.createElement("div");
    item.className = "place-row";

    const label = field("Place", "text", row.label, (v) => (row.label = v), "e.g. Free University");
    const address = field("Address", "text", row.address, (v) => {
      row.address = v;
      row.located = undefined;
    }, "Street and number, or a well-known place");
    const trips = field("Trips / week", "number", row.trips_per_week, (v) => (row.trips_per_week = Number(v) || 0));
    trips.querySelector("input").min = "0";
    trips.querySelector("input").max = "50";

    const modeLabel = document.createElement("label");
    modeLabel.className = "mini-field";
    const modeText = document.createElement("span");
    modeText.textContent = "How you travel";
    const select = document.createElement("select");
    MODES.forEach(([value, text]) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = text;
      option.selected = row.transport_mode === value;
      select.appendChild(option);
    });
    select.addEventListener("change", () => (row.transport_mode = select.value));
    modeLabel.append(modeText, select);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "button button-quiet button-small";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => {
      rows.splice(index, 1);
      renderPlaces();
    });

    item.append(label, address, trips, modeLabel, remove);
    if (row.located === false) {
      const warn = document.createElement("p");
      warn.className = "card-error";
      warn.textContent = "This address was not found on the map, so its trips are not counted. Try a fuller address.";
      item.appendChild(warn);
    }
    list.appendChild(item);
  });
  document.getElementById("add-place").disabled = rows.length >= 10;
}

function field(labelText, type, value, onInput, placeholder = "") {
  const label = document.createElement("label");
  label.className = "mini-field";
  const span = document.createElement("span");
  span.textContent = labelText;
  const input = document.createElement("input");
  input.type = type;
  input.value = value ?? "";
  input.placeholder = placeholder;
  input.addEventListener("input", () => onInput(input.value));
  label.append(span, input);
  return label;
}

/** Save budget, value of an hour and places; the server recomputes costs. */
export async function savePreferences() {
  const project = state.project;
  if (!project) return;
  const budget = Number(document.getElementById("budget").value) || 0;
  const hour = Number(document.getElementById("hour-value").value) || 0;
  if (budget < 0 || hour < 0) {
    showErrorBanner("input", "Budget and value of an hour cannot be negative.");
    return false;
  }
  const places = rows
    .filter((row) => row.label.trim() && row.address.trim())
    .map((row) => ({
      label: row.label.trim().slice(0, 80),
      address: row.address.trim().slice(0, 300),
      trips_per_week: Math.max(0, Math.min(50, row.trips_per_week)),
      transport_mode: row.transport_mode,
    }));

  await api.updateProject(project.id, { budget_monthly: budget, hour_value: hour });
  const result = await api.savePoints(project.id, places);
  setProject(result.project);
  loadPreferences(result.project);
  const missing = result.points.filter((p) => p.geocode_status !== "ok" && p.geocode_status !== "provided");
  if (missing.length) {
    showErrorBanner("input", `Not found on the map: ${missing.map((p) => p.label).join(", ")}.`, null);
  }
  return true;
}
