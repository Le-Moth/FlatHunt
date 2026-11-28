// View 2, Functions 27 and 28: five priority sliders that always sum to 100 %.
// A move re-ranks on the server after a 150 ms pause (no model call).

const SLIDERS = [
  ["price", "Price"],
  ["commute", "Commute time"],
  ["quietness", "Quietness"],
  ["flexibility", "Contract flexibility"],
  ["space", "Space / amenities"],
];

let weights = {};
let onChange = null;
let debounceTimer = null;
let lastChanged = null;

// Function 27
export function initPrioritySliders(initialWeights, onWeightsChanged) {
  onChange = onWeightsChanged;
  const box = document.getElementById("sliders");
  box.replaceChildren();
  SLIDERS.forEach(([key, label]) => {
    const row = document.createElement("div");
    row.className = "slider-row";
    const name = document.createElement("label");
    name.htmlFor = `w-${key}`;
    name.textContent = label;
    const input = document.createElement("input");
    input.type = "range";
    input.id = `w-${key}`;
    input.min = "0";
    input.max = "100";
    input.step = "1";
    input.addEventListener("input", () => autoNormalizeSliders(key, Number(input.value)));
    const value = document.createElement("output");
    value.id = `w-${key}-value`;
    value.htmlFor = `w-${key}`;
    row.append(name, input, value);
    box.appendChild(row);
  });
  setSliderWeights(initialWeights);
}

/** Show weights from the server without triggering a recalculation. */
export function setSliderWeights(newWeights) {
  weights = { ...newWeights };
  paint();
}

// Function 28
export function autoNormalizeSliders(changedKey, newValue) {
  const value = Math.max(0, Math.min(100, newValue));
  const others = SLIDERS.map(([key]) => key).filter((key) => key !== changedKey);
  const rest = 100 - value;
  const otherTotal = others.reduce((sum, key) => sum + (weights[key] || 0), 0);

  const next = { [changedKey]: value };
  others.forEach((key) => {
    next[key] = otherTotal > 0 ? ((weights[key] || 0) / otherTotal) * rest : rest / others.length;
  });
  // Round to whole percents and put the remainder on the largest other slider.
  // A weight is never pushed below 0 (the server rejects negative weights).
  Object.keys(next).forEach((key) => (next[key] = Math.max(0, Math.round(next[key]))));
  let drift = 100 - Object.values(next).reduce((a, b) => a + b, 0);
  while (drift !== 0) {
    const pool = drift > 0 ? others : others.filter((key) => next[key] > 0);
    const target = (pool.length ? pool : [changedKey]).slice().sort((a, b) => next[b] - next[a])[0];
    const step = drift > 0 ? drift : -Math.min(-drift, next[target]);
    if (step === 0) break;
    next[target] += step;
    drift -= step;
  }
  weights = next;
  lastChanged = changedKey;
  paint();

  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => {
    if (onChange) onChange({ ...weights }, lastChanged);
  }, 150);
}

function paint() {
  SLIDERS.forEach(([key]) => {
    const input = document.getElementById(`w-${key}`);
    const output = document.getElementById(`w-${key}-value`);
    if (!input) return;
    const value = Math.round(weights[key] || 0);
    input.value = String(value);
    input.style.setProperty("--fill", `${value}%`);
    output.textContent = `${value}%`;
  });
  const total = Object.values(weights).reduce((a, b) => a + b, 0);
  const sum = document.getElementById("weights-total");
  if (sum) sum.textContent = `Total ${Math.round(total)}%`;
}
