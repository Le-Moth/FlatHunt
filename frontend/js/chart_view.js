// View 1, Function 26: "True cost vs. commute time" scatter chart.
// X: economic cost per month (rent + bills + transport + value of time).
// Y: one-way commute in minutes. Colour: highest open risk. Size: Deal Score.

import { SEVERITY_COLORS, maxSeverity, money, rankedListings, state } from "./state.js";

let chart = null;

const SEVERITY_LABEL = { high: "high risk", medium: "medium risk", low: "low risk", none: "no open risks" };

export function renderTradeoffChart(listingsData, onSelectListing) {
  const canvas = document.getElementById("tradeoff-chart");
  const note = document.getElementById("chart-note");
  const plotted = [];
  const missing = [];

  listingsData.forEach((listing) => {
    const x = listing.true_cost ? listing.true_cost.c_economic : null;
    const y = listing.commute ? listing.commute.avg_one_way_minutes : null;
    const rentKnown = !(listing.true_cost?.c_monthly?.unknown_items || []).includes("rent");
    if (x === null || y === null || !rentKnown) {
      missing.push({ listing, reason: !rentKnown ? "rent unknown" : y === null ? "commute unknown" : "cost unknown" });
    } else {
      plotted.push({ listing, x, y });
    }
  });

  const currency = state.project ? state.project.currency : "";
  const parts = [];
  if (missing.length) {
    parts.push(
      "Not on the chart: " +
        missing.map((m) => `${m.listing.title} (${m.reason})`).join(", ") +
        ". Add the flat's address in the table and your places in step 2.",
    );
  }
  if (plotted.some((p) => p.listing.true_cost.c_monthly.has_unknowns)) {
    parts.push("Hollow dots still have unknown costs, so their real position may be further right.");
  }
  note.textContent = parts.join(" ");

  if (typeof window.Chart === "undefined") {
    note.textContent = "The chart library did not load. " + note.textContent;
    return;
  }

  const data = plotted.map((p) => {
    const severity = maxSeverity(p.listing);
    const score = p.listing.deal_score ?? 50;
    return {
      x: p.x,
      y: p.y,
      r: 7 + (score / 100) * 15,
      id: p.listing.id,
      title: p.listing.title,
      severity,
      score,
      unknowns: p.listing.true_cost.c_monthly.has_unknowns,
      color: SEVERITY_COLORS[severity],
    };
  });

  const dataset = {
    label: "Flats",
    data,
    backgroundColor: data.map((d) => (d.unknowns ? "rgba(255,255,255,0.9)" : hexToRgba(d.color, 0.78))),
    borderColor: data.map((d) => d.color),
    borderWidth: data.map((d) => (d.id === state.selectedListingId ? 4 : 2)),
    hoverBorderWidth: 4,
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    animation: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 350 },
    layout: { padding: 12 },
    scales: {
      x: {
        title: { display: true, text: `Economic cost per month (${currency}), lower is better` },
        grace: "12%",
        ticks: { callback: (v) => Number(v).toLocaleString("en-US") },
      },
      y: {
        title: { display: true, text: "Commute, minutes one way" },
        beginAtZero: true,
        grace: "15%",
      },
    },
    plugins: {
      legend: { display: false },
      tooltip: {
        callbacks: {
          title: (items) => items[0].raw.title,
          label: (item) => [
            `${money(item.raw.x, currency)} per month${item.raw.unknowns ? " + unknown" : ""}`,
            `${Math.round(item.raw.y)} min one way`,
            `Deal Score ${item.raw.score} · ${SEVERITY_LABEL[item.raw.severity]}`,
          ],
        },
      },
    },
    onClick: (_event, elements) => {
      if (elements.length) onSelectListing(data[elements[0].index].id);
    },
    onHover: (event, elements) => {
      event.native.target.style.cursor = elements.length ? "pointer" : "default";
    },
  };

  if (chart) {
    chart.data.datasets = [dataset];
    chart.options = options;
    chart.update();
  } else {
    chart = new window.Chart(canvas, { type: "bubble", data: { datasets: [dataset] }, options, plugins: [labelPlugin] });
  }

  // Keyboard and screen-reader access to the same points.
  const buttons = document.getElementById("chart-points");
  buttons.replaceChildren();
  rankedListings().forEach((listing) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip" + (listing.id === state.selectedListingId ? " is-active" : "");
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = SEVERITY_COLORS[maxSeverity(listing)];
    button.append(dot, document.createTextNode(`${listing.ranking.rank}. ${listing.title}`));
    button.addEventListener("click", () => onSelectListing(listing.id));
    buttons.appendChild(button);
  });
}

// Draw each flat's name next to its bubble so the chart reads without hovering.
const labelPlugin = {
  id: "flatLabels",
  afterDatasetsDraw(chartInstance) {
    const { ctx } = chartInstance;
    const meta = chartInstance.getDatasetMeta(0);
    ctx.save();
    ctx.font = "600 12px Segoe UI, Inter, system-ui, sans-serif";
    ctx.fillStyle = "#14211c";
    ctx.textBaseline = "middle";
    meta.data.forEach((point, index) => {
      const raw = chartInstance.data.datasets[0].data[index];
      const right = point.x + raw.r + 6;
      const fits = right + ctx.measureText(raw.title).width < chartInstance.chartArea.right;
      ctx.textAlign = fits ? "left" : "right";
      ctx.fillText(raw.title, fits ? right : point.x - raw.r - 6, point.y);
    });
    ctx.restore();
  },
};

function hexToRgba(hex, alpha) {
  const value = hex.replace("#", "");
  const r = parseInt(value.slice(0, 2), 16);
  const g = parseInt(value.slice(2, 4), 16);
  const b = parseInt(value.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
