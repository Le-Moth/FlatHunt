// Function 34: one notification component for input errors (R3.1),
// AI service failures (R3.2) and network problems, with a safe retry button.

const TITLES = {
  input: "Please check the input",
  ai: "The AI service had a problem",
  network: "Connection problem",
  info: "Done",
};

let hideTimer = null;

export function showErrorBanner(errorType, error, retryCallback = null) {
  const banner = document.getElementById("error-banner");
  if (!banner) return;
  const message = typeof error === "string" ? error : error.message;
  const suggestion = typeof error === "string" ? null : error.suggestion;
  const code = typeof error === "string" ? null : error.code;

  banner.className = "error-banner is-" + (errorType || "input");
  banner.replaceChildren();

  const text = document.createElement("div");
  text.className = "error-banner-text";
  const title = document.createElement("strong");
  title.textContent = TITLES[errorType] || TITLES.input;
  const body = document.createElement("span");
  body.textContent = " " + message + (suggestion ? " " + suggestion : "");
  text.append(title, body);
  if (code && errorType !== "info") {
    const small = document.createElement("small");
    small.textContent = code;
    text.appendChild(small);
  }
  banner.appendChild(text);

  const actions = document.createElement("div");
  actions.className = "error-banner-actions";
  if (retryCallback) {
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "button button-small button-primary";
    retry.textContent = "Try again";
    retry.addEventListener("click", () => {
      hideErrorBanner();
      retryCallback();
    });
    actions.appendChild(retry);
  }
  const close = document.createElement("button");
  close.type = "button";
  close.className = "button button-small button-quiet";
  close.textContent = "Dismiss";
  close.setAttribute("aria-label", "Dismiss message");
  close.addEventListener("click", hideErrorBanner);
  actions.appendChild(close);
  banner.appendChild(actions);

  banner.hidden = false;
  clearTimeout(hideTimer);
  if (errorType === "info") hideTimer = setTimeout(hideErrorBanner, 4000);
}

export function hideErrorBanner() {
  const banner = document.getElementById("error-banner");
  if (banner) banner.hidden = true;
}
