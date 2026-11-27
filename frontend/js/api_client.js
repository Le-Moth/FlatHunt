// Function 23: one fetch() wrapper for every endpoint of the site.
// Network failures and HTTP 4xx/5xx become ApiError with the server's
// error_code, message and suggestion, so views can show them consistently.

import { showErrorBanner } from "./error_banner.js";

export class ApiError extends Error {
  constructor(status, detail) {
    const info = normalizeDetail(detail);
    super(info.message);
    this.status = status;
    this.code = info.code;
    this.suggestion = info.suggestion;
    this.retryable = info.retryable;
    this.detail = detail;
  }
}

function normalizeDetail(detail) {
  if (typeof detail === "string") return { message: detail, code: "HTTP_ERROR" };
  if (Array.isArray(detail)) {
    return {
      message: detail.map((item) => (item.loc ? item.loc.slice(1).join(".") + ": " : "") + item.msg).join("; "),
      code: "VALIDATION_ERROR",
    };
  }
  if (detail && typeof detail === "object") {
    return {
      message: detail.error_message || detail.message || "Request failed.",
      code: detail.error_code || "HTTP_ERROR",
      suggestion: detail.suggestion || null,
      retryable: Boolean(detail.retryable),
    };
  }
  return { message: "Request failed.", code: "HTTP_ERROR" };
}

/**
 * @param {string} url
 * @param {{method?: string, json?: any, body?: FormData, quiet?: boolean, retry?: () => void}} options
 *   quiet: do not show the banner (the caller shows the error in place).
 */
export async function apiRequest(url, options = {}) {
  const init = { method: options.method || (options.json || options.body ? "POST" : "GET"), headers: {} };
  if (options.json !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(options.json);
  } else if (options.body) {
    init.body = options.body;
  }

  let response;
  try {
    response = await fetch(url, init);
  } catch (error) {
    const failure = new ApiError(0, {
      error_code: "NETWORK_ERROR",
      error_message: "The FlatHunt server cannot be reached.",
      suggestion: "Check that the server is running (uvicorn backend.app:app --port 8000), then try again.",
      retryable: true,
    });
    if (!options.quiet) showErrorBanner("network", failure, options.retry);
    throw failure;
  }

  let data = null;
  const text = await response.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text.slice(0, 300) };
    }
  }

  if (!response.ok) {
    const failure = new ApiError(response.status, data && data.detail !== undefined ? data.detail : data);
    if (!options.quiet) {
      const type = failure.code.startsWith("AI_") || failure.code.startsWith("OCR_") || failure.code.startsWith("VISION_")
        ? "ai"
        : "input";
      showErrorBanner(type, failure, failure.retryable ? options.retry : null);
    }
    throw failure;
  }
  return data;
}

export const api = {
  health: () => apiRequest("/api/health", { quiet: true }),
  createProject: (body) => apiRequest("/api/projects", { json: body }),
  getProject: (id, opts = {}) => apiRequest(`/api/projects/${id}`, opts),
  updateProject: (id, body) => apiRequest(`/api/projects/${id}`, { method: "PATCH", json: body }),
  savePoints: (id, points) => apiRequest(`/api/projects/${id}/points`, { json: { points } }),
  addListings: (id, listings) => apiRequest(`/api/projects/${id}/listings`, { json: { listings } }),
  addImageListing: (id, file, title, address) => {
    const form = new FormData();
    form.append("file", file);
    if (title) form.append("title", title);
    if (address) form.append("address", address);
    return apiRequest(`/api/projects/${id}/listings/image`, { body: form, quiet: true });
  },
  analyze: (id, listingIds, opts = {}) =>
    apiRequest(`/api/projects/${id}/analyze`, { json: { listing_ids: listingIds }, ...opts }),
  updateField: (listingId, fieldName, value) =>
    apiRequest(`/api/listings/${listingId}/fields`, { method: "PATCH", json: { field_name: fieldName, value } }),
  deleteListing: (listingId) => apiRequest(`/api/listings/${listingId}`, { method: "DELETE" }),
  resolveRisk: (riskId, isResolved) =>
    apiRequest(`/api/risks/${riskId}/resolve`, { method: "PATCH", json: { is_resolved: isResolved } }),
  recalculate: (id, weights, changedSlider) =>
    apiRequest(`/api/projects/${id}/recalculate`, { json: { weights, changed_slider: changedSlider } }),
};
