const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const classifyBtn = document.getElementById("classifyBtn");
const clearBtn = document.getElementById("clearBtn");
const downloadBtn = document.getElementById("downloadBtn");
const fileList = document.getElementById("fileList");
const summaryGrid = document.getElementById("summaryGrid");
const fileResults = document.getElementById("fileResults");
const pageResults = document.getElementById("pageResults");
const reviewQueue = document.getElementById("reviewQueue");
const statusBox = document.getElementById("status");
const modelChip = document.getElementById("modelChip");

let selectedFiles = [];
let lastResult = null;

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function setStatus(message, kind = "info") {
  statusBox.textContent = message;
  statusBox.className = `status is-visible ${kind}`;
}

function clearStatus() {
  statusBox.textContent = "";
  statusBox.className = "status";
}

function setFiles(files) {
  selectedFiles = Array.from(files);
  renderFileList();
}

function renderFileList() {
  if (!selectedFiles.length) {
    fileList.innerHTML = '<span class="muted">No files selected.</span>';
    return;
  }
  fileList.innerHTML = selectedFiles
    .map((file) => `<span class="file-pill" title="${escapeHtml(file.name)}">${escapeHtml(file.name)} · ${formatBytes(file.size)}</span>`)
    .join("");
}

function badge(value) {
  const safe = escapeHtml(value || "unknown");
  return `<span class="badge ${safe}">${safe.replaceAll("_", " ")}</span>`;
}

function renderSummary(summary = {}) {
  summaryGrid.innerHTML = `
    <div><dt>Files</dt><dd>${summary.classified_files ?? 0}</dd></div>
    <div><dt>Pages</dt><dd>${summary.classified_pages ?? 0}</dd></div>
    <div><dt>Review</dt><dd>${summary.review_count ?? 0}</dd></div>
    <div><dt>Errors</dt><dd>${summary.error_count ?? 0}</dd></div>
  `;
}

function renderFileResults(rows = []) {
  if (!rows.length) {
    fileResults.innerHTML = '<tr><td colspan="5" class="muted">No file-level results yet.</td></tr>';
    return;
  }
  fileResults.innerHTML = rows
    .map((row) => `
      <tr>
        <td>${escapeHtml(row.source_archive ? `${row.source_archive} / ${row.file_name}` : row.file_name)}</td>
        <td>${row.page_count}</td>
        <td>${escapeHtml(row.predicted_label || "")}</td>
        <td>${badge(row.finance_status)}</td>
        <td>${row.review_required ? "Yes" : "No"}</td>
      </tr>
    `)
    .join("");
}

function formatTopK(topK = []) {
  return topK
    .map((item) => `${escapeHtml(item.label)} ${(Number(item.score) * 100).toFixed(1)}%`)
    .join("<br>");
}

function uniqueReasons(...groups) {
  const seen = new Set();
  const output = [];
  groups.flat().forEach((reason) => {
    if (!reason || seen.has(reason)) return;
    seen.add(reason);
    output.push(reason);
  });
  return output;
}

function renderPageResults(rows = []) {
  if (!rows.length) {
    pageResults.innerHTML = '<tr><td colspan="6" class="muted">No page predictions yet.</td></tr>';
    return;
  }
  pageResults.innerHTML = rows
    .map((row) => `
      <tr>
        <td>${escapeHtml(row.source_archive ? `${row.source_archive} / ${row.file_name}` : row.file_name)}</td>
        <td>${row.page_number}/${row.total_pages}</td>
        <td>
          ${escapeHtml(row.predicted_label || "")}<br>
          ${badge(row.finance_status)}
          ${row.guardrail_applied ? `<br><span class="guardrail-note">guardrail from ${escapeHtml(row.model_predicted_label || "model")}</span>` : ""}
        </td>
        <td>
          ${(Number(row.confidence || 0) * 100).toFixed(1)}%
          ${row.confidence_source ? `<br><span class="muted">${escapeHtml(row.confidence_source.replaceAll("_", " "))}</span>` : ""}
        </td>
        <td>${formatTopK(row.top_k)}</td>
        <td>${escapeHtml(uniqueReasons(row.review_reason || [], row.guardrail_reason || []).join("; ")) || '<span class="muted">None</span>'}</td>
      </tr>
    `)
    .join("");
}

function renderReviewQueue(rows = []) {
  if (!rows.length) {
    reviewQueue.innerHTML = '<div class="muted">No review items.</div>';
    return;
  }
  reviewQueue.innerHTML = rows
    .map((item) => {
      const fileName = item.file_name || "Upload";
      const page = item.page_number ? `Page ${item.page_number}` : item.error || "Review";
      const reason = item.detail || (item.review_reason || []).join("; ") || "Manual review required.";
      return `
        <div class="review-item">
          <strong>${escapeHtml(fileName)} · ${escapeHtml(page)}</strong>
          <span>${escapeHtml(reason)}</span>
        </div>
      `;
    })
    .join("");
}

function renderResult(result) {
  lastResult = result;
  if (result.model_name) {
    modelChip.textContent = result.model_name;
  }
  renderSummary(result.batch_summary || {});
  renderFileResults(result.file_results || []);
  renderPageResults(result.page_results || []);
  renderReviewQueue(result.review_items || []);
  downloadBtn.disabled = !(result.page_results || []).length && !(result.errors || []).length;
}

async function loadHealth() {
  try {
    const response = await fetch("/health");
    const health = await response.json();
    modelChip.textContent = health.demo_classifier
      ? `${health.model_name} · demo`
      : health.model_name;
  } catch (error) {
    modelChip.textContent = "Model unavailable";
  }
}

async function classifySelected() {
  if (!selectedFiles.length) {
    setStatus("Choose one or more supported files before classifying.", "error");
    return;
  }

  clearStatus();
  classifyBtn.disabled = true;
  classifyBtn.textContent = "Classifying";
  setStatus("Uploading and classifying files. The first model load can take a while.", "info");

  const formData = new FormData();
  selectedFiles.forEach((file) => formData.append("files", file));

  try {
    const response = await fetch("/classify", {
      method: "POST",
      body: formData,
    });
    const result = await response.json();
    renderResult(result);
    if (!response.ok) {
      setStatus("No pages were classified. Check the review queue for setup or file errors.", "error");
    } else {
      setStatus("Classification complete.", "info");
    }
  } catch (error) {
    setStatus(`Request failed: ${error.message}`, "error");
  } finally {
    classifyBtn.disabled = false;
    classifyBtn.textContent = "Classify";
  }
}

function downloadCsv() {
  if (!lastResult) return;
  const rows = [
    [
      "source_archive",
      "file_name",
      "page_number",
      "total_pages",
      "predicted_label",
      "confidence",
      "confidence_source",
      "model_predicted_label",
      "model_confidence",
      "guardrail_applied",
      "guardrail_label",
      "guardrail_confidence",
      "guardrail_score",
      "finance_status",
      "review_required",
      "review_reason",
      "guardrail_reason",
      "top_k",
    ],
  ];
  (lastResult.page_results || []).forEach((page) => {
    rows.push([
      page.source_archive || "",
      page.file_name || "",
      page.page_number || "",
      page.total_pages || "",
      page.predicted_label || "",
      page.confidence || "",
      page.confidence_source || "",
      page.model_predicted_label || "",
      page.model_confidence || "",
      page.guardrail_applied || "",
      page.guardrail_label || "",
      page.guardrail_confidence || "",
      page.guardrail_score || "",
      page.finance_status || "",
      page.review_required || "",
      (page.review_reason || []).join("; "),
      (page.guardrail_reason || []).join("; "),
      [
        ...(page.guardrail_applied ? [`model=${page.model_predicted_label}:${Number(page.model_confidence || 0).toFixed(4)}`] : []),
        (page.top_k || []).map((item) => `${item.label}:${Number(item.score).toFixed(4)}`).join("; "),
      ].filter(Boolean).join("; "),
    ]);
  });
  (lastResult.errors || []).forEach((error) => {
    rows.push([
      error.source_archive || "",
      error.file_name || "",
      "",
      "",
      "ERROR",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "unsupported_financial_or_ood",
      "true",
      `${error.error}: ${error.detail}`,
      "",
      "",
    ]);
  });

  const csv = rows
    .map((row) => row.map((cell) => `"${String(cell).replaceAll('"', '""')}"`).join(","))
    .join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "classification_results.csv";
  link.click();
  URL.revokeObjectURL(url);
}

fileInput.addEventListener("change", (event) => setFiles(event.target.files));
classifyBtn.addEventListener("click", classifySelected);
clearBtn.addEventListener("click", () => {
  selectedFiles = [];
  lastResult = null;
  fileInput.value = "";
  renderFileList();
  renderResult({ batch_summary: {}, file_results: [], page_results: [], review_items: [] });
  clearStatus();
});
downloadBtn.addEventListener("click", downloadCsv);

["dragenter", "dragover"].forEach((name) => {
  dropZone.addEventListener(name, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  });
});

["dragleave", "drop"].forEach((name) => {
  dropZone.addEventListener(name, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  });
});

dropZone.addEventListener("drop", (event) => {
  setFiles(event.dataTransfer.files);
});

renderFileList();
renderResult({ batch_summary: {}, file_results: [], page_results: [], review_items: [] });
loadHealth();
