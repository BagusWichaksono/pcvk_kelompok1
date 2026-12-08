/* Frontend klasifikasi patch kerusakan jalan (T31). */
(() => {
  "use strict";

  const MAX_BYTES = 5 * 1024 * 1024;
  const ALLOWED_TYPES = ["image/jpeg", "image/jpg", "image/png"];

  const CLASS_COLORS = {
    D00: "#1f6feb",
    D10: "#7c3aed",
    D20: "#b45309",
    D40: "#b42318",
  };

  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const previewWrap = document.getElementById("preview-wrap");
  const preview = document.getElementById("preview");
  const fileInfo = document.getElementById("file-info");
  const clearBtn = document.getElementById("clear-btn");
  const predictBtn = document.getElementById("predict-btn");
  const statusEl = document.getElementById("status");
  const errorBox = document.getElementById("error-box");
  const healthBadge = document.getElementById("health-badge");

  const resultSection = document.getElementById("result-section");
  const resultClass = document.getElementById("result-class");
  const resultName = document.getElementById("result-name");
  const resultDesc = document.getElementById("result-desc");
  const resultModel = document.getElementById("result-model");
  const scoresSection = document.getElementById("scores-section");
  const scoresList = document.getElementById("scores-list");

  let selectedFile = null;
  let previewUrl = null;

  /* ---------- util ---------- */
  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }

  function setStatus(text, loading = false) {
    statusEl.textContent = text;
    statusEl.classList.toggle("loading", loading);
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function errorMessage(payload, fallback) {
    if (!payload) return fallback;
    const detail = payload.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length) {
      const first = detail[0];
      return first.msg ? `Input tidak valid: ${first.msg}` : fallback;
    }
    return fallback;
  }

  /* ---------- file handling ---------- */
  function validateFile(file) {
    if (!ALLOWED_TYPES.includes(file.type) && !/\.(jpe?g|png)$/i.test(file.name)) {
      return "Tipe file tidak didukung. Gunakan gambar JPG, JPEG, atau PNG.";
    }
    if (file.size > MAX_BYTES) {
      return `Ukuran file ${formatBytes(file.size)} melebihi batas 5 MB.`;
    }
    if (file.size === 0) {
      return "File kosong.";
    }
    return null;
  }

  function setFile(file) {
    clearError();
    const problem = validateFile(file);
    if (problem) {
      showError(problem);
      return;
    }
    selectedFile = file;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    previewWrap.hidden = false;
    fileInfo.textContent = `${file.name} · ${formatBytes(file.size)}`;
    predictBtn.disabled = false;
    setStatus("Siap diklasifikasi.");
    resultSection.hidden = true;
  }

  function resetFile() {
    selectedFile = null;
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    preview.removeAttribute("src");
    previewWrap.hidden = true;
    predictBtn.disabled = true;
    resultSection.hidden = true;
    fileInput.value = "";
    setStatus("");
    clearError();
  }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) setFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((name) => {
    dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      dropZone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((name) => {
    dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });

  dropZone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) setFile(file);
  });

  clearBtn.addEventListener("click", resetFile);

  /* ---------- prediction ---------- */
  function renderScores(scores) {
    if (!Array.isArray(scores) || scores.length === 0) {
      scoresSection.hidden = true;
      return;
    }
    const sorted = [...scores].sort((a, b) => b.score - a.score);
    const maxAbs = Math.max(...sorted.map((s) => Math.abs(s.score)), 1e-9);
    scoresList.innerHTML = "";
    sorted.forEach((item) => {
      const li = document.createElement("li");
      li.className = "score-row";

      const label = document.createElement("span");
      label.textContent = item.class_id;

      const bar = document.createElement("span");
      bar.className = "score-bar";
      const fill = document.createElement("span");
      fill.className = "score-fill";
      const width = Math.max(2, (Math.abs(item.score) / maxAbs) * 100);
      fill.style.width = `${width}%`;
      fill.style.opacity = item.score < 0 ? "0.45" : "1";
      bar.appendChild(fill);

      const value = document.createElement("span");
      value.className = "score-value";
      value.textContent = Number(item.score).toFixed(2);

      li.append(label, bar, value);
      scoresList.appendChild(li);
    });
    scoresSection.hidden = false;
  }

  async function classify() {
    if (!selectedFile) {
      showError("Pilih gambar terlebih dahulu.");
      return;
    }
    clearError();
    predictBtn.disabled = true;
    setStatus("Mengklasifikasi…", true);

    const form = new FormData();
    form.append("file", selectedFile, selectedFile.name);

    try {
      const response = await fetch("/api/predict", { method: "POST", body: form });
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(errorMessage(payload, `Gagal memproses gambar (HTTP ${response.status}).`));
      }

      const cls = payload.predicted_class;
      resultClass.textContent = cls;
      resultClass.style.background = `${CLASS_COLORS[cls] || "#1f6feb"}1a`;
      resultClass.style.color = CLASS_COLORS[cls] || "#1f6feb";
      resultName.textContent = payload.class_name || cls;
      resultDesc.textContent = payload.class_description || "";
      resultModel.textContent = payload.model_name ? `Model: ${payload.model_name}` : "";
      renderScores(payload.decision_scores);
      resultSection.hidden = false;
      resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
      setStatus("Selesai.");
    } catch (error) {
      resultSection.hidden = true;
      setStatus("");
      showError(
        error instanceof TypeError
          ? "Tidak dapat menghubungi server. Pastikan backend berjalan."
          : error.message
      );
    } finally {
      predictBtn.disabled = false;
    }
  }

  predictBtn.addEventListener("click", classify);

  /* ---------- health & metrics ---------- */
  async function loadHealth() {
    try {
      const response = await fetch("/api/health");
      const data = await response.json();
      if (data.model_loaded) {
        healthBadge.textContent = "Model siap";
        healthBadge.className = "badge badge-ok";
        healthBadge.title = data.model_name || "";
      } else {
        healthBadge.textContent = "Model belum tersedia";
        healthBadge.className = "badge badge-error";
        healthBadge.title = data.error || "Jalankan training lalu mulai ulang server.";
      }
    } catch {
      healthBadge.textContent = "Server tidak terjangkau";
      healthBadge.className = "badge badge-error";
    }
  }

  function percent(value) {
    return `${(value * 100).toFixed(1)}%`;
  }

  async function loadMetrics() {
    const body = document.getElementById("metrics-body");
    try {
      const response = await fetch("/api/metrics");
      if (!response.ok) throw new Error("metrik belum tersedia");
      const data = await response.json();
      const test = data.test || {};
      document.getElementById("metrics-accuracy").textContent = percent(test.accuracy ?? 0);
      document.getElementById("metrics-f1").textContent = percent(test.macro_f1 ?? 0);
      document.getElementById("metrics-samples").textContent = String(test.n_samples ?? "—");

      body.innerHTML = "";
      Object.entries(test.per_class || {}).forEach(([cls, values]) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${cls}</td>
          <td>${percent(values.precision)}</td>
          <td>${percent(values.recall)}</td>
          <td>${percent(values.f1)}</td>
          <td>${values.support}</td>`;
        body.appendChild(tr);
      });
      if (!Object.keys(test.per_class || {}).length) {
        body.innerHTML = '<tr><td colspan="5" class="muted">Metrik per kelas tidak tersedia.</td></tr>';
      }
    } catch {
      body.innerHTML = '<tr><td colspan="5" class="muted">Metrik belum tersedia. Jalankan training terlebih dahulu.</td></tr>';
    }
  }

  loadHealth();
  loadMetrics();
})();
