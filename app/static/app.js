/* Frontend klasifikasi patch kerusakan jalan (T31) + sidebar navigasi halaman. */
(() => {
  "use strict";

  document.body.classList.add("js");

  const MAX_BYTES = 5 * 1024 * 1024;
  const ALLOWED_TYPES = ["image/jpeg", "image/jpg", "image/png"];
  const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const CLASS_COLORS = {
    D00: "#1f6feb",
    D10: "#7c3aed",
    D20: "#b45309",
    D40: "#b42318",
  };

  const SECTION_TITLES = {
    "upload-section": "Unggah Patch",
    "result-section": "Hasil Klasifikasi",
    "metrics-section": "Metrik Model",
    "classes-section": "Empat Kelas",
  };

  /* ---------- elemen ---------- */
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const previewWrap = document.getElementById("preview-wrap");
  const preview = document.getElementById("preview");
  const fileInfo = document.getElementById("file-info");
  const clearBtn = document.getElementById("clear-btn");
  const predictBtn = document.getElementById("predict-btn");
  const statusEl = document.getElementById("status");
  const errorBox = document.getElementById("error-box");

  const resultSection = document.getElementById("result-section");
  const resultClass = document.getElementById("result-class");
  const resultName = document.getElementById("result-name");
  const resultDesc = document.getElementById("result-desc");
  const resultModel = document.getElementById("result-model");
  const scoresSection = document.getElementById("scores-section");
  const scoresList = document.getElementById("scores-list");

  const sidebar = document.getElementById("sidebar");
  const overlay = document.getElementById("sidebar-overlay");
  const menuToggle = document.getElementById("menu-toggle");
  const topbarPage = document.getElementById("topbar-page");
  const navLinks = Array.from(document.querySelectorAll(".nav-link"));
  const pageSections = Array.from(document.querySelectorAll("main > [data-page]"));
  const resultNavLink = navLinks.find((link) => link.dataset.section === "result-section");

  let selectedFile = null;
  let previewUrl = null;
  let currentPage = "main";

  /* ============================================================
     SIDEBAR / DRAWER
     ============================================================ */
  function openDrawer() {
    sidebar.classList.add("is-open");
    overlay.hidden = false;
    menuToggle.setAttribute("aria-expanded", "true");
    document.body.classList.add("drawer-open");
  }

  function closeDrawer() {
    sidebar.classList.remove("is-open");
    overlay.hidden = true;
    menuToggle.setAttribute("aria-expanded", "false");
    document.body.classList.remove("drawer-open");
  }

  function toggleDrawer() {
    if (sidebar.classList.contains("is-open")) closeDrawer();
    else openDrawer();
  }

  menuToggle.addEventListener("click", toggleDrawer);
  overlay.addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeDrawer();
  });

  /* ============================================================
     NAVIGASI DUA HALAMAN (main / info)
     main = unggah + hasil · info = metrik + empat kelas
     ============================================================ */
  function setResultNavEnabled(enabled) {
    if (!resultNavLink) return;
    resultNavLink.classList.toggle("is-disabled", !enabled);
    if (enabled) resultNavLink.removeAttribute("aria-disabled");
    else resultNavLink.setAttribute("aria-disabled", "true");
  }

  function setActiveSection(id) {
    navLinks.forEach((link) => {
      const active = link.dataset.section === id;
      link.classList.toggle("is-active", active);
      if (active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    if (SECTION_TITLES[id]) topbarPage.textContent = SECTION_TITLES[id];
  }

  function showPage(page) {
    currentPage = page;
    pageSections.forEach((section) => {
      section.classList.toggle("is-page-active", section.dataset.page === page);
    });
  }

  function scrollToBehavior() {
    return REDUCED_MOTION ? "auto" : "smooth";
  }

  function navigateTo(link) {
    const page = link.dataset.page || "main";
    const targetId = link.dataset.section;
    const target = document.getElementById(targetId);

    showPage(page);
    setActiveSection(targetId);

    const doScroll = () => {
      if (target && targetId !== "upload-section" && !target.hidden) {
        target.scrollIntoView({ behavior: scrollToBehavior(), block: "start" });
      } else {
        window.scrollTo({ top: 0, behavior: scrollToBehavior() });
      }
    };
    requestAnimationFrame(() => requestAnimationFrame(doScroll));
  }

  let spyTicking = false;

  function updateActiveSection() {
    spyTicking = false;
    const pageLinks = navLinks.filter(
      (link) => (link.dataset.page || "main") === currentPage
    );
    const visible = pageLinks
      .map((link) => document.getElementById(link.dataset.section))
      .filter((section) => section && section.getClientRects().length > 0)
      .sort((a, b) => a.offsetTop - b.offsetTop);
    if (!visible.length) return;
    let current = visible[0];
    const marker = window.scrollY + 170;
    visible.forEach((section) => {
      if (section.offsetTop <= marker) current = section;
    });
    if (
      visible.length > 1 &&
      document.documentElement.scrollHeight > window.innerHeight + 24 &&
      window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 8
    ) {
      current = visible[visible.length - 1];
    }
    setActiveSection(current.id);
  }

  window.addEventListener(
    "scroll",
    () => {
      if (spyTicking) return;
      spyTicking = true;
      requestAnimationFrame(updateActiveSection);
    },
    { passive: true }
  );

  navLinks.forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      if (link.classList.contains("is-disabled")) return;
      closeDrawer();
      navigateTo(link);
    });
  });

  /* ============================================================
     UTIL
     ============================================================ */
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

  function animateNumber(element, target, format, duration = 900) {
    if (REDUCED_MOTION) {
      element.textContent = format(target);
      return;
    }
    const start = performance.now();
    function frame(now) {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      element.textContent = format(target * eased);
      if (progress < 1) requestAnimationFrame(frame);
      else element.textContent = format(target);
    }
    requestAnimationFrame(frame);
  }

  /* ============================================================
     FILE HANDLING
     ============================================================ */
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
    setResultNavEnabled(false);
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
    setResultNavEnabled(false);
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

  /* ============================================================
     PREDIKSI
     ============================================================ */
  function renderScores(scores) {
    if (!Array.isArray(scores) || scores.length === 0) {
      scoresSection.hidden = true;
      return;
    }
    const sorted = [...scores].sort((a, b) => b.score - a.score);
    const maxAbs = Math.max(...sorted.map((s) => Math.abs(s.score)), 1e-9);
    scoresList.innerHTML = "";

    sorted.forEach((item, index) => {
      const li = document.createElement("li");
      li.className = "score-row";
      li.style.animationDelay = `${index * 55}ms`;

      const label = document.createElement("span");
      label.textContent = item.class_id;

      const bar = document.createElement("span");
      bar.className = "score-bar";
      const fill = document.createElement("span");
      fill.className = "score-fill";
      fill.style.width = "0%";
      fill.style.opacity = item.score < 0 ? "0.45" : "1";
      bar.appendChild(fill);

      const value = document.createElement("span");
      value.className = "score-value";
      value.textContent = Number(item.score).toFixed(2);

      li.append(label, bar, value);
      scoresList.appendChild(li);

      const width = Math.max(2, (Math.abs(item.score) / maxAbs) * 100);
      requestAnimationFrame(() => {
        fill.style.width = `${width}%`;
      });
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
      setResultNavEnabled(true);
      setStatus("Selesai.");
      resultSection.scrollIntoView({
        behavior: REDUCED_MOTION ? "auto" : "smooth",
        block: "start",
      });
      setActiveSection("result-section");
    } catch (error) {
      resultSection.hidden = true;
      setResultNavEnabled(false);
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

  /* ============================================================
     HEALTH & METRICS
     ============================================================ */
  async function checkHealth() {
    try {
      const response = await fetch("/api/health");
      const data = await response.json();
      if (!data.model_loaded) {
        console.warn("Model belum tersedia:", data.error || "jalankan training lalu mulai ulang server.");
      }
    } catch {
      console.warn("Server tidak terjangkau saat memeriksa status model.");
    }
  }

  function percent(value) {
    return `${(value * 100).toFixed(1)}%`;
  }

  async function loadMetrics() {
    const body = document.getElementById("metrics-body");
    const accuracyEl = document.getElementById("metrics-accuracy");
    const f1El = document.getElementById("metrics-f1");
    const samplesEl = document.getElementById("metrics-samples");
    try {
      const response = await fetch("/api/metrics");
      if (!response.ok) throw new Error("metrik belum tersedia");
      const data = await response.json();
      const test = data.test || {};

      animateNumber(accuracyEl, Number(test.accuracy ?? 0), (value) => percent(value));
      animateNumber(f1El, Number(test.macro_f1 ?? 0), (value) => percent(value));
      animateNumber(samplesEl, Number(test.n_samples ?? 0), (value) => String(Math.round(value)));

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

  /* ============================================================
     INIT
     ============================================================ */
  setResultNavEnabled(false);
  updateActiveSection();
  checkHealth();
  loadMetrics();
})();
