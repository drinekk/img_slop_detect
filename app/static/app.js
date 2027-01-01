(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const placeholder = document.getElementById("dropzone-placeholder");
  const previewWrap = document.getElementById("preview-wrap");
  const previewImg = document.getElementById("preview-img");
  const clearBtn = document.getElementById("clear-btn");
  const analyzeBtn = document.getElementById("analyze-btn");
  const btnLabel = analyzeBtn.querySelector(".btn-label");
  const spinner = analyzeBtn.querySelector(".spinner");
  const fileMeta = document.getElementById("file-meta");
  const errorBox = document.getElementById("error-box");

  const resultEmpty = document.getElementById("result-empty");
  const resultContent = document.getElementById("result-content");
  const verdictBadge = document.getElementById("verdict-badge");
  const verdictConfidence = document.getElementById("verdict-confidence");
  const probRealBar = document.getElementById("prob-real-bar");
  const probAiBar = document.getElementById("prob-ai-bar");
  const probRealText = document.getElementById("prob-real-text");
  const probAiText = document.getElementById("prob-ai-text");
  const metaLevel = document.getElementById("meta-level");
  const metaTime = document.getElementById("meta-time");
  const metaSize = document.getElementById("meta-size");
  const metaFilename = document.getElementById("meta-filename");

  let selectedFile = null;
  let objectUrl = null;

  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} Б`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} МБ`;
  }

  function setFile(file) {
    if (!file) return;
    clearError();

    if (!file.type || !file.type.startsWith("image/")) {
      showError("Пожалуйста, выберите файл изображения (PNG, JPG, WEBP, BMP).");
      return;
    }

    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
    }

    selectedFile = file;
    objectUrl = URL.createObjectURL(file);
    previewImg.src = objectUrl;
    placeholder.classList.add("hidden");
    previewWrap.classList.remove("hidden");
    analyzeBtn.disabled = false;
    const metaText = `${file.name || "изображение"} · ${formatBytes(file.size)}`;
    fileMeta.textContent = metaText;
    fileMeta.title = file.name || "";
  }

  function resetFile() {
    selectedFile = null;
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    fileInput.value = "";
    previewImg.src = "";
    previewWrap.classList.add("hidden");
    placeholder.classList.remove("hidden");
    analyzeBtn.disabled = true;
    fileMeta.textContent = "";
    fileMeta.title = "";
    clearError();
  }

  function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading || !selectedFile;
    spinner.classList.toggle("hidden", !isLoading);
    btnLabel.textContent = isLoading ? "Анализирую..." : "Проверить изображение";
  }

  function renderResult(data) {
    resultEmpty.classList.add("hidden");
    resultContent.classList.remove("hidden");

    const isAi = data.verdict === "ai";
    verdictBadge.textContent = data.verdict_label || (isAi ? "ИИ / графика" : "Настоящее фото");
    verdictBadge.className = `verdict-badge ${isAi ? "verdict-ai" : "verdict-real"}`;

    const confPct = (data.confidence * 100).toFixed(1);
    verdictConfidence.textContent = `Уверенность модели: ${confPct}%`;

    const realPct = (data.real_probability * 100).toFixed(1);
    const aiPct = (data.ai_probability * 100).toFixed(1);
    probRealBar.style.width = `${realPct}%`;
    probAiBar.style.width = `${aiPct}%`;
    probRealText.textContent = `${realPct}%`;
    probAiText.textContent = `${aiPct}%`;

    let level = "Низкая";
    if (data.confidence >= 0.9) level = "Высокая";
    else if (data.confidence >= 0.7) level = "Средняя";
    metaLevel.textContent = level;

    const ms = Number(data.inference_ms);
    metaTime.textContent = ms >= 1000 ? `${(ms / 1000).toFixed(1)} сек` : `${ms.toFixed(0)} мс`;
    metaSize.textContent = Array.isArray(data.image_size)
      ? `${data.image_size[0]} × ${data.image_size[1]}`
      : "—";
    metaFilename.textContent = data.filename || "—";
    metaFilename.title = data.filename || "";
  }

  dropzone.addEventListener("click", (event) => {
    if (event.target === clearBtn) return;
    fileInput.click();
  });

  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setFile(fileInput.files[0]);
    }
  });

  clearBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    resetFile();
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) setFile(file);
  });

  document.addEventListener("paste", (event) => {
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          setFile(file);
          break;
        }
      }
    }
  });

  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    clearError();
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        showError(payload.detail || `Ошибка сервера (${response.status}).`);
        return;
      }

      renderResult(payload);
    } catch (err) {
      showError(`Не удалось связаться с сервером: ${err.message}`);
    } finally {
      setLoading(false);
    }
  });
})();
