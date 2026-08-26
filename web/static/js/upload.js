/* ─── UPLOAD PAGE JS FOR BISINDO IMAGE RECOGNITION ─────────── */

document.addEventListener("DOMContentLoaded", () => {
    // ─── DOM ELEMENTS ─────────────────────────────────────────
    const uploadZone = document.getElementById("upload-zone");
    const fileInput = document.getElementById("file-input");
    const previewContainer = document.getElementById("preview-container");
    const previewImage = document.getElementById("preview-image");
    const fileInfoEl = document.getElementById("file-info");
    const btnRemoveImage = document.getElementById("btn-remove-image");
    const uploadStatusBadge = document.getElementById("upload-status");

    const modelSelect = document.getElementById("upload-model-select");
    const btnAnalyze = document.getElementById("btn-analyze");
    const btnReset = document.getElementById("btn-reset");

    const analyzeLoading = document.getElementById("analyze-loading");
    const predLetterEl = document.getElementById("pred-letter");
    const predConfidenceEl = document.getElementById("pred-confidence");
    const confidenceBar = document.getElementById("confidence-bar");
    const candidatesList = document.getElementById("candidates-list");

    const annotatedCard = document.getElementById("annotated-card");
    const annotatedImage = document.getElementById("annotated-image");
    const metaHands = document.getElementById("meta-hands");
    const metaModel = document.getElementById("meta-model");
    const metaTime = document.getElementById("meta-time");

    const resultMessage = document.getElementById("result-message");

    // ─── STATE ─────────────────────────────────────────────────
    let selectedFile = null;
    let isAnalyzing = false;

    // ─── DRAG & DROP ──────────────────────────────────────────
    uploadZone.addEventListener("click", () => {
        if (!isAnalyzing) fileInput.click();
    });

    uploadZone.addEventListener("dragenter", (e) => {
        e.preventDefault();
        e.stopPropagation();
        uploadZone.classList.add("drag-over");
    });

    uploadZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        e.stopPropagation();
        uploadZone.classList.add("drag-over");
    });

    uploadZone.addEventListener("dragleave", (e) => {
        e.preventDefault();
        e.stopPropagation();
        uploadZone.classList.remove("drag-over");
    });

    uploadZone.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
        uploadZone.classList.remove("drag-over");

        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) {
            handleFile(fileInput.files[0]);
        }
    });

    // ─── FILE HANDLING ─────────────────────────────────────────
    function handleFile(file) {
        // Validate type
        const validTypes = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
        if (!validTypes.includes(file.type)) {
            showMessage("error", "Format file tidak didukung. Gunakan JPG, PNG, WebP, atau BMP.");
            return;
        }

        // Validate size (10 MB max)
        if (file.size > 10 * 1024 * 1024) {
            showMessage("error", "Ukuran file melebihi batas 10 MB.");
            return;
        }

        selectedFile = file;
        hideMessage();

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewContainer.style.display = "block";
            uploadZone.style.display = "none";

            // File info
            const sizeKB = (file.size / 1024).toFixed(1);
            const sizeMB = (file.size / 1024 / 1024).toFixed(2);
            const sizeStr = file.size > 1024 * 1024 ? `${sizeMB} MB` : `${sizeKB} KB`;
            fileInfoEl.innerHTML = `
                <span><i class="fa-solid fa-file-image"></i> ${file.name}</span>
                <span><i class="fa-solid fa-weight-hanging"></i> ${sizeStr}</span>
            `;

            // Update status
            uploadStatusBadge.textContent = "Gambar siap";
            uploadStatusBadge.className = "badge active";
        };
        reader.readAsDataURL(file);

        // Enable analyze button
        btnAnalyze.disabled = false;
    }

    function removeImage() {
        selectedFile = null;
        fileInput.value = "";
        previewContainer.style.display = "none";
        uploadZone.style.display = "flex";
        previewImage.src = "";
        fileInfoEl.innerHTML = "";
        btnAnalyze.disabled = true;
        uploadStatusBadge.textContent = "Belum ada gambar";
        uploadStatusBadge.className = "badge";
    }

    btnRemoveImage.addEventListener("click", removeImage);

    // ─── ANALYZE IMAGE ────────────────────────────────────────
    btnAnalyze.addEventListener("click", async () => {
        if (!selectedFile || isAnalyzing) return;

        isAnalyzing = true;
        btnAnalyze.disabled = true;
        btnAnalyze.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Menganalisis...';
        analyzeLoading.style.display = "flex";
        hideMessage();

        // Reset previous results
        resetResults();

        try {
            const formData = new FormData();
            formData.append("image", selectedFile);
            formData.append("model", modelSelect.value);

            const response = await fetch("/predict-image", {
                method: "POST",
                body: formData
            });

            const data = await response.json();

            if (response.status >= 400) {
                showMessage("error", data.error || "Terjadi kesalahan saat memproses gambar.");
                return;
            }

            if (data.error && data.n_hands === 0) {
                // No hands detected but image was returned
                showMessage("warning", data.error);
                if (data.image) {
                    annotatedImage.src = `data:image/jpeg;base64,${data.image}`;
                    annotatedCard.style.display = "flex";
                    metaHands.innerHTML = '<i class="fa-solid fa-hand"></i> 0 tangan';
                }
                return;
            }

            if (data.error) {
                showMessage("error", data.error);
                return;
            }

            // ── Success: render results ──
            renderResults(data);

        } catch (err) {
            console.error("Fetch error:", err);
            showMessage("error", "Gagal menghubungi server. Pastikan server berjalan.");
        } finally {
            isAnalyzing = false;
            btnAnalyze.disabled = false;
            btnAnalyze.innerHTML = '<i class="fa-solid fa-magnifying-glass-chart"></i> Analisis Gambar';
            analyzeLoading.style.display = "none";
        }
    });

    // ─── RENDER RESULTS ───────────────────────────────────────
    function renderResults(data) {
        // Prediction letter with animation
        predLetterEl.textContent = data.letter || "?";
        predLetterEl.style.animation = "none";
        void predLetterEl.offsetWidth;
        predLetterEl.style.animation = "pop 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275)";

        // Confidence
        const pct = (data.confidence * 100).toFixed(2);
        predConfidenceEl.textContent = `${pct}%`;
        confidenceBar.style.width = `${pct}%`;

        if (data.confidence > 0.8) {
            confidenceBar.style.background = "linear-gradient(90deg, var(--color-primary), var(--color-success))";
        } else if (data.confidence > 0.5) {
            confidenceBar.style.background = "linear-gradient(90deg, var(--color-primary), var(--color-accent))";
        } else {
            confidenceBar.style.background = "linear-gradient(90deg, var(--color-primary), var(--color-danger))";
        }

        // Annotated image
        if (data.image) {
            annotatedImage.src = `data:image/jpeg;base64,${data.image}`;
            annotatedCard.style.display = "flex";
        }

        // Meta info
        metaHands.innerHTML = `<i class="fa-solid fa-hand"></i> ${data.n_hands} tangan`;
        const modelNames = { xgboost: "XGBoost", random_forest: "Random Forest" };
        metaModel.innerHTML = `<i class="fa-solid fa-brain"></i> ${modelNames[data.model_used] || data.model_used}`;
        metaTime.innerHTML = `<i class="fa-solid fa-clock"></i> ${data.inference_ms} ms`;

        // Top 5 candidates
        candidatesList.innerHTML = "";
        if (data.top5 && data.top5.length > 0) {
            data.top5.forEach(cand => {
                const candPct = (cand.confidence * 100).toFixed(2);
                const row = document.createElement("div");
                row.className = "candidate-row";
                row.innerHTML = `
                    <div class="candidate-label">${cand.letter}</div>
                    <div class="candidate-bar-wrapper">
                        <div class="candidate-bar" style="width: ${candPct}%"></div>
                    </div>
                    <div class="candidate-value">${candPct}%</div>
                `;
                candidatesList.appendChild(row);
            });
        }

        showMessage("success", `Prediksi berhasil! Huruf <strong>${data.letter}</strong> dengan confidence ${pct}%.`);
    }

    function resetResults() {
        predLetterEl.textContent = "?";
        predConfidenceEl.textContent = "0.00%";
        confidenceBar.style.width = "0%";
        annotatedCard.style.display = "none";
        annotatedImage.src = "";
        candidatesList.innerHTML = '<div class="candidate-row empty">Upload gambar untuk melihat prediksi</div>';
        metaHands.innerHTML = '<i class="fa-solid fa-hand"></i> 0 tangan';
        metaModel.innerHTML = '<i class="fa-solid fa-brain"></i> —';
        metaTime.innerHTML = '<i class="fa-solid fa-clock"></i> 0 ms';
    }

    // ─── RESET BUTTON ─────────────────────────────────────────
    btnReset.addEventListener("click", () => {
        removeImage();
        resetResults();
        hideMessage();
    });

    // ─── MESSAGE DISPLAY ──────────────────────────────────────
    function showMessage(type, text) {
        resultMessage.style.display = "flex";
        resultMessage.className = `result-message ${type}`;
        const icons = {
            success: "fa-circle-check",
            error: "fa-circle-xmark",
            warning: "fa-triangle-exclamation",
            info: "fa-circle-info"
        };
        resultMessage.innerHTML = `
            <i class="fa-solid ${icons[type] || icons.info}"></i>
            <span>${text}</span>
        `;
    }

    function hideMessage() {
        resultMessage.style.display = "none";
    }
});
