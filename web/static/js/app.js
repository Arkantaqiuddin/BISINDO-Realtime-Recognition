/* ─── WEB APPLICATION JS FOR BISINDO REAL-TIME ───────────────── */

document.addEventListener("DOMContentLoaded", () => {
    // ─── DOM ELEMENTS ─────────────────────────────────────────
    const webcamEl = document.getElementById("webcam");
    const canvasEl = document.getElementById("output-canvas");
    const ctx = canvasEl.getContext("2d");
    
    const loadingOverlay = document.getElementById("loading-overlay");
    const connStatus = document.getElementById("conn-status");
    const handCountBadge = document.getElementById("hand-count");
    
    // Controls
    const cameraSelect = document.getElementById("camera-select");
    const modelSelect = document.getElementById("model-select");
    const btnToggleCam = document.getElementById("btn-toggle-cam");
    const btnFlip = document.getElementById("btn-flip");
    const btnDrawLandmarks = document.getElementById("btn-draw-landmarks");
    
    // Prediction Displays
    const predLetterEl = document.getElementById("pred-letter");
    const predConfidenceEl = document.getElementById("pred-confidence");
    const confidenceBar = document.getElementById("confidence-bar");
    const candidatesList = document.getElementById("candidates-list");
    
    // Sentence Builder
    const sentenceBox = document.getElementById("sentence-box");
    const btnAddSpace = document.getElementById("btn-add-space");
    const btnBackspace = document.getElementById("btn-backspace");
    const btnClearSentence = document.getElementById("btn-clear-sentence");
    const btnSpeak = document.getElementById("btn-speak");
    
    // System Stats
    const statLatency = document.getElementById("stat-latency");
    const statWS = document.getElementById("stat-ws");
    const statFPS = document.getElementById("stat-fps");

    // ─── APP STATE ────────────────────────────────────────────
    let isCameraOn = false;
    let cameraInstance = null;
    let handsInstance = null;
    let isSocketConnected = false;
    let activeModel = "xgboost";
    let drawSkeleton = true;
    let isMirrored = true;
    
    // FPS & Latency tracking
    let fpsIntervalStart = performance.now();
    let fpsFrames = 0;
    let lastPredictSentTime = 0;
    let wsPingStart = 0;
    const PREDICT_THROTTLE_MS = 60; // Max ~16 predictions per second to avoid overload
    
    // Stable Letter Logic for Sentence Builder
    let stableLetter = "";
    let stableFrames = 0;
    const STABLE_FRAMES_THRESHOLD = 8; // Number of consecutive frames needed to commit a sign
    const STABLE_CONF_THRESHOLD = 0.82; // Minimum confidence to start matching a stable letter

    // ─── WEBSOCKET SETUP ──────────────────────────────────────
    const socket = io();

    socket.on("connect", () => {
        console.log("WebSocket connected!");
        isSocketConnected = true;
        updateConnectionStatus("connected", "Connected");
    });

    socket.on("disconnect", () => {
        console.log("WebSocket disconnected!");
        isSocketConnected = false;
        updateConnectionStatus("disconnected", "Disconnected");
        updatePredictionUI("?", 0, []);
    });

    socket.on("server_ready", (data) => {
        console.log("Server ready, features:", data);
        updateConnectionStatus("connected", "Ready");
    });

    socket.on("prediction", (data) => {
        const elapsedWS = Math.round(performance.now() - lastPredictSentTime);
        statWS.textContent = `${elapsedWS} ms`;

        if (data.error) {
            console.error("Prediction error from server:", data.error);
            return;
        }

        // Update Stats
        statLatency.textContent = `${data.inference_ms || 0} ms`;

        // Update Prediction Display
        const letter = data.letter || "?";
        const confidence = data.confidence || 0;
        const top5 = data.top5 || [];

        updatePredictionUI(letter, confidence, top5);

        // Process stable letter insertion
        processStableLetter(letter, confidence);
    });

    function updateConnectionStatus(state, text) {
        connStatus.className = `status-badge ${state}`;
        const label = connStatus.querySelector(".status-label");
        if (label) label.textContent = text;
    }

    // ─── ENUMERATE CAMERAS ────────────────────────────────────
    async function initCameraOptions() {
        try {
            await navigator.mediaDevices.getUserMedia({ video: true }); // Request initial permission
            const devices = await navigator.mediaDevices.enumerateDevices();
            const videoDevices = devices.filter(d => d.kind === "videoinput");
            
            cameraSelect.innerHTML = "";
            if (videoDevices.length === 0) {
                cameraSelect.innerHTML = '<option value="">Tidak ada kamera terdeteksi</option>';
                return;
            }

            videoDevices.forEach((device, index) => {
                const option = document.createElement("option");
                option.value = device.deviceId;
                option.text = device.label || `Kamera ${index + 1}`;
                cameraSelect.appendChild(option);
            });
        } catch (err) {
            console.error("Gagal mendeteksi kamera:", err);
            cameraSelect.innerHTML = '<option value="">Akses kamera ditolak</option>';
        }
    }

    // ─── MEDIAPIPE HANDS SETUP ────────────────────────────────
    function initMediaPipe() {
        loadingOverlay.style.display = "flex";
        
        handsInstance = new Hands({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
        });

        handsInstance.setOptions({
            maxNumHands: 2,
            modelComplexity: 1,
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5
        });

        handsInstance.onResults(onHandResults);
        console.log("MediaPipe Hands loaded!");
        loadingOverlay.style.display = "none";
    }

    // Canvas size mapping
    function adjustCanvasSize() {
        canvasEl.width = webcamEl.videoWidth || 640;
        canvasEl.height = webcamEl.videoHeight || 480;
    }

    // Process Hand Results
    function onHandResults(results) {
        adjustCanvasSize();
        
        // Clear and draw webcam frame on canvas
        ctx.save();
        ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
        
        if (isMirrored) {
            ctx.translate(canvasEl.width, 0);
            ctx.scale(-1, 1);
        }
        
        ctx.drawImage(results.image, 0, 0, canvasEl.width, canvasEl.height);

        // Drawing Hands Skeleton
        let handCount = 0;
        const handsToSend = [];

        if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
            handCount = results.multiHandLandmarks.length;

            for (let i = 0; i < handCount; i++) {
                const landmarks = results.multiHandLandmarks[i];
                const handedness = results.multiHandedness[i];
                
                // Draw skeleton if option is enabled
                if (drawSkeleton) {
                    drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {
                        color: "rgba(99, 102, 241, 0.75)",
                        lineWidth: 4
                    });
                    drawLandmarks(ctx, landmarks, {
                        color: "rgba(6, 182, 212, 0.9)",
                        lineWidth: 2,
                        radius: 5
                    });
                }

                // Map landmarks list [[x, y, z], ...]
                const lmsArray = landmarks.map(lm => [lm.x, lm.y, lm.z]);
                
                // Get correct labels (Left vs Right). MediaPipe labels relative to actual hand
                const label = handedness.label; // "Left" or "Right"
                handsToSend.push({
                    label: label,
                    landmarks: lmsArray
                });
            }
        }
        
        ctx.restore();

        // Update Hand count badge
        handCountBadge.textContent = `${handCount} Tangan Terdeteksi`;
        if (handCount > 0) {
            handCountBadge.className = "badge active";
        } else {
            handCountBadge.className = "badge";
            updatePredictionUI("?", 0, []);
            stableLetter = "";
            stableFrames = 0;
        }

        // Frame rate calculation
        fpsFrames++;
        const now = performance.now();
        if (now - fpsIntervalStart >= 1000) {
            const fps = Math.round((fpsFrames * 1000) / (now - fpsIntervalStart));
            statFPS.textContent = `${fps} FPS`;
            fpsFrames = 0;
            fpsIntervalStart = now;
        }

        // Stream landmarks to server via socket.io with throttling
        if (handsToSend.length > 0 && isSocketConnected) {
            if (now - lastPredictSentTime >= PREDICT_THROTTLE_MS) {
                lastPredictSentTime = now;
                socket.emit("predict", { hands: handsToSend, model: activeModel });
            }
        }
    }

    // ─── CAMERA LIFECYCLE ─────────────────────────────────────
    async function startCamera() {
        if (!handsInstance) {
            initMediaPipe();
        }

        const deviceId = cameraSelect.value;
        const constraints = {
            video: deviceId ? { deviceId: { exact: deviceId } } : true
        };

        try {
            const stream = await navigator.mediaDevices.getUserMedia(constraints);
            webcamEl.srcObject = stream;
            
            cameraInstance = new Camera(webcamEl, {
                onFrame: async () => {
                    if (isCameraOn) {
                        await handsInstance.send({ image: webcamEl });
                    }
                },
                width: 640,
                height: 480
            });

            await cameraInstance.start();
            isCameraOn = true;
            btnToggleCam.innerHTML = '<i class="fa-solid fa-stop"></i> Hentikan Kamera';
            btnToggleCam.className = "btn btn-danger";
            console.log("Camera started successfully");
        } catch (err) {
            console.error("Gagal menyalakan kamera:", err);
            alert("Tidak dapat mengakses kamera. Pastikan izin kamera telah diberikan.");
        }
    }

    function stopCamera() {
        if (cameraInstance) {
            cameraInstance.stop();
            cameraInstance = null;
        }
        if (webcamEl.srcObject) {
            webcamEl.srcObject.getTracks().forEach(track => track.stop());
            webcamEl.srcObject = null;
        }
        
        isCameraOn = false;
        btnToggleCam.innerHTML = '<i class="fa-solid fa-play"></i> Mulai Kamera';
        btnToggleCam.className = "btn btn-primary";
        handCountBadge.textContent = "0 Tangan Terdeteksi";
        handCountBadge.className = "badge";
        
        // Clear canvas
        ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
        
        updatePredictionUI("?", 0, []);
        console.log("Camera stopped");
    }

    btnToggleCam.addEventListener("click", () => {
        if (isCameraOn) {
            stopCamera();
        } else {
            startCamera();
        }
    });

    btnFlip.addEventListener("click", () => {
        isMirrored = !isMirrored;
        if (isMirrored) {
            webcamEl.className = "";
            btnFlip.classList.remove("active");
        } else {
            webcamEl.className = "no-mirror";
            btnFlip.classList.add("active");
        }
    });

    btnDrawLandmarks.addEventListener("click", () => {
        drawSkeleton = !drawSkeleton;
        if (drawSkeleton) {
            btnDrawLandmarks.classList.add("active");
        } else {
            btnDrawLandmarks.classList.remove("active");
        }
    });

    cameraSelect.addEventListener("change", () => {
        if (isCameraOn) {
            stopCamera();
            startCamera();
        }
    });

    modelSelect.addEventListener("change", () => {
        activeModel = modelSelect.value;
        console.log(`Active model changed to: ${activeModel}`);
    });

    // ─── UPDATE PREDICTION UI ──────────────────────────────────
    function updatePredictionUI(letter, confidence, top5) {
        // Main letter
        if (letter !== predLetterEl.textContent) {
            predLetterEl.textContent = letter;
            
            // Visual pulse when letter changes (except for "?" )
            if (letter !== "?") {
                predLetterEl.style.animation = "none";
                void predLetterEl.offsetWidth; // Trigger reflow
                predLetterEl.style.animation = "pop 0.2s cubic-bezier(0.175, 0.885, 0.32, 1.275)";
            }
        }

        // Confidence display
        const pct = (confidence * 100).toFixed(2);
        predConfidenceEl.textContent = `${pct}%`;
        confidenceBar.style.width = `${pct}%`;

        // Style the bar by confidence
        if (confidence > 0.8) {
            confidenceBar.style.background = "linear-gradient(90deg, var(--color-primary), var(--color-success))";
        } else if (confidence > 0.5) {
            confidenceBar.style.background = "linear-gradient(90deg, var(--color-primary), var(--color-accent))";
        } else {
            confidenceBar.style.background = "linear-gradient(90deg, var(--color-primary), var(--color-danger))";
        }

        // Candidates List
        candidatesList.innerHTML = "";
        if (top5.length === 0) {
            candidatesList.innerHTML = '<div class="candidate-row empty">Belum ada input tangan</div>';
            return;
        }

        top5.forEach(cand => {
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

    // ─── SENTENCE BUILDER LOGIC ──────────────────────────────
    function processStableLetter(letter, confidence) {
        if (letter === "?" || confidence < STABLE_CONF_THRESHOLD) {
            stableLetter = "";
            stableFrames = 0;
            return;
        }

        if (letter === stableLetter) {
            stableFrames++;
            if (stableFrames === STABLE_FRAMES_THRESHOLD) {
                appendLetter(letter);
                triggerFlashAnimation();
                stableFrames = 0; // Reset after appending
            }
        } else {
            stableLetter = letter;
            stableFrames = 1;
        }
    }

    function appendLetter(letter) {
        // Remove active placeholder style
        sentenceBox.removeAttribute("placeholder");
        
        // Append
        sentenceBox.textContent += letter;
        sentenceBox.scrollTop = sentenceBox.scrollHeight;
    }

    function triggerFlashAnimation() {
        predLetterEl.style.color = "var(--color-success)";
        predLetterEl.style.textShadow = "0 0 15px var(--color-success)";
        setTimeout(() => {
            predLetterEl.style.color = "var(--color-accent)";
            predLetterEl.style.textShadow = "0 0 10px rgba(6, 182, 212, 0.4)";
        }, 300);
    }

    btnAddSpace.addEventListener("click", () => {
        sentenceBox.textContent += " ";
        sentenceBox.scrollTop = sentenceBox.scrollHeight;
    });

    btnBackspace.addEventListener("click", () => {
        const text = sentenceBox.textContent;
        if (text.length > 0) {
            sentenceBox.textContent = text.slice(0, -1);
        }
    });

    btnClearSentence.addEventListener("click", () => {
        sentenceBox.textContent = "";
    });

    // Text to Speech
    btnSpeak.addEventListener("click", () => {
        const text = sentenceBox.textContent.trim();
        if (!text) return;
        
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = "id-ID"; // Indonesian Voice
        window.speechSynthesis.speak(utterance);
    });

    // ─── APP STARTUP ──────────────────────────────────────────
    initCameraOptions();
});
