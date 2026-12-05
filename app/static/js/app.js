/**
 * AquaGuard AI - Frontend Controller (Phase 5)
 * Handles model selection, image & video uploads/previews, threshold controls,
 * REST API interactions, accessibility/error states, and local prediction history.
 */

document.addEventListener('DOMContentLoaded', () => {
    const HISTORY_STORAGE_KEY = 'aquaguard_prediction_history_v1';
    const MAX_HISTORY_ITEMS = 50;
    const ALLOWED_IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'];
    const ALLOWED_VIDEO_EXTS = ['.mp4', '.avi', '.mov', '.mkv'];
    const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
    const MAX_VIDEO_BYTES = 50 * 1024 * 1024;

    const FALLBACK_MODELS = {
        baseline: {
            key: 'baseline',
            label: 'Original Baseline (YOLOv8n, 10 Epochs)',
            model_name: 'YOLOv8n',
            training_epochs: 10,
            precision: 0.8344,
            recall: 0.6765,
            map50: 0.7941,
            map50_95: 0.5490,
            metrics_type: 'Baseline Evaluation (10 Epochs)',
            is_default: true,
            available: true,
            relative_path: 'artifacts/training/baseline-10ep/weights/best.pt',
            notes: 'Verified production default baseline checkpoint.',
        },
        experiment_b: {
            key: 'experiment_b',
            label: 'Experiment B (YOLOv8n, 17/30 Epochs)',
            model_name: 'YOLOv8n (Experiment B)',
            training_epochs: 17,
            precision: 0.8595,
            recall: 0.6979,
            map50: 0.8191,
            map50_95: 0.5543,
            metrics_type: 'Experiment B Validation (Stopped at Epoch 17/30)',
            is_default: false,
            available: true,
            relative_path: 'artifacts/training/experiments/experiment-B-30ep/weights/best.pt',
            notes: 'Stopped early at epoch 17; higher recall on small items, more FPs at conf=0.25 (try conf 0.45-0.49).',
        },
    };

    // -------------------------------------------------------------------------
    // State Management
    // -------------------------------------------------------------------------
    const state = {
        imageFile: null,
        selectedImageSampleId: null,
        selectedImageSampleName: null,
        imagePreviewObjectUrl: null,
        videoFile: null,
        selectedVideoSampleId: null,
        selectedVideoSampleName: null,
        samples: [],
        availableModels: { ...FALLBACK_MODELS },
        selectedModelKey: 'baseline',
        activeDevice: 'CPU',
        latestPrediction: null,
        history: [],
    };

    // -------------------------------------------------------------------------
    // DOM Elements
    // -------------------------------------------------------------------------
    const statusDot = document.getElementById('system-status-dot');
    const statusText = document.getElementById('system-status-text');
    const headerModelBadge = document.getElementById('header-model-badge');

    const navTabs = document.querySelectorAll('.nav-tab');
    const tabPanes = document.querySelectorAll('.tab-pane');

    // Image Tab
    const imageDropzone = document.getElementById('image-dropzone');
    const imageFileInput = document.getElementById('image-file-input');
    const imageFileInfo = document.getElementById('image-file-info');
    const imageFileName = document.getElementById('image-file-name');
    const imageClearBtn = document.getElementById('image-clear-btn');
    const imageSourcePreviewBox = document.getElementById('image-source-preview-box');
    const imageSourcePreview = document.getElementById('image-source-preview');
    const imagePreviewLabel = document.getElementById('image-preview-label');
    const imageInputError = document.getElementById('image-input-error');
    const imageSampleChips = document.getElementById('image-sample-chips');
    const imageModelSelect = document.getElementById('image-model-select');
    const imageModelSummary = document.getElementById('image-model-summary');
    const imageConfSlider = document.getElementById('image-conf-slider');
    const imageConfVal = document.getElementById('image-conf-val');
    const imageIouSlider = document.getElementById('image-iou-slider');
    const imageIouVal = document.getElementById('image-iou-val');
    const enableSegmentationCheckbox = document.getElementById('enable-segmentation-checkbox');
    const btnRunImage = document.getElementById('btn-run-image');
    const imageSpinner = document.getElementById('image-spinner');
    const imagePlaceholder = document.getElementById('image-placeholder');
    const imageOutputContainer = document.getElementById('image-output-container');
    const imageAlertBanner = document.getElementById('image-alert-banner');
    const statDetectionCount = document.getElementById('stat-detection-count');
    const statInferenceTime = document.getElementById('stat-inference-time');
    const statImageDims = document.getElementById('stat-image-dims');
    const statImageFormat = document.getElementById('stat-image-format');
    const statImageModel = document.getElementById('stat-image-model');
    const statImageThresholds = document.getElementById('stat-image-thresholds');
    const annotatedImageDisplay = document.getElementById('annotated-image-display');
    const detectionsTableBody = document.getElementById('detections-table-body');

    // Segmentation Tab
    const segmentationPlaceholder = document.getElementById('segmentation-placeholder');
    const segmentationResultsContainer = document.getElementById('segmentation-results-container');
    const segmentationCardsGrid = document.getElementById('segmentation-cards-grid');

    // Video Tab
    const videoDropzone = document.getElementById('video-dropzone');
    const videoFileInput = document.getElementById('video-file-input');
    const videoFileInfo = document.getElementById('video-file-info');
    const videoFileName = document.getElementById('video-file-name');
    const videoClearBtn = document.getElementById('video-clear-btn');
    const videoInputError = document.getElementById('video-input-error');
    const videoSampleChips = document.getElementById('video-sample-chips');
    const videoModelSelect = document.getElementById('video-model-select');
    const videoModelSummary = document.getElementById('video-model-summary');
    const videoConfSlider = document.getElementById('video-conf-slider');
    const videoConfVal = document.getElementById('video-conf-val');
    const videoIouSlider = document.getElementById('video-iou-slider');
    const videoIouVal = document.getElementById('video-iou-val');
    const btnRunVideo = document.getElementById('btn-run-video');
    const videoSpinner = document.getElementById('video-spinner');
    const videoProcessingStatus = document.getElementById('video-processing-status');
    const videoPlaceholder = document.getElementById('video-placeholder');
    const videoOutputContainer = document.getElementById('video-output-container');
    const videoAlertBanner = document.getElementById('video-alert-banner');
    const statVideoFrames = document.getElementById('stat-video-frames');
    const statVideoDetections = document.getElementById('stat-video-detections');
    const statVideoFps = document.getElementById('stat-video-fps');
    const statVideoLatency = document.getElementById('stat-video-latency');
    const statVideoModel = document.getElementById('stat-video-model');
    const statVideoThresholds = document.getElementById('stat-video-thresholds');
    const annotatedVideoPlayer = document.getElementById('annotated-video-player');

    // History Tab
    const historyCountBadge = document.getElementById('history-count-badge');
    const historyPlaceholder = document.getElementById('history-placeholder');
    const historyTableContainer = document.getElementById('history-table-container');
    const historyTableBody = document.getElementById('history-table-body');
    const btnClearHistory = document.getElementById('btn-clear-history');

    // Metrics Tab
    const metricsTitle = document.getElementById('metrics-title');
    const metricsSubtitle = document.getElementById('metrics-subtitle');
    const metricsStatusBadge = document.getElementById('metrics-status-badge');
    const metricPrecision = document.getElementById('metric-precision');
    const metricRecall = document.getElementById('metric-recall');
    const metricMap50 = document.getElementById('metric-map50');
    const metricMap5095 = document.getElementById('metric-map5095');
    const metricsEpochs = document.getElementById('metrics-epochs');
    const metricsDevice = document.getElementById('metrics-device');
    const metricsCheckpointPath = document.getElementById('metrics-checkpoint-path');
    const metricsNotes = document.getElementById('metrics-notes');

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------
    function escapeHtml(str) {
        return String(str ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    function getExt(filename) {
        const idx = filename.lastIndexOf('.');
        return idx >= 0 ? filename.slice(idx).toLowerCase() : '';
    }

    function showBanner(el, type, message) {
        if (!el) return;
        el.className = `alert-banner ${type}`;
        el.textContent = message;
        el.classList.remove('hidden');
        el.style.display = 'block';
    }

    function hideBanner(el) {
        if (!el) return;
        el.classList.add('hidden');
        el.style.display = 'none';
        el.textContent = '';
    }

    function formatModelLabel(key) {
        const entry = state.availableModels[key];
        if (entry && entry.label) return entry.label;
        if (key === 'experiment_b') return 'Experiment B (YOLOv8n, 17/30 Epochs)';
        return 'Original Baseline (YOLOv8n, 10 Epochs)';
    }

    function shortModelName(key) {
        if (key === 'experiment_b') return 'Experiment B (Ep 17)';
        if (key === 'baseline') return 'Original Baseline (Ep 10)';
        return formatModelLabel(key);
    }

    // -------------------------------------------------------------------------
    // Tab Navigation
    // -------------------------------------------------------------------------
    navTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            navTabs.forEach(t => {
                t.classList.remove('active');
                t.setAttribute('aria-selected', 'false');
            });
            tabPanes.forEach(p => p.classList.remove('active'));

            tab.classList.add('active');
            tab.setAttribute('aria-selected', 'true');
            const targetPane = document.getElementById(tab.dataset.tab);
            if (targetPane) targetPane.classList.add('active');
        });
    });

    // -------------------------------------------------------------------------
    // Sliders Real-time Binding
    // -------------------------------------------------------------------------
    imageConfSlider.addEventListener('input', (e) => {
        imageConfVal.textContent = parseFloat(e.target.value).toFixed(2);
    });
    imageIouSlider.addEventListener('input', (e) => {
        imageIouVal.textContent = parseFloat(e.target.value).toFixed(2);
    });
    videoConfSlider.addEventListener('input', (e) => {
        videoConfVal.textContent = parseFloat(e.target.value).toFixed(2);
    });
    videoIouSlider.addEventListener('input', (e) => {
        videoIouVal.textContent = parseFloat(e.target.value).toFixed(2);
    });

    // -------------------------------------------------------------------------
    // Model Selection & Synchronization
    // -------------------------------------------------------------------------
    function renderModelSummaryCard(cardEl, key) {
        if (!cardEl) return;
        const meta = state.availableModels[key] || FALLBACK_MODELS.baseline;
        const isExpB = key === 'experiment_b';
        cardEl.classList.toggle('exp-warning', isExpB);
        const pPct = meta.precision != null ? `${(meta.precision * 100).toFixed(2)}%` : 'N/A';
        const rPct = meta.recall != null ? `${(meta.recall * 100).toFixed(2)}%` : 'N/A';
        const mapPct = meta.map50 != null ? `${(meta.map50 * 100).toFixed(2)}%` : 'N/A';
        cardEl.innerHTML = `
            <span class="model-summary-path">Checkpoint: <code>${escapeHtml(meta.relative_path)}</code></span>
            <span class="model-summary-note">${escapeHtml(meta.notes)} (P: ${pPct} | R: ${rPct} | mAP@0.5: ${mapPct})</span>
        `;
    }

    function updateMetricsTabFromInfo(info) {
        if (!info) return;
        const key = info.active_model_key || state.selectedModelKey;
        const isBaseline = key === 'baseline';

        if (metricsTitle) {
            metricsTitle.textContent = isBaseline
                ? 'Verified Baseline Model Evaluation'
                : 'Experiment B Model Validation Profile';
        }
        if (metricsSubtitle) {
            metricsSubtitle.textContent = isBaseline
                ? 'Trained YOLOv8-nano baseline metrics across 341 validation images and 374 object instances.'
                : 'Experiment B (stopped after Epoch 17/30) validation profile across 341 validation images (threshold calibration recommended).';
        }
        if (metricsStatusBadge) {
            metricsStatusBadge.textContent = isBaseline ? 'Status: Baseline Default' : 'Status: Experiment B (Eval Only)';
        }
        if (metricPrecision && info.precision != null) {
            metricPrecision.textContent = `${(info.precision * 100).toFixed(2)}%`;
        }
        if (metricRecall && info.recall != null) {
            metricRecall.textContent = `${(info.recall * 100).toFixed(2)}%`;
        }
        if (metricMap50 && info.map50 != null) {
            metricMap50.textContent = `${(info.map50 * 100).toFixed(2)}%`;
        }
        if (metricMap5095 && info.map50_95 != null) {
            metricMap5095.textContent = `${(info.map50_95 * 100).toFixed(2)}%`;
        }
        if (metricsEpochs && info.training_epochs != null) {
            metricsEpochs.textContent = isBaseline
                ? `${info.training_epochs} Epochs (CPU)`
                : `${info.training_epochs} / 30 Epochs (Stopped Early)`;
        }
        if (metricsDevice && info.device) {
            metricsDevice.textContent = info.device;
        }
        if (metricsCheckpointPath) {
            const localMeta = state.availableModels[key];
            metricsCheckpointPath.textContent = (localMeta && localMeta.relative_path) || info.model_path || '';
        }
        if (metricsNotes) {
            metricsNotes.textContent = info.notes || (isBaseline
                ? 'Verified production default baseline checkpoint.'
                : 'Higher small-object recall; evaluate at conf 0.45-0.49 to curb FPs.');
        }
    }

    async function selectModel(modelKey, fetchFromApi = true) {
        state.selectedModelKey = modelKey;
        if (imageModelSelect && imageModelSelect.value !== modelKey) {
            imageModelSelect.value = modelKey;
        }
        if (videoModelSelect && videoModelSelect.value !== modelKey) {
            videoModelSelect.value = modelKey;
        }
        renderModelSummaryCard(imageModelSummary, modelKey);
        renderModelSummaryCard(videoModelSummary, modelKey);

        if (headerModelBadge) {
            headerModelBadge.textContent = `${shortModelName(modelKey)} • ${state.activeDevice}`;
        }

        if (fetchFromApi) {
            try {
                const res = await fetch(`/api/v1/model-info?model_key=${encodeURIComponent(modelKey)}`);
                if (res.ok) {
                    const info = await res.json();
                    updateMetricsTabFromInfo(info);
                    return;
                }
            } catch (err) {
                console.warn('Could not refresh model-info:', err);
            }
        }
        const local = state.availableModels[modelKey];
        if (local) {
            updateMetricsTabFromInfo({
                ...local,
                active_model_key: modelKey,
                device: state.activeDevice,
            });
        }
    }

    if (imageModelSelect) {
        imageModelSelect.addEventListener('change', (e) => selectModel(e.target.value, true));
    }
    if (videoModelSelect) {
        videoModelSelect.addEventListener('change', (e) => selectModel(e.target.value, true));
    }

    // -------------------------------------------------------------------------
    // System Health & Model Info Initialization
    // -------------------------------------------------------------------------
    async function initSystem() {
        try {
            const [healthRes, infoRes] = await Promise.all([
                fetch('/api/v1/health'),
                fetch('/api/v1/model-info'),
            ]);

            if (healthRes.ok) {
                const healthData = await healthRes.json();
                state.activeDevice = healthData.device || 'CPU';
                if (healthData.model_loaded) {
                    statusDot.className = 'status-dot active';
                    statusText.textContent = `Model Online (${state.activeDevice})`;
                } else {
                    statusDot.className = 'status-dot error';
                    statusText.textContent = 'Model Degraded / Missing';
                }

                if (typeof healthData.default_confidence === 'number') {
                    const confStr = healthData.default_confidence.toFixed(2);
                    imageConfSlider.value = confStr;
                    imageConfVal.textContent = confStr;
                    videoConfSlider.value = confStr;
                    videoConfVal.textContent = confStr;
                }
                if (typeof healthData.default_iou === 'number') {
                    const iouStr = healthData.default_iou.toFixed(2);
                    imageIouSlider.value = iouStr;
                    imageIouVal.textContent = iouStr;
                    videoIouSlider.value = iouStr;
                    videoIouVal.textContent = iouStr;
                }
            } else {
                statusDot.className = 'status-dot error';
                statusText.textContent = 'API Unavailable';
            }

            if (infoRes.ok) {
                const infoData = await infoRes.json();
                if (Array.isArray(infoData.available_models) && infoData.available_models.length > 0) {
                    const map = {};
                    infoData.available_models.forEach(item => {
                        map[item.key] = item;
                    });
                    state.availableModels = map;
                    populateModelSelects(infoData.available_models, infoData.active_model_key || 'baseline');
                }
                await selectModel(infoData.active_model_key || 'baseline', false);
                updateMetricsTabFromInfo(infoData);
            } else {
                await selectModel('baseline', false);
            }
        } catch (err) {
            statusDot.className = 'status-dot error';
            statusText.textContent = 'Offline';
            await selectModel('baseline', false);
        }

        loadHistory();
        loadSamples();
    }

    function populateModelSelects(models, activeKey) {
        [imageModelSelect, videoModelSelect].forEach(sel => {
            if (!sel) return;
            sel.innerHTML = '';
            models.forEach(m => {
                const opt = document.createElement('option');
                opt.value = m.key;
                const defaultTag = m.is_default ? ' — Default' : '';
                const availTag = m.available === false ? ' [Unavailable]' : '';
                opt.textContent = `${m.label}${defaultTag}${availTag}`;
                if (m.available === false) opt.disabled = true;
                if (m.key === activeKey) opt.selected = true;
                sel.appendChild(opt);
            });
        });
    }

    async function loadSamples() {
        try {
            const res = await fetch('/api/v1/samples');
            if (!res.ok) return;
            const data = await res.json();
            state.samples = data.samples || [];

            const imageSamples = state.samples.filter(s => s.type === 'image');
            if (imageSamples.length > 0) {
                imageSampleChips.innerHTML = '';
                imageSamples.forEach((sample, idx) => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.className = 'chip';
                    btn.textContent = sample.name || `Sample ${idx + 1}`;
                    btn.title = sample.description;
                    btn.dataset.sampleId = sample.id;
                    btn.addEventListener('click', () => selectImageSample(sample, btn));
                    imageSampleChips.appendChild(btn);
                });
            }

            const videoSamples = state.samples.filter(s => s.type === 'video');
            if (videoSamples.length > 0) {
                videoSampleChips.innerHTML = '';
                videoSamples.forEach((sample) => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.className = 'chip';
                    btn.textContent = sample.name;
                    btn.title = sample.description;
                    btn.dataset.sampleId = sample.id;
                    btn.addEventListener('click', () => selectVideoSample(sample, btn));
                    videoSampleChips.appendChild(btn);
                });
            }
        } catch (err) {
            console.warn('Failed to load sample assets:', err);
        }
    }

    // -------------------------------------------------------------------------
    // Image Upload & Preview Handling
    // -------------------------------------------------------------------------
    imageDropzone.addEventListener('click', (e) => {
        if (!e.target.classList.contains('btn-clear')) {
            imageFileInput.click();
        }
    });
    imageDropzone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            imageFileInput.click();
        }
    });
    imageDropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        imageDropzone.classList.add('dragover');
    });
    imageDropzone.addEventListener('dragleave', () => {
        imageDropzone.classList.remove('dragover');
    });
    imageDropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        imageDropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleImageFile(e.dataTransfer.files[0]);
        }
    });
    imageFileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleImageFile(e.target.files[0]);
        }
    });

    function setLocalImagePreview(url, labelText) {
        if (state.imagePreviewObjectUrl && state.imagePreviewObjectUrl !== url) {
            URL.revokeObjectURL(state.imagePreviewObjectUrl);
            state.imagePreviewObjectUrl = null;
        }
        imageSourcePreview.src = url;
        imagePreviewLabel.textContent = labelText;
        imageSourcePreviewBox.classList.remove('hidden');
    }

    function clearLocalImagePreview() {
        if (state.imagePreviewObjectUrl) {
            URL.revokeObjectURL(state.imagePreviewObjectUrl);
            state.imagePreviewObjectUrl = null;
        }
        imageSourcePreview.src = '';
        imageSourcePreviewBox.classList.add('hidden');
    }

    function handleImageFile(file) {
        hideBanner(imageInputError);
        const ext = getExt(file.name);
        if (!ALLOWED_IMAGE_EXTS.includes(ext)) {
            showBanner(
                imageInputError,
                'error',
                `Unsupported image format "${ext || 'unknown'}". Allowed formats: ${ALLOWED_IMAGE_EXTS.join(', ')}.`
            );
            return;
        }
        if (file.size === 0) {
            showBanner(imageInputError, 'error', 'Selected image file is empty (0 bytes).');
            return;
        }
        if (file.size > MAX_IMAGE_BYTES) {
            showBanner(imageInputError, 'error', 'Image exceeds maximum 20 MB upload size.');
            return;
        }

        state.imageFile = file;
        state.selectedImageSampleId = null;
        state.selectedImageSampleName = null;
        clearImageSampleSelection();

        imageFileName.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        imageDropzone.querySelector('.dropzone-content').classList.add('hidden');
        imageFileInfo.classList.remove('hidden');

        const objUrl = URL.createObjectURL(file);
        setLocalImagePreview(objUrl, 'Uploaded file');
        state.imagePreviewObjectUrl = objUrl;
    }

    imageClearBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetImageUpload();
    });

    function resetImageUpload() {
        state.imageFile = null;
        imageFileInput.value = '';
        imageFileInfo.classList.add('hidden');
        imageDropzone.querySelector('.dropzone-content').classList.remove('hidden');
        clearLocalImagePreview();
        hideBanner(imageInputError);
    }

    function selectImageSample(sample, chipElement) {
        resetImageUpload();
        state.selectedImageSampleId = sample.id;
        state.selectedImageSampleName = sample.name;

        document.querySelectorAll('#image-sample-chips .chip').forEach(c => c.classList.remove('selected'));
        chipElement.classList.add('selected');
        setLocalImagePreview(`/api/v1/samples/${encodeURIComponent(sample.id)}/preview`, `Sample: ${sample.id}`);
    }

    function clearImageSampleSelection() {
        document.querySelectorAll('#image-sample-chips .chip').forEach(c => c.classList.remove('selected'));
    }

    // -------------------------------------------------------------------------
    // Run Image Detection
    // -------------------------------------------------------------------------
    btnRunImage.addEventListener('click', async () => {
        hideBanner(imageInputError);
        if (!state.imageFile && !state.selectedImageSampleId) {
            showBanner(imageInputError, 'warning', 'Please upload an image file or select a sample scene before running detection.');
            return;
        }

        const chosenModelKey = imageModelSelect ? imageModelSelect.value : state.selectedModelKey;
        const formData = new FormData();
        if (state.imageFile) {
            formData.append('file', state.imageFile);
        } else if (state.selectedImageSampleId) {
            formData.append('sample_id', state.selectedImageSampleId);
        }
        formData.append('model_key', chosenModelKey);
        formData.append('confidence', imageConfSlider.value);
        formData.append('iou', imageIouSlider.value);
        formData.append('enable_segmentation', enableSegmentationCheckbox.checked);

        btnRunImage.disabled = true;
        imageSpinner.classList.remove('hidden');
        btnRunImage.querySelector('.btn-text').textContent = 'Running Detection...';

        try {
            const res = await fetch('/api/v1/predict/image', {
                method: 'POST',
                body: formData,
            });
            const data = await res.json();

            if (!res.ok) {
                throw new Error(data.detail || 'Image inference failed.');
            }

            state.latestPrediction = data;
            renderImageResults(data);
            renderSegmentationResults(data);
            recordHistory({
                type: 'image',
                source: data.source || (state.imageFile ? state.imageFile.name : state.selectedImageSampleName || 'Sample Image'),
                modelKey: data.model_key || chosenModelKey,
                confidence: data.confidence_threshold ?? parseFloat(imageConfSlider.value),
                iou: data.iou_threshold ?? parseFloat(imageIouSlider.value),
                detections: data.detection_count ?? 0,
                processingTimeText: `${data.total_processing_time_ms ?? data.inference_time_ms ?? 0} ms`,
            });
        } catch (err) {
            console.error('Image prediction error:', err);
            showBanner(imageAlertBanner, 'error', `Error: ${err.message}`);
            imagePlaceholder.classList.add('hidden');
            imageOutputContainer.classList.remove('hidden');
            annotatedImageDisplay.removeAttribute('src');
            detectionsTableBody.innerHTML = `<tr><td colspan="7" style="text-align: center; color: var(--danger);">${escapeHtml(err.message)}</td></tr>`;
        } finally {
            btnRunImage.disabled = false;
            imageSpinner.classList.add('hidden');
            btnRunImage.querySelector('.btn-text').textContent = '🔍 Run Plastic Detection';
        }
    });

    function renderImageResults(data) {
        imagePlaceholder.classList.add('hidden');
        imageOutputContainer.classList.remove('hidden');

        const usedKey = data.model_key || state.selectedModelKey;
        const usedConf = (data.confidence_threshold ?? parseFloat(imageConfSlider.value)).toFixed(2);
        const usedIou = (data.iou_threshold ?? parseFloat(imageIouSlider.value)).toFixed(2);

        statDetectionCount.textContent = data.detection_count;
        statInferenceTime.textContent = `${data.inference_time_ms} ms`;
        statImageDims.textContent = `${data.image_width} × ${data.image_height}`;
        statImageFormat.textContent = (data.image_metadata && data.image_metadata.format) || 'JPEG/PNG';
        if (statImageModel) statImageModel.textContent = shortModelName(usedKey);
        if (statImageThresholds) statImageThresholds.textContent = `conf ${usedConf} • IoU ${usedIou}`;

        if (data.detection_count > 0) {
            showBanner(
                imageAlertBanner,
                'success',
                `🎯 Detected ${data.detection_count} plastic object(s) using ${shortModelName(usedKey)} at conf ≥ ${usedConf}.`
            );
        } else {
            showBanner(
                imageAlertBanner,
                'warning',
                `No floating plastic objects detected at confidence ≥ ${usedConf} using ${shortModelName(usedKey)}. Try lowering the confidence slider or inspecting another sample.`
            );
        }

        annotatedImageDisplay.src = `${data.annotated_image_url}?t=${Date.now()}`;
        annotatedImageDisplay.alt = `Annotated detection output for ${data.source || 'input image'}`;

        detectionsTableBody.innerHTML = '';
        if (data.detections && data.detections.length > 0) {
            data.detections.forEach((d, idx) => {
                const tr = document.createElement('tr');
                const sizeCat = d.size_category || 'N/A';
                const sizeBadgeClass = `badge-size badge-${sizeCat}`;
                const bboxArea = d.bbox_area ? `${d.bbox_area} px²` : 'N/A';
                const relArea = d.relative_area ? `${(d.relative_area * 100).toFixed(2)}%` : 'N/A';

                tr.innerHTML = `
                    <td>${idx + 1}</td>
                    <td><span class="badge-class">${escapeHtml(d.class_name)}</span></td>
                    <td class="confidence-cell">${(d.confidence * 100).toFixed(1)}%</td>
                    <td class="coord-cell">[${d.x1}, ${d.y1}, ${d.x2}, ${d.y2}]</td>
                    <td class="coord-cell">${bboxArea}</td>
                    <td class="coord-cell">${relArea}</td>
                    <td><span class="${escapeHtml(sizeBadgeClass)}">${escapeHtml(sizeCat.toUpperCase())}</span></td>
                `;
                detectionsTableBody.appendChild(tr);
            });
        } else {
            const tr = document.createElement('tr');
            tr.innerHTML = `<td colspan="7" style="text-align: center; color: var(--text-muted);">No plastic objects detected above confidence threshold ${usedConf}</td>`;
            detectionsTableBody.appendChild(tr);
        }
    }

    function renderSegmentationResults(data) {
        const segResults = data.segmentation_results;
        if (!segResults || segResults.length === 0) {
            segmentationPlaceholder.classList.remove('hidden');
            segmentationResultsContainer.classList.add('hidden');
            segmentationCardsGrid.innerHTML = '';
            return;
        }

        segmentationPlaceholder.classList.add('hidden');
        segmentationResultsContainer.classList.remove('hidden');
        segmentationCardsGrid.innerHTML = '';

        segResults.forEach((item, idx) => {
            const det = item.detection || {};
            const seg = item.segmentation || {};
            const feat = item.features || {};

            const card = document.createElement('div');
            card.className = 'seg-card';

            const maskImgSrc = seg.mask_path || '';
            const rgbColor = feat.mean_color_rgb || [0, 0, 0];
            const colorBoxStyle = `background-color: rgb(${rgbColor[0]}, ${rgbColor[1]}, ${rgbColor[2]});`;

            card.innerHTML = `
                <div class="seg-card-header">
                    <h4>Object #${idx + 1} • <span class="badge-class">${escapeHtml(det.class_name || 'plastic')}</span></h4>
                    <span class="confidence-badge">${((det.confidence || 0) * 100).toFixed(1)}% conf</span>
                </div>
                <div class="seg-card-body">
                    <div class="seg-mask-preview">
                        ${maskImgSrc ? `<img src="${escapeHtml(maskImgSrc)}" alt="Binary Mask" class="mask-thumbnail">` : `<div class="no-mask">No mask saved</div>`}
                        <div class="mask-caption">Method: ${escapeHtml(seg.method || 'Otsu')}</div>
                    </div>
                    <div class="seg-features-list">
                        <h5>Geometric & Shape Features</h5>
                        <div class="feat-row"><span>Mask Area:</span> <strong>${feat.mask_area || seg.mask_area || 0} px</strong></div>
                        <div class="feat-row"><span>Contour Area:</span> <strong>${feat.contour_area || 0} px²</strong></div>
                        <div class="feat-row"><span>Aspect Ratio:</span> <strong>${feat.aspect_ratio || 0}</strong></div>
                        <div class="feat-row"><span>Compactness:</span> <strong>${feat.compactness || 0}</strong></div>
                        <div class="feat-row"><span>Solidity:</span> <strong>${feat.solidity || 0}</strong></div>
                        <div class="feat-row"><span>Extent:</span> <strong>${feat.extent || 0}</strong></div>
                        
                        <h5 style="margin-top: 10px;">Color Summary</h5>
                        <div class="feat-row color-row">
                            <span>Mean RGB:</span>
                            <div class="color-swatch-container">
                                <span class="color-swatch" style="${colorBoxStyle}"></span>
                                <strong>[${rgbColor.map(v => Math.round(v)).join(', ')}]</strong>
                            </div>
                        </div>
                    </div>
                </div>
            `;
            segmentationCardsGrid.appendChild(card);
        });
    }

    // -------------------------------------------------------------------------
    // Video Upload & Selection Handling
    // -------------------------------------------------------------------------
    videoDropzone.addEventListener('click', (e) => {
        if (!e.target.classList.contains('btn-clear')) {
            videoFileInput.click();
        }
    });
    videoDropzone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            videoFileInput.click();
        }
    });
    videoDropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        videoDropzone.classList.add('dragover');
    });
    videoDropzone.addEventListener('dragleave', () => {
        videoDropzone.classList.remove('dragover');
    });
    videoDropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        videoDropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleVideoFile(e.dataTransfer.files[0]);
        }
    });
    videoFileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleVideoFile(e.target.files[0]);
        }
    });

    function handleVideoFile(file) {
        hideBanner(videoInputError);
        const ext = getExt(file.name);
        if (!ALLOWED_VIDEO_EXTS.includes(ext)) {
            showBanner(
                videoInputError,
                'error',
                `Unsupported video format "${ext || 'unknown'}". Allowed formats: ${ALLOWED_VIDEO_EXTS.join(', ')}.`
            );
            return;
        }
        if (file.size === 0) {
            showBanner(videoInputError, 'error', 'Selected video file is empty (0 bytes).');
            return;
        }
        if (file.size > MAX_VIDEO_BYTES) {
            showBanner(videoInputError, 'error', 'Video exceeds maximum 50 MB upload size.');
            return;
        }

        state.videoFile = file;
        state.selectedVideoSampleId = null;
        state.selectedVideoSampleName = null;
        clearVideoSampleSelection();

        videoFileName.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
        videoDropzone.querySelector('.dropzone-content').classList.add('hidden');
        videoFileInfo.classList.remove('hidden');
    }

    videoClearBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetVideoUpload();
    });

    function resetVideoUpload() {
        state.videoFile = null;
        videoFileInput.value = '';
        videoFileInfo.classList.add('hidden');
        videoDropzone.querySelector('.dropzone-content').classList.remove('hidden');
        hideBanner(videoInputError);
    }

    function selectVideoSample(sample, chipElement) {
        resetVideoUpload();
        state.selectedVideoSampleId = sample.id;
        state.selectedVideoSampleName = sample.name;

        document.querySelectorAll('#video-sample-chips .chip').forEach(c => c.classList.remove('selected'));
        chipElement.classList.add('selected');
    }

    function clearVideoSampleSelection() {
        document.querySelectorAll('#video-sample-chips .chip').forEach(c => c.classList.remove('selected'));
    }

    // -------------------------------------------------------------------------
    // Run Video Stream Analysis
    // -------------------------------------------------------------------------
    btnRunVideo.addEventListener('click', async () => {
        hideBanner(videoInputError);
        if (!state.videoFile && !state.selectedVideoSampleId) {
            showBanner(videoInputError, 'warning', 'Please upload a video file or select the sample video first.');
            return;
        }

        const chosenModelKey = videoModelSelect ? videoModelSelect.value : state.selectedModelKey;
        const confVal = videoConfSlider.value;
        const iouVal = videoIouSlider.value;

        const formData = new FormData();
        if (state.videoFile) {
            formData.append('file', state.videoFile);
        } else if (state.selectedVideoSampleId) {
            formData.append('sample_id', state.selectedVideoSampleId);
        }
        formData.append('model_key', chosenModelKey);
        formData.append('confidence', confVal);
        formData.append('iou', iouVal);

        btnRunVideo.disabled = true;
        videoSpinner.classList.remove('hidden');
        btnRunVideo.querySelector('.btn-text').textContent = 'Processing Video Frames (CPU)...';
        if (videoProcessingStatus) {
            videoProcessingStatus.textContent = `Running ${shortModelName(chosenModelKey)} on CPU (conf=${parseFloat(confVal).toFixed(2)}, IoU=${parseFloat(iouVal).toFixed(2)})...`;
            videoProcessingStatus.classList.remove('hidden');
        }

        try {
            const res = await fetch('/api/v1/predict/video', {
                method: 'POST',
                body: formData,
            });
            const data = await res.json();

            if (!res.ok) {
                throw new Error(data.detail || 'Video processing failed.');
            }

            renderVideoResults(data);
            recordHistory({
                type: 'video',
                source: data.source || (state.videoFile ? state.videoFile.name : state.selectedVideoSampleName || 'Sample Video'),
                modelKey: data.model_key || chosenModelKey,
                confidence: data.confidence_threshold ?? parseFloat(confVal),
                iou: data.iou_threshold ?? parseFloat(iouVal),
                detections: data.total_detections ?? 0,
                processingTimeText: `${data.total_processing_time_s ?? 0}s (${data.processing_fps ?? 0} FPS)`,
            });
        } catch (err) {
            console.error('Video prediction error:', err);
            showBanner(videoAlertBanner, 'error', `Error: ${err.message}`);
            videoPlaceholder.classList.add('hidden');
            videoOutputContainer.classList.remove('hidden');
        } finally {
            btnRunVideo.disabled = false;
            videoSpinner.classList.add('hidden');
            btnRunVideo.querySelector('.btn-text').textContent = '⚡ Process Video Feed';
            if (videoProcessingStatus) {
                videoProcessingStatus.classList.add('hidden');
            }
        }
    });

    function renderVideoResults(data) {
        videoPlaceholder.classList.add('hidden');
        videoOutputContainer.classList.remove('hidden');

        const usedKey = data.model_key || state.selectedModelKey;
        const usedConf = (data.confidence_threshold ?? parseFloat(videoConfSlider.value)).toFixed(2);
        const usedIou = (data.iou_threshold ?? parseFloat(videoIouSlider.value)).toFixed(2);

        statVideoFrames.textContent = data.frames_processed;
        statVideoDetections.textContent = data.total_detections;
        statVideoFps.textContent = `${data.processing_fps} FPS`;
        statVideoLatency.textContent = `${data.average_inference_time_ms} ms`;
        if (statVideoModel) statVideoModel.textContent = shortModelName(usedKey);
        if (statVideoThresholds) statVideoThresholds.textContent = `conf ${usedConf} • IoU ${usedIou}`;

        if (data.total_detections > 0) {
            showBanner(
                videoAlertBanner,
                'success',
                `🎬 Processed ${data.frames_processed} frames in ${data.total_processing_time_s}s using ${shortModelName(usedKey)} (${data.total_detections} cumulative detections).`
            );
        } else {
            showBanner(
                videoAlertBanner,
                'warning',
                `Processed ${data.frames_processed} frames using ${shortModelName(usedKey)} with 0 plastic detections at conf ≥ ${usedConf}.`
            );
        }

        if (data.output_video_url) {
            annotatedVideoPlayer.src = `${data.output_video_url}?t=${Date.now()}`;
            annotatedVideoPlayer.load();
            annotatedVideoPlayer.play().catch(e => console.log('Autoplay prevented by browser:', e));
        }
    }

    // -------------------------------------------------------------------------
    // Prediction History (Client-side Session Log)
    // -------------------------------------------------------------------------
    function loadHistory() {
        try {
            const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
            state.history = raw ? JSON.parse(raw) : [];
            if (!Array.isArray(state.history)) state.history = [];
        } catch (err) {
            state.history = [];
        }
        renderHistory();
    }

    function recordHistory(entry) {
        const record = {
            timestamp: new Date().toLocaleString(),
            type: entry.type,
            source: entry.source,
            modelKey: entry.modelKey,
            confidence: Number(entry.confidence).toFixed(2),
            iou: Number(entry.iou).toFixed(2),
            detections: entry.detections,
            processingTimeText: entry.processingTimeText,
        };
        state.history.unshift(record);
        if (state.history.length > MAX_HISTORY_ITEMS) {
            state.history = state.history.slice(0, MAX_HISTORY_ITEMS);
        }
        try {
            localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history));
        } catch (err) {
            console.warn('Could not persist history:', err);
        }
        renderHistory();
    }

    function renderHistory() {
        if (historyCountBadge) {
            historyCountBadge.textContent = state.history.length;
            historyCountBadge.classList.toggle('hidden', state.history.length === 0);
        }

        if (!historyTableBody) return;
        if (state.history.length === 0) {
            historyPlaceholder.classList.remove('hidden');
            historyTableContainer.classList.add('hidden');
            historyTableBody.innerHTML = '';
            return;
        }

        historyPlaceholder.classList.add('hidden');
        historyTableContainer.classList.remove('hidden');
        historyTableBody.innerHTML = '';

        state.history.forEach(item => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td class="coord-cell">${escapeHtml(item.timestamp)}</td>
                <td><span class="badge-modality ${escapeHtml(item.type)}">${escapeHtml(item.type)}</span></td>
                <td>${escapeHtml(item.source)}</td>
                <td>${escapeHtml(shortModelName(item.modelKey))}</td>
                <td class="coord-cell">conf ${escapeHtml(item.confidence)} / IoU ${escapeHtml(item.iou)}</td>
                <td><strong>${escapeHtml(item.detections)}</strong></td>
                <td class="coord-cell">${escapeHtml(item.processingTimeText)}</td>
            `;
            historyTableBody.appendChild(tr);
        });
    }

    if (btnClearHistory) {
        btnClearHistory.addEventListener('click', () => {
            state.history = [];
            try {
                localStorage.removeItem(HISTORY_STORAGE_KEY);
            } catch (err) {
                console.warn('Could not clear localStorage history:', err);
            }
            renderHistory();
        });
    }

    initSystem();
});
