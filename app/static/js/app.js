/**
 * AquaGuard AI - Frontend Controller
 * Handles Dark/Light theming, model selection, image & video workflows,
 * local prediction history, and Module 4 analytics visualization.
 */

document.addEventListener('DOMContentLoaded', () => {
    const THEME_STORAGE_KEY = 'aquaguard_theme';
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
            notes: 'Stopped early at epoch 17; higher small-object recall, inspect at conf 0.45-0.49.',
        },
        grouped_yolov8n: {
            key: 'grouped_yolov8n',
            label: 'Grouped-Split YOLOv8n (10 Epochs, Zero-Leakage)',
            model_name: 'YOLOv8n (Video-Grouped Split)',
            training_epochs: 10,
            precision: 0.5772,
            recall: 0.5642,
            map50: 0.4681,
            map50_95: 0.2768,
            metrics_type: 'Video-Grouped Validation (10 Epochs, 0 Shared Videos)',
            is_default: false,
            available: true,
            relative_path: 'artifacts/training/experiments/grouped-split-yolov8n/weights/best.pt',
            notes: 'Fresh YOLOv8n trained on zero-leakage video-grouped TrashCan split (1,402 train / 351 val images, 0 shared video IDs).',
        },
    };

    // Authoritative fallback analytics values matching artifacts/evaluation/*.json verbatim
    const FALLBACK_ANALYTICS = {
        phase3_comparison: {
            validation_rect_true: {
                baseline_10ep: { precision: 0.8344, recall: 0.6765, mAP50: 0.7959, 'mAP50-95': 0.5492 },
                experiment_B_30ep: { precision: 0.8595, recall: 0.6979, mAP50: 0.8191, 'mAP50-95': 0.5543 },
                delta: { precision: 0.0251, recall: 0.0214, mAP50: 0.0232, 'mAP50-95': 0.0051 },
            },
        },
        phase4_calibration: {
            baseline: [
                { confidence: 0.25, tp: 279, fp: 89, fn: 95, precision: 0.7582, recall: 0.7460, f1: 0.7520 },
                { confidence: 0.35, tp: 261, fp: 62, fn: 113, precision: 0.8080, recall: 0.6979, f1: 0.7489 },
                { confidence: 0.40, tp: 257, fp: 51, fn: 117, precision: 0.8344, recall: 0.6872, f1: 0.7537 },
                { confidence: 0.45, tp: 248, fp: 39, fn: 126, precision: 0.8641, recall: 0.6631, f1: 0.7504 },
                { confidence: 0.49, tp: 240, fp: 38, fn: 134, precision: 0.8633, recall: 0.6417, f1: 0.7362 },
            ],
            experiment_b: [
                { confidence: 0.25, tp: 287, fp: 120, fn: 87, precision: 0.7052, recall: 0.7674, f1: 0.7350 },
                { confidence: 0.35, tp: 273, fp: 83, fn: 101, precision: 0.7669, recall: 0.7299, f1: 0.7479 },
                { confidence: 0.40, tp: 268, fp: 70, fn: 106, precision: 0.7929, recall: 0.7166, f1: 0.7528 },
                { confidence: 0.45, tp: 265, fp: 61, fn: 109, precision: 0.8129, recall: 0.7086, f1: 0.7571 },
                { confidence: 0.49, tp: 264, fp: 47, fn: 110, precision: 0.8489, recall: 0.7059, f1: 0.7708 },
            ],
        },
        calibration_disclaimer: 'Threshold sweeps are evaluated on the TrashCan 341-image validation set for operating-point calibration only, not independent generalization proof (38/41 val video IDs overlap train).',
        onnx_benchmark: {
            image_benchmark: {
                pytorch: { model_load_time_ms: 272.17, avg_inference_latency_ms: 94.41, fps: 10.59, rss_delta_mb: 182.1 },
                onnx: { model_load_time_ms: 106.1, avg_inference_latency_ms: 105.14, fps: 9.51, rss_delta_mb: 82.56 },
            },
            video_benchmark: {
                pytorch: { total_detections: 30, average_inference_time_ms: 56.65, total_processing_time_s: 1.77, processing_fps: 16.91 },
                onnx: { total_detections: 30, average_inference_time_ms: 70.74, total_processing_time_s: 2.18, processing_fps: 13.74 },
            },
        },
        split_provenance: {
            grouped_split: { train_images: 1402, val_images: 351, shared_video_ids_count: 0 },
        },
    };

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------
    const state = {
        theme: document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark',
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
        latestVideoSession: null,
        history: [],
        analytics: FALLBACK_ANALYTICS,
        calibMode: 'pr',
        benchMode: 'image',
        p4Split: 'grouped_val',
        p4SweepMetric: 'f1',
        p4RobustSeverity: 'severe',
    };

    // -------------------------------------------------------------------------
    // DOM References
    // -------------------------------------------------------------------------
    const statusDot = document.getElementById('system-status-dot');
    const statusText = document.getElementById('system-status-text');
    const headerModelBadge = document.getElementById('header-model-badge');
    const themeToggleBtn = document.getElementById('theme-toggle-btn');
    const themeIconSun = document.getElementById('theme-icon-sun');
    const themeIconMoon = document.getElementById('theme-icon-moon');
    const themeToggleLabel = document.getElementById('theme-toggle-label');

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
    const enableVideoTrackingCheckbox = document.getElementById('enable-video-tracking-checkbox');
    const btnRunVideo = document.getElementById('btn-run-video');
    const videoSpinner = document.getElementById('video-spinner');
    const videoProcessingStatus = document.getElementById('video-processing-status');
    const videoPlaceholder = document.getElementById('video-placeholder');
    const videoOutputContainer = document.getElementById('video-output-container');
    const videoAlertBanner = document.getElementById('video-alert-banner');
    const statVideoFrames = document.getElementById('stat-video-frames');
    const statVideoUnique = document.getElementById('stat-video-unique');
    const statVideoDetections = document.getElementById('stat-video-detections');
    const statVideoFps = document.getElementById('stat-video-fps');
    const statVideoActiveTracks = document.getElementById('stat-video-active-tracks');
    const statVideoAvgDuration = document.getElementById('stat-video-avg-duration');
    const statVideoLatency = document.getElementById('stat-video-latency');
    const statVideoTracker = document.getElementById('stat-video-tracker');
    const statVideoModel = document.getElementById('stat-video-model');
    const statVideoThresholds = document.getElementById('stat-video-thresholds');
    const statVideoDuration = document.getElementById('stat-video-duration');
    const annotatedVideoPlayer = document.getElementById('annotated-video-player');
    const videoSizeDistribution = document.getElementById('video-size-distribution');
    const distSmallCount = document.getElementById('dist-small-count');
    const distMediumCount = document.getElementById('dist-medium-count');
    const distLargeCount = document.getElementById('dist-large-count');
    const videoTrackingTableContainer = document.getElementById('video-tracking-table-container');
    const videoTrackingTbody = document.getElementById('video-tracking-tbody');
    const videoSessionBadge = document.getElementById('video-session-badge');
    const btnExportVideoCsv = document.getElementById('btn-export-video-csv');
    const btnExportVideoJson = document.getElementById('btn-export-video-json');
    const btnDownloadVideoReport = document.getElementById('btn-download-video-report');
    const videoExportStatus = document.getElementById('video-export-status');

    // History Tab
    const historyCountBadge = document.getElementById('history-count-badge');
    const historyPlaceholder = document.getElementById('history-placeholder');
    const historyTableContainer = document.getElementById('history-table-container');
    const historyTableBody = document.getElementById('history-table-body');
    const btnClearHistory = document.getElementById('btn-clear-history');

    // Module 4 Analytics Tab
    const metricsTitle = document.getElementById('metrics-title');
    const metricsSubtitle = document.getElementById('metrics-subtitle');
    const metricsStatusBadge = document.getElementById('metrics-status-badge');
    const metricPrecision = document.getElementById('metric-precision');
    const metricRecall = document.getElementById('metric-recall');
    const metricMap50 = document.getElementById('metric-map50');
    const metricMap5095 = document.getElementById('metric-map5095');
    const kpiDeltaPrecision = document.getElementById('kpi-delta-precision');
    const kpiDeltaRecall = document.getElementById('kpi-delta-recall');
    const kpiDeltaMap50 = document.getElementById('kpi-delta-map50');
    const kpiDeltaMap5095 = document.getElementById('kpi-delta-map5095');
    const modelComparisonTbody = document.getElementById('model-comparison-tbody');
    const calibrationDisclaimerBox = document.getElementById('calibration-disclaimer-box');
    const metricsEpochs = document.getElementById('metrics-epochs');
    const metricsDevice = document.getElementById('metrics-device');
    const metricsCheckpointPath = document.getElementById('metrics-checkpoint-path');
    const metricsNotes = document.getElementById('metrics-notes');
    const groupedSplitSummary = document.getElementById('grouped-split-summary');
    const p4ProvenanceBanner = document.getElementById('p4-provenance-banner');
    const p4ComparisonTbody = document.getElementById('p4-comparison-tbody');
    const p4ErrorTbody = document.getElementById('p4-error-tbody');
    const p4RobustnessDesc = document.getElementById('p4-robustness-desc');

    // -------------------------------------------------------------------------
    // Utilities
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

    function shortModelName(key) {
        if (key === 'experiment_b') return 'Experiment B (Ep 17)';
        if (key === 'grouped_yolov8n') return 'Grouped YOLOv8n (Ep 10)';
        if (key === 'baseline') return 'Original Baseline (Ep 10)';
        const entry = state.availableModels[key];
        return (entry && entry.label) || key;
    }

    // -------------------------------------------------------------------------
    // Theme System (Dark Default + Light Mode Persistence)
    // -------------------------------------------------------------------------
    function applyTheme(theme, persist = true) {
        const validTheme = theme === 'light' ? 'light' : 'dark';
        state.theme = validTheme;
        document.documentElement.setAttribute('data-theme', validTheme);
        if (persist) {
            try {
                localStorage.setItem(THEME_STORAGE_KEY, validTheme);
            } catch (e) {
                console.warn('Could not persist theme preference:', e);
            }
        }
        if (themeToggleBtn) {
            themeToggleBtn.setAttribute('aria-pressed', validTheme === 'light' ? 'true' : 'false');
        }
        if (themeIconSun && themeIconMoon && themeToggleLabel) {
            if (validTheme === 'dark') {
                themeIconSun.classList.remove('hidden');
                themeIconMoon.classList.add('hidden');
                themeToggleLabel.textContent = 'Light Mode';
            } else {
                themeIconSun.classList.add('hidden');
                themeIconMoon.classList.remove('hidden');
                themeToggleLabel.textContent = 'Dark Mode';
            }
        }
        renderAllAnalyticsCharts();
        if (state.latestVideoSession) {
            renderVideoAnalyticsCharts(state.latestVideoSession);
        }
    }

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', () => {
            applyTheme(state.theme === 'dark' ? 'light' : 'dark', true);
        });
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

            if (tab.dataset.tab === 'metrics-tab') {
                renderAllAnalyticsCharts();
            }
        });
    });

    // -------------------------------------------------------------------------
    // Sliders Binding
    // -------------------------------------------------------------------------
    imageConfSlider.addEventListener('input', e => {
        imageConfVal.textContent = parseFloat(e.target.value).toFixed(2);
    });
    imageIouSlider.addEventListener('input', e => {
        imageIouVal.textContent = parseFloat(e.target.value).toFixed(2);
    });
    videoConfSlider.addEventListener('input', e => {
        videoConfVal.textContent = parseFloat(e.target.value).toFixed(2);
    });
    videoIouSlider.addEventListener('input', e => {
        videoIouVal.textContent = parseFloat(e.target.value).toFixed(2);
    });

    // -------------------------------------------------------------------------
    // Analytics Charts & Summary Table
    // -------------------------------------------------------------------------
    function renderAllAnalyticsCharts() {
        if (!window.AquaCharts) return;
        const a = state.analytics || FALLBACK_ANALYTICS;
        const p3Rect = a.phase3_comparison && a.phase3_comparison.validation_rect_true;
        if (p3Rect) {
            window.AquaCharts.renderModelComparisonChart('chart-model-comparison', 'legend-model-comparison', p3Rect);
            renderModelComparisonTable(p3Rect);
        }
        if (a.phase4_calibration) {
            window.AquaCharts.renderThresholdCalibrationChart(
                'chart-threshold-calibration',
                'legend-threshold-calibration',
                a.phase4_calibration,
                state.calibMode
            );
        }
        if (a.onnx_benchmark) {
            window.AquaCharts.renderRuntimeBenchmarkChart(
                'chart-runtime-benchmark',
                'legend-runtime-benchmark',
                'runtime-benchmark-note',
                a.onnx_benchmark,
                state.benchMode
            );
        }
        if (calibrationDisclaimerBox && a.calibration_disclaimer) {
            calibrationDisclaimerBox.innerHTML = `<strong>Validation-Set Calibration Only:</strong> ${escapeHtml(a.calibration_disclaimer)}`;
        }
        if (groupedSplitSummary && a.split_provenance && a.split_provenance.grouped_split) {
            const g = a.split_provenance.grouped_split;
            groupedSplitSummary.textContent = `${g.train_images} train / ${g.val_images} val images • ${g.shared_video_ids_count} shared video IDs`;
        }
        renderPhase4EvaluationDashboard();
    }

    function renderPhase4EvaluationDashboard() {
        const p4 = state.analytics && state.analytics.phase4_evaluation;
        if (!p4 || !window.AquaCharts) {
            if (p4ComparisonTbody) p4ComparisonTbody.innerHTML = '<tr><td colspan="5">Phase 4 evaluation summary not generated yet.</td></tr>';
            if (p4ErrorTbody) p4ErrorTbody.innerHTML = '<tr><td colspan="4">Run Phase 4 evaluation script to populate error summary.</td></tr>';
            return;
        }

        const splitKey = state.p4Split === 'original_val' ? 'original_val' : 'grouped_val';
        const splitData = (p4.split_evaluations && p4.split_evaluations[splitKey]) || {};
        const sweeps = (p4.confidence_analysis && p4.confidence_analysis[splitKey]) || {};

        if (p4ProvenanceBanner) {
            p4ProvenanceBanner.innerHTML = splitKey === 'grouped_val'
                ? '<strong>Grouped Val (351 Images, 16 Videos):</strong> Zero-leakage independent test for <code>Grouped YOLOv8n</code> only; <strong>Baseline &amp; Experiment B</strong> overlap 350/351 images in <code>original_train</code> (non-independent).'
                : '<strong>Original Val (341 Images, 41 Videos):</strong> Contaminated for all 3 models — Baseline/Exp B overlap 330/341 images (38 videos) and Grouped YOLOv8n overlaps 261/341 images (32 videos).';
        }

        const bVal = (splitData.baseline && splitData.baseline.ultralytics_rect_val) || {};
        const eVal = (splitData.experiment_b && splitData.experiment_b.ultralytics_rect_val) || {};
        const gVal = (splitData.grouped_yolov8n && splitData.grouped_yolov8n.ultralytics_rect_val) || {};

        window.AquaCharts.renderPhase4ThreeModelBars('chart-p4-split-metrics', 'legend-p4-split-metrics', [
            { label: 'Precision', baseline: bVal.precision || 0, experiment_b: eVal.precision || 0, grouped_yolov8n: gVal.precision || 0 },
            { label: 'Recall', baseline: bVal.recall || 0, experiment_b: eVal.recall || 0, grouped_yolov8n: gVal.recall || 0 },
            { label: 'mAP@0.5', baseline: bVal.mAP50 || 0, experiment_b: eVal.mAP50 || 0, grouped_yolov8n: gVal.mAP50 || 0 },
            { label: 'mAP@0.5:0.95', baseline: bVal['mAP50-95'] || 0, experiment_b: eVal['mAP50-95'] || 0, grouped_yolov8n: gVal['mAP50-95'] || 0 },
        ]);

        window.AquaCharts.renderPhase4SweepChart('chart-p4-conf-sweep', 'legend-p4-conf-sweep', sweeps, state.p4SweepMetric);

        const bSz = (splitData.baseline && splitData.baseline.standardized_conf_025 && splitData.baseline.standardized_conf_025.size_metrics) || {};
        const eSz = (splitData.experiment_b && splitData.experiment_b.standardized_conf_025 && splitData.experiment_b.standardized_conf_025.size_metrics) || {};
        const gSz = (splitData.grouped_yolov8n && splitData.grouped_yolov8n.standardized_conf_025 && splitData.grouped_yolov8n.standardized_conf_025.size_metrics) || {};
        window.AquaCharts.renderPhase4ThreeModelBars('chart-p4-size-metrics', 'legend-p4-size-metrics', [
            { label: 'Small (<1%)', baseline: bSz.small?.recall || 0, experiment_b: eSz.small?.recall || 0, grouped_yolov8n: gSz.small?.recall || 0 },
            { label: 'Medium (1–5%)', baseline: bSz.medium?.recall || 0, experiment_b: eSz.medium?.recall || 0, grouped_yolov8n: gSz.medium?.recall || 0 },
            { label: 'Large (>5%)', baseline: bSz.large?.recall || 0, experiment_b: eSz.large?.recall || 0, grouped_yolov8n: gSz.large?.recall || 0 },
        ]);

        const vSteady = (p4.video_tracking_evaluation && p4.video_tracking_evaluation.steady_state) || {};
        window.AquaCharts.renderPhase4ThreeModelBars('chart-p4-speed', 'legend-p4-speed', [
            {
                label: 'Image FPS',
                baseline: splitData.baseline?.fps || 0,
                experiment_b: splitData.experiment_b?.fps || 0,
                grouped_yolov8n: splitData.grouped_yolov8n?.fps || 0,
            },
            {
                label: 'Video ByteTrack FPS',
                baseline: vSteady.baseline_tracking?.processing_fps || 0,
                experiment_b: vSteady.experiment_b_tracking?.processing_fps || 0,
                grouped_yolov8n: vSteady.grouped_yolov8n_tracking?.processing_fps || 0,
            },
        ], { isPercent: false, unit: 'FPS' });

        // Robustness bar chart
        const rob = p4.robustness || {};
        const byModel = rob.by_model || {};
        if (p4RobustnessDesc && rob.sample_count) {
            p4RobustnessDesc.textContent = `F1 score across ${rob.sample_count} grouped-val images (seed=${rob.seed || 42}, conf=0.25, severity=${state.p4RobustSeverity}).`;
        }
        const shortTransform = {
            clean: 'Clean',
            reduced_brightness: 'Low Light',
            increased_brightness: 'Bright',
            reduced_contrast: 'Low Contrast',
            gaussian_noise: 'Noise',
            motion_blur: 'Motion Blur',
            gaussian_blur: 'Gauss Blur',
            color_distortion: 'Color Shift',
            haze: 'Haze',
        };
        const baseRows = (byModel.baseline || []).filter(r => r.transform === 'clean' || r.severity === state.p4RobustSeverity);
        const robGroups = baseRows.map(r => {
            const findF1 = mKey => {
                const match = (byModel[mKey] || []).find(x => x.transform === r.transform && x.severity === r.severity);
                return match ? match.f1 : 0;
            };
            return {
                label: shortTransform[r.transform] || r.transform,
                baseline: findF1('baseline'),
                experiment_b: findF1('experiment_b'),
                grouped_yolov8n: findF1('grouped_yolov8n'),
            };
        });
        window.AquaCharts.renderPhase4ThreeModelBars('chart-p4-robustness', 'legend-p4-robustness', robGroups);

        // Comparison & Error Tables
        const order = [
            { key: 'baseline', label: 'Original Baseline' },
            { key: 'experiment_b', label: 'Experiment B (17ep)' },
            { key: 'grouped_yolov8n', label: 'Grouped YOLOv8n' },
        ];
        if (p4ComparisonTbody) {
            p4ComparisonTbody.innerHTML = order.map(o => {
                const row = splitData[o.key] || {};
                const rv = row.ultralytics_rect_val || {};
                const indep = row.independent_on_split === true;
                const badge = indep
                    ? '<span class="status-pill default-pill">Independent</span>'
                    : '<span class="status-pill partial-pill">Overlap / Non-Indep</span>';
                const fmtPct = v => (typeof v === 'number' ? `${(v * 100).toFixed(2)}%` : '—');
                return `<tr>
                    <td><strong>${escapeHtml(o.label)}</strong></td>
                    <td>${badge}</td>
                    <td class="coord-cell">${fmtPct(rv.precision)} / ${fmtPct(rv.recall)}</td>
                    <td class="coord-cell">${fmtPct(rv.mAP50)}</td>
                    <td class="coord-cell">${fmtPct(rv['mAP50-95'])}</td>
                </tr>`;
            }).join('');
        }
        if (p4ErrorTbody) {
            p4ErrorTbody.innerHTML = order.map(o => {
                const st = (splitData[o.key] && splitData[o.key].standardized_conf_025) || {};
                const sm = st.size_metrics || {};
                const f1Pct = typeof st.f1 === 'number' ? `${(st.f1 * 100).toFixed(2)}%` : '—';
                return `<tr>
                    <td><strong>${escapeHtml(o.label)}</strong></td>
                    <td class="coord-cell">${st.tp ?? 0} / ${st.fp ?? 0} / ${st.fn ?? 0}</td>
                    <td class="confidence-cell">${f1Pct}</td>
                    <td class="coord-cell">${sm.small?.fn ?? 0} / ${sm.medium?.fn ?? 0} / ${sm.large?.fn ?? 0}</td>
                </tr>`;
            }).join('');
        }
    }

    document.querySelectorAll('[data-p4-split]').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('[data-p4-split]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            state.p4Split = btn.dataset.p4Split;
            renderPhase4EvaluationDashboard();
        });
    });

    document.querySelectorAll('[data-p4-sweep]').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('[data-p4-sweep]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            state.p4SweepMetric = btn.dataset.p4Sweep;
            renderPhase4EvaluationDashboard();
        });
    });

    document.querySelectorAll('[data-p4-sev]').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('[data-p4-sev]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            state.p4RobustSeverity = btn.dataset.p4Sev;
            renderPhase4EvaluationDashboard();
        });
    });

    function renderModelComparisonTable(p3Rect) {
        if (!modelComparisonTbody || !p3Rect) return;
        const b = p3Rect.baseline_10ep;
        const e = p3Rect.experiment_B_30ep;
        modelComparisonTbody.innerHTML = `
            <tr>
                <td><strong>Original Baseline</strong></td>
                <td class="coord-cell">baseline-10ep/best.pt</td>
                <td><span class="status-pill default-pill">Completed (10/10 • Default)</span></td>
                <td class="coord-cell">${(b.precision * 100).toFixed(2)}%</td>
                <td class="coord-cell">${(b.recall * 100).toFixed(2)}%</td>
                <td class="coord-cell">${(b.mAP50 * 100).toFixed(2)}%</td>
                <td class="coord-cell">${(b['mAP50-95'] * 100).toFixed(2)}%</td>
            </tr>
            <tr>
                <td><strong>Experiment B</strong></td>
                <td class="coord-cell">experiment-B-30ep/best.pt</td>
                <td><span class="status-pill partial-pill">Partially Trained (17/30 epochs)</span></td>
                <td class="coord-cell">${(e.precision * 100).toFixed(2)}%</td>
                <td class="coord-cell">${(e.recall * 100).toFixed(2)}%</td>
                <td class="coord-cell">${(e.mAP50 * 100).toFixed(2)}%</td>
                <td class="coord-cell">${(e['mAP50-95'] * 100).toFixed(2)}%</td>
            </tr>
        `;
    }

    document.querySelectorAll('[data-calib-mode]').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('[data-calib-mode]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            state.calibMode = btn.dataset.calibMode;
            renderAllAnalyticsCharts();
        });
    });

    document.querySelectorAll('[data-bench-mode]').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('[data-bench-mode]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            state.benchMode = btn.dataset.benchMode;
            renderAllAnalyticsCharts();
        });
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
        const isGrouped = key === 'grouped_yolov8n';
        const p3Rect = state.analytics?.phase3_comparison?.validation_rect_true;
        const delta = p3Rect?.delta;

        if (metricsTitle) {
            if (isBaseline) metricsTitle.textContent = 'Verified Baseline Model Evaluation';
            else if (isGrouped) metricsTitle.textContent = 'Grouped-Split YOLOv8n Evaluation (10 Epochs, Zero-Leakage)';
            else metricsTitle.textContent = 'Experiment B Model Validation Profile (17/30 Epochs)';
        }
        if (metricsSubtitle) {
            if (isBaseline) metricsSubtitle.textContent = 'YOLOv8n production default across 341 validation images (374 instances); see Phase 3 comparison and Phase 4 evaluation below.';
            else if (isGrouped) metricsSubtitle.textContent = 'Fresh YOLOv8n trained cleanly on artifacts/yolo_dataset_video_grouped/ (0 shared ROV video IDs).';
            else metricsSubtitle.textContent = 'Partially trained Experiment B candidate (stopped at Epoch 17/30 on CPU); deltas reflect identical Phase 3 rect=True validation vs Baseline.';
        }
        if (metricsStatusBadge) {
            if (isBaseline) metricsStatusBadge.textContent = 'Status: Baseline Default';
            else if (isGrouped) metricsStatusBadge.textContent = 'Status: Grouped Split (10 Epochs)';
            else metricsStatusBadge.textContent = 'Status: Experiment B (17/30 Epochs)';
        }
        if (metricPrecision && info.precision != null) metricPrecision.textContent = `${(info.precision * 100).toFixed(2)}%`;
        if (metricRecall && info.recall != null) metricRecall.textContent = `${(info.recall * 100).toFixed(2)}%`;
        if (metricMap50 && info.map50 != null) metricMap50.textContent = `${(info.map50 * 100).toFixed(2)}%`;
        if (metricMap5095 && info.map50_95 != null) metricMap5095.textContent = `${(info.map50_95 * 100).toFixed(2)}%`;

        const setDelta = (el, val) => {
            if (!el) return;
            if (isBaseline || !delta || val == null) {
                el.textContent = 'Default';
                el.className = 'kpi-delta';
            } else {
                const pp = (val * 100).toFixed(2);
                el.textContent = `${val >= 0 ? '+' : ''}${pp} pp vs Base`;
                el.className = `kpi-delta ${val >= 0 ? 'positive' : ''}`;
            }
        };
        setDelta(kpiDeltaPrecision, delta?.precision);
        setDelta(kpiDeltaRecall, delta?.recall);
        setDelta(kpiDeltaMap50, delta?.mAP50);
        setDelta(kpiDeltaMap5095, delta?.['mAP50-95']);

        if (metricsEpochs && info.training_epochs != null) {
            if (isBaseline) metricsEpochs.textContent = `${info.training_epochs} / 10 Epochs (CPU)`;
            else if (isGrouped) metricsEpochs.textContent = `${info.training_epochs} / 10 Epochs (Video-Grouped CPU)`;
            else metricsEpochs.textContent = `${info.training_epochs} / 30 Epochs (Stopped Early)`;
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
                : 'Partially trained candidate; tune confidence to 0.45-0.49 to reduce low-threshold FPs.');
        }
    }

    async function selectModel(modelKey, fetchFromApi = true) {
        state.selectedModelKey = modelKey;
        if (imageModelSelect && imageModelSelect.value !== modelKey) imageModelSelect.value = modelKey;
        if (videoModelSelect && videoModelSelect.value !== modelKey) videoModelSelect.value = modelKey;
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
            updateMetricsTabFromInfo({ ...local, active_model_key: modelKey, device: state.activeDevice });
        }
    }

    if (imageModelSelect) imageModelSelect.addEventListener('change', e => selectModel(e.target.value, true));
    if (videoModelSelect) videoModelSelect.addEventListener('change', e => selectModel(e.target.value, true));

    // -------------------------------------------------------------------------
    // System Initialization
    // -------------------------------------------------------------------------
    async function initSystem() {
        applyTheme(state.theme, false);

        try {
            const [healthRes, infoRes, analyticsRes] = await Promise.all([
                fetch('/api/v1/health'),
                fetch('/api/v1/model-info'),
                fetch('/api/v1/analytics-summary'),
            ]);

            if (analyticsRes && analyticsRes.ok) {
                const analyticsPayload = await analyticsRes.json();
                state.analytics = {
                    phase3_comparison: analyticsPayload.phase3_comparison || FALLBACK_ANALYTICS.phase3_comparison,
                    phase4_calibration: analyticsPayload.phase4_calibration || FALLBACK_ANALYTICS.phase4_calibration,
                    calibration_disclaimer: analyticsPayload.calibration_disclaimer || FALLBACK_ANALYTICS.calibration_disclaimer,
                    onnx_benchmark: analyticsPayload.onnx_benchmark || FALLBACK_ANALYTICS.onnx_benchmark,
                    split_provenance: analyticsPayload.split_provenance || FALLBACK_ANALYTICS.split_provenance,
                    phase4_evaluation: analyticsPayload.phase4_evaluation || null,
                };
            }

            if (healthRes.ok) {
                const healthData = await healthRes.json();
                state.activeDevice = healthData.device || 'CPU';
                if (healthData.model_loaded) {
                    statusDot.className = 'status-dot active';
                    statusText.textContent = `Model Online (${state.activeDevice})`;
                } else {
                    statusDot.className = 'status-dot error';
                    statusText.textContent = 'Model Degraded';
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
                    infoData.available_models.forEach(item => { map[item.key] = item; });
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

        renderAllAnalyticsCharts();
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
                videoSamples.forEach(sample => {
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
    imageDropzone.addEventListener('click', e => {
        if (!e.target.classList.contains('btn-clear')) imageFileInput.click();
    });
    imageDropzone.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            imageFileInput.click();
        }
    });
    imageDropzone.addEventListener('dragover', e => {
        e.preventDefault();
        imageDropzone.classList.add('dragover');
    });
    imageDropzone.addEventListener('dragleave', () => imageDropzone.classList.remove('dragover'));
    imageDropzone.addEventListener('drop', e => {
        e.preventDefault();
        imageDropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) handleImageFile(e.dataTransfer.files[0]);
    });
    imageFileInput.addEventListener('change', e => {
        if (e.target.files.length > 0) handleImageFile(e.target.files[0]);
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
            showBanner(imageInputError, 'error', `Unsupported image format "${ext || 'unknown'}". Allowed formats: ${ALLOWED_IMAGE_EXTS.join(', ')}.`);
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

    imageClearBtn.addEventListener('click', e => {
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
            const res = await fetch('/api/v1/predict/image', { method: 'POST', body: formData });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'Image inference failed.');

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
            detectionsTableBody.innerHTML = `<tr><td colspan="7" style="text-align: center; color: var(--error);">${escapeHtml(err.message)}</td></tr>`;
        } finally {
            btnRunImage.disabled = false;
            imageSpinner.classList.add('hidden');
            btnRunImage.querySelector('.btn-text').textContent = 'Run Plastic Detection';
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
            showBanner(imageAlertBanner, 'success', `Detected ${data.detection_count} plastic object(s) using ${shortModelName(usedKey)} at conf >= ${usedConf}.`);
        } else {
            showBanner(imageAlertBanner, 'warning', `No floating plastic objects detected at confidence >= ${usedConf} using ${shortModelName(usedKey)}. Try lowering the confidence slider or inspecting another sample.`);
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
                        <h5>Geometric &amp; Shape Features</h5>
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
    // Video Upload & Inference
    // -------------------------------------------------------------------------
    videoDropzone.addEventListener('click', e => {
        if (!e.target.classList.contains('btn-clear')) videoFileInput.click();
    });
    videoDropzone.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            videoFileInput.click();
        }
    });
    videoDropzone.addEventListener('dragover', e => {
        e.preventDefault();
        videoDropzone.classList.add('dragover');
    });
    videoDropzone.addEventListener('dragleave', () => videoDropzone.classList.remove('dragover'));
    videoDropzone.addEventListener('drop', e => {
        e.preventDefault();
        videoDropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) handleVideoFile(e.dataTransfer.files[0]);
    });
    videoFileInput.addEventListener('change', e => {
        if (e.target.files.length > 0) handleVideoFile(e.target.files[0]);
    });

    function handleVideoFile(file) {
        hideBanner(videoInputError);
        const ext = getExt(file.name);
        if (!ALLOWED_VIDEO_EXTS.includes(ext)) {
            showBanner(videoInputError, 'error', `Unsupported video format "${ext || 'unknown'}". Allowed formats: ${ALLOWED_VIDEO_EXTS.join(', ')}.`);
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

    videoClearBtn.addEventListener('click', e => {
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

    btnRunVideo.addEventListener('click', async () => {
        hideBanner(videoInputError);
        if (!state.videoFile && !state.selectedVideoSampleId) {
            showBanner(videoInputError, 'warning', 'Please upload a video file or select the sample video first.');
            return;
        }

        const chosenModelKey = videoModelSelect ? videoModelSelect.value : state.selectedModelKey;
        const confVal = videoConfSlider.value;
        const iouVal = videoIouSlider.value;
        const trackingEnabled = enableVideoTrackingCheckbox ? enableVideoTrackingCheckbox.checked : true;

        const formData = new FormData();
        if (state.videoFile) {
            formData.append('file', state.videoFile);
        } else if (state.selectedVideoSampleId) {
            formData.append('sample_id', state.selectedVideoSampleId);
        }
        formData.append('model_key', chosenModelKey);
        formData.append('confidence', confVal);
        formData.append('iou', iouVal);
        formData.append('enable_tracking', trackingEnabled ? 'true' : 'false');

        btnRunVideo.disabled = true;
        videoSpinner.classList.remove('hidden');
        btnRunVideo.querySelector('.btn-text').textContent = 'Processing Video Frames...';
        if (videoProcessingStatus) {
            videoProcessingStatus.textContent = `Running ${shortModelName(chosenModelKey)} on CPU (conf=${parseFloat(confVal).toFixed(2)}, IoU=${parseFloat(iouVal).toFixed(2)})...`;
            videoProcessingStatus.classList.remove('hidden');
        }

        try {
            const res = await fetch('/api/v1/predict/video', { method: 'POST', body: formData });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'Video processing failed.');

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
            btnRunVideo.querySelector('.btn-text').textContent = 'Process Video Feed';
            if (videoProcessingStatus) videoProcessingStatus.classList.add('hidden');
        }
    });

    if (annotatedVideoPlayer) {
        annotatedVideoPlayer.addEventListener('loadedmetadata', () => {
            const dur = Number.isFinite(annotatedVideoPlayer.duration)
                ? `${annotatedVideoPlayer.duration.toFixed(2)}s`
                : 'unknown';
            const dims = (annotatedVideoPlayer.videoWidth && annotatedVideoPlayer.videoHeight)
                ? `${annotatedVideoPlayer.videoWidth}×${annotatedVideoPlayer.videoHeight}`
                : 'video';
            if (statVideoDuration) {
                statVideoDuration.textContent = `${dur} (${dims} • H.264 MP4)`;
            }
        });

        annotatedVideoPlayer.addEventListener('loadeddata', () => {
            if (statVideoDuration && !statVideoDuration.textContent.includes('ready')) {
                statVideoDuration.textContent = `${statVideoDuration.textContent} • ready`;
            }
        });

        annotatedVideoPlayer.addEventListener('canplay', () => {
            annotatedVideoPlayer.controls = true;
        });

        annotatedVideoPlayer.addEventListener('error', () => {
            if (!annotatedVideoPlayer.getAttribute('src')) return;
            const err = annotatedVideoPlayer.error;
            const reasons = {
                1: 'Video playback aborted before completion.',
                2: 'Network error while streaming the processed MP4 output.',
                3: 'Browser failed to decode the processed video stream.',
                4: 'Video codec/container is not supported by this browser.',
            };
            const detail = err && reasons[err.code] ? reasons[err.code] : 'Unable to load processed video stream.';
            if (statVideoDuration) statVideoDuration.textContent = 'Playback error';
            showBanner(videoAlertBanner, 'error', `Playback Error: ${detail}`);
        });
    }

    function renderVideoResults(data) {
        videoPlaceholder.classList.add('hidden');
        videoOutputContainer.classList.remove('hidden');

        const usedKey = data.model_key || state.selectedModelKey;
        const usedConf = (data.confidence_threshold ?? parseFloat(videoConfSlider.value)).toFixed(2);
        const usedIou = (data.iou_threshold ?? parseFloat(videoIouSlider.value)).toFixed(2);
        const trackingEnabled = data.tracking_enabled !== false;
        const uniqueObjects = data.total_unique_objects ?? 0;
        const activeTracks = data.active_tracks ?? 0;
        const avgTrackDuration = Number(data.average_track_duration_s ?? 0).toFixed(2);
        const trackerLabel = trackingEnabled
            ? (String(data.tracker_name || 'bytetrack').toLowerCase() === 'bytetrack' ? 'ByteTrack' : String(data.tracker_name))
            : 'Disabled';

        statVideoFrames.textContent = data.frames_processed;
        statVideoDetections.textContent = data.total_frame_detections ?? data.total_detections;
        statVideoFps.textContent = `${data.processing_fps} FPS`;
        statVideoLatency.textContent = `${data.average_inference_time_ms} ms`;
        if (statVideoUnique) statVideoUnique.textContent = trackingEnabled ? uniqueObjects : '—';
        if (statVideoActiveTracks) statVideoActiveTracks.textContent = trackingEnabled ? activeTracks : '—';
        if (statVideoAvgDuration) statVideoAvgDuration.textContent = trackingEnabled ? `${avgTrackDuration} s` : '—';
        if (statVideoTracker) statVideoTracker.textContent = trackerLabel;
        if (statVideoModel) statVideoModel.textContent = shortModelName(usedKey);
        if (statVideoThresholds) statVideoThresholds.textContent = `conf ${usedConf} • IoU ${usedIou}`;
        if (statVideoDuration) statVideoDuration.textContent = 'Loading video metadata...';

        if (data.total_detections > 0 && trackingEnabled) {
            showBanner(
                videoAlertBanner,
                'success',
                `Processed ${data.frames_processed} frames in ${data.total_processing_time_s}s using ${shortModelName(usedKey)} (${uniqueObjects} unique tracked object(s) across ${data.total_detections} frame detections).`
            );
        } else if (data.total_detections > 0) {
            showBanner(videoAlertBanner, 'success', `Processed ${data.frames_processed} frames in ${data.total_processing_time_s}s using ${shortModelName(usedKey)} (${data.total_detections} cumulative detections).`);
        } else {
            showBanner(videoAlertBanner, 'warning', `Processed ${data.frames_processed} frames using ${shortModelName(usedKey)} with 0 plastic detections at conf >= ${usedConf}.`);
        }

        const sizeDist = data.size_distribution || { small: 0, medium: 0, large: 0 };
        if (videoSizeDistribution && distSmallCount && distMediumCount && distLargeCount) {
            distSmallCount.textContent = sizeDist.small ?? 0;
            distMediumCount.textContent = sizeDist.medium ?? 0;
            distLargeCount.textContent = sizeDist.large ?? 0;
            videoSizeDistribution.classList.toggle('hidden', (data.total_detections ?? 0) === 0);
        }

        const tracks = Array.isArray(data.track_statistics) ? data.track_statistics : [];
        if (videoTrackingTableContainer && videoTrackingTbody) {
            videoTrackingTbody.innerHTML = '';
            if (trackingEnabled && tracks.length > 0) {
                tracks.forEach(trk => {
                    const tr = document.createElement('tr');
                    const avgConfPct = ((Number(trk.average_confidence) || 0) * 100).toFixed(1);
                    const sz = trk.size_category || 'medium';
                    tr.innerHTML = `
                        <td><span class="badge-track-id">ID #${escapeHtml(trk.track_id)}</span></td>
                        <td><span class="badge-size badge-${escapeHtml(sz)}">${escapeHtml(sz)}</span></td>
                        <td class="coord-cell">${escapeHtml(trk.first_frame)}</td>
                        <td class="coord-cell">${escapeHtml(trk.last_frame)}</td>
                        <td class="coord-cell"><strong>${escapeHtml(trk.frames_observed)}</strong></td>
                        <td class="confidence-cell">${avgConfPct}%</td>
                        <td class="coord-cell">${Number(trk.duration_s || 0).toFixed(2)} s</td>
                    `;
                    videoTrackingTbody.appendChild(tr);
                });
                videoTrackingTableContainer.classList.remove('hidden');
            } else {
                videoTrackingTableContainer.classList.add('hidden');
            }
        }

        if (data.output_video_url && annotatedVideoPlayer) {
            annotatedVideoPlayer.pause();
            annotatedVideoPlayer.removeAttribute('src');
            annotatedVideoPlayer.load();

            annotatedVideoPlayer.controls = true;
            annotatedVideoPlayer.muted = true;
            annotatedVideoPlayer.src = data.output_video_url;
            annotatedVideoPlayer.load();
        }

        state.latestVideoSession = data;
        const sid = data.session_id || null;
        if (videoSessionBadge) {
            videoSessionBadge.textContent = sid ? `Session: ${sid}` : 'Session: Unavailable';
        }
        [btnExportVideoCsv, btnExportVideoJson, btnDownloadVideoReport].forEach(btn => {
            if (btn) btn.disabled = !sid;
        });
        hideBanner(videoExportStatus);
        renderVideoAnalyticsCharts(data);
    }

    function renderVideoAnalyticsCharts(data) {
        if (!window.AquaCharts || !data) return;
        const analytics = data.video_analytics || {};
        const timeline = analytics.timeline || data.frame_timeline || [];
        window.AquaCharts.renderVideoTimelineChart('chart-video-timeline', 'legend-video-timeline', timeline);
        window.AquaCharts.renderVideoSizeChart(
            'chart-video-sizes',
            'legend-video-sizes',
            analytics.size_distribution || data.size_distribution,
            analytics.unique_size_distribution || data.unique_size_distribution
        );
        window.AquaCharts.renderVideoHistogramChart(
            'chart-video-durations',
            analytics.duration_histogram || [],
            'Tracked Objects',
            'accentPrimary'
        );
        window.AquaCharts.renderVideoHistogramChart(
            'chart-video-confidences',
            analytics.confidence_histogram || [],
            'Tracked Objects',
            'accentSecondary'
        );
    }

    async function downloadSessionArtifact(btn, endpointSuffix, fallbackFilename, actionLabel) {
        const sid = state.latestVideoSession && state.latestVideoSession.session_id;
        if (!sid) {
            showBanner(videoExportStatus, 'warning', 'Run video analysis first before exporting.');
            return;
        }
        const origText = btn ? btn.textContent : '';
        if (btn) {
            btn.disabled = true;
            btn.textContent = `Exporting...`;
        }
        hideBanner(videoExportStatus);
        try {
            const res = await fetch(`/api/v1/video/sessions/${encodeURIComponent(sid)}${endpointSuffix}`);
            if (!res.ok) {
                let detail = `Export failed (${res.status})`;
                try {
                    const errBody = await res.json();
                    if (errBody && errBody.detail) detail = errBody.detail;
                } catch (_) {}
                throw new Error(detail);
            }
            const blob = await res.blob();
            const disp = res.headers.get('content-disposition') || '';
            const match = disp.match(/filename="([^"]+)"/i);
            const filename = match ? match[1] : fallbackFilename;
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            showBanner(videoExportStatus, 'success', `Downloaded ${actionLabel}: ${filename}`);
        } catch (err) {
            console.error('Export error:', err);
            showBanner(videoExportStatus, 'error', `Export Error: ${err.message}`);
        } finally {
            if (btn) {
                btn.textContent = origText;
                btn.disabled = !(state.latestVideoSession && state.latestVideoSession.session_id);
            }
        }
    }

    if (btnExportVideoCsv) {
        btnExportVideoCsv.addEventListener('click', () => {
            downloadSessionArtifact(btnExportVideoCsv, '/export/csv', 'aquaguard_tracks.csv', 'CSV track table');
        });
    }
    if (btnExportVideoJson) {
        btnExportVideoJson.addEventListener('click', () => {
            downloadSessionArtifact(btnExportVideoJson, '/export/json', 'aquaguard_analytics.json', 'JSON analytics export');
        });
    }
    if (btnDownloadVideoReport) {
        btnDownloadVideoReport.addEventListener('click', () => {
            downloadSessionArtifact(btnDownloadVideoReport, '/report', 'aquaguard_report.html', 'HTML summary report');
        });
    }

    // -------------------------------------------------------------------------
    // Prediction History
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
        if (state.history.length > MAX_HISTORY_ITEMS) state.history = state.history.slice(0, MAX_HISTORY_ITEMS);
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
