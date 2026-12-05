/**
 * AquaGuard AI — Theme-Aware SVG Charting Utilities
 * Renders responsive, zero-dependency vector visualizations for Module 4 Analytics.
 */

window.AquaCharts = (() => {
    const SVG_NS = 'http://www.w3.org/2000/svg';

    function getThemeTokens() {
        const cs = getComputedStyle(document.documentElement);
        const read = (name, fb) => (cs.getPropertyValue(name) || '').trim() || fb;
        return {
            textPrimary: read('--text-primary', '#F1F5F7'),
            textSecondary: read('--text-secondary', '#A8B6C2'),
            textMuted: read('--text-muted', '#7F909E'),
            gridLine: read('--grid-line', 'rgba(168, 182, 194, 0.18)'),
            border: read('--border', '#34434F'),
            accentPrimary: read('--accent-primary', '#43BFA5'),
            accentSecondary: read('--accent-secondary', '#75A9C8'),
            warning: read('--warning', '#E7AD58'),
            error: read('--error', '#E47777'),
            cardBg: read('--bg-card', '#202D38'),
        };
    }

    function el(tag, attrs = {}, text = null) {
        const node = document.createElementNS(SVG_NS, tag);
        Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, String(v)));
        if (text !== null) node.textContent = text;
        return node;
    }

    function escapeHtml(str) {
        return String(str ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
    }

    function showTooltip(evt, title, rows) {
        const tip = document.getElementById('chart-tooltip');
        if (!tip) return;
        tip.innerHTML = `
            <div class="tt-title">${escapeHtml(title)}</div>
            ${rows.map(r => `
                <div class="tt-row">
                    <span>${escapeHtml(r.label)}</span>
                    <strong style="color: ${r.color || 'inherit'}">${escapeHtml(r.value)}</strong>
                </div>
            `).join('')}
        `;
        tip.classList.remove('hidden');

        const margin = 14;
        const rect = tip.getBoundingClientRect();
        let x = evt.clientX + margin;
        let y = evt.clientY - rect.height / 2;
        if (x + rect.width > window.innerWidth - 10) {
            x = evt.clientX - rect.width - margin;
        }
        if (y < 10) y = 10;
        if (y + rect.height > window.innerHeight - 10) {
            y = window.innerHeight - rect.height - 10;
        }
        tip.style.left = `${x}px`;
        tip.style.top = `${y}px`;
    }

    function hideTooltip() {
        const tip = document.getElementById('chart-tooltip');
        if (tip) tip.classList.add('hidden');
    }

    // -------------------------------------------------------------------------
    // Chart 1: Grouped Bar Chart (Baseline vs Experiment B, rect=True)
    // -------------------------------------------------------------------------
    function renderModelComparisonChart(containerId, legendId, phase3Rect) {
        const wrap = document.getElementById(containerId);
        const legendEl = document.getElementById(legendId);
        if (!wrap || !phase3Rect) return;

        const t = getThemeTokens();
        const base = phase3Rect.baseline_10ep;
        const expb = phase3Rect.experiment_B_30ep;

        const categories = [
            { label: 'Precision', b: base.precision, e: expb.precision },
            { label: 'Recall', b: base.recall, e: expb.recall },
            { label: 'mAP@0.5', b: base.mAP50, e: expb.mAP50 },
            { label: 'mAP@0.5:0.95', b: base['mAP50-95'], e: expb['mAP50-95'] },
        ];

        const W = 540;
        const H = 265;
        const pad = { top: 20, right: 16, bottom: 38, left: 48 };
        const plotW = W - pad.left - pad.right;
        const plotH = H - pad.top - pad.bottom;

        const svg = el('svg', { viewBox: `0 0 ${W} ${H}` });

        // Y-axis gridlines (0.0 to 1.0 step 0.2)
        [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(val => {
            const y = pad.top + plotH * (1 - val);
            svg.appendChild(el('line', {
                x1: pad.left,
                y1: y,
                x2: W - pad.right,
                y2: y,
                stroke: t.gridLine,
                'stroke-width': 1,
            }));
            svg.appendChild(el('text', {
                x: pad.left - 8,
                y: y + 4,
                'text-anchor': 'end',
                fill: t.textMuted,
                'font-size': 11,
                'font-family': 'var(--font-mono)',
            }, `${Math.round(val * 100)}%`));
        });

        const groupW = plotW / categories.length;
        const barW = Math.min(34, groupW * 0.28);
        const barGap = 6;

        categories.forEach((cat, idx) => {
            const cx = pad.left + groupW * idx + groupW / 2;
            const bx = cx - barW - barGap / 2;
            const ex = cx + barGap / 2;

            const bH = Math.max(2, cat.b * plotH);
            const eH = Math.max(2, cat.e * plotH);
            const by = pad.top + plotH - bH;
            const ey = pad.top + plotH - eH;

            const deltaPp = ((cat.e - cat.b) * 100).toFixed(2);
            const ttRows = [
                { label: 'Original Baseline (10ep)', value: `${(cat.b * 100).toFixed(2)}%`, color: t.accentSecondary },
                { label: 'Experiment B (17/30ep)', value: `${(cat.e * 100).toFixed(2)}%`, color: t.accentPrimary },
                { label: 'Delta', value: `${cat.e >= cat.b ? '+' : ''}${deltaPp} pp`, color: t.textPrimary },
            ];

            const bRect = el('rect', {
                x: bx,
                y: by,
                width: barW,
                height: bH,
                rx: 4,
                fill: t.accentSecondary,
                opacity: 0.92,
                style: 'cursor: pointer;',
            });
            const eRect = el('rect', {
                x: ex,
                y: ey,
                width: barW,
                height: eH,
                rx: 4,
                fill: t.accentPrimary,
                opacity: 0.95,
                style: 'cursor: pointer;',
            });

            [bRect, eRect].forEach(r => {
                r.addEventListener('mousemove', evt => showTooltip(evt, `${cat.label} (rect=True)`, ttRows));
                r.addEventListener('mouseleave', hideTooltip);
            });

            svg.appendChild(bRect);
            svg.appendChild(eRect);

            // Value labels above bars
            svg.appendChild(el('text', {
                x: bx + barW / 2,
                y: by - 5,
                'text-anchor': 'middle',
                fill: t.textSecondary,
                'font-size': 10,
                'font-family': 'var(--font-mono)',
            }, (cat.b * 100).toFixed(1)));

            svg.appendChild(el('text', {
                x: ex + barW / 2,
                y: ey - 5,
                'text-anchor': 'middle',
                fill: t.accentPrimary,
                'font-size': 10,
                'font-weight': 700,
                'font-family': 'var(--font-mono)',
            }, (cat.e * 100).toFixed(1)));

            // X-axis label
            svg.appendChild(el('text', {
                x: cx,
                y: H - 12,
                'text-anchor': 'middle',
                fill: t.textSecondary,
                'font-size': 11.5,
                'font-weight': 600,
            }, cat.label));
        });

        wrap.innerHTML = '';
        wrap.appendChild(svg);

        if (legendEl) {
            legendEl.innerHTML = `
                <span class="legend-item"><span class="legend-swatch" style="background:${t.accentSecondary}"></span>Original Baseline (10 epochs)</span>
                <span class="legend-item"><span class="legend-swatch" style="background:${t.accentPrimary}"></span>Experiment B (17/30 epochs, stopped early)</span>
            `;
        }
    }

    // -------------------------------------------------------------------------
    // Chart 2: Confidence Threshold Calibration Line Chart
    // -------------------------------------------------------------------------
    function renderThresholdCalibrationChart(containerId, legendId, calibData, mode = 'pr') {
        const wrap = document.getElementById(containerId);
        const legendEl = document.getElementById(legendId);
        if (!wrap || !calibData) return;

        const t = getThemeTokens();
        const baseArr = calibData.baseline || [];
        const expArr = calibData.experiment_b || [];
        const xs = baseArr.map(d => d.confidence);
        if (xs.length === 0) return;

        const seriesList = mode === 'f1'
            ? [
                { name: 'Baseline F1', arr: baseArr, key: 'f1', color: t.accentSecondary, dashed: true },
                { name: 'Experiment B F1', arr: expArr, key: 'f1', color: t.accentPrimary, dashed: false },
            ]
            : [
                { name: 'Baseline Precision', arr: baseArr, key: 'precision', color: t.accentSecondary, dashed: true },
                { name: 'Baseline Recall', arr: baseArr, key: 'recall', color: t.warning, dashed: true },
                { name: 'Exp B Precision', arr: expArr, key: 'precision', color: t.accentPrimary, dashed: false },
                { name: 'Exp B Recall', arr: expArr, key: 'recall', color: t.error, dashed: false },
            ];

        const W = 540;
        const H = 260;
        const pad = { top: 20, right: 20, bottom: 38, left: 48 };
        const plotW = W - pad.left - pad.right;
        const plotH = H - pad.top - pad.bottom;
        const minY = 0.60;
        const maxY = 0.90;

        const svg = el('svg', { viewBox: `0 0 ${W} ${H}` });

        // Horizontal gridlines from 0.60 to 0.90
        [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90].forEach(val => {
            const y = pad.top + plotH * (1 - (val - minY) / (maxY - minY));
            svg.appendChild(el('line', {
                x1: pad.left,
                y1: y,
                x2: W - pad.right,
                y2: y,
                stroke: t.gridLine,
                'stroke-width': 1,
            }));
            svg.appendChild(el('text', {
                x: pad.left - 8,
                y: y + 4,
                'text-anchor': 'end',
                fill: t.textMuted,
                'font-size': 10.5,
                'font-family': 'var(--font-mono)',
            }, `${Math.round(val * 100)}%`));
        });

        const xPos = idx => pad.left + (idx / Math.max(1, xs.length - 1)) * plotW;
        const yPos = val => pad.top + plotH * (1 - (Math.min(maxY, Math.max(minY, val)) - minY) / (maxY - minY));

        // X ticks
        xs.forEach((conf, idx) => {
            const x = xPos(idx);
            svg.appendChild(el('line', {
                x1: x,
                y1: pad.top,
                x2: x,
                y2: pad.top + plotH,
                stroke: t.gridLine,
                'stroke-dasharray': '3 3',
                'stroke-width': 1,
            }));
            svg.appendChild(el('text', {
                x,
                y: H - 12,
                'text-anchor': 'middle',
                fill: t.textSecondary,
                'font-size': 11,
                'font-family': 'var(--font-mono)',
            }, conf.toFixed(2)));
        });

        // Draw lines
        seriesList.forEach(s => {
            const pts = s.arr.map((item, idx) => `${xPos(idx)},${yPos(item[s.key])}`).join(' ');
            const polyAttrs = {
                fill: 'none',
                stroke: s.color,
                'stroke-width': 2.5,
                'stroke-linejoin': 'round',
                'stroke-linecap': 'round',
                points: pts,
            };
            if (s.dashed) polyAttrs['stroke-dasharray'] = '6 4';
            svg.appendChild(el('polyline', polyAttrs));

            s.arr.forEach((item, idx) => {
                svg.appendChild(el('circle', {
                    cx: xPos(idx),
                    cy: yPos(item[s.key]),
                    r: 4,
                    fill: s.color,
                    stroke: t.cardBg,
                    'stroke-width': 1.5,
                }));
            });
        });

        // Hover hit columns for rich comparison tooltip at each threshold
        xs.forEach((conf, idx) => {
            const x = xPos(idx);
            const hit = el('rect', {
                x: x - 28,
                y: pad.top,
                width: 56,
                height: plotH,
                fill: 'transparent',
                style: 'cursor: crosshair;',
            });
            const b = baseArr[idx];
            const e = expArr[idx];
            hit.addEventListener('mousemove', evt => {
                const rows = mode === 'f1'
                    ? [
                        { label: `Base F1 (${b.tp} TP / ${b.fp} FP / ${b.fn} FN)`, value: (b.f1 * 100).toFixed(2) + '%', color: t.accentSecondary },
                        { label: `Exp B F1 (${e.tp} TP / ${e.fp} FP / ${e.fn} FN)`, value: (e.f1 * 100).toFixed(2) + '%', color: t.accentPrimary },
                    ]
                    : [
                        { label: `Base P / R (${b.fp} FP, ${b.fn} FN)`, value: `${(b.precision * 100).toFixed(1)}% / ${(b.recall * 100).toFixed(1)}%`, color: t.accentSecondary },
                        { label: `Exp B P / R (${e.fp} FP, ${e.fn} FN)`, value: `${(e.precision * 100).toFixed(1)}% / ${(e.recall * 100).toFixed(1)}%`, color: t.accentPrimary },
                    ];
                showTooltip(evt, `Confidence = ${conf.toFixed(2)}`, rows);
            });
            hit.addEventListener('mouseleave', hideTooltip);
            svg.appendChild(hit);
        });

        wrap.innerHTML = '';
        wrap.appendChild(svg);

        if (legendEl) {
            legendEl.innerHTML = seriesList.map(s => `
                <span class="legend-item">
                    <span class="legend-line ${s.dashed ? 'dashed' : ''}" style="background:${s.color}; border-color:${s.color}"></span>
                    ${escapeHtml(s.name)}
                </span>
            `).join('');
        }
    }

    // -------------------------------------------------------------------------
    // Chart 3: PyTorch vs ONNX Runtime Split Benchmark Chart
    // -------------------------------------------------------------------------
    function renderRuntimeBenchmarkChart(containerId, legendId, noteId, onnxBench, mode = 'image') {
        const wrap = document.getElementById(containerId);
        const legendEl = document.getElementById(legendId);
        const noteEl = document.getElementById(noteId);
        if (!wrap || !onnxBench) return;

        const t = getThemeTokens();
        const W = 540;
        const H = 260;
        const pad = { top: 20, right: 20, bottom: 38, left: 54 };
        const plotW = W - pad.left - pad.right;
        const plotH = H - pad.top - pad.bottom;

        let groups = [];
        let maxVal = 120;
        let unitLabel = '';
        let noteText = '';

        if (mode === 'video') {
            const vb = onnxBench.video_benchmark;
            const pt = vb.pytorch;
            const ox = vb.onnx;
            groups = [
                { label: 'Avg Latency (ms/frame)', pt: pt.average_inference_time_ms, ox: ox.average_inference_time_ms, unit: 'ms' },
                { label: 'Processing FPS', pt: pt.processing_fps, ox: ox.processing_fps, unit: 'FPS' },
                { label: 'Total Clip Time (s)', pt: pt.total_processing_time_s, ox: ox.total_processing_time_s, unit: 's' },
            ];
            maxVal = 85;
            unitLabel = 'Value';
            noteText = `Condition: 30-frame 480×270 clip (synthetic_test.mp4) on CPU (${pt.total_detections} detections matched). Separate from 640×640 image benchmark.`;
        } else {
            const ib = onnxBench.image_benchmark;
            const pt = ib.pytorch;
            const ox = ib.onnx;
            groups = [
                { label: 'Avg Latency (ms)', pt: pt.avg_inference_latency_ms, ox: ox.avg_inference_latency_ms, unit: 'ms' },
                { label: 'Model Load (ms)', pt: pt.model_load_time_ms, ox: ox.model_load_time_ms, unit: 'ms' },
                { label: 'RSS Memory Δ (MB)', pt: pt.rss_delta_mb, ox: ox.rss_delta_mb, unit: 'MB' },
                { label: 'Throughput (FPS)', pt: pt.fps, ox: ox.fps, unit: 'FPS' },
            ];
            maxVal = 300;
            noteText = `Condition: 25 images, identical 640×640 letterboxed BGR, warmup=5 on CPU (100% box/count agreement; RSS Δ lower on ONNX: 82.6 MB vs 182.1 MB).`;
        }

        const svg = el('svg', { viewBox: `0 0 ${W} ${H}` });
        const ticks = 5;
        for (let i = 0; i <= ticks; i++) {
            const val = (maxVal / ticks) * i;
            const y = pad.top + plotH * (1 - val / maxVal);
            svg.appendChild(el('line', {
                x1: pad.left,
                y1: y,
                x2: W - pad.right,
                y2: y,
                stroke: t.gridLine,
                'stroke-width': 1,
            }));
            svg.appendChild(el('text', {
                x: pad.left - 8,
                y: y + 4,
                'text-anchor': 'end',
                fill: t.textMuted,
                'font-size': 10.5,
                'font-family': 'var(--font-mono)',
            }, Math.round(val)));
        }

        const groupW = plotW / groups.length;
        const barW = Math.min(32, groupW * 0.27);
        const barGap = 6;

        groups.forEach((g, idx) => {
            const cx = pad.left + groupW * idx + groupW / 2;
            const px = cx - barW - barGap / 2;
            const ox = cx + barGap / 2;

            const pH = Math.max(2, (g.pt / maxVal) * plotH);
            const oH = Math.max(2, (g.ox / maxVal) * plotH);
            const py = pad.top + plotH - pH;
            const oy = pad.top + plotH - oH;

            const ttRows = [
                { label: 'PyTorch (.pt)', value: `${g.pt} ${g.unit}`, color: t.accentPrimary },
                { label: 'ONNX Runtime (.onnx)', value: `${g.ox} ${g.unit}`, color: t.accentSecondary },
            ];

            const pRect = el('rect', { x: px, y: py, width: barW, height: pH, rx: 4, fill: t.accentPrimary, style: 'cursor:pointer;' });
            const oRect = el('rect', { x: ox, y: oy, width: barW, height: oH, rx: 4, fill: t.accentSecondary, style: 'cursor:pointer;' });
            [pRect, oRect].forEach(r => {
                r.addEventListener('mousemove', evt => showTooltip(evt, g.label, ttRows));
                r.addEventListener('mouseleave', hideTooltip);
            });

            svg.appendChild(pRect);
            svg.appendChild(oRect);

            svg.appendChild(el('text', {
                x: px + barW / 2,
                y: py - 5,
                'text-anchor': 'middle',
                fill: t.accentPrimary,
                'font-size': 9.8,
                'font-weight': 700,
                'font-family': 'var(--font-mono)',
            }, String(g.pt)));

            svg.appendChild(el('text', {
                x: ox + barW / 2,
                y: oy - 5,
                'text-anchor': 'middle',
                fill: t.accentSecondary,
                'font-size': 9.8,
                'font-weight': 700,
                'font-family': 'var(--font-mono)',
            }, String(g.ox)));

            svg.appendChild(el('text', {
                x: cx,
                y: H - 12,
                'text-anchor': 'middle',
                fill: t.textSecondary,
                'font-size': 10.5,
                'font-weight': 600,
            }, g.label));
        });

        wrap.innerHTML = '';
        wrap.appendChild(svg);

        if (legendEl) {
            legendEl.innerHTML = `
                <span class="legend-item"><span class="legend-swatch" style="background:${t.accentPrimary}"></span>PyTorch Baseline (best.pt)</span>
                <span class="legend-item"><span class="legend-swatch" style="background:${t.accentSecondary}"></span>ONNX Runtime (best.onnx)</span>
            `;
        }
        if (noteEl) {
            noteEl.textContent = noteText;
        }
    }

    return {
        renderModelComparisonChart,
        renderThresholdCalibrationChart,
        renderRuntimeBenchmarkChart,
        hideTooltip,
    };
})();
