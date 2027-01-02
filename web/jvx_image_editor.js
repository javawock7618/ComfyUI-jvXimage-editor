import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

function apiUrl(route) {
    const normalized = String(route || "").startsWith("/") ? String(route) : `/${String(route || "")}`;
    if (api && typeof api.apiURL === "function") return api.apiURL(normalized);
    return `/api${normalized}`;
}

function fetchComfyApi(route, options) {
    const normalized = String(route || "").startsWith("/") ? String(route) : `/${String(route || "")}`;
    if (api && typeof api.fetchApi === "function") return api.fetchApi(normalized, options);
    return fetch(`/api${normalized}`, options);
}

const EXT_NAME = "jvX_Image_Editor.Studio";
const NODE_NAME = "jvX_Image_Editor";
const PROP_KEY = "jvxImageEditorState";

const MIN_W = 540;
const MIN_H = 380;
const MIN_DOM_W = 540;
const MIN_DOM_H = 260;
const MAX_W = 2600;
const MAX_H = 2200;
const DEFAULT_W = 1040;
const DEFAULT_H = 680;

const BBOX_COLORS = [
    "#ef4444", "#3b82f6", "#22c55e", "#eab308",
    "#a855f7", "#06b6d4", "#f97316", "#ec4899",
];

const BBOX_ACTIONS = [
    ["edit", "Add / Edit"],
    ["remove", "Remove"],
    ["replace", "Replace"],
];

function bboxPromptPlaceholder(action, hasRef = false) {
    if (action === "remove") return "Optional target (e.g. bird) — leave blank to remove all inside box...";
    if (hasRef) {
        return "Optional pose/action (e.g. standing, smiling, full body) — leave blank to auto-place...";
    }
    if (action === "replace") return "What to replace with (e.g. airplane, red sports car)...";
    return "Describe what to add/edit (or e.g. delete bird)...";
}

const BLEND_MODES = [
    ["normal", "Normal"],
    ["multiply", "Multiply"],
    ["screen", "Screen"],
    ["overlay", "Overlay"],
    ["darken", "Darken"],
    ["lighten", "Lighten"],
    ["add", "Add"],
];

const ASPECT_PRESETS = [
    ["1:1", 1, 1],
    ["2:1", 2, 1],
    ["16:9", 16, 9],
    ["9:16", 9, 16],
    ["4:3", 4, 3],
    ["3:2", 3, 2],
    ["2:3", 2, 3],
];

const MAX_CANVAS_DIM = 8192;
const MP_PRESETS = [0.5, 1.0, 1.5, 2.0];

const BACKEND_PROFILES = {
    qwen21: {
        id: "qwen21",
        nodeType: "jvX_Backend_QwenImage21",
        name: "Qwen-Image-2.1",
        short: "Qwen 2.1",
        color: "#38bdf8",
        steps: 8,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        multiple: 8,
        guideMode: "annotated",
        supportsNegative: true,
        mpPresets: [0.5, 1.0, 1.5, 2.0],
        maxDim: 4096,
        draftScale: 0.25,
        draftSteps: 3,
        maxAzimuth: 45,
        minElevation: -60,
        maxElevation: 90,
        angleMode: "pan_outpaint",
    },
    qwen_edit_2511: {
        id: "qwen_edit_2511",
        nodeType: "jvX_Backend_QwenEdit2511",
        name: "Qwen-Image-Edit-2511",
        short: "Qwen 2511",
        color: "#10b981",
        steps: 4,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        multiple: 16,
        guideMode: "coords",
        supportsNegative: true,
        mpPresets: [0.5, 1.0, 1.5, 2.0],
        maxDim: 4096,
        draftScale: 0.25,
        draftSteps: 2,
        maxAzimuth: 180,
        minElevation: -60,
        maxElevation: 90,
        angleMode: "native_360",
    },
    minimax_h3: {
        id: "minimax_h3",
        nodeType: "jvX_Backend_MiniMaxH3",
        name: "MiniMax-H3-Image",
        short: "MiniMax H3",
        color: "#a855f7",
        steps: 6,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        multiple: 32,
        guideMode: "coords",
        supportsNegative: false,
        mpPresets: [4.0, 8.0, 12.0, 16.0],
        maxDim: 8192,
        draftScale: 0.25,
        draftSteps: 2,
        maxAzimuth: 180,
        minElevation: -60,
        maxElevation: 90,
        angleMode: "native_360",
    },
    flux3_klein: {
        id: "flux3_klein",
        nodeType: "jvX_Backend_Flux3Klein",
        name: "FLUX 3 Image Klein",
        short: "FLUX 3 Klein",
        color: "#f59e0b",
        steps: 16,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        multiple: 16,
        guideMode: "coords",
        supportsNegative: false,
        mpPresets: [0.5, 1.0, 1.5, 2.0],
        maxDim: 4096,
        draftScale: 0.25,
        draftSteps: 3,
        maxAzimuth: 45,
        minElevation: -60,
        maxElevation: 90,
        angleMode: "pan_outpaint",
    },
    ideogram_46: {
        id: "ideogram_46",
        nodeType: "jvX_Backend_Ideogram46",
        name: "Ideogram 4.6 dev",
        short: "Ideogram 4.6",
        color: "#ec4899",
        steps: 12,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        multiple: 32,
        guideMode: "coords",
        supportsNegative: false,
        mpPresets: [1.0, 2.0, 4.0, 8.0],
        maxDim: 4096,
        draftScale: 0.25,
        draftSteps: 4,
        maxAzimuth: 180,
        minElevation: -60,
        maxElevation: 90,
        angleMode: "native_360",
    },
    moss_image: {
        id: "moss_image",
        nodeType: "jvX_Backend_MossImage",
        name: "MOSS-Image (T2I / Edit LoRA)",
        short: "MOSS-Image",
        color: "#22c55e",
        steps: 25,
        cfg: 2.5,
        sampler: "er_sde",
        scheduler: "simple",
        multiple: 16,
        guideMode: "coords",
        supportsNegative: true,
        mpPresets: [0.5, 1.0, 1.5, 2.0],
        maxDim: 4096,
        draftScale: 0.25,
        draftSteps: 8,
        maxAzimuth: 45,
        minElevation: -60,
        maxElevation: 90,
        angleMode: "none",
        supportsCharSheet: false,
    },
    krea2: {
        id: "krea2",
        nodeType: "jvX_Backend_Krea2",
        name: "Krea 2 (T2I / Qwen-Edit-Plus Ref)",
        short: "Krea 2",
        color: "#06b6d4",
        steps: 8,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        multiple: 16,
        guideMode: "coords",
        supportsNegative: true,
        mpPresets: [1.0, 1.5, 2.0, 4.0],
        maxDim: 4096,
        draftScale: 0.25,
        draftSteps: 3,
        maxAzimuth: 45,
        minElevation: -60,
        maxElevation: 90,
        angleMode: "none",
        supportsCharSheet: false,
    },
    canvas_only: {
        id: "canvas_only",
        nodeType: "",
        name: "Canvas Only (No Backend)",
        short: "Canvas Only",
        color: "#94a3b8",
        steps: 8,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        multiple: 8,
        guideMode: "auto",
        supportsNegative: true,
        mpPresets: [0.5, 1.0, 1.5, 2.0],
        maxDim: 8192,
        draftScale: 0.25,
        draftSteps: 1,
        maxAzimuth: 45,
        minElevation: -60,
        maxElevation: 90,
        angleMode: "none",
    },
};

function _getGraphLink(graph, linkId) {
    if (!graph || linkId == null) return null;
    if (typeof graph.getLink === "function") {
        const lk = graph.getLink(linkId);
        if (lk) return lk;
    }
    if (graph._links && typeof graph._links.get === "function") {
        const lk = graph._links.get(linkId);
        if (lk) return lk;
    }
    const links = graph.links;
    if (!links) return null;
    return (typeof links.get === "function") ? links.get(linkId) : links[linkId];
}

function _getGraphNodeById(graph, id) {
    if (!graph || id == null) return null;
    if (typeof graph.getNodeById === "function") return graph.getNodeById(id);
    return (graph._nodes || []).find((n) => n && n.id === id) || null;
}

function _getNodeClassName(n) {
    if (!n) return "";
    return String(
        n.comfyClass ||
        n.type ||
        n.constructor?.comfyClass ||
        n.properties?.["Node name for S&R"] ||
        ""
    ).trim();
}

function _matchBackendProfileForNode(n) {
    if (!n || n.mode === 2) return null; // skip muted backend nodes
    const candidates = [
        n.comfyClass,
        n.type,
        n.constructor?.comfyClass,
        n.properties?.["Node name for S&R"],
    ]
        .filter(Boolean)
        .map((s) => String(s).trim());
    for (const prof of Object.values(BACKEND_PROFILES)) {
        if (prof.nodeType && candidates.includes(prof.nodeType)) return prof;
    }
    return null;
}

function _readBooleanControlValue(upNode, graph, widgetIdx, depth = 0) {
    if (!upNode || depth > 4) return null;
    const inputs = Array.isArray(upNode.inputs) ? upNode.inputs : [];
    const widgets = Array.isArray(upNode.widgets) ? upNode.widgets : [];
    const w = widgetIdx >= 0 ? widgets[widgetIdx] : null;
    const wName = String(w?.name || "").toLowerCase();

    // Check if this boolean control is driven by an upstream linked node (e.g. PrimitiveBoolean)
    const linkedBoolInp = inputs.find((inp) => {
        if (!inp || inp.link == null) return false;
        const nm = String(inp.name || "").toLowerCase();
        return (wName && nm === wName) || nm === "select_b" || nm === "switch" || nm === "boolean" || nm === "select_true";
    });
    if (linkedBoolInp && graph) {
        const lk = _getGraphLink(graph, linkedBoolInp.link);
        const src = lk ? _getGraphNodeById(graph, lk.origin_id) : null;
        if (src && Array.isArray(src.widgets) && src.widgets.length > 0) {
            const sv = src.widgets[0]?.value;
            if (typeof sv === "boolean") return sv;
            if (sv === 0 || sv === 1 || sv === "true" || sv === "false") {
                return sv === true || sv === 1 || sv === "true";
            }
        }
    }
    if (w) {
        const val = w.value !== undefined ? w.value : upNode.widgets_values?.[widgetIdx];
        if (val !== undefined) return Boolean(val);
    }
    return null;
}

function _resolveVirtualSetNodeInput(getNode, graph) {
    if (!getNode || !graph) return null;
    const cls = _getNodeClassName(getNode).toLowerCase();
    if (!cls.includes("getnode") && cls !== "get_node" && cls !== "easy getnode") return null;
    const nameVal = String(
        getNode.widgets?.[0]?.value ?? getNode.widgets_values?.[0] ?? getNode.title ?? ""
    ).trim();
    if (!nameVal) return null;
    const allNodes = Array.isArray(graph._nodes) ? graph._nodes : [];
    for (const cand of allNodes) {
        if (!cand || cand === getNode || cand.mode === 2) continue;
        const cCls = _getNodeClassName(cand).toLowerCase();
        if (!cCls.includes("setnode") && cCls !== "set_node" && cCls !== "easy setnode") continue;
        const cName = String(
            cand.widgets?.[0]?.value ?? cand.widgets_values?.[0] ?? cand.title ?? ""
        ).trim();
        if (cName === nameVal) {
            const linked = (cand.inputs || []).find((i) => i && i.link != null);
            if (linked) return linked;
        }
    }
    return null;
}

function _pickUpstreamBackendInput(upNode, graph, originSlot = 0) {
    // 0) Wireless GetNode -> matching SetNode input
    const virtualInp = _resolveVirtualSetNodeInput(upNode, graph);
    if (virtualInp) return { matched: true, input: virtualInp };

    const inputs = Array.isArray(upNode?.inputs) ? upNode.inputs : [];
    if (!inputs.length) return { matched: false, input: null };

    const widgets = Array.isArray(upNode?.widgets) ? upNode.widgets : [];
    const getWidgetVal = (w, idx) => (w && w.value !== undefined ? w.value : upNode?.widgets_values?.[idx]);
    const upCls = _getNodeClassName(upNode).toLowerCase();

    // Data-carrying inputs (exclude pure control/selector widgets unless they are the only inputs)
    const dataInputs = inputs.filter((inp) => {
        if (!inp) return false;
        const nm = String(inp.name || "").toLowerCase();
        if (nm === "select_b" || nm === "switch" || nm === "boolean" || nm === "select_true") return false;
        if (inp.widget) {
            const t = String(inp.type || "").toUpperCase();
            if (t === "BOOLEAN" || t === "INT" || t === "FLOAT" || t === "COMBO" || t === "STRING") return false;
        }
        return true;
    });
    const candInputs = dataInputs.length ? dataInputs : inputs;

    // 0.5) jvX_MultiSwitch: select_b chooses *_a vs *_b for the matching output slot index
    if (upCls === "jvx_multiswitch" || inputs.some((i) => i && /^.+?_(a|b)$/i.test(String(i.name || "")))) {
        const sbIdx = widgets.findIndex((w) => String(w?.name || "").toLowerCase() === "select_b");
        const sbVal = _readBooleanControlValue(upNode, graph, sbIdx);
        const wantSuffix = sbVal ? "_b" : "_a";
        const suffixed = candInputs.filter((i) => String(i?.name || "").toLowerCase().endsWith(wantSuffix));
        if (suffixed.length > 0) {
            const slotIdx = Math.max(0, Math.min(suffixed.length - 1, Number(originSlot) || 0));
            return { matched: true, input: suffixed[slotIdx] };
        }
    }

    // 1) Boolean switch (e.g. ComfySwitchNode: switch -> on_true / on_false)
    const boolWIdx = widgets.findIndex((w) => {
        const wn = String(w?.name || "").toLowerCase();
        return wn === "switch" || wn === "boolean" || wn === "select_true" || wn === "select_b" || w?.type === "toggle";
    });
    const hasBoolInp = inputs.some((i) => {
        const nm = String(i?.name || "").toLowerCase();
        return nm === "switch" || nm === "boolean" || nm === "select_true" || nm === "select_b";
    });
    if (boolWIdx >= 0 || hasBoolInp) {
        const bvRes = _readBooleanControlValue(upNode, graph, boolWIdx);
        if (bvRes !== null) {
            const bv = Boolean(bvRes);
            const wantName = bv ? "on_true" : "on_false";
            const hit = inputs.find((i) => i && String(i.name || "").toLowerCase() === wantName);
            if (hit) return { matched: true, input: hit };
            if (candInputs.length >= 2) {
                return { matched: true, input: bv ? candInputs[1] : candInputs[0] };
            }
        }
    }

    // 2) Named / Indexed selector widget (e.g. BranchNode `branch`, ImpactSwitch `select`, LazySwitch / easy anythingIndexSwitch `index`)
    const selectorPriority = ["branch", "select", "index", "input", "active", "which", "slot", "choice", "mode"];
    let selWIdx = -1;
    for (const key of selectorPriority) {
        const idx = widgets.findIndex((w) => String(w?.name || "").toLowerCase() === key);
        if (idx >= 0) {
            selWIdx = idx;
            break;
        }
    }
    if (selWIdx < 0) {
        selWIdx = widgets.findIndex((w) => {
            const wn = String(w?.name || "").toLowerCase();
            return selectorPriority.some((k) => wn.includes(k));
        });
    }

    if (selWIdx >= 0) {
        const rawVal = getWidgetVal(widgets[selWIdx], selWIdx);
        if (rawVal != null && rawVal !== "") {
            const strVal = String(rawVal).trim();
            const lowVal = strVal.toLowerCase();

            // 2a) Match input by exact label / localized_name / name (handles BranchNode custom labels like "Moss-Image")
            const exact = candInputs.find((i) =>
                i && (i.label === strVal || i.localized_name === strVal || i.name === strVal)
            );
            if (exact) return { matched: true, input: exact };

            const ciHit = candInputs.find((i) =>
                i && (
                    String(i.label || "").trim().toLowerCase() === lowVal ||
                    String(i.localized_name || "").trim().toLowerCase() === lowVal ||
                    String(i.name || "").trim().toLowerCase() === lowVal
                )
            );
            if (ciHit) return { matched: true, input: ciHit };

            // 2b) Numeric index (0-based or 1-based: value0..N, input0..N, input_1..N, branch1..N, on_1..N)
            const numVal = Number(rawVal);
            if (Number.isInteger(numVal)) {
                const bySuffix = candInputs.find((i) => {
                    const nm = String(i?.name || "").toLowerCase();
                    return (
                        nm === `branch${numVal}` ||
                        nm === `branch_${numVal}` ||
                        nm === `input_${numVal}` ||
                        nm === `input${numVal}` ||
                        nm === `value_${numVal}` ||
                        nm === `value${numVal}` ||
                        nm === `in_${numVal}` ||
                        nm === `in${numVal}` ||
                        nm === `opt_${numVal}` ||
                        nm === `opt${numVal}` ||
                        nm === `on_${numVal}`
                    );
                });
                if (bySuffix) return { matched: true, input: bySuffix };
                // Detect 0-based naming (value0, input0, in0, input_0, etc.)
                const hasZeroName = candInputs.some((i) => /(?:^|[^0-9])0$/.test(String(i?.name || "")));
                const idx0 = hasZeroName ? numVal : (numVal >= 1 && numVal <= candInputs.length ? numVal - 1 : numVal);
                if (idx0 >= 0 && idx0 < candInputs.length) {
                    return { matched: true, input: candInputs[idx0] };
                }
            }
        }
    }

    // 3) Fallback (Reroute, rgthree Any Switch, Bypassed node): first connected branch that resolves to a non-muted node
    const linkedCands = candInputs.filter((i) => i && i.link != null);
    if (!linkedCands.length) return { matched: false, input: null };

    const isBranchActive = (linkId, depth = 0, seen = new Set()) => {
        if (linkId == null || depth > 8) return false;
        const lObj = _getGraphLink(graph, linkId);
        const oNode = lObj ? _getGraphNodeById(graph, lObj.origin_id) : null;
        if (!oNode || seen.has(oNode.id)) return false;
        if (oNode.mode === 2) return false; // Muted
        seen.add(oNode.id);
        if (_matchBackendProfileForNode(oNode)) return true;
        const oCls = _getNodeClassName(oNode).toLowerCase();
        if (oCls.includes("reroute") || oNode.mode === 4) {
            const up = (oNode.inputs || []).find((x) => x && x.link != null);
            return up ? isBranchActive(up.link, depth + 1, seen) : false;
        }
        return true;
    };

    for (const cInp of linkedCands) {
        if (isBranchActive(cInp.link)) {
            return { matched: true, input: cInp };
        }
    }
    return { matched: true, input: linkedCands[0] };
}

function detectConnectedBackendProfile(node) {
    try {
        if (!node || !Array.isArray(node.inputs) || !node.graph) return BACKEND_PROFILES.canvas_only;
        const inp = node.inputs.find((i) => i && i.name === "backend");
        if (!inp || inp.link == null) return BACKEND_PROFILES.canvas_only;

        const graph = node.graph;
        const visited = new Set([node.id]);
        let curLinkId = inp.link;
        let firstUnknownType = "";

        for (let depth = 0; depth < 24 && curLinkId != null; depth++) {
            const linkObj = _getGraphLink(graph, curLinkId);
            if (!linkObj) break;
            const originNode = _getGraphNodeById(graph, linkObj.origin_id);
            if (!originNode || visited.has(originNode.id)) break;
            visited.add(originNode.id);

            // If a direct backend node is muted, treat as disconnected (Canvas Only)
            if (originNode.mode === 2) {
                return BACKEND_PROFILES.canvas_only;
            }

            const matchedProf = _matchBackendProfileForNode(originNode);
            if (matchedProf) return matchedProf;

            const oType = _getNodeClassName(originNode);
            if (!firstUnknownType && oType) firstUnknownType = oType;

            const picked = _pickUpstreamBackendInput(originNode, graph, linkObj.origin_slot ?? 0);
            if (!picked.matched) break;
            if (!picked.input || picked.input.link == null) {
                // Active branch/switch slot is explicitly unconnected -> treat as Canvas Only
                return BACKEND_PROFILES.canvas_only;
            }
            curLinkId = picked.input.link;
        }

        if (!firstUnknownType) return BACKEND_PROFILES.canvas_only;
        return {
            ...BACKEND_PROFILES.qwen21,
            id: "custom",
            name: firstUnknownType,
            short: firstUnknownType.replace(/^jvX_Backend_/, ""),
            color: "#14b8a6",
        };
    } catch {
        return BACKEND_PROFILES.canvas_only;
    }
}

const DEFAULT_COLOR_GRADE = {
    exposure: 0.0,
    contrast: 0.0,
    highlights: 0.0,
    shadows: 0.0,
    saturation: 0.0,
    temperature: 0.0,
    tint: 0.0,
    gamma: 1.0,
    sharpness: 0.0,
    vignette: 0.0,
};

const OUTPUT_COLOR_PRESETS = [
    ["Reset", { ...DEFAULT_COLOR_GRADE }],
    ["Vivid", { ...DEFAULT_COLOR_GRADE, contrast: 18, saturation: 22, highlights: -10, shadows: 12, sharpness: 18 }],
    ["Warm Film", { ...DEFAULT_COLOR_GRADE, exposure: 0.08, contrast: 12, shadows: 15, highlights: -18, temperature: 22, tint: 6, saturation: -8, vignette: 24 }],
    ["Cool Crisp", { ...DEFAULT_COLOR_GRADE, contrast: 16, highlights: 8, temperature: -18, tint: -4, saturation: 6, sharpness: 22 }],
    ["B&W", { ...DEFAULT_COLOR_GRADE, contrast: 28, highlights: 12, shadows: -10, saturation: -100, vignette: 22 }],
    ["Soft Matte", { ...DEFAULT_COLOR_GRADE, contrast: -14, shadows: 24, highlights: -16, saturation: -12, gamma: 1.06 }],
];

function normalizeColorGrade(raw) {
    const src = (raw && typeof raw === "object") ? raw : {};
    const n = (k, lo, hi, def) => {
        const v = Number(src[k]);
        return Number.isFinite(v) ? clamp(v, lo, hi) : def;
    };
    return {
        exposure: Number(n("exposure", -2.0, 2.0, 0.0).toFixed(2)),
        contrast: Math.round(n("contrast", -100, 100, 0)),
        highlights: Math.round(n("highlights", -100, 100, 0)),
        shadows: Math.round(n("shadows", -100, 100, 0)),
        saturation: Math.round(n("saturation", -100, 100, 0)),
        temperature: Math.round(n("temperature", -100, 100, 0)),
        tint: Math.round(n("tint", -100, 100, 0)),
        gamma: Number(n("gamma", 0.5, 2.0, 1.0).toFixed(2)),
        sharpness: Math.round(n("sharpness", 0, 100, 0)),
        vignette: Math.round(n("vignette", -100, 100, 0)),
    };
}

function isColorGradeActive(cfg) {
    if (!cfg || typeof cfg !== "object" || cfg.enabled === false) return false;
    const c = normalizeColorGrade(cfg);
    return (
        Math.abs(c.exposure) > 0.001 ||
        Math.abs(c.contrast) > 0.2 ||
        Math.abs(c.highlights) > 0.2 ||
        Math.abs(c.shadows) > 0.2 ||
        Math.abs(c.saturation) > 0.2 ||
        Math.abs(c.temperature) > 0.2 ||
        Math.abs(c.tint) > 0.2 ||
        Math.abs(c.gamma - 1.0) > 0.001 ||
        c.sharpness > 0.2 ||
        Math.abs(c.vignette) > 0.2
    );
}

function colorGradeSig(cfg) {
    if (!isColorGradeActive(cfg)) return "neutral";
    const c = normalizeColorGrade(cfg);
    return `${c.exposure}|${c.contrast}|${c.highlights}|${c.shadows}|${c.saturation}|${c.temperature}|${c.tint}|${c.gamma}|${c.sharpness}|${c.vignette}`;
}

function renderGradedCanvasFromSource(srcImg, cfg, maxEdge = 1280) {
    const sw = srcImg.naturalWidth || srcImg.width || 0;
    const sh = srcImg.naturalHeight || srcImg.height || 0;
    if (sw <= 0 || sh <= 0) return null;
    const sc = Math.min(1, maxEdge / Math.max(sw, sh, 1));
    const w = Math.max(1, Math.round(sw * sc));
    const h = Math.max(1, Math.round(sh * sc));
    const outCanvas = document.createElement("canvas");
    outCanvas.width = w;
    outCanvas.height = h;
    const octx = outCanvas.getContext("2d", { willReadFrequently: true });
    octx.drawImage(srcImg, 0, 0, w, h);

    if (!isColorGradeActive(cfg)) return outCanvas;
    const c = normalizeColorGrade(cfg);
    let imgData;
    try {
        imgData = octx.getImageData(0, 0, w, h);
    } catch {
        return outCanvas;
    }
    const d = imgData.data;
    const len = d.length;

    const expMul = Math.abs(c.exposure) > 0.001 ? Math.pow(2.0, c.exposure) : 1.0;
    const hasWB = Math.abs(c.temperature) > 0.2 || Math.abs(c.tint) > 0.2;
    const t = c.temperature / 100.0;
    const ti = c.tint / 100.0;
    const rGain = hasWB ? Math.max(0.2, 1.0 + t * 0.22 + ti * 0.10) : 1.0;
    const gGain = hasWB ? Math.max(0.2, 1.0 - ti * 0.16) : 1.0;
    const bGain = hasWB ? Math.max(0.2, 1.0 - t * 0.22 + ti * 0.10) : 1.0;
    const hasHS = Math.abs(c.highlights) > 0.2 || Math.abs(c.shadows) > 0.2;
    const sAmt = (c.shadows / 100.0) * 0.45;
    const hAmt = (c.highlights / 100.0) * 0.45;
    const hasCon = Math.abs(c.contrast) > 0.2;
    const conK = 1.0 + (c.contrast / 100.0) * (c.contrast >= 0 ? 1.2 : 0.85);
    const hasGam = Math.abs(c.gamma - 1.0) > 0.001;
    const invGam = 1.0 / Math.max(0.2, c.gamma);
    const hasSat = Math.abs(c.saturation) > 0.2;
    const satMul = Math.max(0.0, 1.0 + c.saturation / 100.0);
    const hasVig = Math.abs(c.vignette) > 0.2;
    const vigStr = (c.vignette / 100.0) * 0.75;
    const halfW = Math.max(1, (w - 1) * 0.5);
    const halfH = Math.max(1, (h - 1) * 0.5);

    for (let i = 0, p = 0; i < len; i += 4, p++) {
        let r = d[i] / 255.0;
        let g = d[i + 1] / 255.0;
        let b = d[i + 2] / 255.0;

        if (expMul !== 1.0) { r *= expMul; g *= expMul; b *= expMul; }
        if (hasWB) { r *= rGain; g *= gGain; b *= bGain; }
        r = r < 0 ? 0 : (r > 1 ? 1 : r);
        g = g < 0 ? 0 : (g > 1 ? 1 : g);
        b = b < 0 ? 0 : (b > 1 ? 1 : b);

        if (hasHS) {
            const luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
            let delta = 0.0;
            if (sAmt !== 0) {
                const sm = 1.0 - luma;
                delta += sAmt * sm * sm * (1.0 - luma * 0.5);
            }
            if (hAmt !== 0) {
                delta += hAmt * luma * luma * (0.5 + luma * 0.5);
            }
            r = r + delta; g = g + delta; b = b + delta;
            r = r < 0 ? 0 : (r > 1 ? 1 : r);
            g = g < 0 ? 0 : (g > 1 ? 1 : g);
            b = b < 0 ? 0 : (b > 1 ? 1 : b);
        }

        if (hasCon) {
            r = (r - 0.5) * conK + 0.5;
            g = (g - 0.5) * conK + 0.5;
            b = (b - 0.5) * conK + 0.5;
            r = r < 0 ? 0 : (r > 1 ? 1 : r);
            g = g < 0 ? 0 : (g > 1 ? 1 : g);
            b = b < 0 ? 0 : (b > 1 ? 1 : b);
        }

        if (hasGam) {
            r = Math.pow(r > 1e-7 ? r : 1e-7, invGam);
            g = Math.pow(g > 1e-7 ? g : 1e-7, invGam);
            b = Math.pow(b > 1e-7 ? b : 1e-7, invGam);
        }

        if (hasSat) {
            const luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
            r = luma + (r - luma) * satMul;
            g = luma + (g - luma) * satMul;
            b = luma + (b - luma) * satMul;
            r = r < 0 ? 0 : (r > 1 ? 1 : r);
            g = g < 0 ? 0 : (g > 1 ? 1 : g);
            b = b < 0 ? 0 : (b > 1 ? 1 : b);
        }

        if (hasVig) {
            const x = p % w;
            const y = (p - x) / w;
            const nx = (x - halfW) / halfW;
            const ny = (y - halfH) / halfH;
            let r2 = (nx * nx + ny * ny) * 0.5;
            if (r2 > 1.5) r2 = 1.5;
            let vf = 1.0 - vigStr * r2 * r2;
            if (vf < 0.15) vf = 0.15;
            else if (vf > 1.65) vf = 1.65;
            r *= vf; g *= vf; b *= vf;
            r = r < 0 ? 0 : (r > 1 ? 1 : r);
            g = g < 0 ? 0 : (g > 1 ? 1 : g);
            b = b < 0 ? 0 : (b > 1 ? 1 : b);
        }

        d[i] = Math.round(r * 255);
        d[i + 1] = Math.round(g * 255);
        d[i + 2] = Math.round(b * 255);
    }

    if (c.sharpness > 0.2 && w >= 4 && h >= 4) {
        const amt = (c.sharpness / 100.0) * 1.1;
        const orig = new Uint8ClampedArray(d);
        const stride = w * 4;
        for (let y = 1; y < h - 1; y++) {
            const row = y * stride;
            for (let x = 1; x < w - 1; x++) {
                const idx = row + x * 4;
                for (let ch = 0; ch < 3; ch++) {
                    const avg = (
                        orig[idx - stride + ch] + orig[idx + stride + ch] +
                        orig[idx - 4 + ch] + orig[idx + 4 + ch] + orig[idx + ch] * 4
                    ) * 0.125;
                    const v = orig[idx + ch] + (orig[idx + ch] - avg) * amt;
                    d[idx + ch] = v < 0 ? 0 : (v > 255 ? 255 : Math.round(v));
                }
            }
        }
    }

    octx.putImageData(imgData, 0, 0);
    return outCanvas;
}


// ---------------------------------------------------------------------------
// Nodes 2.0 / 1.0 Utility & Standards Compliance
// ---------------------------------------------------------------------------
function isSizePair(val) {
    return val != null && typeof val.length === "number" && val.length >= 2;
}

function isVueNodesMode() {
    if (typeof window !== "undefined" && window.LiteGraph && window.LiteGraph.vueNodesMode) return true;
    if (typeof LiteGraph !== "undefined" && LiteGraph.vueNodesMode) return true;
    try {
        if (app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled")) return true;
    } catch {}
    return false;
}

function isLiveGraphNode(node) {
    if (!node || !node.graph || node.id == null || node.id === -1) return false;
    try {
        if (typeof node.graph.getNodeById === "function") {
            const found = node.graph.getNodeById(node.id);
            if (!found) return false;
            if (found === node) return true;
            // Vue Nodes 2.0 reactive Proxy may wrap the same LGraphNode instance
            if (node.__jvxEditorInstanceId && found.__jvxEditorInstanceId === node.__jvxEditorInstanceId) {
                return true;
            }
            return false;
        }
        const list = node.graph._nodes;
        if (Array.isArray(list)) {
            if (list.includes(node)) return true;
            if (node.__jvxEditorInstanceId) {
                return list.some((n) => n && n.__jvxEditorInstanceId === node.__jvxEditorInstanceId);
            }
            return false;
        }
    } catch {}
    return true;
}

function sanitizeNodeProperties(node) {
    if (!node || !node.properties) return;
    for (const k of ["aux_id", "cnr_id", "ver"]) {
        if (node.properties[k] === null) {
            delete node.properties[k];
        }
    }
}

function hideRawWidget(w) {
    if (!w) return;
    w.hidden = true;
    w.options = { ...(w.options || {}), hidden: true };
    w.computeSize = () => [0, -4];
    w.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0, maxWidth: 0 });
}

function uid(prefix = "id") {
    return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
}

function normalizeMultiple(m) {
    const n = Math.round(Number(m));
    return clamp(Number.isFinite(n) && n >= 1 ? n : 8, 1, 256);
}

function snapDim(v, multiple = 8) {
    const mult = normalizeMultiple(multiple);
    const lo = Math.max(mult, Math.ceil(64 / mult) * mult);
    const hi = Math.max(lo, Math.floor(MAX_CANVAS_DIM / mult) * mult);
    const n = clamp(Math.round(Number(v) || 1024), lo, hi);
    return clamp(Math.round(n / mult) * mult, lo, hi);
}

function isInputConnected(node, inputName) {
    if (!node || !Array.isArray(node.inputs)) return false;
    const inp = node.inputs.find((i) => i && i.name === inputName);
    return Boolean(inp && inp.link != null);
}

function getInputLinkState(node, inputName) {
    // Returns "none" | "active" | "bypassed" (detects muted mode=2 or bypassed mode=4 upstream nodes)
    if (!node || !Array.isArray(node.inputs)) return "none";
    const inp = node.inputs.find((i) => i && i.name === inputName);
    if (!inp || inp.link == null) return "none";
    if (!node.graph) return "active";
    try {
        const graph = node.graph;
        const visited = new Set([node.id]);
        let curLinkId = inp.link;
        for (let depth = 0; depth < 16 && curLinkId != null; depth++) {
            const lk = _getGraphLink(graph, curLinkId);
            if (!lk) break;
            const origin = _getGraphNodeById(graph, lk.origin_id);
            if (!origin || visited.has(origin.id)) break;
            visited.add(origin.id);
            if (origin.mode === 2) return "bypassed";
            if (origin.mode === 4) {
                // Bypassed node passes through its matching input if connected; otherwise effectively disconnected
                const upIn = Array.isArray(origin.inputs) ? origin.inputs.find((x) => x && x.link != null) : null;
                if (!upIn) return "bypassed";
                curLinkId = upIn.link;
                continue;
            }
            const oType = _getNodeClassName(origin).toLowerCase();
            if (oType === "reroute" || oType.includes("reroute")) {
                const upIn = Array.isArray(origin.inputs) ? origin.inputs.find((x) => x && x.link != null) : null;
                if (!upIn) return "bypassed";
                curLinkId = upIn.link;
                continue;
            }
            return "active";
        }
    } catch {}
    return "active";
}

function isVlClipConnected(node) {
    if (isInputConnected(node, "vl_clip")) return true;
    try {
        if (!node || !Array.isArray(node.inputs) || !node.graph) return false;
        const inp = node.inputs.find((i) => i && i.name === "backend");
        if (!inp || inp.link == null) return false;
        const graph = node.graph;
        const visited = new Set([node.id]);
        let curLinkId = inp.link;
        for (let depth = 0; depth < 24 && curLinkId != null; depth++) {
            const linkObj = _getGraphLink(graph, curLinkId);
            if (!linkObj) break;
            const originNode = _getGraphNodeById(graph, linkObj.origin_id);
            if (!originNode || visited.has(originNode.id)) break;
            visited.add(originNode.id);
            if (originNode.mode === 2) return false;
            if (isInputConnected(originNode, "vl_clip")) return true;
            if (_matchBackendProfileForNode(originNode)) return false;
            const picked = _pickUpstreamBackendInput(originNode, graph, linkObj.origin_slot ?? 0);
            if (!picked.matched || !picked.input || picked.input.link == null) break;
            curLinkId = picked.input.link;
        }
    } catch {}
    return false;
}

function ensureStyles() {
    if (document.getElementById("jvx-image-editor-styles")) return;
    const style = document.createElement("style");
    style.id = "jvx-image-editor-styles";
    style.textContent = `
        /* Nodes 2.0 (Frontend 1.61+ / Tailwind node-widget) DOM Widget Layout Override */
        :has(> .lg-node-widgets > .lg-node-widget .jvx-ie-root),
        :has(> [data-testid="node-widgets"] > [data-testid="node-widget"] .jvx-ie-root) {
            min-height: 0px !important;
        }
        .lg-node-widgets:has(.jvx-ie-root),
        [data-testid="node-widgets"]:has(.jvx-ie-root) {
            flex: 1 1 0% !important;
            min-height: 0px !important;
            width: 100% !important;
            gap: 0px !important;
            row-gap: 0px !important;
            padding: 0px !important;
            margin: 0px !important;
            display: flex !important;
            flex-direction: column !important;
        }
        .lg-node-widget:has(.jvx-ie-root),
        [data-testid="node-widget"]:has(.jvx-ie-root) {
            flex: 1 1 0% !important;
            height: auto !important;
            min-height: 0px !important;
            width: 100% !important;
            max-width: 100% !important;
            align-self: stretch !important;
            align-items: stretch !important;
            justify-content: flex-start !important;
            grid-template-rows: minmax(0px, 1fr) !important;
            overflow: hidden !important;
            margin: 0px !important;
            padding: 0px !important;
            gap: 0px !important;
            row-gap: 0px !important;
            display: flex !important;
            flex-direction: column !important;
        }
        .lg-node-widget:has(.jvx-ie-root) > *:not(:has(.jvx-ie-root)):not([data-slot-key]):not(:has([data-slot-key])),
        [data-testid="node-widget"]:has(.jvx-ie-root) > *:not(:has(.jvx-ie-root)):not([data-slot-key]):not(:has([data-slot-key])) {
            display: none !important;
        }
        .lg-node-widget:has(.jvx-ie-root) > :has(.jvx-ie-root),
        .lg-node-widget:has(.jvx-ie-root) > :has(.jvx-ie-root) > :has(.jvx-ie-root),
        .lg-node-widget:has(.jvx-ie-root) .dom-widget:has(.jvx-ie-root),
        .lg-node-widget:has(.jvx-ie-root) div:has(> .jvx-ie-root),
        [data-testid="node-widget"]:has(.jvx-ie-root) > :has(.jvx-ie-root),
        [data-testid="node-widget"]:has(.jvx-ie-root) > :has(.jvx-ie-root) > :has(.jvx-ie-root),
        [data-testid="node-widget"]:has(.jvx-ie-root) .dom-widget:has(.jvx-ie-root),
        [data-testid="node-widget"]:has(.jvx-ie-root) div:has(> .jvx-ie-root) {
            flex: 1 1 0% !important;
            align-self: stretch !important;
            align-items: stretch !important;
            justify-content: flex-start !important;
            height: 100% !important;
            min-height: 0px !important;
            width: 100% !important;
            min-width: 0px !important;
            max-width: 100% !important;
            margin: 0px !important;
            padding: 0px !important;
            gap: 0px !important;
            row-gap: 0px !important;
            grid-template-rows: minmax(0px, 1fr) !important;
            display: flex !important;
            flex-direction: column !important;
        }
        .lg-node-widget .jvx-ie-root,
        [data-testid="node-widget"] .jvx-ie-root {
            height: 100% !important;
            max-height: 100% !important;
            min-height: 0px !important;
            width: 100% !important;
            box-sizing: border-box !important;
        }
        .lg-node-widgets:has(.jvx-ie-root) > *:not(:has(.jvx-ie-root)),
        [data-testid="node-widgets"]:has(.jvx-ie-root) > *:not(:has(.jvx-ie-root)) {
            display: none !important;
        }
        /* Suppress ComfyUI Nodes 2.0 native live/image preview below the studio widget */
        .lg-node-widgets:has(.jvx-ie-root) ~ *:not([class*="resize"]):not([class*="handle"]):not([data-testid*="resize"]),
        [data-testid="node-widgets"]:has(.jvx-ie-root) ~ *:not([class*="resize"]):not([class*="handle"]):not([data-testid*="resize"]) {
            display: none !important;
        }
        .lg-node-widget:has(.jvx-ie-root) ~ .lg-node-widget,
        [data-testid="node-widget"]:has(.jvx-ie-root) ~ [data-testid="node-widget"] {
            display: none !important;
        }

        /* Zero-px I/O Collapse (never display:none on slots!) */
        .jvx-ie-io-collapsed {
            max-height: 0px !important;
            min-height: 0px !important;
            height: 0px !important;
            flex: 0 0 0px !important;
            overflow: hidden !important;
            padding-top: 0px !important;
            padding-bottom: 0px !important;
            margin-top: 0px !important;
            margin-bottom: 0px !important;
            border-top-width: 0px !important;
            border-bottom-width: 0px !important;
            gap: 0px !important;
            row-gap: 0px !important;
            opacity: 0 !important;
            pointer-events: none !important;
        }
        .jvx-ie-io-collapsed-card {
            row-gap: 0px !important;
            gap: 0px !important;
        }
        .jvx-ie-io-collapsed-body {
            row-gap: 0px !important;
            gap: 0px !important;
            padding-top: 0px !important;
            margin-top: 0px !important;
        }
        .jvx-ie-io-collapsed-body > *:not(:first-child),
        .jvx-ie-io-collapsed + * {
            margin-top: 0px !important;
            padding-top: 0px !important;
        }

        /* Editor Root & Layout */
        .jvx-ie-root {
            box-sizing: border-box;
            width: 100%;
            height: 100%;
            min-width: 0;
            min-height: 0;
            contain: layout style;
            display: flex;
            flex-direction: column;
            background: #12151c;
            color: #e2e8f0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: 11px;
            border: 1px solid #262e3d;
            border-radius: 6px;
            overflow: hidden;
            user-select: none;
            cursor: default;
        }
        .jvx-ie-root * { box-sizing: border-box; }

        /* Inline BBox Direct Prompt Popover */
        .jvx-ie-bbox-pop {
            position: absolute;
            z-index: 40;
            width: 260px;
            max-width: calc(100% - 16px);
            background: rgba(15, 20, 30, 0.96);
            border: 1px solid #38bdf8;
            border-radius: 6px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.65);
            padding: 7px;
            display: none;
            flex-direction: column;
            gap: 5px;
            cursor: default;
        }
        .jvx-ie-bbox-pop.visible { display: flex; }
        .jvx-ie-bbox-pop-head {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 11px;
            font-weight: 600;
            color: #f1f5f9;
        }
        .jvx-ie-bbox-pop-ta {
            width: 100%;
            min-height: 58px;
            max-height: 140px;
            resize: vertical;
            background: #0b0f17;
            border: 1px solid #334155;
            border-radius: 4px;
            color: #f8fafc;
            padding: 5px 7px;
            font-size: 11px;
            font-family: inherit;
            line-height: 1.4;
            outline: none;
            user-select: text;
        }
        .jvx-ie-bbox-pop-ta:focus { border-color: #38bdf8; }
        .jvx-ie-bbox-pop-foot {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            font-size: 9px;
            color: #94a3b8;
        }

        .jvx-ie-topbar {
            flex-shrink: 0;
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 4px;
            padding: 5px 7px;
            background: #181d27;
            border-bottom: 1px solid #262e3d;
        }
        .jvx-ie-sep {
            width: 1px;
            height: 18px;
            background: #2c3547;
            margin: 0 2px;
        }
        .jvx-ie-backend-pill {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 2px 7px;
            border-radius: 999px;
            font-size: 10px;
            font-weight: 700;
            background: #131c2e;
            border: 1px solid #334155;
            color: #e2e8f0;
            cursor: pointer;
            white-space: nowrap;
        }
        .jvx-ie-backend-pill:hover { filter: brightness(1.12); }
        .jvx-ie-btn {
            appearance: none;
            border: 1px solid #303a4f;
            background: #202736;
            color: #cbd5e1;
            border-radius: 4px;
            padding: 3px 7px;
            font-size: 11px;
            line-height: 1.3;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 4px;
            white-space: nowrap;
        }
        .jvx-ie-btn:hover { background: #2a3447; color: #f8fafc; }
        .jvx-ie-btn:disabled { opacity: 0.42; cursor: not-allowed; }
        .jvx-ie-btn.active {
            background: #2563eb;
            border-color: #3b82f6;
            color: #ffffff;
        }
        .jvx-ie-btn.draft {
            background: #0f4c5c;
            border-color: #14b8a6;
            color: #ccfbf1;
            font-weight: 600;
        }
        .jvx-ie-btn.draft:hover { background: #115e70; }
        .jvx-ie-btn.run {
            background: #15803d;
            border-color: #22c55e;
            color: #ffffff;
            font-weight: 600;
        }
        .jvx-ie-btn.run:hover { background: #16a34a; }
        .jvx-ie-btn.danger:hover {
            background: #7f1d1d;
            border-color: #ef4444;
            color: #fecaca;
        }
        .jvx-ie-btn.io-toggle {
            background: #131c2e;
            border: 1px solid #38bdf8;
            color: #7dd3fc;
            border-radius: 5px;
            padding: 3px 9px;
            font-weight: 700;
            box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.14);
        }
        .jvx-ie-btn.io-toggle:hover {
            background: #1b2a44;
            border-color: #7dd3fc;
            color: #e0f2fe;
        }
        .jvx-ie-btn.io-toggle.expanded {
            background: #172338;
            border-color: rgba(56, 189, 248, 0.72);
            color: #93c5fd;
        }
        .jvx-ie-spacer { flex: 1 1 auto; }

        /* Progress Bar Strip (directly under topbar) */
        .jvx-ie-prog-track {
            flex-shrink: 0;
            width: 100%;
            height: 4px;
            background: #0e131d;
            border-bottom: 1px solid #202838;
            position: relative;
            overflow: hidden;
        }
        .jvx-ie-prog-fill {
            height: 100%;
            width: 0%;
            background: linear-gradient(90deg, #0284c7, #38bdf8, #22c55e);
            transition: width 0.14s ease-out, opacity 0.25s ease;
            opacity: 0;
        }
        .jvx-ie-prog-fill.active {
            opacity: 1;
        }
        .jvx-ie-prog-fill.indeterminate {
            opacity: 1;
            width: 34% !important;
            position: absolute;
            left: -34%;
            animation: jvx-ie-indet 1.15s ease-in-out infinite;
        }
        .jvx-ie-prog-fill.done {
            opacity: 1;
            width: 100% !important;
            background: #22c55e;
        }
        .jvx-ie-prog-fill.error {
            opacity: 1;
            width: 100% !important;
            background: #ef4444;
        }
        @keyframes jvx-ie-indet {
            0% { left: -34%; }
            100% { left: 100%; }
        }
        .jvx-ie-status-wrap {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            min-width: 0;
        }
        .jvx-ie-prog-pct {
            font-size: 10px;
            font-weight: 700;
            color: #38bdf8;
            font-variant-numeric: tabular-nums;
            display: none;
            white-space: nowrap;
        }
        .jvx-ie-prog-pct.visible {
            display: inline;
        }

        .jvx-ie-main {
            flex: 1 1 0%;
            min-width: 0;
            min-height: 0;
            display: flex;
            flex-direction: row;
            overflow: hidden;
        }
        .jvx-ie-stage-wrap {
            flex: 1 1 0%;
            min-width: 0;
            min-height: 0;
            position: relative;
            background: #0d1016;
            overflow: hidden;
            contain: layout style;
        }
        .jvx-ie-stage-wrap.dragover::after {
            content: "Drop Image or Camera RAW (.dng, .arw, .cr2, .cr3, .nef, .raf, ...)";
            position: absolute;
            inset: 8px;
            border: 2px dashed #38bdf8;
            border-radius: 8px;
            background: rgba(14, 116, 144, 0.28);
            color: #e0f2fe;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 13px;
            font-weight: 600;
            pointer-events: none;
            z-index: 30;
        }
        .jvx-ie-canvas {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            display: block;
            touch-action: none;
        }
        .jvx-ie-hud {
            position: absolute;
            left: 10px;
            bottom: 16px;
            display: flex;
            align-items: center;
            gap: 4px;
            background: rgba(15, 20, 29, 0.90);
            border: 1px solid #334155;
            border-radius: 5px;
            padding: 3px 7px;
            font-size: 10px;
            color: #94a3b8;
            pointer-events: auto;
            z-index: 25;
        }

        /* Compare Overlay */
        .jvx-ie-compare {
            position: absolute;
            inset: 0;
            padding: 10px 14px 44px 14px;
            background: #0b0e14;
            display: none;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            z-index: 26;
        }
        .jvx-ie-compare.visible { display: flex; }
        .jvx-ie-cmp-box {
            position: relative;
            flex-shrink: 0;
            box-shadow: 0 4px 24px rgba(0,0,0,0.55);
            border: 1px solid #2a3346;
            overflow: visible;
            cursor: ew-resize;
            touch-action: none;
        }
        .jvx-ie-cmp-img {
            display: block;
            width: 100%;
            height: 100%;
            object-fit: fill;
            pointer-events: none;
            user-select: none;
        }
        .jvx-ie-cmp-after {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            object-fit: fill;
            pointer-events: none;
            user-select: none;
        }
        .jvx-ie-cmp-line {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 2px;
            background: #38bdf8;
            box-shadow: 0 0 8px rgba(56, 189, 248, 0.8);
            pointer-events: none;
            transform: translateX(-1px);
        }
        .jvx-ie-cmp-handle {
            position: absolute;
            top: 50%;
            width: 28px;
            height: 28px;
            border-radius: 999px;
            background: #0ea5e9;
            border: 2px solid #f8fafc;
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 700;
            transform: translate(-50%, -50%);
            box-shadow: 0 2px 10px rgba(0,0,0,0.6);
            pointer-events: none;
        }
        .jvx-ie-cmp-badge {
            position: absolute;
            top: 8px;
            padding: 2px 7px;
            border-radius: 4px;
            font-size: 10px;
            font-weight: 600;
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.3);
            color: #f1f5f9;
            pointer-events: none;
        }
        .jvx-ie-cmp-badge.left { left: 8px; }
        .jvx-ie-cmp-badge.right { right: 8px; }
        .jvx-ie-cmp-bar {
            position: absolute;
            bottom: 6px;
            left: 50%;
            transform: translateX(-50%);
            width: max-content;
            max-width: calc(100% - 16px);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: center;
            gap: 4px 6px;
            background: rgba(15, 23, 42, 0.90);
            border: 1px solid #334155;
            border-radius: 5px;
            padding: 4px 8px;
            z-index: 28;
        }
        .jvx-ie-cmp-shots {
            display: inline-flex;
            align-items: center;
            flex-wrap: wrap;
            flex-shrink: 0;
            gap: 3px;
        }
        .jvx-ie-cmp-shots:empty {
            display: none;
        }
        .jvx-ie-cmp-meta {
            font-size: 10px;
            color: #cbd5e1;
            min-width: 0;
            max-width: 100%;
            flex: 0 1 auto;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .jvx-ie-cmp-bar > .jvx-ie-btn {
            flex-shrink: 0;
        }
        .jvx-ie-cmp-prompt-box {
            position: absolute;
            left: 12px;
            right: 12px;
            bottom: 40px;
            max-height: 46%;
            background: rgba(11, 15, 23, 0.95);
            border: 1px solid #38bdf8;
            border-radius: 6px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.72);
            padding: 7px 8px;
            display: none;
            flex-direction: column;
            gap: 5px;
            z-index: 29;
        }
        .jvx-ie-cmp-prompt-box.visible { display: flex; }
        .jvx-ie-exec-prompt {
            width: 100%;
            min-height: 78px;
            max-height: 240px;
            resize: vertical;
            background: #0b0f17;
            border: 1px solid #263144;
            border-radius: 4px;
            color: #cbd5e1;
            padding: 5px 6px;
            font-size: 10.5px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            line-height: 1.4;
            outline: none;
            user-select: text;
            cursor: text;
        }
        .jvx-ie-exec-prompt:focus { border-color: #38bdf8; }

        /* Right Sidebar */
        .jvx-ie-side {
            width: 276px;
            flex-shrink: 0;
            background: #151922;
            border-left: 1px solid #262e3d;
            display: flex;
            flex-direction: column;
            min-height: 0;
            overflow: hidden;
        }
        .jvx-ie-tabs {
            display: flex;
            border-bottom: 1px solid #262e3d;
            background: #181d27;
            flex-shrink: 0;
        }
        .jvx-ie-tab {
            flex: 1 1 0%;
            text-align: center;
            padding: 6px 4px;
            cursor: pointer;
            font-size: 11px;
            font-weight: 600;
            color: #94a3b8;
            border-bottom: 2px solid transparent;
        }
        .jvx-ie-tab:hover { color: #e2e8f0; }
        .jvx-ie-tab.active {
            color: #38bdf8;
            border-bottom-color: #38bdf8;
            background: #151922;
        }
        .jvx-ie-tab.disabled {
            opacity: 0.38;
            cursor: not-allowed;
            color: #64748b;
        }
        .jvx-ie-tab.disabled:hover {
            color: #64748b;
        }
        .jvx-ie-pane {
            flex: 1 1 0%;
            min-width: 0;
            min-height: 0;
            overflow-y: auto;
            overflow-x: hidden;
            padding: 8px;
            display: none;
            flex-direction: column;
            gap: 8px;
        }
        .jvx-ie-pane.active { display: flex; }

        .jvx-ie-sec {
            background: #1a202c;
            border: 1px solid #273042;
            border-radius: 5px;
            padding: 7px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            min-width: 0;
            max-width: 100%;
            overflow: hidden;
        }
        .jvx-ie-sec-title {
            font-size: 10px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #94a3b8;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 4px;
            min-width: 0;
            max-width: 100%;
            overflow: hidden;
        }
        .jvx-ie-sec-title-text {
            min-width: 0;
            flex: 1 1 0%;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .jvx-ie-row {
            display: flex;
            align-items: center;
            gap: 6px;
            min-width: 0;
        }
        .jvx-ie-grid2 {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 5px;
        }
        .jvx-ie-field {
            display: flex;
            flex-direction: column;
            gap: 2px;
            min-width: 0;
        }
        .jvx-ie-field label {
            font-size: 10px;
            color: #94a3b8;
        }
        .jvx-ie-input, .jvx-ie-select, .jvx-ie-textarea {
            width: 100%;
            background: #0f131b;
            border: 1px solid #2d3748;
            border-radius: 4px;
            color: #f1f5f9;
            padding: 3px 6px;
            font-size: 11px;
            outline: none;
            user-select: text;
        }
        .jvx-ie-input:focus, .jvx-ie-select:focus, .jvx-ie-textarea:focus {
            border-color: #38bdf8;
        }
        .jvx-ie-textarea {
            resize: vertical;
            min-height: 52px;
            font-family: inherit;
            line-height: 1.35;
        }
        .jvx-ie-textarea.linked-disabled {
            opacity: 0.52;
            background: #141923;
            border-style: dashed;
            border-color: #3b475c;
            color: #94a3b8;
            cursor: not-allowed;
        }
        .jvx-ie-link-badge {
            font-size: 9.5px;
            font-weight: 600;
            text-transform: none;
            letter-spacing: 0;
            color: #4ade80;
            background: rgba(21, 128, 61, 0.22);
            border: 1px solid rgba(34, 197, 94, 0.45);
            border-radius: 999px;
            padding: 1px 6px;
        }

        /* Layer & BBox Cards (Unified Layer Stack with Thumbnails) */
        .jvx-ie-list {
            display: flex;
            flex-direction: column;
            gap: 4px;
            max-height: 276px;
            overflow-y: auto;
            overflow-x: hidden;
            padding-right: 2px;
            overscroll-behavior: contain;
            scrollbar-width: thin;
            scrollbar-color: #3b4a63 #12161f;
        }
        .jvx-ie-list::-webkit-scrollbar,
        .jvx-ie-pane::-webkit-scrollbar {
            width: 6px;
        }
        .jvx-ie-list::-webkit-scrollbar-track,
        .jvx-ie-pane::-webkit-scrollbar-track {
            background: #12161f;
            border-radius: 3px;
        }
        .jvx-ie-list::-webkit-scrollbar-thumb,
        .jvx-ie-pane::-webkit-scrollbar-thumb {
            background: #3b4a63;
            border-radius: 3px;
        }
        .jvx-ie-list::-webkit-scrollbar-thumb:hover,
        .jvx-ie-pane::-webkit-scrollbar-thumb:hover {
            background: #4e6282;
        }
        .jvx-ie-item {
            display: flex;
            align-items: center;
            gap: 6px;
            padding: 4px 5px;
            border-radius: 5px;
            background: #12161f;
            border: 1px solid #263042;
            cursor: pointer;
            flex-shrink: 0;
        }
        .jvx-ie-item:hover { border-color: #3b4a63; }
        .jvx-ie-item.selected {
            border-color: #38bdf8;
            background: #172536;
        }
        .jvx-ie-item.dragging {
            opacity: 0.42;
            border-color: #38bdf8;
        }
        .jvx-ie-item.drop-above {
            box-shadow: 0 -2px 0 0 #38bdf8;
        }
        .jvx-ie-item.drop-below {
            box-shadow: 0 2px 0 0 #38bdf8;
        }
        .jvx-ie-drag-handle {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 14px;
            align-self: stretch;
            flex-shrink: 0;
            color: #64748b;
            font-size: 12px;
            line-height: 1;
            letter-spacing: -1px;
            cursor: grab;
            touch-action: none;
            user-select: none;
            border-radius: 3px;
        }
        .jvx-ie-drag-handle:hover {
            color: #cbd5e1;
            background: rgba(148, 163, 184, 0.12);
        }
        .jvx-ie-drag-handle:active {
            cursor: grabbing;
        }
        .jvx-ie-thumb {
            position: relative;
            width: 32px;
            height: 32px;
            flex-shrink: 0;
            border-radius: 4px;
            border: 1px solid #334155;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
            background-color: #0e121a;
            background-image:
                linear-gradient(45deg, #1b2230 25%, transparent 25%),
                linear-gradient(-45deg, #1b2230 25%, transparent 25%),
                linear-gradient(45deg, transparent 75%, #1b2230 75%),
                linear-gradient(-45deg, transparent 75%, #1b2230 75%);
            background-size: 8px 8px;
            background-position: 0 0, 0 4px, 4px -4px, -4px 0;
        }
        .jvx-ie-thumb img,
        .jvx-ie-thumb canvas {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            pointer-events: none;
        }
        .jvx-ie-thumb-pill {
            position: absolute;
            right: 1px;
            bottom: 1px;
            font-size: 7.5px;
            font-weight: 800;
            line-height: 1;
            padding: 1px 2.5px;
            border-radius: 2px;
            background: rgba(15, 23, 42, 0.88);
            color: #e2e8f0;
            pointer-events: none;
        }
        .jvx-ie-thumb-pill.raw { background: #9a3412; color: #ffedd5; }
        .jvx-ie-thumb-pill.pnt { background: #5b21b6; color: #ede9fe; }
        .jvx-ie-thumb-pill.txt { background: #0369a1; color: #e0f2fe; }
        .jvx-ie-thumb-pill.bg { background: #15803d; color: #dcfce7; }
        .jvx-ie-item.bg-item { border-style: dashed; border-color: #2f4359; }
        .jvx-ie-item.bg-item.has-bg { border-style: solid; border-color: #244a3c; }
        .jvx-ie-item.bg-item.selected { border-color: #38bdf8; }
        .jvx-ie-item.bg-item.dragover { border-color: #38bdf8; background: rgba(14, 116, 144, 0.28); }
        .jvx-ie-item-meta {
            flex: 1 1 0%;
            min-width: 0;
            display: flex;
            flex-direction: column;
            gap: 1px;
        }
        .jvx-ie-item-name {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 11px;
            font-weight: 500;
            color: #f1f5f9;
        }
        .jvx-ie-item-sub {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 9.5px;
            color: #94a3b8;
        }
        .jvx-ie-badge {
            font-size: 9px;
            font-weight: 700;
            padding: 1px 4px;
            border-radius: 3px;
            background: #334155;
            color: #e2e8f0;
            flex-shrink: 0;
        }
        .jvx-ie-badge.raw { background: #7c2d12; color: #fed7aa; }
        .jvx-ie-badge.pnt { background: #4c1d95; color: #ddd6fe; }
        .jvx-ie-swatch-row {
            display: flex;
            align-items: center;
            gap: 4px;
            flex-wrap: wrap;
        }
        .jvx-ie-swatch {
            width: 16px;
            height: 16px;
            border-radius: 3px;
            border: 2px solid transparent;
            cursor: pointer;
            padding: 0;
        }
        .jvx-ie-swatch.active { border-color: #ffffff; }
        .jvx-ie-icon-btn {
            background: transparent;
            border: none;
            color: #94a3b8;
            cursor: pointer;
            padding: 1px 3px;
            font-size: 11px;
            border-radius: 3px;
        }
        .jvx-ie-icon-btn:hover { background: #263042; color: #ffffff; }

        .jvx-ie-bbox-card {
            background: #12161f;
            border: 1px solid #263042;
            border-radius: 4px;
            padding: 5px 6px;
            display: flex;
            flex-direction: column;
            gap: 4px;
        }
        .jvx-ie-bbox-card.selected { border-color: #38bdf8; }
        .jvx-ie-status {
            font-size: 10px;
            color: #94a3b8;
            max-width: 190px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .jvx-ie-ref-drop {
            display: flex;
            align-items: center;
            gap: 6px;
            padding: 4px 6px;
            border: 1px dashed #3b4a63;
            border-radius: 4px;
            background: #0f131b;
            color: #94a3b8;
            font-size: 10px;
            cursor: pointer;
            transition: border-color 0.12s, background 0.12s;
        }
        .jvx-ie-ref-drop:hover,
        .jvx-ie-ref-drop.dragover {
            border-color: #38bdf8;
            background: rgba(14, 116, 144, 0.22);
            color: #e0f2fe;
        }
        .jvx-ie-ref-thumb {
            width: 28px;
            height: 28px;
            border-radius: 3px;
            border: 1px solid #334155;
            object-fit: cover;
            flex-shrink: 0;
            background: #0b0f17;
        }
        .jvx-ie-ref-name {
            flex: 1 1 0%;
            min-width: 0;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            color: #e2e8f0;
            font-size: 10px;
        }
        .jvx-ie-seed-box {
            display: flex;
            align-items: center;
            gap: 4px;
            min-width: 0;
        }
        .jvx-ie-seed-btn {
            appearance: none;
            width: 24px;
            height: 23px;
            flex-shrink: 0;
            padding: 0;
            border: 1px solid #303a4f;
            border-radius: 4px;
            background: #202736;
            color: #cbd5e1;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
        }
        .jvx-ie-seed-btn:hover {
            background: #2a3447;
            border-color: #38bdf8;
            color: #f8fafc;
        }
        .jvx-ie-seed-btn.mode-randomize {
            color: #38bdf8;
            border-color: #1d4ed8;
            background: rgba(37, 99, 235, 0.22);
        }
        .jvx-ie-seed-btn.mode-fixed {
            color: #94a3b8;
        }
        .jvx-ie-seed-btn.mode-increment {
            color: #4ade80;
            border-color: #15803d;
            background: rgba(21, 128, 61, 0.20);
        }
        .jvx-ie-seed-btn.mode-decrement {
            color: #fbbf24;
            border-color: #b45309;
            background: rgba(180, 83, 9, 0.20);
        }


        .jvx-ie-tab {
            flex: 1 1 auto !important;
            padding: 6px 4px !important;
            font-size: 10.5px !important;
            white-space: nowrap;
        }
        .jvx-ie-beta-pill {
            display: inline-flex;
            align-items: center;
            padding: 1px 5px;
            border-radius: 4px;
            font-size: 9px;
            font-weight: 800;
            letter-spacing: 0.04em;
            background: rgba(245, 158, 11, 0.20);
            border: 1px solid rgba(245, 158, 11, 0.55);
            color: #fbbf24;
            text-transform: uppercase;
            line-height: 1.2;
        }
        .jvx-ie-h3-rec-banner {
            background: linear-gradient(135deg, rgba(168, 85, 247, 0.16), rgba(245, 158, 11, 0.12));
            border: 1px solid rgba(168, 85, 247, 0.45);
            border-radius: 5px;
            padding: 6px 7px;
            display: flex;
            flex-direction: column;
            gap: 3px;
            font-size: 10px;
            line-height: 1.38;
            color: #e2e8f0;
        }
        .jvx-ie-h3-rec-head {
            display: flex;
            align-items: center;
            gap: 5px;
            font-weight: 700;
            color: #e9d5ff;
            font-size: 10px;
        }
        .jvx-ie-angle-view {
            position: absolute;
            inset: 0;
            background: radial-gradient(circle at 50% 45%, #161d2b 0%, #0b0e14 80%);
            display: none;
            overflow: hidden;
            z-index: 25;
        }
        .jvx-ie-angle-view.visible { display: block; }
        .jvx-ie-angle-canvas {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            display: block;
            cursor: grab;
            touch-action: none;
        }
        .jvx-ie-angle-top-badge {
            position: absolute;
            top: 8px;
            left: 10px;
            right: 10px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            pointer-events: none;
            z-index: 27;
        }
        .jvx-ie-angle-top-pill {
            background: rgba(15, 23, 42, 0.86);
            border: 1px solid #334155;
            border-radius: 5px;
            padding: 3px 8px;
            font-size: 10px;
            color: #cbd5e1;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .jvx-ie-angle-hud {
            position: absolute;
            bottom: 10px;
            left: 50%;
            transform: translateX(-50%);
            display: flex;
            align-items: center;
            gap: 5px;
            background: rgba(15, 23, 42, 0.90);
            border: 1px solid #334155;
            border-radius: 5px;
            padding: 3px 8px;
            font-size: 10px;
            color: #e2e8f0;
            z-index: 27;
        }
        .jvx-ie-shot-list {
            display: flex;
            flex-direction: column;
            gap: 3px;
            max-height: 140px;
            overflow-y: auto;
        }
        .jvx-ie-shot-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 4px;
            padding: 3px 6px;
            border-radius: 4px;
            background: #12161f;
            border: 1px solid #263042;
            font-size: 10px;
            cursor: pointer;
        }
        .jvx-ie-shot-item.active {
            border-color: #38bdf8;
            background: #172536;
        }

        /* Built-in Live Sampling Preview (Docked at Bottom of Right Sidebar) */
        .jvx-ie-live-prev {
            flex-shrink: 0;
            width: 100%;
            max-height: 220px;
            background: #0f131b;
            border-top: 1px solid #38bdf8;
            padding: 6px 8px 8px 8px;
            display: none;
            flex-direction: column;
            gap: 4px;
            overflow: hidden;
        }
        .jvx-ie-live-prev.visible { display: flex; }
        .jvx-ie-live-prev-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 9.5px;
            font-weight: 700;
            color: #7dd3fc;
            flex-shrink: 0;
        }
        .jvx-ie-live-prev img {
            width: 100%;
            height: auto;
            max-height: 184px;
            object-fit: contain;
            border-radius: 4px;
            border: 1px solid #263042;
            display: block;
            background: #070a0f;
        }

    `;
    document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// I/O Collapsing Registry (Nodes 2.0 Safe — Zero-px class, never display:none)
// ---------------------------------------------------------------------------
const _ioRegistry = new Map();
let _ioPollStarted = false;

function _looksLikeHeader(el, card, node) {
    if (!el || el.nodeType !== 1) return false;
    // Direct first child of the Vue node card is ALWAYS the header/title bar
    if (card && el.parentElement === card && el === card.firstElementChild) return true;
    const cls = String(el.className || "").toLowerCase();
    if (cls.includes("header") || cls.includes("title")) return true;
    const testId = String(el.getAttribute?.("data-testid") || "").toLowerCase();
    if (testId.includes("header") || testId.includes("title")) return true;
    if (el.matches?.("header, [class*='header'], [class*='title'], [data-testid*='header'], [data-testid*='title']")) {
        return true;
    }
    if (el.querySelector?.("header, [class*='node-header'], [class*='node-title'], [data-testid*='header'], [data-testid*='title']")) {
        return true;
    }
    const titleStr = String(node?.title || "ComfyUI-jvXimage-editor").trim();
    if (titleStr && el.children && el.children.length <= 6) {
        const txt = (el.textContent || "").trim();
        const isKnownTitle = txt === titleStr || txt.includes("ComfyUI-jvXimage-editor") || txt.includes("jvX Image Editor");
        if (isKnownTitle && !el.querySelector?.("[data-slot-key], [data-slot-name], .lg-slot")) {
            return true;
        }
    }
    return false;
}

function isForbiddenCollapseTarget(el, card, rootEl, node) {
    if (!el || el.nodeType !== 1 || el === card || el === rootEl) return true;
    if (rootEl && (el.contains(rootEl) || rootEl.contains(el))) return true;
    if (_looksLikeHeader(el, card, node)) return true;

    const testId = String(el.getAttribute?.("data-testid") || "").toLowerCase();
    if (
        testId &&
        (testId.includes("header") ||
            testId.includes("title") ||
            testId.includes("widget") ||
            testId.includes("resize") ||
            testId.includes("handle"))
    ) {
        return true;
    }

    const cls = String(el.className || "").toLowerCase();
    if (
        cls.includes("widget") ||
        cls.includes("node-body") ||
        cls.includes("node-content") ||
        cls.includes("inner-wrapper")
    ) {
        return true;
    }
    if (el.querySelector?.('[class*="widget"], [data-widget-name], .dom-widget, canvas, input, select, textarea')) {
        return true;
    }
    for (const ch of el.children || []) {
        if (_looksLikeHeader(ch, card, node)) return true;
    }
    return false;
}

function findNodeCardForRoot(rootEl) {
    if (!rootEl || !rootEl.isConnected) return null;
    return (
        rootEl.closest?.(".lg-node") ||
        rootEl.closest?.(".comfy-node") ||
        rootEl.closest?.("[data-node-id]") ||
        rootEl.closest?.(".vue-node") ||
        null
    );
}

function applyIoCollapseCanvas10(node, collapsed) {
    const nw = isSizePair(node.size) ? Math.round(Number(node.size[0]) || DEFAULT_W) : DEFAULT_W;
    let changed = false;

    if (collapsed) {
        if (node.widgets_start_y !== 6) {
            node.widgets_start_y = 6;
            changed = true;
        }
        for (const slot of (node.inputs || [])) {
            if (!slot) continue;
            if (slot.__jvxOrigLabel === undefined) {
                slot.__jvxOrigLabel = slot.label ?? null;
            }
            if (slot.label !== " ") {
                slot.label = " ";
                changed = true;
            }
            if (!slot.pos || slot.pos[0] !== 0 || slot.pos[1] !== -14) {
                slot.pos = [0, -14];
                changed = true;
            }
        }
        for (const slot of (node.outputs || [])) {
            if (!slot) continue;
            if (slot.__jvxOrigLabel === undefined) {
                slot.__jvxOrigLabel = slot.label ?? null;
            }
            if (slot.label !== " ") {
                slot.label = " ";
                changed = true;
            }
            if (!slot.pos || slot.pos[0] !== nw || slot.pos[1] !== -14) {
                slot.pos = [nw, -14];
                changed = true;
            }
        }
    } else {
        if (node.widgets_start_y !== undefined) {
            delete node.widgets_start_y;
            changed = true;
        }
        for (const slot of [...(node.inputs || []), ...(node.outputs || [])]) {
            if (!slot) continue;
            if (slot.pos !== undefined) {
                delete slot.pos;
                changed = true;
            }
            if (slot.__jvxOrigLabel !== undefined) {
                if (slot.__jvxOrigLabel === null) {
                    delete slot.label;
                } else {
                    slot.label = slot.__jvxOrigLabel;
                }
                delete slot.__jvxOrigLabel;
                changed = true;
            }
        }
    }

    if (changed) {
        node.setDirtyCanvas?.(true, true);
    }
}

function applyIoCollapseDOM(entry) {
    const { node, rootEl, getCollapsed, updateBtn } = entry;
    if (!isLiveGraphNode(node)) return;
    const collapsed = Boolean(getCollapsed());
    updateBtn();
    if (!isVueNodesMode()) {
        applyIoCollapseCanvas10(node, collapsed);
        return;
    }
    // Nodes 2.0 safety: never leave Nodes 1.0 slot overrides behind
    if (node.widgets_start_y !== undefined) {
        applyIoCollapseCanvas10(node, false);
    }

    const card = findNodeCardForRoot(rootEl);
    if (!card) return;

    if (!collapsed) {
        card.classList.remove("jvx-ie-io-collapsed-card");
        card.querySelectorAll(".jvx-ie-io-collapsed").forEach((el) => el.classList.remove("jvx-ie-io-collapsed"));
        card.querySelectorAll(".jvx-ie-io-collapsed-body").forEach((el) => el.classList.remove("jvx-ie-io-collapsed-body"));
        return;
    }
    card.classList.add("jvx-ie-io-collapsed-card");

    // Safety un-collapse if any forbidden element ever got tagged
    card.querySelectorAll(".jvx-ie-io-collapsed").forEach((el) => {
        if (isForbiddenCollapseTarget(el, card, rootEl, node)) {
            el.classList.remove("jvx-ie-io-collapsed");
        }
    });

    const targets = new Set();
    const slotSelectors = '.lg-node-slots, [data-slot-key], [data-slot-name], .lg-slot, .comfy-slot, [class*="node-slot"], [class*="lg-slot"]';
    card.querySelectorAll(slotSelectors).forEach((el) => {
        if (isForbiddenCollapseTarget(el, card, rootEl, node)) return;
        let cur = el;
        while (cur && cur.parentElement && cur.parentElement !== card) {
            if (isForbiddenCollapseTarget(cur.parentElement, card, rootEl, node)) break;
            cur = cur.parentElement;
        }
        if (!isForbiddenCollapseTarget(cur, card, rootEl, node)) {
            targets.add(cur);
        }
    });

    // Walk up from rootEl inside the body (stop BEFORE card's direct header sibling)
    let walker = rootEl;
    while (walker && walker.parentElement && walker !== card) {
        const parent = walker.parentElement;
        let prev = walker.previousElementSibling;
        while (prev) {
            if (!isForbiddenCollapseTarget(prev, card, rootEl, node)) {
                targets.add(prev);
            }
            prev = prev.previousElementSibling;
        }
        if (parent && parent !== card) {
            parent.classList.toggle("jvx-ie-io-collapsed-body", collapsed);
        }
        walker = parent;
    }

    targets.forEach((el) => {
        el.classList.add("jvx-ie-io-collapsed");
    });
}

function startIoPoll() {
    if (_ioPollStarted) return;
    _ioPollStarted = true;
    setInterval(() => {
        for (const [node, entry] of _ioRegistry.entries()) {
            if (!isLiveGraphNode(node)) {
                _ioRegistry.delete(node);
                continue;
            }
            applyIoCollapseDOM(entry);
            if (typeof entry.onPoll === "function") entry.onPoll();
        }
    }, 200);
}

// ---------------------------------------------------------------------------
// Default State & Normalization (with per-backend sampler persistence)
// ---------------------------------------------------------------------------
function getBackendKey(prof) {
    if (!prof || prof.id === "canvas_only") return "";
    return prof.id === "custom" ? `custom:${prof.name || "unknown"}` : String(prof.id);
}

function normalizeBackendSettingEntry(raw) {
    const v = (raw && typeof raw === "object") ? raw : {};
    const samplerStr = String(v.sampler || "euler");
    const schedulerStr = String(v.scheduler || "simple");
    const cfgVal = Number(clamp(Number(v.cfg ?? 1.0), 0.5, 20).toFixed(2));
    return {
        steps: Math.round(clamp(Number(v.steps ?? 8), 1, 100)),
        cfg: cfgVal,
        denoise: Number(clamp(Number(v.denoise ?? 1.0), 0.05, 1.0).toFixed(2)),
        sampler: samplerStr,
        scheduler: schedulerStr,
        draftScale: Number(clamp(Number(v.draftScale ?? 0.25), 0.25, 1.0).toFixed(2)),
        draftSteps: Math.round(clamp(Number(v.draftSteps ?? 3), 1, 30)),
        draftCfg: Number(clamp(Number(v.draftCfg ?? cfgVal), 0.5, 10).toFixed(2)),
        draftSampler: String(v.draftSampler || samplerStr),
        draftScheduler: String(v.draftScheduler || schedulerStr),
        multiple: normalizeMultiple(v.multiple ?? 8),
        guideMode: ["auto", "annotated", "coords"].includes(String(v.guideMode || "auto"))
            ? String(v.guideMode)
            : "auto",
    };
}

function captureBackendSettingsFromState(st) {
    return normalizeBackendSettingEntry({
        steps: st?.sampler?.steps,
        cfg: st?.sampler?.cfg,
        denoise: st?.sampler?.denoise,
        sampler: st?.sampler?.sampler,
        scheduler: st?.sampler?.scheduler,
        draftScale: st?.draft?.scale,
        draftSteps: st?.draft?.steps,
        draftCfg: st?.draft?.cfg,
        draftSampler: st?.draft?.sampler || st?.sampler?.sampler,
        draftScheduler: st?.draft?.scheduler || st?.sampler?.scheduler,
        multiple: st?.canvas?.multiple,
        guideMode: st?.prompt?.guideMode,
    });
}

const BACKEND_SETTINGS_LS_KEY = "jvx_image_editor_backend_settings_v1";

function loadStoredBackendSettingsMap() {
    try {
        const raw = window.localStorage?.getItem(BACKEND_SETTINGS_LS_KEY);
        if (!raw) return {};
        const parsed = JSON.parse(raw);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
        const out = {};
        for (const [k, v] of Object.entries(parsed)) {
            if (!k || k === "canvas_only" || !v || typeof v !== "object") continue;
            out[String(k)] = normalizeBackendSettingEntry(v);
        }
        return out;
    } catch {
        return {};
    }
}

function saveStoredBackendSettingEntry(key, entry) {
    if (!key || key === "canvas_only" || !entry || typeof entry !== "object") return;
    try {
        const map = loadStoredBackendSettingsMap();
        map[String(key)] = normalizeBackendSettingEntry(entry);
        window.localStorage?.setItem(BACKEND_SETTINGS_LS_KEY, JSON.stringify(map));
    } catch {
        // ignore storage quota / private mode errors
    }
}

function defaultBgLayer() {
    return {
        name: "",
        path: "",
        isRaw: false,
        natW: 0,
        natH: 0,
        visible: true,
        opacity: 1.0,
        rawExposure: 0.0,
        fitMode: "contain",
        color: { ...DEFAULT_COLOR_GRADE },
    };
}

function defaultState() {
    return {
        uiSize: [DEFAULT_W, DEFAULT_H],
        slotsCollapsed: false,
        runMode: "full",
        lastBackendId: "",
        backendSettings: {},
        runNonce: 0,
        canvas: {
            width: 1024,
            height: 1024,
            multiple: 8,
            bgColor: "#111318",
        },
        bgLayer: defaultBgLayer(),
        layers: [],
        bboxes: [],
        stackOrder: [],
        prompt: {
            positive: "",
            negative: "nsfw, worst quality, bad anatomy, watermark, jpeg artifact",
            guideMode: "auto",
            bboxExecMode: "auto",
            regionalConditioning: true,
            autoExpandBBox: true,
            translateToEn: false,
            preserveUnmasked: "auto",
            maskFeather: 8,
            charSheetMode: "off",
            charSheetBg: "white",
            charSheetMagicPrompt: true,
            charSheetDirectJson: true,
        },
        sampler: {
            steps: 8,
            cfg: 1.0,
            sampler: "euler",
            scheduler: "simple",
            denoise: 1.0,
            seed: Math.floor(Math.random() * 999999999999),
            seedMode: "randomize",
            samplingPreview: "auto",
        },
        draft: {
            scale: 0.25,
            steps: 3,
            cfg: 1.0,
            sampler: "euler",
            scheduler: "simple",
            blockDownstream: true,
        },
        multiAngle: {
            enabled: false,
            azimuth: 0,
            elevation: 0,
            distance: 1.0,
            grayMarginPct: 25,
            vlKeypointHint: true,
            backgroundHint: "",
            multiShot: false,
            shots: [],
        },
        faceDetailer: {
            mode: "auto",
            steps: 0,
            denoise: 0.45,
            maxFacePct: 18,
            maxFaces: 4,
            useBBoxRef: true,
        },
        outputColor: {
            enabled: true,
            ...DEFAULT_COLOR_GRADE,
        },
        lastResult: null,
    };
}

function normalizeState(raw) {
    const def = defaultState();
    if (!raw || typeof raw !== "object") return def;
    const mergedCanvas = { ...def.canvas, ...(raw.canvas || {}) };
    mergedCanvas.multiple = normalizeMultiple(mergedCanvas.multiple ?? 8);
    mergedCanvas.width = snapDim(mergedCanvas.width, mergedCanvas.multiple);
    mergedCanvas.height = snapDim(mergedCanvas.height, mergedCanvas.multiple);
    delete mergedCanvas.mode;

    const mergedSampler = { ...def.sampler, ...(raw.sampler || {}) };
    delete mergedSampler.resolution;
    if (!["auto", "latent_rgb", "off"].includes(mergedSampler.samplingPreview)) {
        mergedSampler.samplingPreview = "auto";
    }
    if (mergedSampler.seedMode === "random" || !["randomize", "fixed", "increment", "decrement"].includes(mergedSampler.seedMode)) {
        mergedSampler.seedMode = "randomize";
    }
    if (mergedSampler.seedMode === "randomize" && (!mergedSampler.seed || Number(mergedSampler.seed) === 0)) {
        mergedSampler.seed = Math.floor(Math.random() * 999999999999);
    }

    const mergedDraft = { ...def.draft, ...(raw.draft || {}) };
    if (mergedDraft.scale == null && raw.draft?.resolution) {
        mergedDraft.scale = clamp(Number(raw.draft.resolution) / Math.max(mergedCanvas.width, mergedCanvas.height, 1), 0.25, 1.0);
    }
    mergedDraft.scale = clamp(Number(mergedDraft.scale ?? 0.25), 0.25, 1.0);
    delete mergedDraft.resolution;

    return {
        ...def,
        ...raw,
        uiSize: isSizePair(raw.uiSize) ? [Number(raw.uiSize[0]), Number(raw.uiSize[1])] : def.uiSize,
        slotsCollapsed: Boolean(raw.slotsCollapsed),
        canvas: mergedCanvas,
        bgLayer: {
            ...defaultBgLayer(),
            ...(raw.bgLayer || {}),
            color: normalizeColorGrade(raw.bgLayer?.color),
        },
        layers: Array.isArray(raw.layers) ? raw.layers.map((l) => ({
            ...l,
            color: l.type === "text" ? l.color : normalizeColorGrade(l.color),
        })) : [],
        bboxes: Array.isArray(raw.bboxes) ? raw.bboxes.map((b) => ({ ...b })) : [],
        stackOrder: Array.isArray(raw.stackOrder) ? raw.stackOrder.map((id) => String(id)) : [],
        prompt: (() => {
            const p = { ...def.prompt, ...(raw.prompt || {}) };
            if (p.charSheetMode === "4col") p.charSheetMode = "4shot";
            else if (p.charSheetMode !== "4shot" && p.charSheetMode !== "1pass") p.charSheetMode = "off";
            p.charSheetBg = ["white", "light_gray", "neutral"].includes(p.charSheetBg) ? p.charSheetBg : "white";
            p.charSheetMagicPrompt = p.charSheetMagicPrompt !== false;
            p.charSheetDirectJson = p.charSheetDirectJson !== false;
            return p;
        })(),
        sampler: mergedSampler,
        draft: mergedDraft,
        backendSettings: (() => {
            const rawBs = (raw.backendSettings && typeof raw.backendSettings === "object" && !Array.isArray(raw.backendSettings))
                ? raw.backendSettings
                : {};
            const out = {};
            for (const [k, v] of Object.entries(rawBs)) {
                if (!k || k === "canvas_only" || !v || typeof v !== "object") continue;
                out[String(k)] = normalizeBackendSettingEntry(v);
            }
            return out;
        })(),
        multiAngle: (() => {
            const src = (raw.multiAngle && typeof raw.multiAngle === "object") ? raw.multiAngle : {};
            const az = clamp(Math.round(Number(src.azimuth || 0)), -180, 180);
            const el = clamp(Math.round(Number(src.elevation || 0)), -60, 90);
            const dist = Number(clamp(Number(src.distance ?? 1.0), 0.35, 2.50).toFixed(2));
            const grayMarginPct = clamp(Math.round(Number(src.grayMarginPct ?? 25)), 15, 50);
            const shots = Array.isArray(src.shots)
                ? src.shots.filter((s) => s && typeof s === "object").map((s) => ({
                    id: String(s.id || uid("shot")),
                    label: String(s.label || ""),
                    azimuth: clamp(Math.round(Number(s.azimuth || 0)), -180, 180),
                    elevation: clamp(Math.round(Number(s.elevation || 0)), -60, 90),
                    distance: Number(clamp(Number(s.distance ?? 1.0), 0.35, 2.50).toFixed(2)),
                    hint: String(s.hint || ""),
                }))
                : [];
            return {
                enabled: Boolean(src.enabled),
                azimuth: az,
                elevation: el,
                distance: dist,
                grayMarginPct,
                vlKeypointHint: src.vlKeypointHint !== false,
                backgroundHint: String(src.backgroundHint ?? src.sceneHint ?? ""),
                multiShot: Boolean(src.multiShot),
                shots,
            };
        })(),
        faceDetailer: (() => {
            const fc = (raw.faceDetailer && typeof raw.faceDetailer === "object") ? raw.faceDetailer : {};
            const mode = fc.mode === "off" ? "off" : "auto";
            return {
                mode,
                steps: clamp(Math.round(Number(fc.steps ?? 0)), 0, 60),
                denoise: Number(clamp(Number(fc.denoise ?? 0.45), 0.10, 1.00).toFixed(2)),
                maxFacePct: clamp(Math.round(Number(fc.maxFacePct ?? 18)), 5, 65),
                maxFaces: clamp(Math.round(Number(fc.maxFaces ?? 4)), 1, 8),
                useBBoxRef: fc.useBBoxRef !== false,
            };
        })(),
        outputColor: {
            enabled: raw.outputColor?.enabled !== false,
            ...normalizeColorGrade(raw.outputColor),
        },
        lastResult: raw.lastResult || null,
    };
}

// ---------------------------------------------------------------------------
// Main Studio UI Attachment
// ---------------------------------------------------------------------------
function attachImageEditorUI(node) {
    node.__jvxEditorInstanceId = uid("inst");
    ensureStyles();
    sanitizeNodeProperties(node);

    const stateWidget = (node.widgets || []).find((w) => w.name === "editor_state");
    hideRawWidget(stateWidget);

    let initialRaw = null;
    if (node.properties && node.properties[PROP_KEY]) {
        initialRaw = node.properties[PROP_KEY];
    } else if (stateWidget && typeof stateWidget.value === "string" && stateWidget.value.trim().startsWith("{")) {
        try { initialRaw = JSON.parse(stateWidget.value); } catch {}
    }
    let state = normalizeState(initialRaw);

    let tool = "select"; // select | brush | eraser | bbox
    let viewMode = "edit"; // edit | compare
    let selectedLayerId = state.layers.length ? state.layers[state.layers.length - 1].id : null;
    let selectedBBoxId = null;
    let brushColor = "#ffffff";
    let brushSize = 24;
    let brushOpacity = 1.0;
    let compareSplit = 0.5;
    let activeCompareShotIdx = 0;
    const colorCompareGuide = {
        active: false,
        scope: null, // "bg" | "layer:<id>" | "output"
        colorObj: null,
        split: 0.5,
    };

    function getColorScopeForObj(colorObj) {
        if (!colorObj) return null;
        if (state.bgLayer && state.bgLayer.color === colorObj) return "bg";
        if (state.outputColor && state.outputColor === colorObj) return "output";
        const found = (state.layers || []).find((l) => l && l.color === colorObj);
        return found ? `layer:${found.id}` : null;
    }

    function setColorExpandedGuide(colorObj, expanded) {
        const sc = getColorScopeForObj(colorObj);
        if (!sc) return;
        if (expanded) {
            colorCompareGuide.scope = sc;
            colorCompareGuide.colorObj = colorObj;
            colorCompareGuide.active = true;
        } else if (colorCompareGuide.scope === sc) {
            colorCompareGuide.active = false;
            colorCompareGuide.scope = null;
            colorCompareGuide.colorObj = null;
        }
        scheduleRenderCanvas();
    }

    function isColorSplitGuideVisible() {
        if (!colorCompareGuide.active || !colorCompareGuide.scope) return false;
        if (viewMode !== "edit") return false;
        if (colorCompareGuide.scope === "bg") {
            return Boolean(state.bgLayer?.path);
        }
        if (colorCompareGuide.scope.startsWith("layer:")) {
            const lid = colorCompareGuide.scope.slice("layer:".length);
            const lay = (state.layers || []).find((l) => l && l.id === lid);
            return Boolean(lay && lay.visible !== false && lay.type !== "text");
        }
        if (colorCompareGuide.scope === "output") {
            return true;
        }
        return false;
    }

    let viewZoom = 1.0;
    let viewPanX = 0;
    let viewPanY = 0;

    // Runtime caches (images, graded canvases, & paint canvases with LRU bounds)
    const imgCache = new Map();       // key: path + ev -> HTMLImageElement (max 64)
    const gradedImgCache = new Map(); // key: srcKey + colorSig -> HTMLCanvasElement (max 48)
    const paintCanvases = new Map();  // key: layer.id -> { canvas, ctx, dirty }
    const undoStack = [];
    const redoStack = [];
    const MAX_HISTORY = 40;

    let envInfo = {
        rawpy_available: true,
        samplers: ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde", "uni_pc", "res_multistep"],
        schedulers: ["simple", "normal", "karras", "sgm_uniform", "beta"],
        available_backends: {},
    };

    function syncStackOrder() {
        const bboxMap = new Map();
        state.bboxes.forEach((bb, idx) => {
            if (bb && bb.id) bboxMap.set(bb.id, { kind: "bbox", id: bb.id, item: bb, bboxIdx: idx, layerIdx: -1 });
        });
        const layerMap = new Map();
        state.layers.forEach((l, idx) => {
            if (l && l.id) layerMap.set(l.id, { kind: "layer", id: l.id, item: l, bboxIdx: -1, layerIdx: idx });
        });

        const seen = new Set();
        const ordered = [];
        const rawOrder = Array.isArray(state.stackOrder) ? state.stackOrder : [];
        for (const id of rawOrder) {
            if (seen.has(id)) continue;
            if (bboxMap.has(id)) {
                ordered.push(bboxMap.get(id));
                seen.add(id);
            } else if (layerMap.has(id)) {
                ordered.push(layerMap.get(id));
                seen.add(id);
            }
        }
        // Append any missing BBoxes first (top-down), then any missing Layers (top-down)
        const missingTop = [];
        for (const bb of state.bboxes) {
            if (bb && bb.id && !seen.has(bb.id)) {
                missingTop.push(bboxMap.get(bb.id));
                seen.add(bb.id);
            }
        }
        const missingLayers = [];
        for (let i = state.layers.length - 1; i >= 0; i--) {
            const l = state.layers[i];
            if (l && l.id && !seen.has(l.id)) {
                missingLayers.push(layerMap.get(l.id));
                seen.add(l.id);
            }
        }
        const finalEntries = ordered.length
            ? [...missingTop, ...ordered, ...missingLayers]
            : [...missingTop, ...missingLayers];
        state.stackOrder = finalEntries.map((e) => e.id);
        return finalEntries;
    }

    function prependStackOrder(id) {
        if (!id) return;
        const cur = Array.isArray(state.stackOrder) ? state.stackOrder : [];
        state.stackOrder = [id, ...cur.filter((x) => x !== id)];
    }

    function applyStackOrder(orderedIds) {
        const bboxById = new Map(state.bboxes.map((bb) => [bb.id, bb]));
        const layerById = new Map(state.layers.map((l) => [l.id, l]));
        const nextBBoxes = [];
        const nextLayersTopDown = [];
        const nextOrder = [];
        const seen = new Set();
        for (const id of orderedIds) {
            if (seen.has(id)) continue;
            if (bboxById.has(id)) {
                nextBBoxes.push(bboxById.get(id));
                nextOrder.push(id);
                seen.add(id);
            } else if (layerById.has(id)) {
                nextLayersTopDown.push(layerById.get(id));
                nextOrder.push(id);
                seen.add(id);
            }
        }
        for (const bb of state.bboxes) {
            if (!seen.has(bb.id)) { nextBBoxes.push(bb); nextOrder.push(bb.id); seen.add(bb.id); }
        }
        for (let i = state.layers.length - 1; i >= 0; i--) {
            const l = state.layers[i];
            if (!seen.has(l.id)) { nextLayersTopDown.push(l); nextOrder.push(l.id); seen.add(l.id); }
        }
        state.bboxes = nextBBoxes;
        state.layers = nextLayersTopDown.reverse();
        state.stackOrder = nextOrder;
    }

    function snapshotForUndo() {
        return JSON.stringify({
            canvas: state.canvas,
            bgLayer: state.bgLayer,
            layers: state.layers,
            bboxes: state.bboxes,
            stackOrder: state.stackOrder,
        });
    }

    function pushUndo() {
        undoStack.push(snapshotForUndo());
        if (undoStack.length > MAX_HISTORY) undoStack.shift();
        redoStack.length = 0;
        updateUndoButtons();
    }

    function applySnapshot(jsonStr) {
        try {
            const snap = JSON.parse(jsonStr);
            state.canvas = { ...state.canvas, ...(snap.canvas || {}) };
            state.bgLayer = { ...defaultBgLayer(), ...(snap.bgLayer || {}) };
            state.layers = Array.isArray(snap.layers) ? snap.layers : [];
            state.bboxes = Array.isArray(snap.bboxes) ? snap.bboxes : [];
            state.stackOrder = Array.isArray(snap.stackOrder) ? snap.stackOrder : [];
            syncStackOrder();
            if (selectedLayerId !== "__bg__" && !state.layers.some((l) => l.id === selectedLayerId)) {
                selectedLayerId = state.layers.length ? state.layers[state.layers.length - 1].id : (state.bgLayer.path ? "__bg__" : null);
            }
            if (!state.bboxes.some((b) => b.id === selectedBBoxId)) {
                selectedBBoxId = null;
            }
            persistState();
            renderSidebar();
            renderCanvas();
        } catch {}
    }

    function doUndo() {
        if (!undoStack.length) return;
        redoStack.push(snapshotForUndo());
        applySnapshot(undoStack.pop());
        updateUndoButtons();
    }

    function doRedo() {
        if (!redoStack.length) return;
        undoStack.push(snapshotForUndo());
        applySnapshot(redoStack.pop());
        updateUndoButtons();
    }

    let _activeSettingsBackendKey = "";
    let _pendingAdoptFromLegacyCustom = false;

    function saveActiveBackendSettings() {
        if (!_activeSettingsBackendKey || _activeSettingsBackendKey === "canvas_only") return;
        if (!state.backendSettings || typeof state.backendSettings !== "object") {
            state.backendSettings = {};
        }
        const snap = captureBackendSettingsFromState(state);
        state.backendSettings[_activeSettingsBackendKey] = snap;
        saveStoredBackendSettingEntry(_activeSettingsBackendKey, snap);
    }

    let _persistTimer = null;
    function persistStateImmediate() {
        if (_persistTimer) {
            clearTimeout(_persistTimer);
            _persistTimer = null;
        }
        saveActiveBackendSettings();
        sanitizeNodeProperties(node);
        node.properties = node.properties || {};
        if (isSizePair(node.size)) {
            state.uiSize = [Math.round(node.size[0]), Math.round(node.size[1])];
        }
        const serialized = JSON.stringify(state);
        node.properties[PROP_KEY] = JSON.parse(serialized);
        if (stateWidget) {
            stateWidget.value = serialized;
        }
    }

    function persistState() {
        saveActiveBackendSettings();
        if (_persistTimer) clearTimeout(_persistTimer);
        _persistTimer = setTimeout(persistStateImmediate, 90);
    }

    function getCanvasMultiple() {
        const m = normalizeMultiple(state.canvas.multiple ?? 8);
        state.canvas.multiple = m;
        return m;
    }

    function getCanvasDims() {
        const mult = getCanvasMultiple();
        return {
            w: snapDim(state.canvas.width || 1024, mult),
            h: snapDim(state.canvas.height || 1024, mult),
        };
    }

    function syncCanvasToBg() {
        const bg = state.bgLayer;
        if (!bg || !bg.natW || !bg.natH) return false;
        const mult = getCanvasMultiple();
        state.canvas.width = snapDim(bg.natW, mult);
        state.canvas.height = snapDim(bg.natH, mult);
        return true;
    }

    function getCanvasMegapixels() {
        const { w, h } = getCanvasDims();
        return Math.round(((w * h) / 1_000_000) * 100) / 100;
    }

    function applyCanvasMegapixels(targetMp, aspectOverride = null) {
        const mp = clamp(Number(targetMp) || 1.0, 0.1, 32.0);
        const targetPx = mp * 1_000_000;
        const mult = getCanvasMultiple();
        const { w: curW, h: curH } = getCanvasDims();
        let ar = aspectOverride && aspectOverride > 0 ? aspectOverride : (curW / Math.max(1, curH));
        // Snap AR to exact BG or standard aspect preset if within 2.5% to prevent cumulative drift
        if (!aspectOverride) {
            let matchedAr = false;
            if (state.bgLayer?.path && state.bgLayer.natW > 0 && state.bgLayer.natH > 0) {
                const bgAr = state.bgLayer.natW / state.bgLayer.natH;
                if (Math.abs(ar - bgAr) / bgAr <= 0.025) {
                    ar = bgAr;
                    matchedAr = true;
                }
            }
            if (!matchedAr) {
                for (const [, rw, rh] of ASPECT_PRESETS) {
                    const pAr = rw / rh;
                    if (Math.abs(ar - pAr) / pAr <= 0.025) {
                        ar = pAr;
                        break;
                    }
                }
            }
        }
        const idealW = Math.sqrt(targetPx * ar);
        const idealH = Math.sqrt(targetPx / ar);
        const lo = Math.max(mult, Math.ceil(64 / mult) * mult);
        const hi = Math.max(lo, Math.floor(MAX_CANVAS_DIM / mult) * mult);
        const wCand = [
            clamp(Math.floor(idealW / mult) * mult, lo, hi),
            clamp(Math.ceil(idealW / mult) * mult, lo, hi),
        ];
        const hCand = [
            clamp(Math.floor(idealH / mult) * mult, lo, hi),
            clamp(Math.ceil(idealH / mult) * mult, lo, hi),
        ];
        let bestW = snapDim(idealW, mult);
        let bestH = snapDim(idealH, mult);
        let bestScore = Infinity;
        for (const w of wCand) {
            for (const h of hCand) {
                const mpErr = Math.abs(w * h - targetPx) / targetPx;
                const arErr = Math.abs((w / h) - ar) / ar;
                const score = mpErr + 0.35 * arErr;
                if (score < bestScore) {
                    bestScore = score;
                    bestW = w;
                    bestH = h;
                }
            }
        }
        state.canvas.width = bestW;
        state.canvas.height = bestH;
    }

    function imageUrl(relPath, ev = 0) {
        return apiUrl(`/jvx_image_editor/image?path=${encodeURIComponent(relPath)}&ev=${encodeURIComponent(Number(ev || 0).toFixed(2))}`);
    }

    function getLoadedImage(layer) {
        if (!layer || !layer.path) return null;
        const ev = layer.isRaw ? Number(layer.rawExposure || 0) : 0;
        const key = `${layer.path}|${ev.toFixed(2)}`;
        const existing = imgCache.get(key);
        if (existing) return existing.complete && existing.naturalWidth > 0 ? existing : null;

        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => {
            if (!layer.natW || !layer.natH) {
                layer.natW = img.naturalWidth;
                layer.natH = img.naturalHeight;
            }
            renderCanvas();
        };
        img.src = imageUrl(layer.path, ev);
        if (imgCache.size >= 64) {
            const oldestKey = imgCache.keys().next().value;
            if (oldestKey !== undefined) imgCache.delete(oldestKey);
        }
        imgCache.set(key, img);
        return null;
    }

    function getGradedImageSource(srcImg, colorCfg, cachePrefix, maxEdge = 1280) {
        if (!srcImg || !isColorGradeActive(colorCfg)) return srcImg;
        const sig = colorGradeSig(colorCfg);
        const key = `${cachePrefix}|${maxEdge}|${sig}`;
        const cached = gradedImgCache.get(key);
        if (cached) return cached;
        const graded = renderGradedCanvasFromSource(srcImg, colorCfg, maxEdge);
        if (!graded) return srcImg;
        if (gradedImgCache.size >= 48) {
            const oldestKey = gradedImgCache.keys().next().value;
            if (oldestKey !== undefined) gradedImgCache.delete(oldestKey);
        }
        gradedImgCache.set(key, graded);
        return graded;
    }

    function getLoadedRefImage(relPath) {
        if (!relPath) return null;
        const key = `${relPath}|0.00`;
        const existing = imgCache.get(key);
        if (existing) return existing.complete && existing.naturalWidth > 0 ? existing : null;

        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => renderCanvas();
        img.src = imageUrl(relPath, 0);
        if (imgCache.size >= 64) {
            const oldestKey = imgCache.keys().next().value;
            if (oldestKey !== undefined) imgCache.delete(oldestKey);
        }
        imgCache.set(key, img);
        return null;
    }

    function ensurePaintCanvas(layer) {
        let rec = paintCanvases.get(layer.id);
        const dims = getCanvasDims();
        if (!rec) {
            const c = document.createElement("canvas");
            c.width = dims.w;
            c.height = dims.h;
            const ctx = c.getContext("2d");
            rec = { canvas: c, ctx, dirty: false, loadedPath: null };
            paintCanvases.set(layer.id, rec);
        }
        if (layer.path && rec.loadedPath !== layer.path) {
            rec.loadedPath = layer.path;
            const img = new Image();
            img.crossOrigin = "anonymous";
            img.onload = () => {
                rec.canvas.width = img.naturalWidth || dims.w;
                rec.canvas.height = img.naturalHeight || dims.h;
                rec.ctx.clearRect(0, 0, rec.canvas.width, rec.canvas.height);
                rec.ctx.drawImage(img, 0, 0);
                renderCanvas();
            };
            img.src = imageUrl(layer.path, 0) + `&t=${Date.now()}`;
        }
        return rec;
    }

    async function flushPaintLayer(layer) {
        const rec = paintCanvases.get(layer.id);
        if (!rec || !rec.dirty) return;
        rec.dirty = false;
        const blob = await new Promise((resolve) => rec.canvas.toBlob(resolve, "image/png"));
        if (!blob) return;
        const fd = new FormData();
        fd.append("layer_id", layer.id);
        fd.append("file", blob, `${layer.id}.png`);
        const resp = await fetchComfyApi("/jvx_image_editor/save_paint", { method: "POST", body: fd });
        const data = await resp.json();
        if (data.ok) {
            layer.path = data.rel_path;
            rec.loadedPath = data.rel_path;
            persistState();
        }
    }

    async function flushAllPaintLayers() {
        for (const l of state.layers) {
            if (l.type === "paint") {
                await flushPaintLayer(l);
            }
        }
    }

    async function translateTextToEnglish(text, btnEl = null) {
        const src = String(text || "");
        if (!src.trim()) return src;
        const origLabel = btnEl ? btnEl.textContent : "";
        if (btnEl) {
            btnEl.disabled = true;
            btnEl.textContent = "...";
        }
        try {
            statusEl.textContent = "Translating prompt to English...";
            const resp = await fetchComfyApi("/jvx_image_editor/translate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: src }),
            });
            const data = await resp.json();
            if (!data.ok) throw new Error(data.error || "Translation failed");
            statusEl.textContent = data.changed ? "Translated prompt to English" : "Prompt is already in English";
            return String(data.translated ?? src);
        } catch (err) {
            statusEl.textContent = `Translate error: ${err.message}`;
            return src;
        } finally {
            if (btnEl) {
                btnEl.disabled = false;
                btnEl.textContent = origLabel;
            }
        }
    }

    // -----------------------------------------------------------------------
    // OS Font Loader & Text Layer Measurement / Rendering
    // -----------------------------------------------------------------------
    let osFonts = [];
    const loadedBrowserFonts = new Map(); // fontName -> "loading" | "loaded" | "error"
    const _measureCanvas = document.createElement("canvas");
    const _measureCtx = _measureCanvas.getContext("2d");

    function cssSafeFontId(fontName) {
        let h = 0;
        for (let i = 0; i < fontName.length; i++) {
            h = ((h << 5) - h + fontName.charCodeAt(i)) | 0;
        }
        return `JVXFont_${Math.abs(h).toString(36)}`;
    }

    function ensureBrowserFont(fontName) {
        if (!fontName || typeof FontFace === "undefined") return;
        const st = loadedBrowserFonts.get(fontName);
        if (st) return;
        loadedBrowserFonts.set(fontName, "loading");
        const safeId = cssSafeFontId(fontName);
        const url = apiUrl(`/jvx_image_editor/font_file?name=${encodeURIComponent(fontName)}`);
        const face = new FontFace(safeId, `url("${url}")`);
        face.load()
            .then((loaded) => {
                document.fonts.add(loaded);
                loadedBrowserFonts.set(fontName, "loaded");
                scheduleRenderCanvas();
            })
            .catch(() => {
                loadedBrowserFonts.set(fontName, "error");
            });
    }

    function buildCanvasFontSpec(layer, fontSize) {
        const fname = String(layer.fontFamily || "").trim();
        let weight = "normal";
        let style = "normal";
        if (fname) {
            ensureBrowserFont(fname);
            const rawParts = fname.split(" / ").map((p) => p.trim()).filter(Boolean);
            const famCandidates = [];
            let styleTagAll = "";
            for (const part of rawParts) {
                let base = part;
                if (part.endsWith(")")) {
                    const openIdx = part.lastIndexOf("(");
                    if (openIdx > 0) {
                        styleTagAll += " " + part.slice(openIdx + 1, -1).toLowerCase();
                        base = part.slice(0, openIdx).trim();
                    }
                }
                base = base.replaceAll('"', "");
                if (base && !famCandidates.includes(base)) famCandidates.push(base);
            }
            if (styleTagAll.includes("bold") || styleTagAll.includes("black") || styleTagAll.includes("heavy") || styleTagAll.includes("太字")) {
                weight = "bold";
            }
            if (styleTagAll.includes("italic") || styleTagAll.includes("oblique") || styleTagAll.includes("斜体")) {
                style = "italic";
            }
            const safeId = cssSafeFontId(fname);
            const famListCss = famCandidates.map((c) => `"${c}"`).join(", ");
            const fallbackPart = famListCss ? `${famListCss}, ` : "";
            return `${style} ${weight} ${fontSize}px "${safeId}", ${fallbackPart}"Yu Gothic", "Meiryo", "Noto Sans CJK JP", sans-serif`;
        }
        return `${style} ${weight} ${fontSize}px "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "Hiragino Sans", sans-serif`;
    }

    function measureTextLayerMetrics(layer, targetCtx = null) {
        const mctx = targetCtx || _measureCtx;
        const rawText = String(layer.text != null ? layer.text : "Text");
        const lines = (rawText.length ? rawText : " ").split(/\r?\n/);
        const fontSize = Math.max(8, Math.round(Number(layer.fontSize) || 64));
        const strokeWidth = Math.max(0, Math.round(Number(layer.strokeWidth) || 0));
        const lineHeight = Math.max(12, Math.round(fontSize * 1.25));
        const padX = Math.max(8, Math.round(fontSize * 0.25 + strokeWidth));
        const padY = Math.max(6, Math.round(fontSize * 0.20 + strokeWidth));

        mctx.save();
        mctx.font = buildCanvasFontSpec(layer, fontSize);
        const lineWidths = lines.map((ln) => Math.max(1, mctx.measureText(ln || " ").width));
        mctx.restore();

        const contentW = Math.max(20, Math.ceil(Math.max(...lineWidths)));
        const contentH = Math.max(lineHeight, lines.length * lineHeight);
        const boxW = contentW + padX * 2;
        const boxH = contentH + padY * 2;
        layer.natW = boxW;
        layer.natH = boxH;
        return { lines, fontSize, strokeWidth, lineHeight, padX, padY, lineWidths, boxW, boxH };
    }

    function drawTextLayerLocal(targetCtx, layer, dw, dh) {
        const m = measureTextLayerMetrics(layer, targetCtx);
        const sx = dw / Math.max(1, m.boxW);
        const sy = dh / Math.max(1, m.boxH);

        targetCtx.save();
        targetCtx.scale(sx, sy);
        targetCtx.translate(-m.boxW * 0.5, -m.boxH * 0.5);

        const bgOpacity = clamp(Number(layer.bgOpacity ?? 0), 0, 1);
        if (bgOpacity > 0.001) {
            const hex = String(layer.bgColor || "#000000").replace("#", "");
            let r = 0, g = 0, b = 0;
            if (hex.length >= 6) {
                r = parseInt(hex.slice(0, 2), 16) || 0;
                g = parseInt(hex.slice(2, 4), 16) || 0;
                b = parseInt(hex.slice(4, 6), 16) || 0;
            }
            const rad = Math.max(4, Math.round(Math.min(m.boxW, m.boxH) * 0.08));
            targetCtx.fillStyle = `rgba(${r}, ${g}, ${b}, ${bgOpacity})`;
            targetCtx.beginPath();
            if (typeof targetCtx.roundRect === "function") {
                targetCtx.roundRect(0, 0, m.boxW, m.boxH, rad);
            } else {
                targetCtx.rect(0, 0, m.boxW, m.boxH);
            }
            targetCtx.fill();
        }

        targetCtx.font = buildCanvasFontSpec(layer, m.fontSize);
        targetCtx.textBaseline = "top";
        targetCtx.lineJoin = "round";
        targetCtx.lineCap = "round";
        const align = layer.align || "center";

        m.lines.forEach((ln, idx) => {
            if (!ln) return;
            const lw = m.lineWidths[idx];
            let tx = (m.boxW - lw) * 0.5;
            if (align === "left") tx = m.padX;
            else if (align === "right") tx = m.boxW - m.padX - lw;
            const ty = m.padY + idx * m.lineHeight + Math.max(0, (m.lineHeight - m.fontSize) * 0.35);

            if (m.strokeWidth > 0) {
                targetCtx.lineWidth = m.strokeWidth * 2;
                targetCtx.strokeStyle = layer.strokeColor || "#000000";
                targetCtx.strokeText(ln, tx, ty);
            }
            targetCtx.fillStyle = layer.color || "#ffffff";
            targetCtx.fillText(ln, tx, ty);
        });

        targetCtx.restore();
    }

    fetchComfyApi("/jvx_image_editor/font_list")
        .then((r) => r.json())
        .then((data) => {
            if (data && Array.isArray(data.fonts)) {
                osFonts = data.fonts;
                renderSidebar();
            }
        })
        .catch(() => {});

    // -----------------------------------------------------------------------
    // Build DOM Structure
    // -----------------------------------------------------------------------
    const root = document.createElement("div");
    root.className = "jvx-ie-root";

    // Stop LiteGraph/Vue canvas pan/zoom interference inside UI
    for (const evName of ["pointerdown", "mousedown", "contextmenu"]) {
        root.addEventListener(evName, (e) => {
            e.stopPropagation();
        });
    }

    // Top Bar
    const topBar = document.createElement("div");
    topBar.className = "jvx-ie-topbar";

    const ioBtn = document.createElement("button");
    ioBtn.className = "jvx-ie-btn io-toggle";
    ioBtn.title = "Toggle I/O Slots";

    function updateIoBtnLabel() {
        const inCnt = (node.inputs || []).filter((i) => i.link != null).length;
        const outCnt = (node.outputs || []).filter((o) => Array.isArray(o.links) && o.links.length > 0).length;
        const arrow = state.slotsCollapsed ? "▸" : "▾";
        ioBtn.textContent = `${arrow} I/O (${inCnt}→${outCnt})`;
        ioBtn.classList.toggle("expanded", !state.slotsCollapsed);
    }

    let _lastPolledBackendSig = "";
    function pollUpstreamBackendChange() {
        const prof = getActiveBackendProfile();
        const nextKey = getBackendKey(prof);
        const sig = `${nextKey || "canvas_only"}|${prof.short}`;
        if (!_lastPolledBackendSig) {
            _lastPolledBackendSig = sig;
            if (nextKey && _activeSettingsBackendKey !== nextKey) {
                syncBackendBadge(true);
            }
            return;
        }
        if (sig !== _lastPolledBackendSig || (nextKey !== _activeSettingsBackendKey)) {
            _lastPolledBackendSig = sig;
            syncBackendBadge(true);
            if (viewMode === "angle") renderAnglePreview();
        }
    }

    const ioEntry = {
        node,
        rootEl: root,
        getCollapsed: () => state.slotsCollapsed,
        updateBtn: updateIoBtnLabel,
        onPoll: pollUpstreamBackendChange,
    };

    function ensureRegistered() {
        if (isLiveGraphNode(node)) {
            _ioRegistry.set(node, ioEntry);
            startIoPoll();
            applyIoCollapseDOM(ioEntry);
        }
    }

    ioBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const keepW = isSizePair(node.size) ? Math.round(node.size[0]) : DEFAULT_W;
        const keepH = isSizePair(node.size) ? Math.round(node.size[1]) : DEFAULT_H;
        state.slotsCollapsed = !state.slotsCollapsed;
        persistState();
        ensureRegistered();
        requestAnimationFrame(() => {
            if (isVueNodesMode() && isLiveGraphNode(node) && isSizePair(node.size)) {
                if (Math.abs(node.size[0] - keepW) > 2 || Math.abs(node.size[1] - keepH) > 2) {
                    node.size[0] = keepW;
                    node.size[1] = keepH;
                    node.setSize?.([keepW, keepH]);
                }
            }
            scheduleRenderCanvas();
        });
    });

    function isAngleSupportedByBackend() {
        const prof = getActiveBackendProfile();
        return Boolean(prof && prof.angleMode && prof.angleMode !== "none");
    }

    function setSidebarTab(nextTab) {
        if (nextTab === "angle" && !isAngleSupportedByBackend()) return;
        activeTab = nextTab;
        if (activeTab !== "angle") {
            if (state.multiAngle && state.multiAngle.enabled) {
                state.multiAngle.enabled = false;
            }
            if (viewMode === "angle") {
                viewMode = "edit";
            }
        }
        tabEls.forEach(([tid, el, p]) => {
            el.classList.toggle("active", tid === activeTab);
            p.classList.toggle("active", tid === activeTab);
        });
        persistState();
        syncToolbar();
        renderSidebar(false);
    }

    const mkToolBtn = (id, label, title) => {
        const b = document.createElement("button");
        b.className = "jvx-ie-btn";
        b.textContent = label;
        b.title = title;
        b.dataset.tool = id;
        b.addEventListener("click", () => {
            tool = id;
            viewMode = "edit";
            syncToolbar();
            renderCanvas();
        });
        return b;
    };

    const btnSelect = mkToolBtn("select", "↖ Select", "Select, move, scale, and rotate layers or BBoxes (Ctrl+Drag: Draw BBox)");
    const btnBrush = mkToolBtn("brush", "🖌 Brush", "Draw on paint layer (auto-creates paint layer if needed)");
    const btnEraser = mkToolBtn("eraser", "🧹 Eraser", "Erase on active paint layer");

    const btnEditView = document.createElement("button");
    btnEditView.className = "jvx-ie-btn";
    btnEditView.textContent = "Edit";
    btnEditView.title = "Switch to 2D Canvas Editor view";
    btnEditView.addEventListener("click", () => {
        viewMode = "edit";
        syncToolbar();
        renderCanvas();
    });

    function isAngleEffectivelyActive() {
        if (!isAngleSupportedByBackend()) return false;
        const ma = state.multiAngle || {};
        if (!ma.enabled) return false;
        if (ma.multiShot && Array.isArray(ma.shots) && ma.shots.length > 0) return true;
        return (
            Math.abs(Number(ma.azimuth || 0)) >= 2 ||
            Math.abs(Number(ma.elevation || 0)) >= 2 ||
            Math.abs(Number(ma.distance ?? 1.0) - 1.0) >= 0.04
        );
    }

    const btnAngleView = document.createElement("button");
    btnAngleView.className = "jvx-ie-btn";
    btnAngleView.textContent = "🎥 Angle (Beta)";
    btnAngleView.title = "Interactive 3D Camera Angle (Beta • MiniMax-H3 / Qwen 2511 Recommended)";
    btnAngleView.addEventListener("click", () => {
        if (!isAngleSupportedByBackend()) return;
        if (viewMode === "angle") {
            viewMode = "edit";
        } else {
            viewMode = "angle";
            if (activeTab !== "angle") {
                setSidebarTab("angle");
                return;
            }
        }
        syncToolbar();
        renderCanvas();
        renderAnglePreview();
    });

    const btnCompareView = document.createElement("button");
    btnCompareView.className = "jvx-ie-btn";
    btnCompareView.textContent = "⇄ Compare";
    btnCompareView.title = "Compare Before and After results with a split slider";
    btnCompareView.addEventListener("click", () => {
        viewMode = "compare";
        syncToolbar();
    });

    const btnUndo = document.createElement("button");
    btnUndo.className = "jvx-ie-btn";
    btnUndo.textContent = "↶";
    btnUndo.title = "Undo (Ctrl+Z)";
    btnUndo.addEventListener("click", doUndo);

    const btnRedo = document.createElement("button");
    btnRedo.className = "jvx-ie-btn";
    btnRedo.textContent = "↷";
    btnRedo.title = "Redo (Ctrl+Y)";
    btnRedo.addEventListener("click", doRedo);

    function updateUndoButtons() {
        btnUndo.disabled = undoStack.length === 0;
        btnRedo.disabled = redoStack.length === 0;
    }

    const statusWrap = document.createElement("div");
    statusWrap.className = "jvx-ie-status-wrap";
    const statusEl = document.createElement("span");
    statusEl.className = "jvx-ie-status";
    statusEl.textContent = "Ready • Drop images/RAW";
    const progPctEl = document.createElement("span");
    progPctEl.className = "jvx-ie-prog-pct";
    statusWrap.append(statusEl, progPctEl);

    const progTrack = document.createElement("div");
    progTrack.className = "jvx-ie-prog-track";
    const progFill = document.createElement("div");
    progFill.className = "jvx-ie-prog-fill";
    progTrack.append(progFill);

    let _progFadeTimer = null;
    const execState = {
        active: false,
        stageIdx: 0,
        stageTotal: 1,
        stageLabel: "",
    };

    function setProgressUI(mode, pct = 0, label = null) {
        if (_progFadeTimer) {
            clearTimeout(_progFadeTimer);
            _progFadeTimer = null;
        }
        progFill.classList.remove("active", "indeterminate", "done", "error");
        if (label != null) {
            statusEl.textContent = label;
            statusEl.title = label;
        }
        if (mode === "idle") {
            progFill.style.width = "0%";
            progPctEl.textContent = "";
            progPctEl.classList.remove("visible");
        } else if (mode === "indeterminate") {
            progFill.style.width = "";
            progFill.classList.add("indeterminate");
            progPctEl.textContent = "";
            progPctEl.classList.remove("visible");
        } else if (mode === "determinate") {
            const p = clamp(Math.round(Number(pct) || 0), 0, 100);
            progFill.style.width = `${p}%`;
            progFill.classList.add("active");
            progPctEl.textContent = `${p}%`;
            progPctEl.classList.add("visible");
        } else if (mode === "done") {
            progFill.classList.add("done");
            progPctEl.textContent = "100%";
            progPctEl.classList.add("visible");
            _progFadeTimer = setTimeout(() => {
                progFill.classList.remove("done", "active");
                progFill.style.width = "0%";
                progPctEl.classList.remove("visible");
            }, 1800);
        } else if (mode === "error") {
            progFill.classList.add("error");
            progPctEl.textContent = "";
            progPctEl.classList.remove("visible");
            _progFadeTimer = setTimeout(() => {
                progFill.classList.remove("error");
                progFill.style.width = "0%";
            }, 3000);
        }
    }

    const btnDraft = document.createElement("button");
    btnDraft.className = "jvx-ie-btn draft";
    btnDraft.textContent = "⚡ Draft";
    btnDraft.title = "Fast low-res draft preview (blocks downstream save by default)";

    const btnRun = document.createElement("button");
    btnRun.className = "jvx-ie-btn run";
    btnRun.textContent = "▶ Run";
    btnRun.title = "Full quality generation & image output using connected Backend";

    const sep1 = document.createElement("div"); sep1.className = "jvx-ie-sep";
    const sep2 = document.createElement("div"); sep2.className = "jvx-ie-sep";
    const sep3 = document.createElement("div"); sep3.className = "jvx-ie-sep";
    const spacer = document.createElement("div"); spacer.className = "jvx-ie-spacer";

    const backendPill = document.createElement("button");
    backendPill.type = "button";
    backendPill.className = "jvx-ie-backend-pill";
    backendPill.title = "Active Model Backend (click to open Sampler settings)";
    backendPill.addEventListener("click", () => {
        setSidebarTab("sampler");
        renderCanvas();
    });

    function getActiveBackendProfile() {
        return detectConnectedBackendProfile(node);
    }

    function applyBackendSettingsSnapshot(snap, multipleFallback = 8) {
        if (!snap || typeof snap !== "object") return;
        const norm = normalizeBackendSettingEntry({ ...snap, multiple: snap.multiple ?? multipleFallback });
        state.sampler.steps = norm.steps;
        state.sampler.cfg = norm.cfg;
        state.sampler.denoise = norm.denoise;
        state.sampler.sampler = norm.sampler;
        state.sampler.scheduler = norm.scheduler;
        state.draft.scale = norm.draftScale;
        state.draft.steps = norm.draftSteps;
        state.draft.cfg = norm.draftCfg;
        state.draft.sampler = norm.draftSampler;
        state.draft.scheduler = norm.draftScheduler;
        state.canvas.multiple = norm.multiple;
        state.canvas.width = snapDim(state.canvas.width, norm.multiple);
        state.canvas.height = snapDim(state.canvas.height, norm.multiple);
        state.prompt.guideMode = norm.guideMode;
    }

    function applyBackendDefaults(prof, announce = true) {
        if (!prof || prof.id === "canvas_only") return;
        const key = getBackendKey(prof);
        applyBackendSettingsSnapshot({
            steps: prof.steps,
            cfg: prof.cfg,
            denoise: 1.0,
            sampler: prof.sampler,
            scheduler: prof.scheduler,
            draftScale: prof.draftScale,
            draftSteps: prof.draftSteps,
            draftCfg: clamp(Number(prof.cfg ?? 1.0), 0.5, 10),
            draftSampler: prof.sampler,
            draftScheduler: prof.scheduler,
            multiple: prof.multiple,
            guideMode: "auto",
        }, prof.multiple);
        state.lastBackendId = key;
        _activeSettingsBackendKey = key;
        _pendingAdoptFromLegacyCustom = false;
        persistStateImmediate();
        renderSidebar(true);
        renderCanvas();
        if (announce) {
            statusEl.textContent = `Applied ${prof.name} defaults (${prof.steps}st, CFG ${prof.cfg}, mult ${prof.multiple})`;
        }
    }

    function restoreBackendSettings(prof, savedSnap, announce = true) {
        if (!prof || prof.id === "canvas_only" || !savedSnap) return;
        const key = getBackendKey(prof);
        applyBackendSettingsSnapshot(savedSnap, prof.multiple);
        state.lastBackendId = key;
        _activeSettingsBackendKey = key;
        _pendingAdoptFromLegacyCustom = false;
        persistStateImmediate();
        renderSidebar(true);
        renderCanvas();
        if (announce) {
            statusEl.textContent = `Restored ${prof.name} settings (${state.sampler.steps}st, CFG ${state.sampler.cfg}, ${state.sampler.sampler})`;
        }
    }

    function syncBackendBadge(autoAdoptIfChanged = false) {
        const prof = getActiveBackendProfile();
        const nextKey = getBackendKey(prof);
        _lastPolledBackendSig = `${nextKey || "canvas_only"}|${prof.short}`;
        backendPill.textContent = `● ${prof.short}`;
        backendPill.style.borderColor = prof.color;
        backendPill.style.color = prof.color;
        backendPill.title = `Connected Backend: ${prof.name} (click to open Sampler settings)`;
        const maxAz = Number(prof.maxAzimuth || 45);
        if (state.multiAngle && Math.abs(Number(state.multiAngle.azimuth || 0)) > maxAz) {
            state.multiAngle.azimuth = clamp(Math.round(Number(state.multiAngle.azimuth || 0)), -maxAz, maxAz);
        }
        if (prof.supportsCharSheet === false && state.prompt && state.prompt.charSheetMode && state.prompt.charSheetMode !== "off") {
            state.prompt.charSheetMode = "off";
        }
        if (!isAngleSupportedByBackend()) {
            if (state.multiAngle && state.multiAngle.enabled) {
                state.multiAngle.enabled = false;
            }
            if (viewMode === "angle") viewMode = "edit";
            if (activeTab === "angle") {
                activeTab = "layers";
                tabEls.forEach(([tid, el, p]) => {
                    el.classList.toggle("active", tid === activeTab);
                    p.classList.toggle("active", tid === activeTab);
                });
            }
        }
        if (autoAdoptIfChanged) {
            if (_activeSettingsBackendKey && _activeSettingsBackendKey !== nextKey) {
                saveActiveBackendSettings();
            }
            if (!nextKey) {
                if (_activeSettingsBackendKey) {
                    _activeSettingsBackendKey = "";
                    state.lastBackendId = "";
                    persistState();
                    renderSidebar();
                } else {
                    renderSidebar();
                }
            } else if (_activeSettingsBackendKey !== nextKey) {
                if (_pendingAdoptFromLegacyCustom) {
                    _pendingAdoptFromLegacyCustom = false;
                    state.lastBackendId = nextKey;
                    _activeSettingsBackendKey = nextKey;
                    persistState();
                    renderSidebar();
                } else {
                    const saved = state.backendSettings?.[nextKey] || loadStoredBackendSettingsMap()[nextKey];
                    if (saved && typeof saved === "object") {
                        restoreBackendSettings(prof, saved, true);
                    } else {
                        applyBackendDefaults(prof, true);
                    }
                }
            }
        }
        syncToolbar();
    }

    topBar.append(
        ioBtn, backendPill, sep1,
        btnSelect, btnBrush, btnEraser, sep2,
        btnEditView, btnAngleView, btnCompareView, sep3,
        btnUndo, btnRedo,
        spacer, statusWrap, btnDraft, btnRun
    );

    // Main Split Area
    const main = document.createElement("div");
    main.className = "jvx-ie-main";

    // Stage Wrap
    const stageWrap = document.createElement("div");
    stageWrap.className = "jvx-ie-stage-wrap";

    const canvas = document.createElement("canvas");
    canvas.className = "jvx-ie-canvas";
    const ctx = canvas.getContext("2d");

    const hud = document.createElement("div");
    hud.className = "jvx-ie-hud";
    for (const evName of ["pointerdown", "mousedown", "dblclick", "wheel"]) {
        hud.addEventListener(evName, (e) => e.stopPropagation());
    }
    const hudInfo = document.createElement("span");
    hudInfo.style.marginRight = "2px";

    const mkHudBtn = (label, title, onClick) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "jvx-ie-btn";
        b.style.padding = "1px 6px";
        b.style.fontSize = "10px";
        b.textContent = label;
        b.title = title;
        b.addEventListener("pointerdown", (e) => {
            e.stopPropagation();
        });
        b.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            onClick();
        });
        return b;
    };

    const btnZoomOut = mkHudBtn("−", "Zoom out canvas", () => {
        viewZoom = clamp(viewZoom / 1.2, 0.2, 6.0);
        renderCanvas();
    });
    const btnFit = mkHudBtn("Fit", "Reset canvas zoom (100%) and pan to fit viewport", () => {
        dragOp = null;
        viewZoom = 1.0;
        viewPanX = 0;
        viewPanY = 0;
        renderCanvas();
        scheduleRenderCanvas();
        statusEl.textContent = "View reset to Fit (100%)";
    });
    const btnZoomIn = mkHudBtn("+", "Zoom in canvas", () => {
        viewZoom = clamp(viewZoom * 1.2, 0.2, 6.0);
        renderCanvas();
    });
    hud.append(hudInfo, btnZoomOut, btnFit, btnZoomIn);

    // Compare View Overlay
    const compareEl = document.createElement("div");
    compareEl.className = "jvx-ie-compare";
    const cmpBox = document.createElement("div");
    cmpBox.className = "jvx-ie-cmp-box";
    const cmpBeforeImg = document.createElement("img");
    cmpBeforeImg.className = "jvx-ie-cmp-img";
    const cmpAfterImg = document.createElement("img");
    cmpAfterImg.className = "jvx-ie-cmp-after";
    const cmpAfterGradeCanvas = document.createElement("canvas");
    cmpAfterGradeCanvas.className = "jvx-ie-cmp-after";
    cmpAfterGradeCanvas.style.display = "none";
    const cmpLine = document.createElement("div");
    cmpLine.className = "jvx-ie-cmp-line";
    const cmpHandle = document.createElement("div");
    cmpHandle.className = "jvx-ie-cmp-handle";
    cmpHandle.textContent = "◀▶";
    const cmpBadgeL = document.createElement("div");
    cmpBadgeL.className = "jvx-ie-cmp-badge left";
    cmpBadgeL.textContent = "BEFORE";
    const cmpBadgeR = document.createElement("div");
    cmpBadgeR.className = "jvx-ie-cmp-badge right";
    cmpBadgeR.textContent = "AFTER";

    cmpBox.append(cmpBeforeImg, cmpAfterImg, cmpAfterGradeCanvas, cmpLine, cmpHandle, cmpBadgeL, cmpBadgeR);

    function copyTextToClipboard(txt, btnEl) {
        const s = String(txt || "");
        if (!s) return;
        const flash = () => {
            if (!btnEl) return;
            const orig = btnEl.textContent;
            btnEl.textContent = "✓ Copied";
            setTimeout(() => { btnEl.textContent = orig; }, 1100);
        };
        if (navigator?.clipboard?.writeText) {
            navigator.clipboard.writeText(s).then(flash).catch(() => {});
        } else {
            try {
                const ta = document.createElement("textarea");
                ta.value = s;
                ta.style.position = "fixed";
                ta.style.opacity = "0";
                document.body.appendChild(ta);
                ta.select();
                document.execCommand("copy");
                document.body.removeChild(ta);
                flash();
            } catch {}
        }
    }

    const cmpPromptBox = document.createElement("div");
    cmpPromptBox.className = "jvx-ie-cmp-prompt-box";
    for (const evName of ["pointerdown", "mousedown", "dblclick", "wheel"]) {
        cmpPromptBox.addEventListener(evName, (e) => e.stopPropagation());
    }
    const cmpPromptHead = document.createElement("div");
    cmpPromptHead.className = "jvx-ie-sec-title";
    const cmpPromptTitle = document.createElement("span");
    cmpPromptTitle.textContent = "Executed Prompt";
    const cmpPromptBtns = document.createElement("div");
    cmpPromptBtns.className = "jvx-ie-row";
    cmpPromptBtns.style.gap = "4px";
    const btnCmpCopyPrompt = document.createElement("button");
    btnCmpCopyPrompt.type = "button";
    btnCmpCopyPrompt.className = "jvx-ie-btn";
    btnCmpCopyPrompt.style.cssText = "padding:1px 6px;font-size:9.5px;text-transform:none;";
    btnCmpCopyPrompt.textContent = "📋 Copy";
    btnCmpCopyPrompt.addEventListener("click", () => copyTextToClipboard(getActiveComparePrompt(), btnCmpCopyPrompt));
    const btnCmpClosePrompt = document.createElement("button");
    btnCmpClosePrompt.type = "button";
    btnCmpClosePrompt.className = "jvx-ie-icon-btn";
    btnCmpClosePrompt.textContent = "×";
    btnCmpClosePrompt.title = "Close prompt view";
    btnCmpClosePrompt.addEventListener("click", () => {
        cmpPromptBox.classList.remove("visible");
        btnCmpPromptToggle.classList.remove("active");
    });
    cmpPromptBtns.append(btnCmpCopyPrompt, btnCmpClosePrompt);
    cmpPromptHead.append(cmpPromptTitle, cmpPromptBtns);

    const cmpPromptTa = document.createElement("textarea");
    cmpPromptTa.className = "jvx-ie-exec-prompt";
    cmpPromptTa.readOnly = true;
    cmpPromptTa.placeholder = "No executed prompt yet — click ⚡ Draft or ▶ Run";
    cmpPromptBox.append(cmpPromptHead, cmpPromptTa);

    const cmpBar = document.createElement("div");
    cmpBar.className = "jvx-ie-cmp-bar";
    const cmpShotRow = document.createElement("div");
    cmpShotRow.className = "jvx-ie-cmp-shots";
    const cmpMeta = document.createElement("span");
    cmpMeta.className = "jvx-ie-cmp-meta";
    const btnCmpPromptToggle = document.createElement("button");
    btnCmpPromptToggle.type = "button";
    btnCmpPromptToggle.className = "jvx-ie-btn";
    btnCmpPromptToggle.textContent = "📝 Prompt";
    btnCmpPromptToggle.title = "Show or hide the final prompt sent to the model";
    btnCmpPromptToggle.addEventListener("click", () => {
        const nextVis = !cmpPromptBox.classList.contains("visible");
        cmpPromptBox.classList.toggle("visible", nextVis);
        btnCmpPromptToggle.classList.toggle("active", nextVis);
    });
    const btnApplyAsLayer = document.createElement("button");
    btnApplyAsLayer.className = "jvx-ie-btn";
    btnApplyAsLayer.textContent = "➕ Apply as Layer";
    btnApplyAsLayer.title = "Import After image onto the canvas as a new layer";
    cmpBar.append(cmpShotRow, cmpMeta, btnCmpPromptToggle, btnApplyAsLayer);
    compareEl.append(cmpBox, cmpPromptBox, cmpBar);

    function shouldPreviewOutputColorOnCompare() {
        const res = state.lastResult;
        if (!res || res.appliedOutputColor) return false;
        return isColorGradeActive(state.outputColor);
    }

    function updateCompareGradeOverlay() {
        if (!shouldPreviewOutputColorOnCompare() || !cmpAfterImg.complete || !cmpAfterImg.naturalWidth) {
            cmpAfterGradeCanvas.style.display = "none";
            return;
        }
        const graded = getGradedImageSource(cmpAfterImg, state.outputColor, `cmp|${cmpAfterImg.src}`, 1280);
        if (graded && graded !== cmpAfterImg) {
            if (cmpAfterGradeCanvas.width !== graded.width || cmpAfterGradeCanvas.height !== graded.height) {
                cmpAfterGradeCanvas.width = graded.width;
                cmpAfterGradeCanvas.height = graded.height;
            }
            const gctx = cmpAfterGradeCanvas.getContext("2d");
            gctx.clearRect(0, 0, graded.width, graded.height);
            gctx.drawImage(graded, 0, 0);
            cmpAfterGradeCanvas.style.display = "block";
        } else {
            cmpAfterGradeCanvas.style.display = "none";
        }
    }

    function layoutCompareBox() {
        const res = state.lastResult;
        const afterFile = getActiveCompareAfterFilename();
        if (!res || !res.before || !afterFile) {
            cmpBox.style.display = "none";
            return;
        }
        cmpBox.style.display = "";
        const sw = Math.round(stageWrap.clientWidth || compareEl.clientWidth || 0);
        const sh = Math.round(stageWrap.clientHeight || compareEl.clientHeight || 0);
        if (sw <= 32 || sh <= 64) return;

        const barH = Math.max(32, Math.ceil(cmpBar.offsetHeight || 32));
        const bottomReserve = barH + 14;
        compareEl.style.paddingBottom = `${bottomReserve}px`;
        cmpPromptBox.style.bottom = `${barH + 12}px`;
        const availW = Math.max(40, sw - 28);
        const availH = Math.max(40, sh - bottomReserve - 12);
        let natW = (cmpAfterImg.complete && cmpAfterImg.naturalWidth > 0)
            ? cmpAfterImg.naturalWidth
            : ((cmpBeforeImg.complete && cmpBeforeImg.naturalWidth > 0)
                ? cmpBeforeImg.naturalWidth
                : (Number(res.width) || getCanvasDims().w));
        let natH = (cmpAfterImg.complete && cmpAfterImg.naturalHeight > 0)
            ? cmpAfterImg.naturalHeight
            : ((cmpBeforeImg.complete && cmpBeforeImg.naturalHeight > 0)
                ? cmpBeforeImg.naturalHeight
                : (Number(res.height) || getCanvasDims().h));
        natW = Math.max(1, natW);
        natH = Math.max(1, natH);

        const fitScale = Math.min(availW / natW, availH / natH);
        const boxW = Math.max(40, Math.floor(natW * fitScale));
        const boxH = Math.max(40, Math.floor(natH * fitScale));
        cmpBox.style.width = `${boxW}px`;
        cmpBox.style.height = `${boxH}px`;
    }

    cmpBeforeImg.addEventListener("load", () => {
        layoutCompareBox();
        updateCompareVisuals();
    });

    cmpAfterImg.addEventListener("load", () => {
        layoutCompareBox();
        updateCompareGradeOverlay();
        updateCompareVisuals();
    });

    function updateCompareVisuals() {
        const pct = clamp(compareSplit, 0, 1) * 100;
        cmpAfterImg.style.clipPath = `inset(0 0 0 ${pct}%)`;
        cmpAfterGradeCanvas.style.clipPath = `inset(0 0 0 ${pct}%)`;
        cmpLine.style.left = `${pct}%`;
        cmpHandle.style.left = `${pct}%`;
    }

    let cmpDragging = false;
    function setSplitFromPointer(e) {
        const rect = cmpBox.getBoundingClientRect();
        if (rect.width <= 0) return;
        compareSplit = clamp((e.clientX - rect.left) / rect.width, 0, 1);
        updateCompareVisuals();
    }
    cmpBox.addEventListener("pointerdown", (e) => {
        cmpDragging = true;
        cmpBox.setPointerCapture(e.pointerId);
        setSplitFromPointer(e);
    });
    cmpBox.addEventListener("pointermove", (e) => {
        if (cmpDragging) setSplitFromPointer(e);
    });
    const endCmpDrag = (e) => {
        if (!cmpDragging) return;
        cmpDragging = false;
        try { cmpBox.releasePointerCapture(e.pointerId); } catch {}
    };
    cmpBox.addEventListener("pointerup", endCmpDrag);
    cmpBox.addEventListener("pointercancel", endCmpDrag);

    function getActiveCompareAfterFilename() {
        const res = state.lastResult;
        if (Array.isArray(res?.shots) && res.shots.length > 0) {
            const idx = clamp(activeCompareShotIdx, 0, res.shots.length - 1);
            return res.shots[idx]?.after || res?.after || "";
        }
        return res?.after || "";
    }

    function getActiveComparePrompt() {
        const res = state.lastResult;
        if (Array.isArray(res?.shots) && res.shots.length > 0) {
            const idx = clamp(activeCompareShotIdx, 0, res.shots.length - 1);
            return String(res.shots[idx]?.prompt || res?.prompt || "");
        }
        return String(res?.prompt || "");
    }

    function refreshCompareImages() {
        const res = state.lastResult;
        const afterFile = getActiveCompareAfterFilename();
        const execPromptText = getActiveComparePrompt();
        cmpPromptTa.value = execPromptText;
        btnCmpCopyPrompt.disabled = !execPromptText.trim();

        if (!res || !res.before || !afterFile) {
            cmpMeta.textContent = "No result yet — click ⚡ Draft or ▶ Run";
            cmpBeforeImg.removeAttribute("src");
            cmpAfterImg.removeAttribute("src");
            btnApplyAsLayer.disabled = true;
            btnCmpPromptToggle.disabled = true;
            cmpPromptBox.classList.remove("visible");
            btnCmpPromptToggle.classList.remove("active");
            cmpBox.style.display = "none";
            return;
        }
        cmpShotRow.innerHTML = "";
        if (Array.isArray(res.shots) && res.shots.length > 1) {
            activeCompareShotIdx = clamp(activeCompareShotIdx, 0, res.shots.length - 1);
            res.shots.forEach((sh, sIdx) => {
                const sb = document.createElement("button");
                sb.type = "button";
                sb.className = "jvx-ie-btn" + (sIdx === activeCompareShotIdx ? " active" : "");
                sb.style.cssText = "padding:1px 5px;font-size:9.5px;";
                sb.textContent = sh.shortLabel || `#${sIdx + 1}`;
                sb.title = sh.label || `Shot #${sIdx + 1}`;
                sb.addEventListener("click", () => {
                    activeCompareShotIdx = sIdx;
                    refreshCompareImages();
                });
                cmpShotRow.append(sb);
            });
        }
        const bust = `&t=${Date.now()}`;
        cmpBeforeImg.src = imageUrl(`temp/${res.before}`) + bust;
        cmpBadgeL.textContent = "BEFORE";
        cmpAfterImg.src = imageUrl(`temp/${afterFile}`) + bust;
        const modeTag = res.mode === "draft" ? "DRAFT" : "FULL";
        cmpBadgeR.textContent = `AFTER (${modeTag})`;
        const bTag = res.backendName ? `${res.backendName} • ` : "";
        const metaStr = `${bTag}${modeTag} • ${res.width}×${res.height} • ${res.steps}st • ${res.elapsed}s • seed ${res.seed}`;
        cmpMeta.textContent = metaStr;
        cmpMeta.title = metaStr;
        btnApplyAsLayer.disabled = false;
        btnCmpPromptToggle.disabled = false;
        layoutCompareBox();
        updateCompareVisuals();
    }

    btnApplyAsLayer.addEventListener("click", async () => {
        const res = state.lastResult;
        const fname = getActiveCompareAfterFilename();
        if (!res || !fname) return;
        try {
            statusEl.textContent = "Promoting result to layer...";
            const resp = await fetchComfyApi("/jvx_image_editor/promote_temp", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    filename: fname,
                    color: shouldPreviewOutputColorOnCompare() ? state.outputColor : null,
                }),
            });
            const data = await resp.json();
            if (!data.ok) throw new Error(data.error || "Promote failed");
            pushUndo();
            const newLayer = {
                id: uid("img"),
                type: "image",
                name: `Result (${res.mode})`,
                path: data.rel_path,
                isRaw: false,
                natW: data.width,
                natH: data.height,
                x: 0.5,
                y: 0.5,
                scaleX: 1.0,
                scaleY: 1.0,
                rotation: 0,
                opacity: 1.0,
                blendMode: "normal",
                visible: true,
                rawExposure: 0,
            };
            state.layers.push(newLayer);
            prependStackOrder(newLayer.id);
            selectedLayerId = newLayer.id;
            viewMode = "edit";
            persistState();
            syncToolbar();
            renderSidebar();
            renderCanvas();
            statusEl.textContent = "Applied result as new layer";
        } catch (err) {
            statusEl.textContent = `Error: ${err.message}`;
        }
    });

    // Inline BBox Prompt Popover (double-click on BBox)
    const bboxPop = document.createElement("div");
    bboxPop.className = "jvx-ie-bbox-pop";
    const bboxPopHead = document.createElement("div");
    bboxPopHead.className = "jvx-ie-bbox-pop-head";
    const bboxPopDot = document.createElement("span");
    bboxPopDot.style.cssText = "width:10px;height:10px;border-radius:3px;flex-shrink:0;";
    const bboxPopTitle = document.createElement("span");
    bboxPopTitle.style.flex = "1";
    const bboxPopActionSel = document.createElement("select");
    bboxPopActionSel.className = "jvx-ie-select";
    bboxPopActionSel.style.cssText = "width:auto;padding:1px 4px;font-size:10px;";
    for (const [av, atxt] of BBOX_ACTIONS) {
        const o = document.createElement("option");
        o.value = av;
        o.textContent = atxt;
        bboxPopActionSel.append(o);
    }
    const bboxPopTrBtn = document.createElement("button");
    bboxPopTrBtn.type = "button";
    bboxPopTrBtn.className = "jvx-ie-btn";
    bboxPopTrBtn.style.cssText = "padding:1px 5px;font-size:9.5px;";
    bboxPopTrBtn.textContent = "🌐 EN";
    bboxPopTrBtn.title = "Translate this BBox prompt to English (preserves <imageN> tags)";
    bboxPopTrBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const bb = state.bboxes.find((b) => b.id === editingBBoxId);
        if (!bb || !String(bboxPopTa.value || "").trim()) return;
        const translated = await translateTextToEnglish(bboxPopTa.value, bboxPopTrBtn);
        if (translated !== bboxPopTa.value) {
            pushUndo();
            bboxPopTa.value = translated;
            bb.prompt = translated;
            persistState();
            renderSidebar();
            renderCanvas();
        }
    });
    const bboxPopClose = document.createElement("button");
    bboxPopClose.className = "jvx-ie-icon-btn";
    bboxPopClose.textContent = "×";
    bboxPopClose.title = "Close (Esc)";
    bboxPopHead.append(bboxPopDot, bboxPopTitle, bboxPopActionSel, bboxPopTrBtn, bboxPopClose);

    const bboxPopTa = document.createElement("textarea");
    bboxPopTa.className = "jvx-ie-bbox-pop-ta";
    bboxPopTa.placeholder = "Enter prompt for this BBox region...";

    const bboxPopFoot = document.createElement("div");
    bboxPopFoot.className = "jvx-ie-bbox-pop-foot";
    const bboxPopHint = document.createElement("span");
    bboxPopHint.textContent = "Enter: OK • Shift+Enter: Newline • Esc: Close";
    const bboxPopOk = document.createElement("button");
    bboxPopOk.className = "jvx-ie-btn active";
    bboxPopOk.style.padding = "2px 8px";
    bboxPopOk.style.fontSize = "10px";
    bboxPopOk.textContent = "OK";
    bboxPopFoot.append(bboxPopHint, bboxPopOk);

    const bboxPopRefRow = document.createElement("div");
    bboxPopRefRow.className = "jvx-ie-ref-drop";
    bboxPopRefRow.title = "Drop or click to attach a reference image (character/object) to this BBox";

    function syncBBoxPopRefRow(bb) {
        bboxPopRefRow.innerHTML = "";
        if (bb && bb.refPath) {
            const img = document.createElement("img");
            img.className = "jvx-ie-ref-thumb";
            img.src = imageUrl(bb.refPath, 0);
            const nm = document.createElement("span");
            nm.className = "jvx-ie-ref-name";
            nm.textContent = bb.refName || bb.refPath;
            nm.title = bb.refName || bb.refPath;
            const clr = document.createElement("button");
            clr.className = "jvx-ie-icon-btn";
            clr.textContent = "×";
            clr.title = "Remove reference image";
            clr.addEventListener("click", (e) => {
                e.stopPropagation();
                pushUndo();
                bb.refPath = "";
                bb.refName = "";
                bb.refIsRaw = false;
                bboxPopTa.placeholder = bboxPromptPlaceholder(bb.action || "edit", false);
                syncBBoxPopRefRow(bb);
                persistState();
                renderSidebar();
                renderCanvas();
            });
            bboxPopRefRow.append(img, nm, clr);
        } else {
            bboxPopRefRow.textContent = "📎 Attach Ref Image (drop or click)";
        }
    }

    bboxPopRefRow.addEventListener("click", (e) => {
        e.stopPropagation();
        const bb = state.bboxes.find((b) => b.id === editingBBoxId);
        if (bb) pickRefImageForBBox(bb);
    });
    bboxPopRefRow.addEventListener("dragover", (e) => {
        e.preventDefault();
        e.stopPropagation();
        bboxPopRefRow.classList.add("dragover");
    });
    bboxPopRefRow.addEventListener("dragleave", (e) => {
        e.preventDefault();
        bboxPopRefRow.classList.remove("dragover");
    });
    bboxPopRefRow.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
        bboxPopRefRow.classList.remove("dragover");
        const bb = state.bboxes.find((b) => b.id === editingBBoxId);
        const f = e.dataTransfer?.files?.[0];
        if (bb && f) uploadRefImageForBBox(bb, f);
    });

    bboxPop.append(bboxPopHead, bboxPopRefRow, bboxPopTa, bboxPopFoot);

    for (const evName of ["pointerdown", "mousedown", "dblclick", "wheel"]) {
        bboxPop.addEventListener(evName, (e) => e.stopPropagation());
    }

    let editingBBoxId = null;

    function closeBBoxPromptPopover() {
        if (!editingBBoxId) return;
        editingBBoxId = null;
        bboxPop.classList.remove("visible");
        persistState();
        renderSidebar();
        renderCanvas();
    }

    function openBBoxPromptPopover(bb) {
        if (!bb) return;
        const idx = state.bboxes.findIndex((b) => b.id === bb.id);
        if (idx < 0) return;
        editingBBoxId = bb.id;
        const act = bb.action || "edit";
        bboxPopDot.style.background = bb.color || "#ef4444";
        bboxPopTitle.textContent = `BBox #${idx + 1}`;
        bboxPopActionSel.value = act;
        bboxPopTa.placeholder = bboxPromptPlaceholder(act, Boolean(bb.refPath));
        bboxPopTa.value = bb.prompt || "";
        syncBBoxPopRefRow(bb);

        const t = getStageTransform();
        const popW = 260;
        const popH = 166;
        const rawLeft = t.ox + bb.x * t.drawW;
        const rawTop = t.oy + (bb.y + bb.h) * t.drawH + 6;
        const altTop = t.oy + bb.y * t.drawH - popH - 6;
        const left = clamp(rawLeft, 8, Math.max(8, t.sw - popW - 8));
        const top = (rawTop + popH <= t.sh - 8)
            ? clamp(rawTop, 8, Math.max(8, t.sh - popH - 8))
            : clamp(altTop, 8, Math.max(8, t.sh - popH - 8));

        bboxPop.style.left = `${Math.round(left)}px`;
        bboxPop.style.top = `${Math.round(top)}px`;
        bboxPop.classList.add("visible");
        requestAnimationFrame(() => {
            bboxPopTa.focus();
            bboxPopTa.setSelectionRange(bboxPopTa.value.length, bboxPopTa.value.length);
        });
    }

    bboxPopActionSel.addEventListener("change", () => {
        const bb = state.bboxes.find((b) => b.id === editingBBoxId);
        if (!bb) return;
        pushUndo();
        bb.action = bboxPopActionSel.value;
        bboxPopTa.placeholder = bboxPromptPlaceholder(bb.action, Boolean(bb.refPath));
        persistState();
        renderSidebar();
        renderCanvas();
    });
    bboxPopTa.addEventListener("input", () => {
        const bb = state.bboxes.find((b) => b.id === editingBBoxId);
        if (!bb) return;
        bb.prompt = bboxPopTa.value;
        persistState();
        renderCanvas();
    });
    bboxPopTa.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Escape") {
            e.preventDefault();
            closeBBoxPromptPopover();
        } else if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            closeBBoxPromptPopover();
        }
    });
    bboxPopClose.addEventListener("click", closeBBoxPromptPopover);
    bboxPopOk.addEventListener("click", closeBBoxPromptPopover);

    // Inline Text Layer Editor Popover (double-click on Text Layer)
    const textPop = document.createElement("div");
    textPop.className = "jvx-ie-bbox-pop";
    const textPopHead = document.createElement("div");
    textPopHead.className = "jvx-ie-bbox-pop-head";
    const textPopBadge = document.createElement("span");
    textPopBadge.className = "jvx-ie-badge";
    textPopBadge.style.cssText = "background:#0369a1;color:#e0f2fe;";
    textPopBadge.textContent = "TXT";
    const textPopTitle = document.createElement("span");
    textPopTitle.style.flex = "1";
    textPopTitle.textContent = "Edit Text Layer";
    const textPopModeSel = document.createElement("select");
    textPopModeSel.className = "jvx-ie-select";
    textPopModeSel.style.cssText = "width:auto;padding:1px 4px;font-size:10px;";
    for (const [mv, mtxt] of [["ai_blend", "AI Blend"], ["direct_overlay", "Direct"]]) {
        const o = document.createElement("option");
        o.value = mv;
        o.textContent = mtxt;
        textPopModeSel.append(o);
    }
    const textPopClose = document.createElement("button");
    textPopClose.className = "jvx-ie-icon-btn";
    textPopClose.textContent = "×";
    textPopClose.title = "Close (Esc)";
    textPopHead.append(textPopBadge, textPopTitle, textPopModeSel, textPopClose);

    const textPopTa = document.createElement("textarea");
    textPopTa.className = "jvx-ie-bbox-pop-ta";
    textPopTa.placeholder = "Type text to render on canvas...";

    const textPopFoot = document.createElement("div");
    textPopFoot.className = "jvx-ie-bbox-pop-foot";
    const textPopHint = document.createElement("span");
    textPopHint.textContent = "Ctrl+Enter: OK • Enter: Newline • Esc: Close";
    const textPopOk = document.createElement("button");
    textPopOk.className = "jvx-ie-btn active";
    textPopOk.style.padding = "2px 8px";
    textPopOk.style.fontSize = "10px";
    textPopOk.textContent = "OK";
    textPopFoot.append(textPopHint, textPopOk);

    textPop.append(textPopHead, textPopTa, textPopFoot);

    for (const evName of ["pointerdown", "mousedown", "dblclick", "wheel"]) {
        textPop.addEventListener(evName, (e) => e.stopPropagation());
    }

    let editingTextLayerId = null;

    function closeTextLayerPopover() {
        if (!editingTextLayerId) return;
        editingTextLayerId = null;
        textPop.classList.remove("visible");
        persistState();
        renderSidebar();
        renderCanvas();
    }

    function openTextLayerPopover(layer) {
        if (!layer || layer.type !== "text") return;
        closeBBoxPromptPopover();
        editingTextLayerId = layer.id;
        textPopModeSel.value = layer.renderMode || "ai_blend";
        textPopTa.value = layer.text != null ? layer.text : "Text";

        const t = getStageTransform();
        const g = getLayerGeomCanvas(layer, t.cw, t.ch);
        const popW = 260;
        const popH = 132;
        const rawLeft = t.ox + (g.cx - g.w * 0.5) * t.scale;
        const rawTop = t.oy + (g.cy + g.h * 0.5) * t.scale + 8;
        const altTop = t.oy + (g.cy - g.h * 0.5) * t.scale - popH - 8;
        const left = clamp(rawLeft, 8, Math.max(8, t.sw - popW - 8));
        const top = (rawTop + popH <= t.sh - 8)
            ? clamp(rawTop, 8, Math.max(8, t.sh - popH - 8))
            : clamp(altTop, 8, Math.max(8, t.sh - popH - 8));

        textPop.style.left = `${Math.round(left)}px`;
        textPop.style.top = `${Math.round(top)}px`;
        textPop.classList.add("visible");
        requestAnimationFrame(() => {
            textPopTa.focus();
            textPopTa.select();
        });
    }

    textPopTa.addEventListener("input", () => {
        const l = state.layers.find((x) => x.id === editingTextLayerId && x.type === "text");
        if (!l) return;
        l.text = textPopTa.value;
        const firstLine = (l.text.split(/\r?\n/)[0] || "").trim();
        l.name = firstLine ? `Text: ${firstLine.slice(0, 24)}` : "Text Layer";
        measureTextLayerMetrics(l);
        persistState();
        renderCanvas();
    });
    textPopModeSel.addEventListener("change", () => {
        const l = state.layers.find((x) => x.id === editingTextLayerId && x.type === "text");
        if (!l) return;
        l.renderMode = textPopModeSel.value;
        persistState();
        renderSidebar();
        renderCanvas();
    });
    textPopTa.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Escape") {
            e.preventDefault();
            closeTextLayerPopover();
        } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
            e.preventDefault();
            closeTextLayerPopover();
        }
    });
    textPopClose.addEventListener("click", closeTextLayerPopover);
    textPopOk.addEventListener("click", closeTextLayerPopover);

    // Built-in Live Sampling Preview Card (shown only during active execution when enabled)
    const livePrevEl = document.createElement("div");
    livePrevEl.className = "jvx-ie-live-prev";
    const livePrevHead = document.createElement("div");
    livePrevHead.className = "jvx-ie-live-prev-head";
    const livePrevTitle = document.createElement("span");
    livePrevTitle.textContent = "⏳ Sampling Preview";
    const livePrevMode = document.createElement("span");
    livePrevMode.style.color = "#94a3b8";
    livePrevHead.append(livePrevTitle, livePrevMode);
    const livePrevImg = document.createElement("img");
    livePrevImg.alt = "Sampling Preview";
    livePrevEl.append(livePrevHead, livePrevImg);

    let _livePrevUrl = null;
    function setLivePreviewVisible(vis) {
        const allow = Boolean(vis) && execState.active && (state.sampler.samplingPreview || "auto") !== "off";
        livePrevEl.classList.toggle("visible", allow);
        if (!allow) {
            livePrevImg.removeAttribute("src");
            if (_livePrevUrl) {
                try { URL.revokeObjectURL(_livePrevUrl); } catch {}
                _livePrevUrl = null;
            }
        }
    }
    function updateLivePreviewFromEvent(e) {
        if (!execState.active || (state.sampler.samplingPreview || "auto") === "off") return;
        const detail = e?.detail;
        if (!detail) return;
        try {
            let blob = null;
            if (detail instanceof Blob) {
                blob = detail;
            } else if (detail instanceof ArrayBuffer) {
                blob = new Blob([detail], { type: "image/jpeg" });
            } else if (detail.buffer instanceof ArrayBuffer) {
                const view = new Uint8Array(detail.buffer, detail.byteOffset || 0, detail.byteLength || detail.buffer.byteLength);
                // ComfyUI binary preview frame starts with 8-byte header (type:uint32, len:uint32) or raw image bytes
                if (view.length > 10 && view[0] === 0 && view[1] === 0 && (view[3] === 1 || view[3] === 2)) {
                    const mime = view[3] === 2 ? "image/png" : "image/jpeg";
                    blob = new Blob([view.slice(8)], { type: mime });
                } else {
                    blob = new Blob([view], { type: "image/jpeg" });
                }
            }
            if (!blob || blob.size === 0) return;
            const nextUrl = URL.createObjectURL(blob);
            livePrevImg.src = nextUrl;
            livePrevMode.textContent = (state.sampler.samplingPreview || "auto").toUpperCase();
            if (_livePrevUrl) {
                const oldUrl = _livePrevUrl;
                setTimeout(() => { try { URL.revokeObjectURL(oldUrl); } catch {} }, 120);
            }
            _livePrevUrl = nextUrl;
            livePrevEl.classList.add("visible");
        } catch {}
    }


    // Interactive 3D Camera Angle Viewport Overlay (Beta)
    const angleEl = document.createElement("div");
    angleEl.className = "jvx-ie-angle-view";
    const angleCanvas = document.createElement("canvas");
    angleCanvas.className = "jvx-ie-angle-canvas";
    const actx = angleCanvas.getContext("2d");

    const angleTopBar = document.createElement("div");
    angleTopBar.className = "jvx-ie-angle-top-badge";
    const angleTopLeft = document.createElement("div");
    angleTopLeft.className = "jvx-ie-angle-top-pill";
    const angleTopRight = document.createElement("div");
    angleTopRight.className = "jvx-ie-angle-top-pill";
    angleTopBar.append(angleTopLeft, angleTopRight);

    const angleHud = document.createElement("div");
    angleHud.className = "jvx-ie-angle-hud";
    for (const evName of ["pointerdown", "mousedown", "dblclick", "wheel"]) {
        angleHud.addEventListener(evName, (e) => e.stopPropagation());
    }
    const angleHudVals = document.createElement("span");
    const btnAngleZoomOut = mkHudBtn("−", "Zoom out camera (pull farther back)", () => {
        const ma = state.multiAngle;
        ma.enabled = true;
        ma.distance = Number(clamp(Number(ma.distance ?? 1.0) * 1.12, 0.35, 2.50).toFixed(2));
        persistState();
        syncToolbar();
        if (activeTab === "angle") renderAnglePane();
        renderAnglePreview();
    });
    const btnAngleResetHud = mkHudBtn("↺ Reset", "Reset camera angle to Front 0° and turn Angle OFF", () => {
        resetAngleCamera();
    });
    const btnAngleZoomIn = mkHudBtn("+", "Zoom in camera (move closer)", () => {
        const ma = state.multiAngle;
        ma.enabled = true;
        ma.distance = Number(clamp(Number(ma.distance ?? 1.0) / 1.12, 0.35, 2.50).toFixed(2));
        persistState();
        syncToolbar();
        if (activeTab === "angle") renderAnglePane();
        renderAnglePreview();
    });
    angleHud.append(angleHudVals, btnAngleZoomOut, btnAngleResetHud, btnAngleZoomIn);
    angleEl.append(angleCanvas, angleTopBar, angleHud);

    function resetAngleCamera() {
        state.multiAngle.azimuth = 0;
        state.multiAngle.elevation = 0;
        state.multiAngle.distance = 1.0;
        state.multiAngle.multiShot = false;
        state.multiAngle.enabled = false;
        persistState();
        syncToolbar();
        if (activeTab === "angle") renderAnglePane();
        renderAnglePreview();
    }

    let _angleCardCache = { sig: "", canvas: null };
    function getAngleCardSourceCanvas() {
        const { w: cw, h: ch } = getCanvasDims();
        const bg = state.bgLayer || {};
        const bgSig = `${bg.path || ""}|${bg.visible !== false}|${Number(bg.opacity ?? 1).toFixed(2)}|${Number(bg.rawExposure || 0).toFixed(2)}|${bg.fitMode || "contain"}|${colorGradeSig(bg.color)}`;
        const laySig = state.layers.map((l) => `${l.id}:${l.visible !== false}:${l.path || ""}:${l.x}:${l.y}:${l.scaleX}:${l.scaleY}:${l.rotation}:${l.opacity}:${l.text || ""}:${l.fontFamily || ""}:${l.fontSize || ""}:${l.color || ""}:${colorGradeSig(l.color)}`).join(";");
        const ordSig = (state.stackOrder || []).join(",");
        const sig = `${cw}x${ch}|${state.canvas.bgColor || ""}|${bgSig}|${laySig}|${ordSig}`;
        if (_angleCardCache.canvas && _angleCardCache.sig === sig) {
            return _angleCardCache.canvas;
        }
        const maxSide = 360;
        const sc = Math.min(1, maxSide / Math.max(cw, ch, 1));
        const tw = Math.max(32, Math.round(cw * sc));
        const th = Math.max(32, Math.round(ch * sc));
        const off = document.createElement("canvas");
        off.width = tw;
        off.height = th;
        const octx = off.getContext("2d");
        octx.fillStyle = state.canvas.bgColor || "#111318";
        octx.fillRect(0, 0, tw, th);

        if (state.bgLayer && state.bgLayer.path && state.bgLayer.visible !== false) {
            const bgImg = getLoadedImage(state.bgLayer);
            if (bgImg && bgImg.naturalWidth > 0 && bgImg.naturalHeight > 0) {
                const fm = String(state.bgLayer.fitMode || "contain").toLowerCase();
                let bw, bh;
                if (fm === "stretch") { bw = tw; bh = th; }
                else if (fm === "cover") {
                    const fit = Math.max(tw / bgImg.naturalWidth, th / bgImg.naturalHeight);
                    bw = bgImg.naturalWidth * fit; bh = bgImg.naturalHeight * fit;
                } else {
                    const fit = Math.min(tw / bgImg.naturalWidth, th / bgImg.naturalHeight);
                    bw = bgImg.naturalWidth * fit; bh = bgImg.naturalHeight * fit;
                }
                const gBg = getGradedImageSource(bgImg, state.bgLayer.color, `bg|${state.bgLayer.path}|${Number(state.bgLayer.rawExposure || 0).toFixed(2)}`, 512);
                octx.save();
                octx.globalAlpha = clamp(Number(state.bgLayer.opacity ?? 1.0), 0, 1);
                octx.drawImage(gBg, (tw - bw) * 0.5, (th - bh) * 0.5, bw, bh);
                octx.restore();
            }
        }
        const stackTopDown = syncStackOrder();
        for (let sIdx = stackTopDown.length - 1; sIdx >= 0; sIdx--) {
            const entry = stackTopDown[sIdx];
            if (entry.kind !== "layer") continue;
            const layer = entry.item;
            if (layer.visible === false) continue;
            const g = getLayerGeomCanvas(layer, cw, ch);
            octx.save();
            octx.globalAlpha = clamp(Number(layer.opacity ?? 1.0), 0, 1);
            octx.translate(g.cx * sc, g.cy * sc);
            octx.rotate(g.rad);
            const dw = g.w * sc;
            const dh = g.h * sc;
            if (layer.type === "paint") {
                const rec = ensurePaintCanvas(layer);
                octx.drawImage(rec.canvas, -dw * 0.5, -dh * 0.5, dw, dh);
            } else if (layer.type === "text") {
                drawTextLayerLocal(octx, layer, dw, dh);
            } else {
                const img = getLoadedImage(layer);
                if (img) {
                    const gImg = getGradedImageSource(img, layer.color, `l|${layer.id}|${layer.path}|${Number(layer.rawExposure || 0).toFixed(2)}`, 512);
                    octx.drawImage(gImg, -dw * 0.5, -dh * 0.5, dw, dh);
                }
            }
            octx.restore();
        }
        _angleCardCache = { sig, canvas: off };
        return off;
    }

    function syncAngleSlidersLive() {
        if (activeTab !== "angle") return;
        const ma = state.multiAngle;
        const prof = getActiveBackendProfile();
        const maxAz = Number(prof.maxAzimuth || 45);
        const az = clamp(Math.round(Number(ma.azimuth || 0)), -maxAz, maxAz);
        const el = clamp(Math.round(Number(ma.elevation || 0)), -60, 90);
        const dist = Number(clamp(Number(ma.distance ?? 1.0), 0.35, 2.50).toFixed(2));

        const azInp = paneAngle.querySelector('input[data-angle-key="az"]');
        const azVal = paneAngle.querySelector('span[data-angle-val="az"]');
        if (azInp) azInp.value = String(az);
        if (azVal) azVal.textContent = formatAzimuthReadout(az, prof);

        const elInp = paneAngle.querySelector('input[data-angle-key="el"]');
        const elVal = paneAngle.querySelector('span[data-angle-val="el"]');
        if (elInp) elInp.value = String(el);
        if (elVal) elVal.textContent = `${el > 0 ? "+" : ""}${el}°`;

        const distInp = paneAngle.querySelector('input[data-angle-key="dist"]');
        const distVal = paneAngle.querySelector('span[data-angle-val="dist"]');
        if (distInp) distInp.value = String(dist);
        if (distVal) distVal.textContent = `${Math.round((1.0 / dist) * 100)}% (${dist.toFixed(2)}x)`;

        const gmVal = paneAngle.querySelector('span[data-angle-val="gm"]');
        if (gmVal) gmVal.textContent = formatGrayMarginReadout(ma.grayMarginPct ?? 25, az, prof);
    }

    function computeOutpaintRelayPlanJS(azDeg, marginPct) {
        const pct = clamp(Math.round(Number(marginPct ?? 25)), 15, 50);
        const maxFrac = pct === 33 ? (1.0 / 3.0) : (pct / 100.0);
        const totalPan = Math.min(1.0, Math.abs(Number(azDeg || 0)) / 90.0);
        if (totalPan < 1e-4) return { nPasses: 1, perPassPct: 0, maxPct: pct };
        const nPasses = Math.max(1, Math.ceil((totalPan - 1e-4) / maxFrac));
        const perPassFrac = Math.min(maxFrac, totalPan / nPasses);
        const dispPct = (pct === 33 && Math.abs(perPassFrac - (1.0 / 3.0)) < 0.006)
            ? 33
            : Math.round(perPassFrac * 100);
        return { nPasses, perPassPct: dispPct, maxPct: pct };
    }

    function formatGrayMarginReadout(marginPct, azDeg, prof) {
        const pct = clamp(Math.round(Number(marginPct ?? 25)), 15, 50);
        if (prof && prof.angleMode === "native_360") {
            return `${pct}% (Qwen / FLUX only)`;
        }
        if (Math.abs(Number(azDeg || 0)) >= 2) {
            const plan = computeOutpaintRelayPlanJS(azDeg, pct);
            return `${pct}% (${plan.nPasses}×${plan.perPassPct}%)`;
        }
        const plan45 = computeOutpaintRelayPlanJS(45, pct);
        return `${pct}% (${plan45.nPasses}×${plan45.perPassPct}% at ±45°)`;
    }

    function formatAzimuthReadout(az, prof) {
        const s = `${az > 0 ? "+" : ""}${Math.round(az)}°`;
        if (prof.angleMode !== "native_360" && Math.abs(az) >= 2) {
            const plan = computeOutpaintRelayPlanJS(az, state.multiAngle?.grayMarginPct ?? 25);
            return `${s} (${plan.nPasses}×${plan.perPassPct}% outpaint)`;
        }
        return s;
    }

    function renderAnglePreview() {
        if (viewMode !== "angle") return;
        const sw = Math.round(stageWrap.clientWidth || 0);
        const sh = Math.round(stageWrap.clientHeight || 0);
        if (sw <= 4 || sh <= 4) return;
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const bw = Math.max(1, Math.round(sw * dpr));
        const bh = Math.max(1, Math.round(sh * dpr));
        if (angleCanvas.width !== bw || angleCanvas.height !== bh) {
            angleCanvas.width = bw;
            angleCanvas.height = bh;
        }
        actx.setTransform(bw / sw, 0, 0, bh / sh, 0, 0);
        actx.clearRect(0, 0, sw, sh);

        const prof = getActiveBackendProfile();
        const maxAz = Number(prof.maxAzimuth || 45);
        const ma = state.multiAngle;
        const azDeg = clamp(Number(ma.azimuth || 0), -maxAz, maxAz);
        const elDeg = clamp(Number(ma.elevation || 0), -60, 90);
        const dist = clamp(Number(ma.distance ?? 1.0), 0.35, 2.50);
        const zoomPct = Math.round((1.0 / dist) * 100);

        angleTopLeft.innerHTML = `<span class="jvx-ie-beta-pill">BETA</span><span>3D Camera View • Drag: Orbit (±${maxAz}°) / Tilt (-60°..+90°) • Wheel: Zoom</span>`;
        angleTopRight.innerHTML = `<span style="color:#d8b4fe;font-weight:700;">★ MiniMax-H3 / Ideogram 4.6 / Qwen 2511 Recommended</span><span style="color:${prof.color};font-weight:700;">● ${prof.short}</span>`;
        angleHudVals.textContent = `Az ${azDeg >= 0 ? "+" : ""}${Math.round(azDeg)}° • El ${elDeg >= 0 ? "+" : ""}${Math.round(elDeg)}° • Zoom ${zoomPct}%`;

        const cx = sw * 0.5;
        const cy = sh * 0.52;
        const baseScale = Math.min(sw, sh) * 0.36;

        const az = (azDeg * Math.PI) / 180;
        const el = (elDeg * Math.PI) / 180;
        const sinAz = Math.sin(az), cosAz = Math.cos(az);
        const sinEl = Math.sin(el), cosEl = Math.cos(el);

        // Orthonormal camera basis orbiting around origin
        const rx = cosAz, ry = 0, rz = -sinAz;
        const ux = -sinAz * sinEl, uy = cosEl, uz = -cosAz * sinEl;
        const fx = -sinAz * cosEl, fy = -sinEl, fz = -cosAz * cosEl;

        const camDist = 2.85 * dist;
        const fovF = 2.85;
        const proj = (wx, wy, wz) => {
            const xc = wx * rx + wy * ry + wz * rz;
            const yc = wx * ux + wy * uy + wz * uz;
            const zc = camDist + (wx * fx + wy * fy + wz * fz);
            const persp = fovF / Math.max(0.28, zc);
            return [cx + xc * baseScale * persp, cy - yc * baseScale * persp, zc];
        };

        const { w: cw, h: ch } = getCanvasDims();
        const ar = cw / Math.max(1, ch);
        const halfW = ar >= 1 ? 0.68 : 0.68 * ar;
        const halfH = ar >= 1 ? 0.68 / ar : 0.68;
        const floorY = -halfH - 0.08;
        const gridR = 1.08;
        const ringR = 0.98;

        const drawFloorPass = (zSign) => {
            actx.save();
            const zMin = zSign > 0 ? 0.0 : -gridR;
            const zMax = zSign > 0 ? gridR : 0.0;
            actx.strokeStyle = zSign > 0 ? "rgba(71, 85, 105, 0.45)" : "rgba(51, 65, 85, 0.26)";
            actx.lineWidth = 1.0;
            const step = gridR / 4;
            for (let i = 0; i <= 4; i++) {
                const gz = zSign * i * step;
                const a = proj(-gridR, floorY, gz);
                const b = proj(gridR, floorY, gz);
                actx.beginPath(); actx.moveTo(a[0], a[1]); actx.lineTo(b[0], b[1]); actx.stroke();
            }
            for (let gx = -gridR; gx <= gridR + 0.001; gx += step) {
                const a = proj(gx, floorY, zMin);
                const b = proj(gx, floorY, zMax);
                actx.beginPath(); actx.moveTo(a[0], a[1]); actx.lineTo(b[0], b[1]); actx.stroke();
            }

            if (maxAz < 180) {
                // Qwen 2.1 / FLUX 3: highlight allowed ±45 deg front sector
                if (zSign > 0) {
                    actx.beginPath();
                    const pOrigin = proj(0, floorY, 0);
                    actx.moveTo(pOrigin[0], pOrigin[1]);
                    for (let d = -maxAz; d <= maxAz; d += 3) {
                        const rad = (d * Math.PI) / 180;
                        const p = proj(ringR * Math.sin(rad), floorY, ringR * Math.cos(rad));
                        actx.lineTo(p[0], p[1]);
                    }
                    actx.closePath();
                    actx.fillStyle = "rgba(56, 189, 248, 0.11)";
                    actx.fill();

                    actx.beginPath();
                    for (let d = -maxAz; d <= maxAz; d += 3) {
                        const rad = (d * Math.PI) / 180;
                        const p = proj(ringR * Math.sin(rad), floorY, ringR * Math.cos(rad));
                        if (d === -maxAz) actx.moveTo(p[0], p[1]);
                        else actx.lineTo(p[0], p[1]);
                    }
                    actx.strokeStyle = "rgba(56, 189, 248, 0.85)";
                    actx.lineWidth = 2.2;
                    actx.stroke();

                    actx.font = "bold 9.5px sans-serif";
                    actx.textAlign = "center";
                    actx.fillStyle = "#fbbf24";
                    const pL45 = proj(ringR * Math.sin((-maxAz * Math.PI) / 180) * 1.16, floorY, ringR * Math.cos((maxAz * Math.PI) / 180) * 1.16);
                    const pR45 = proj(ringR * Math.sin((maxAz * Math.PI) / 180) * 1.16, floorY, ringR * Math.cos((maxAz * Math.PI) / 180) * 1.16);
                    actx.fillText(`L -${maxAz}°`, pL45[0], pL45[1]);
                    actx.fillText(`R +${maxAz}°`, pR45[0], pR45[1]);
                }
            } else {
                // MiniMax-H3 full 360 ring
                const d0 = zSign > 0 ? -90 : 90;
                const d1 = zSign > 0 ? 90 : 270;
                actx.beginPath();
                for (let d = d0; d <= d1; d += 3) {
                    const rad = (d * Math.PI) / 180;
                    const p = proj(ringR * Math.sin(rad), floorY, ringR * Math.cos(rad));
                    if (d === d0) actx.moveTo(p[0], p[1]);
                    else actx.lineTo(p[0], p[1]);
                }
                actx.strokeStyle = zSign > 0 ? "rgba(168, 85, 247, 0.80)" : "rgba(148, 163, 184, 0.35)";
                actx.lineWidth = zSign > 0 ? 2.0 : 1.3;
                actx.stroke();

                if (zSign < 0) {
                    const pBack = proj(0, floorY, -(ringR + 0.16));
                    actx.font = "bold 9.5px sans-serif";
                    actx.textAlign = "center";
                    actx.fillStyle = "#fca5a5";
                    actx.fillText("BACK 180°", pBack[0], pBack[1]);
                } else {
                    const pCamL = proj(-(ringR + 0.18), floorY, 0);
                    const pCamR = proj(+(ringR + 0.18), floorY, 0);
                    actx.font = "bold 9.5px sans-serif";
                    actx.textAlign = "center";
                    actx.fillStyle = "#c084fc";
                    actx.fillText("L -90°", pCamL[0], pCamL[1]);
                    actx.fillText("R +90°", pCamR[0], pCamR[1]);
                }
            }

            if (zSign > 0) {
                const pFront = proj(0, floorY, ringR + 0.16);
                actx.font = "bold 10px sans-serif";
                actx.textAlign = "center";
                actx.fillStyle = "#7dd3fc";
                actx.fillText("FRONT 0°", pFront[0], pFront[1]);
            }
            actx.restore();
        };

        const isFrontSide = cosAz >= 0;
        drawFloorPass(isFrontSide ? -1 : 1);

        // Card corners
        const cTL = proj(-halfW, halfH, 0), cTR = proj(halfW, halfH, 0);
        const cBR = proj(halfW, -halfH, 0), cBL = proj(-halfW, -halfH, 0);

        if (isFrontSide) {
            // Draw 3D Image Card front face via subdivided affine triangles for smooth perspective
            const srcCard = getAngleCardSourceCanvas();
            const cols = 8, rows = 6;
            for (let r = 0; r < rows; r++) {
                const v0 = r / rows, v1 = (r + 1) / rows;
                const wy0 = halfH * (1 - 2 * v0), wy1 = halfH * (1 - 2 * v1);
                for (let c = 0; c < cols; c++) {
                    const u0 = c / cols, u1 = (c + 1) / cols;
                    const wx0 = -halfW + 2 * halfW * u0, wx1 = -halfW + 2 * halfW * u1;
                    const p00 = proj(wx0, wy0, 0), p10 = proj(wx1, wy0, 0);
                    const p01 = proj(wx0, wy1, 0), p11 = proj(wx1, wy1, 0);
                    const sx0 = u0 * srcCard.width, sx1 = u1 * srcCard.width;
                    const sy0 = v0 * srcCard.height, sy1 = v1 * srcCard.height;

                    for (const [pa, pb, pc, ua, va, ub, vb, uc, vc] of [
                        [p00, p10, p11, sx0, sy0, sx1, sy0, sx1, sy1],
                        [p00, p11, p01, sx0, sy0, sx1, sy1, sx0, sy1],
                    ]) {
                        const denom = (ua - uc) * (vb - vc) - (ub - uc) * (va - vc);
                        if (Math.abs(denom) < 1e-4) continue;
                        actx.save();
                        actx.beginPath();
                        actx.moveTo(pa[0], pa[1]);
                        actx.lineTo(pb[0], pb[1]);
                        actx.lineTo(pc[0], pc[1]);
                        actx.closePath();
                        actx.clip();
                        const m11 = ((pa[0] - pc[0]) * (vb - vc) - (pb[0] - pc[0]) * (va - vc)) / denom;
                        const m12 = ((pb[0] - pc[0]) * (ua - uc) - (pa[0] - pc[0]) * (ub - uc)) / denom;
                        const dx = pc[0] - m11 * uc - m12 * vc;
                        const m21 = ((pa[1] - pc[1]) * (vb - vc) - (pb[1] - pc[1]) * (va - vc)) / denom;
                        const m22 = ((pb[1] - pc[1]) * (ua - uc) - (pa[1] - pc[1]) * (ub - uc)) / denom;
                        const dy = pc[1] - m21 * uc - m22 * vc;
                        actx.transform(m11, m21, m12, m22, dx, dy);
                        actx.drawImage(srcCard, 0, 0);
                        actx.restore();
                    }
                }
            }
        } else {
            // Back side of card: render opaque matte rear panel (never mirrored front photo!)
            actx.save();
            actx.beginPath();
            actx.moveTo(cTL[0], cTL[1]); actx.lineTo(cTR[0], cTR[1]);
            actx.lineTo(cBR[0], cBR[1]); actx.lineTo(cBL[0], cBL[1]);
            actx.closePath();
            actx.fillStyle = "#161d2b";
            actx.fill();
            actx.clip();
            actx.strokeStyle = "rgba(245, 158, 11, 0.16)";
            actx.lineWidth = 1.0;
            for (let k = -3; k <= 3; k++) {
                const a = proj((k / 4) * halfW, halfH, 0);
                const b = proj((k / 4) * halfW, -halfH, 0);
                actx.beginPath(); actx.moveTo(a[0], a[1]); actx.lineTo(b[0], b[1]); actx.stroke();
            }
            const pCenter = proj(0, 0, 0);
            actx.font = "bold 12px sans-serif";
            actx.textAlign = "center";
            actx.textBaseline = "middle";
            actx.fillStyle = "#fbbf24";
            actx.fillText("REAR VIEW (BEHIND SCENE)", pCenter[0], pCenter[1] - 7);
            actx.font = "10px sans-serif";
            actx.fillStyle = "#94a3b8";
            actx.fillText(`Camera Orbit ${azDeg >= 0 ? "+" : ""}${Math.round(azDeg)}°`, pCenter[0], pCenter[1] + 10);
            actx.restore();
        }

        // Card border
        actx.save();
        actx.strokeStyle = isFrontSide ? "#38bdf8" : "#f59e0b";
        actx.lineWidth = 2.0;
        actx.beginPath();
        actx.moveTo(cTL[0], cTL[1]); actx.lineTo(cTR[0], cTR[1]);
        actx.lineTo(cBR[0], cBR[1]); actx.lineTo(cBL[0], cBL[1]);
        actx.closePath();
        actx.stroke();
        actx.restore();

        drawFloorPass(isFrontSide ? 1 : -1);
    }

    let angleDrag = null;
    angleCanvas.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 && e.button !== 2) return;
        e.preventDefault();
        angleDrag = {
            mode: (e.button === 2 || e.shiftKey) ? "zoom" : "orbit",
            startX: e.clientX,
            startY: e.clientY,
            origAz: Number(state.multiAngle.azimuth || 0),
            origEl: Number(state.multiAngle.elevation || 0),
            origDist: clamp(Number(state.multiAngle.distance ?? 1.0), 0.35, 2.50),
            moved: false,
        };
        angleCanvas.style.cursor = "grabbing";
        try { angleCanvas.setPointerCapture(e.pointerId); } catch {}
    });
    angleCanvas.addEventListener("pointermove", (e) => {
        if (!angleDrag) return;
        e.stopPropagation();
        const dx = e.clientX - angleDrag.startX;
        const dy = e.clientY - angleDrag.startY;
        if (!angleDrag.moved && (Math.abs(dx) >= 2 || Math.abs(dy) >= 2)) {
            angleDrag.moved = true;
            state.multiAngle.enabled = true;
        }
        const prof = getActiveBackendProfile();
        const maxAz = Number(prof.maxAzimuth || 45);
        if (angleDrag.mode === "orbit") {
            let nextAz = angleDrag.origAz - dx * 0.50;
            if (maxAz >= 180) {
                nextAz = ((nextAz % 360) + 540) % 360 - 180;
            } else {
                nextAz = clamp(nextAz, -maxAz, maxAz);
            }
            const nextEl = clamp(angleDrag.origEl + dy * 0.42, -60, 90);
            state.multiAngle.azimuth = Math.round(nextAz);
            state.multiAngle.elevation = Math.round(nextEl);
        } else {
            const factor = Math.exp(dy * 0.006);
            state.multiAngle.distance = Number(clamp(angleDrag.origDist * factor, 0.35, 2.50).toFixed(2));
        }
        syncAngleSlidersLive();
        renderAnglePreview();
    });
    const finishAngleDrag = (e) => {
        if (!angleDrag) return;
        const didMove = angleDrag.moved;
        angleDrag = null;
        angleCanvas.style.cursor = "grab";
        try { angleCanvas.releasePointerCapture(e.pointerId); } catch {}
        if (didMove) state.multiAngle.enabled = true;
        persistState();
        syncToolbar();
        if (activeTab === "angle") renderAnglePane();
        renderAnglePreview();
    };
    angleCanvas.addEventListener("pointerup", finishAngleDrag);
    angleCanvas.addEventListener("pointercancel", finishAngleDrag);
    angleCanvas.addEventListener("dblclick", (e) => {
        e.preventDefault();
        e.stopPropagation();
        resetAngleCamera();
    });

    stageWrap.append(canvas, hud, angleEl, compareEl, bboxPop, textPop);

    // Right Sidebar
    const side = document.createElement("div");
    side.className = "jvx-ie-side";

    const tabsBar = document.createElement("div");
    tabsBar.className = "jvx-ie-tabs";
    let activeTab = "layers";

    const paneLayers = document.createElement("div"); paneLayers.className = "jvx-ie-pane active";
    const panePrompts = document.createElement("div"); panePrompts.className = "jvx-ie-pane";
    const paneAngle = document.createElement("div"); paneAngle.className = "jvx-ie-pane";
    const paneColor = document.createElement("div"); paneColor.className = "jvx-ie-pane";
    const paneSampler = document.createElement("div"); paneSampler.className = "jvx-ie-pane";

    const tabDefs = [
        ["layers", "Layers", paneLayers, "Manage BG, Image/RAW, Paint, Text, and BBox layers"],
        ["prompts", "Prompt", panePrompts, "Global prompt, negative prompt, and BBox/regional options"],
        ["angle", "Angle", paneAngle, "3D Camera Angle (Beta • MiniMax-H3 / Qwen 2511 Recommended)"],
        ["color", "Color", paneColor, "Output finishing color grading (real-time Compare preview & final output)"],
        ["sampler", "Sampler", paneSampler, "Canvas output size, Full Run sampler, and Draft preview"],
    ];
    const tabEls = [];
    for (const [id, label, pane, tip] of tabDefs) {
        const t = document.createElement("div");
        t.className = "jvx-ie-tab" + (id === activeTab ? " active" : "");
        if (id === "angle") {
            t.innerHTML = `Angle <span style="font-size:8.5px;font-weight:800;color:#fbbf24;">BETA</span>`;
        } else {
            t.textContent = label;
        }
        t.title = tip;
        t.addEventListener("click", () => {
            setSidebarTab(id);
            renderCanvas();
        });
        tabEls.push([id, t, pane]);
        tabsBar.append(t);
    }

    side.append(tabsBar, paneLayers, panePrompts, paneAngle, paneColor, paneSampler, livePrevEl);
    main.append(stageWrap, side);
    root.append(topBar, progTrack, main);

    // Hidden file input for "+ Image / RAW"
    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.multiple = true;
    fileInput.accept = "image/*,.dng,.arw,.cr2,.cr3,.nef,.raf,.orf,.rw2,.pef,.srw,.raw,.3fr,.iiq,.kdc,.mrw,.nrw,.sr2,.x3f";
    fileInput.style.display = "none";
    root.append(fileInput);

    // Hidden file input for BBox Reference Image
    let pendingRefBBoxId = null;
    const bboxRefFileInput = document.createElement("input");
    bboxRefFileInput.type = "file";
    bboxRefFileInput.multiple = false;
    bboxRefFileInput.accept = "image/*,.dng,.arw,.cr2,.cr3,.nef,.raf,.orf,.rw2,.pef,.srw,.raw,.3fr,.iiq,.kdc,.mrw,.nrw,.sr2,.x3f";
    bboxRefFileInput.style.display = "none";
    root.append(bboxRefFileInput);

    function pickRefImageForBBox(bb) {
        if (!bb) return;
        pendingRefBBoxId = bb.id;
        bboxRefFileInput.value = "";
        bboxRefFileInput.click();
    }

    async function uploadRefImageForBBox(bb, file) {
        if (!bb || !file) return;
        try {
            statusEl.textContent = `Attaching ref ${file.name}...`;
            const fd = new FormData();
            fd.append("file", file, file.name);
            const resp = await fetchComfyApi("/jvx_image_editor/upload_image", { method: "POST", body: fd });
            const data = await resp.json();
            if (!data.ok) {
                statusEl.textContent = `Error: ${data.error || "Upload failed"}`;
                return;
            }
            pushUndo();
            bb.refPath = data.rel_path;
            bb.refName = data.name;
            bb.refIsRaw = Boolean(data.is_raw);
            if (editingBBoxId === bb.id) {
                bboxPopTa.placeholder = bboxPromptPlaceholder(bb.action || "edit", true);
                syncBBoxPopRefRow(bb);
            }
            persistState();
            renderSidebar();
            renderCanvas();
            statusEl.textContent = `Attached ref "${data.name}" to BBox`;
        } catch (err) {
            statusEl.textContent = `Ref upload error: ${err.message}`;
        }
    }

    bboxRefFileInput.addEventListener("change", () => {
        const f = bboxRefFileInput.files?.[0];
        const bb = state.bboxes.find((b) => b.id === pendingRefBBoxId);
        pendingRefBBoxId = null;
        if (bb && f) uploadRefImageForBBox(bb, f);
        bboxRefFileInput.value = "";
    });

    // Hidden file input for BG Layer
    const bgFileInput = document.createElement("input");
    bgFileInput.type = "file";
    bgFileInput.multiple = false;
    bgFileInput.accept = "image/*,.dng,.arw,.cr2,.cr3,.nef,.raf,.orf,.rw2,.pef,.srw,.raw,.3fr,.iiq,.kdc,.mrw,.nrw,.sr2,.x3f";
    bgFileInput.style.display = "none";
    root.append(bgFileInput);

    async function uploadBgFile(file) {
        if (!file) return;
        try {
            statusEl.textContent = `Loading BG ${file.name}...`;
            const fd = new FormData();
            fd.append("file", file, file.name);
            const resp = await fetchComfyApi("/jvx_image_editor/upload_image", { method: "POST", body: fd });
            const data = await resp.json();
            if (!data.ok) {
                statusEl.textContent = `Error: ${data.error || "Upload failed"}`;
                return;
            }
            pushUndo();
            state.bgLayer = {
                name: data.name,
                path: data.rel_path,
                isRaw: Boolean(data.is_raw),
                natW: data.width,
                natH: data.height,
                visible: true,
                opacity: 1.0,
                rawExposure: 0.0,
                fitMode: "contain",
                color: { ...DEFAULT_COLOR_GRADE },
            };
            syncCanvasToBg();
            selectedLayerId = "__bg__";
            selectedBBoxId = null;
            viewMode = "edit";
            persistState();
            syncToolbar();
            renderSidebar();
            renderCanvas();
            statusEl.textContent = `BG set: ${data.name} → Canvas ${state.canvas.width}×${state.canvas.height}${data.is_raw ? " RAW" : ""}`;
        } catch (err) {
            statusEl.textContent = `BG upload error: ${err.message}`;
        }
    }

    bgFileInput.addEventListener("change", () => {
        const f = bgFileInput.files?.[0];
        if (f) uploadBgFile(f);
        bgFileInput.value = "";
    });

    // -----------------------------------------------------------------------
    // File Upload (Standard Images + Camera RAW)
    // -----------------------------------------------------------------------
    async function uploadAndAddFiles(fileList, dropNormPos = null, allowAutoBg = false) {
        const files = Array.from(fileList || []);
        if (!files.length) return;
        for (let fi = 0; fi < files.length; fi++) {
            const file = files[fi];
            if (allowAutoBg && fi === 0 && !state.bgLayer?.path && state.layers.length === 0) {
                await uploadBgFile(file);
                continue;
            }
            try {
                statusEl.textContent = `Loading ${file.name}...`;
                const fd = new FormData();
                fd.append("file", file, file.name);
                const resp = await fetchComfyApi("/jvx_image_editor/upload_image", { method: "POST", body: fd });
                const data = await resp.json();
                if (!data.ok) {
                    statusEl.textContent = `Error: ${data.error || "Upload failed"}`;
                    continue;
                }
                pushUndo();
                const isFirst = state.layers.length === 0 && !state.bgLayer?.path;
                const layer = {
                    id: uid("img"),
                    type: "image",
                    name: data.name,
                    path: data.rel_path,
                    isRaw: Boolean(data.is_raw),
                    natW: data.width,
                    natH: data.height,
                    x: dropNormPos ? clamp(dropNormPos.x, 0.05, 0.95) : 0.5,
                    y: dropNormPos ? clamp(dropNormPos.y, 0.05, 0.95) : 0.5,
                    scaleX: isFirst ? 1.0 : 0.6,
                    scaleY: isFirst ? 1.0 : 0.6,
                    rotation: 0,
                    opacity: 1.0,
                    blendMode: "normal",
                    visible: true,
                    rawExposure: 0.0,
                };
                state.layers.push(layer);
                prependStackOrder(layer.id);
                selectedLayerId = layer.id;
                selectedBBoxId = null;
                    viewMode = "edit";
                persistState();
                syncToolbar();
                renderSidebar();
                renderCanvas();
                statusEl.textContent = `Added ${data.name} (${data.width}×${data.height}${data.is_raw ? " RAW" : ""})`;
            } catch (err) {
                statusEl.textContent = `Upload error: ${err.message}`;
            }
        }
    }

    fileInput.addEventListener("change", () => {
        uploadAndAddFiles(fileInput.files);
        fileInput.value = "";
    });

    // Drag & Drop on stage
    stageWrap.addEventListener("dragover", (e) => {
        e.preventDefault();
        e.stopPropagation();
        stageWrap.classList.add("dragover");
    });
    stageWrap.addEventListener("dragleave", (e) => {
        e.preventDefault();
        stageWrap.classList.remove("dragover");
    });
    stageWrap.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
        stageWrap.classList.remove("dragover");
        const { sx, sy } = clientToStageCss(e.clientX, e.clientY);
        const pt = screenToCanvasNorm(sx, sy);
        if (e.dataTransfer?.files?.length) {
            uploadAndAddFiles(e.dataTransfer.files, pt, true);
        }
    });

    function addPaintLayer() {
        pushUndo();
        const dims = getCanvasDims();
        const idx = state.layers.filter((l) => l.type === "paint").length + 1;
        const layer = {
            id: uid("paint"),
            type: "paint",
            name: `Paint ${idx}`,
            path: "",
            isRaw: false,
            natW: dims.w,
            natH: dims.h,
            x: 0.5,
            y: 0.5,
            scaleX: 1.0,
            scaleY: 1.0,
            rotation: 0,
            opacity: 1.0,
            blendMode: "normal",
            sketchMode: "refine",
            visible: true,
        };
        state.layers.push(layer);
        prependStackOrder(layer.id);
        selectedLayerId = layer.id;
        selectedBBoxId = null;
        ensurePaintCanvas(layer);
        persistState();
        renderSidebar();
        renderCanvas();
        return layer;
    }

    function addTextLayer(normX = 0.5, normY = 0.5, fontSizeOverride = null) {
        pushUndo();
        const dims = getCanvasDims();
        const fallbackFontSize = Math.max(28, Math.round(Math.min(dims.w, dims.h) * 0.08));
        const fontSize = fontSizeOverride != null
            ? clamp(Math.round(Number(fontSizeOverride) || fallbackFontSize), 12, 512)
            : fallbackFontSize;
        const layer = {
            id: uid("txt"),
            type: "text",
            name: "Text: Text",
            text: "Text",
            fontFamily: "",
            fontSize,
            align: "center",
            color: "#ffffff",
            strokeColor: "#000000",
            strokeWidth: Math.max(1, Math.round(fontSize * 0.06)),
            bgColor: "#000000",
            bgOpacity: 0.0,
            renderMode: "ai_blend",
            natW: 200,
            natH: 90,
            x: clamp(Number(normX ?? 0.5), 0.02, 0.98),
            y: clamp(Number(normY ?? 0.5), 0.02, 0.98),
            scaleX: 1.0,
            scaleY: 1.0,
            rotation: 0,
            opacity: 1.0,
            blendMode: "normal",
            visible: true,
        };
        measureTextLayerMetrics(layer);
        state.layers.push(layer);
        prependStackOrder(layer.id);
        selectedLayerId = layer.id;
        selectedBBoxId = null;
        persistState();
        renderSidebar();
        renderCanvas();
        return layer;
    }

    // -----------------------------------------------------------------------
    // Canvas Coordinate & Geometry Helpers (Zoom-Invariant CSS Layout Space)
    // -----------------------------------------------------------------------
    function getStageCssSize() {
        const sw = Math.max(1, Math.round(stageWrap.clientWidth || 1));
        const sh = Math.max(1, Math.round(stageWrap.clientHeight || 1));
        return { sw, sh };
    }

    function clientToStageCss(clientX, clientY) {
        const rect = canvas.getBoundingClientRect();
        const { sw, sh } = getStageCssSize();
        const rx = rect.width > 0 ? sw / rect.width : 1;
        const ry = rect.height > 0 ? sh / rect.height : 1;
        return {
            sx: (clientX - rect.left) * rx,
            sy: (clientY - rect.top) * ry,
        };
    }

    function getStageTransform() {
        const { sw, sh } = getStageCssSize();
        const { w: cw, h: ch } = getCanvasDims();
        const pad = 24;
        const baseScale = Math.min(Math.max(10, sw - pad * 2) / cw, Math.max(10, sh - pad * 2) / ch);
        const scale = Math.max(0.05, baseScale * viewZoom);
        const drawW = cw * scale;
        const drawH = ch * scale;
        const ox = (sw - drawW) * 0.5 + viewPanX;
        const oy = (sh - drawH) * 0.5 + viewPanY;
        return { sw, sh, cw, ch, scale, drawW, drawH, ox, oy };
    }

    function screenToCanvasPx(sx, sy) {
        const t = getStageTransform();
        return {
            x: (sx - t.ox) / t.scale,
            y: (sy - t.oy) / t.scale,
        };
    }

    function screenToCanvasNorm(sx, sy) {
        const t = getStageTransform();
        return {
            x: (sx - t.ox) / t.drawW,
            y: (sy - t.oy) / t.drawH,
        };
    }

    function getLayerGeomCanvas(layer, cw, ch) {
        if (layer.type === "text") {
            const m = measureTextLayerMetrics(layer);
            const w = m.boxW * Number(layer.scaleX ?? 1.0);
            const h = m.boxH * Number(layer.scaleY ?? 1.0);
            const cx = Number(layer.x ?? 0.5) * cw;
            const cy = Number(layer.y ?? 0.5) * ch;
            const rad = (Number(layer.rotation || 0) * Math.PI) / 180;
            return { cx, cy, w, h, rad };
        }
        const sw = Math.max(1, layer.natW || cw);
        const sh = Math.max(1, layer.natH || ch);
        const baseFit = layer.type === "paint" ? 1.0 : Math.min(cw / sw, ch / sh);
        const w = (layer.type === "paint" ? cw : sw * baseFit) * Number(layer.scaleX ?? 1.0);
        const h = (layer.type === "paint" ? ch : sh * baseFit) * Number(layer.scaleY ?? 1.0);
        const cx = Number(layer.x ?? 0.5) * cw;
        const cy = Number(layer.y ?? 0.5) * ch;
        const rad = (Number(layer.rotation || 0) * Math.PI) / 180;
        return { cx, cy, w, h, rad };
    }

    function canvasPtToLayerLocal(px, py, g) {
        const dx = px - g.cx;
        const dy = py - g.cy;
        const c = Math.cos(-g.rad);
        const s = Math.sin(-g.rad);
        return { x: dx * c - dy * s, y: dx * s + dy * c };
    }

    function layerLocalToScreen(lx, ly, g, t) {
        const c = Math.cos(g.rad);
        const s = Math.sin(g.rad);
        const cx = g.cx + lx * c - ly * s;
        const cy = g.cy + lx * s + ly * c;
        return { x: t.ox + cx * t.scale, y: t.oy + cy * t.scale };
    }

    // -----------------------------------------------------------------------
    // Canvas Rendering
    // -----------------------------------------------------------------------
    let hoverCursor = null;

    let _renderRafId = 0;
    function scheduleRenderCanvas() {
        if (_renderRafId) return;
        _renderRafId = requestAnimationFrame(() => {
            _renderRafId = 0;
            renderCanvas();
        });
    }

    function renderCanvas() {
        const sw = Math.round(stageWrap.clientWidth || 0);
        const sh = Math.round(stageWrap.clientHeight || 0);
        if (sw <= 2 || sh <= 2) return;
        const rawDpr = Math.min(2, window.devicePixelRatio || 1);
        const maxDim = 2048;
        const scaleCap = Math.min(rawDpr, maxDim / Math.max(sw, sh, 1));
        const effDpr = Math.max(0.5, scaleCap);
        const bw = Math.max(1, Math.round(sw * effDpr));
        const bh = Math.max(1, Math.round(sh * effDpr));
        if (canvas.width !== bw || canvas.height !== bh) {
            canvas.width = bw;
            canvas.height = bh;
        }
        ctx.setTransform(bw / sw, 0, 0, bh / sh, 0, 0);
        ctx.clearRect(0, 0, sw, sh);

        const t = getStageTransform();
        hudInfo.textContent = `${t.cw}×${t.ch} • ${Math.round(viewZoom * 100)}% • ${tool.toUpperCase()}`;

        // Draw canvas background & checkerboard
        ctx.save();
        ctx.fillStyle = state.canvas.bgColor || "#111318";
        ctx.fillRect(t.ox, t.oy, t.drawW, t.drawH);

        // Subtle checkerboard inside canvas
        const sq = 12;
        ctx.beginPath();
        ctx.rect(t.ox, t.oy, t.drawW, t.drawH);
        ctx.clip();

        ctx.fillStyle = "rgba(255,255,255,0.03)";
        for (let y = 0; y < t.drawH; y += sq) {
            for (let x = ((Math.floor(y / sq) % 2) * sq); x < t.drawW; x += sq * 2) {
                ctx.fillRect(t.ox + x, t.oy + y, sq, sq);
            }
        }

        // Draw dedicated BG layer at the very bottom (fixed to canvas)
        if (state.bgLayer && state.bgLayer.path && state.bgLayer.visible !== false) {
            const bgImg = getLoadedImage(state.bgLayer);
            if (bgImg && bgImg.naturalWidth > 0 && bgImg.naturalHeight > 0) {
                const fm = String(state.bgLayer.fitMode || "contain").toLowerCase();
                let bw, bh;
                if (fm === "stretch") {
                    bw = t.drawW;
                    bh = t.drawH;
                } else if (fm === "cover") {
                    const fit = Math.max(t.drawW / bgImg.naturalWidth, t.drawH / bgImg.naturalHeight);
                    bw = bgImg.naturalWidth * fit;
                    bh = bgImg.naturalHeight * fit;
                } else {
                    const fit = Math.min(t.drawW / bgImg.naturalWidth, t.drawH / bgImg.naturalHeight);
                    bw = bgImg.naturalWidth * fit;
                    bh = bgImg.naturalHeight * fit;
                }
                const bx = t.ox + (t.drawW - bw) * 0.5;
                const by = t.oy + (t.drawH - bh) * 0.5;
                const gradedBg = getGradedImageSource(bgImg, state.bgLayer.color, `bg|${state.bgLayer.path}|${Number(state.bgLayer.rawExposure || 0).toFixed(2)}`, 1280);
                const bgOp = clamp(Number(state.bgLayer.opacity ?? 1.0), 0, 1);
                if (isColorSplitGuideVisible() && colorCompareGuide.scope === "bg" && gradedBg !== bgImg) {
                    const splitX = t.ox + t.drawW * clamp(colorCompareGuide.split, 0, 1);
                    ctx.save();
                    ctx.globalAlpha = bgOp;
                    ctx.beginPath();
                    ctx.rect(t.ox, t.oy, Math.max(0, splitX - t.ox), t.drawH);
                    ctx.clip();
                    ctx.drawImage(bgImg, bx, by, bw, bh);
                    ctx.restore();

                    ctx.save();
                    ctx.globalAlpha = bgOp;
                    ctx.beginPath();
                    ctx.rect(splitX, t.oy, Math.max(0, t.ox + t.drawW - splitX), t.drawH);
                    ctx.clip();
                    ctx.drawImage(gradedBg, bx, by, bw, bh);
                    ctx.restore();
                } else {
                    ctx.save();
                    ctx.globalAlpha = bgOp;
                    ctx.drawImage(gradedBg, bx, by, bw, bh);
                    ctx.restore();
                }
            }
        }

        ctx.restore();

        // Canvas border
        ctx.strokeStyle = "#334155";
        ctx.lineWidth = 1;
        ctx.strokeRect(t.ox + 0.5, t.oy + 0.5, t.drawW, t.drawH);

        // Empty hint
        if (!state.bgLayer?.path && state.layers.length === 0) {
            ctx.save();
            ctx.fillStyle = "#64748b";
            ctx.font = "13px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("Drop BG Image or RAW file here", t.ox + t.drawW * 0.5, t.oy + t.drawH * 0.5 - 6);
            ctx.font = "11px sans-serif";
            ctx.fillStyle = "#475569";
            ctx.fillText("Canvas size auto-matches the BG image (W×H)", t.ox + t.drawW * 0.5, t.oy + t.drawH * 0.5 + 14);
            ctx.restore();
        }

        // Composite layers & BBoxes bottom-to-top in exact unified sidebar stack order
        const stackTopDown = syncStackOrder();
        for (let sIdx = stackTopDown.length - 1; sIdx >= 0; sIdx--) {
            const entry = stackTopDown[sIdx];
            if (entry.kind === "layer") {
                const layer = entry.item;
                if (layer.visible === false) continue;
                const g = getLayerGeomCanvas(layer, t.cw, t.ch);
                ctx.save();
                ctx.beginPath();
                ctx.rect(t.ox, t.oy, t.drawW, t.drawH);
                ctx.clip();
                ctx.globalAlpha = clamp(Number(layer.opacity ?? 1.0), 0, 1);
                const bm = layer.blendMode || "normal";
                ctx.globalCompositeOperation = bm === "normal" ? "source-over" : (bm === "add" ? "lighter" : bm);
                ctx.translate(t.ox + g.cx * t.scale, t.oy + g.cy * t.scale);
                ctx.rotate(g.rad);
                const dw = g.w * t.scale;
                const dh = g.h * t.scale;

                if (layer.type === "paint") {
                    const rec = ensurePaintCanvas(layer);
                    ctx.drawImage(rec.canvas, -dw * 0.5, -dh * 0.5, dw, dh);
                } else if (layer.type === "text") {
                    drawTextLayerLocal(ctx, layer, dw, dh);
                } else {
                    const img = getLoadedImage(layer);
                    if (img) {
                        const gImg = getGradedImageSource(img, layer.color, `l|${layer.id}|${layer.path}|${Number(layer.rawExposure || 0).toFixed(2)}`, 1280);
                        if (isColorSplitGuideVisible() && colorCompareGuide.scope === `layer:${layer.id}` && gImg !== img) {
                            ctx.restore();
                            const splitX = t.ox + t.drawW * clamp(colorCompareGuide.split, 0, 1);
                            const drawLayerVariant = (srcVar, clipX0, clipX1) => {
                                ctx.save();
                                ctx.beginPath();
                                ctx.rect(t.ox, t.oy, t.drawW, t.drawH);
                                ctx.clip();
                                ctx.beginPath();
                                ctx.rect(clipX0, t.oy, Math.max(0, clipX1 - clipX0), t.drawH);
                                ctx.clip();
                                ctx.globalAlpha = clamp(Number(layer.opacity ?? 1.0), 0, 1);
                                ctx.globalCompositeOperation = bm === "normal" ? "source-over" : (bm === "add" ? "lighter" : bm);
                                ctx.translate(t.ox + g.cx * t.scale, t.oy + g.cy * t.scale);
                                ctx.rotate(g.rad);
                                ctx.drawImage(srcVar, -dw * 0.5, -dh * 0.5, dw, dh);
                                ctx.restore();
                            };
                            drawLayerVariant(img, t.ox, splitX);
                            drawLayerVariant(gImg, splitX, t.ox + t.drawW);
                            continue;
                        }
                        ctx.drawImage(gImg, -dw * 0.5, -dh * 0.5, dw, dh);
                    }
                }
                ctx.restore();
            } else {
                const bb = entry.item;
                const idx = entry.bboxIdx;
                if (bb.visible === false) continue;
                const x = t.ox + bb.x * t.drawW;
                const y = t.oy + bb.y * t.drawH;
                const w = bb.w * t.drawW;
                const h = bb.h * t.drawH;
                const isSel = bb.id === selectedBBoxId;
                ctx.save();
                ctx.fillStyle = `${bb.color || "#ef4444"}22`;
                ctx.fillRect(x, y, w, h);

                // Semi-transparent reference image preview inside BBox (visual guide only, ignored on Remove)
                const bbAct = bb.action || "edit";
                if (bb.refPath && bbAct !== "remove" && w > 4 && h > 4) {
                    const refImg = getLoadedRefImage(bb.refPath);
                    if (refImg && refImg.naturalWidth > 0 && refImg.naturalHeight > 0) {
                        const fit = Math.min(w / refImg.naturalWidth, h / refImg.naturalHeight);
                        const rw = refImg.naturalWidth * fit;
                        const rh = refImg.naturalHeight * fit;
                        const rx = x + (w - rw) * 0.5;
                        const ry = y + (h - rh) * 0.5;
                        ctx.save();
                        ctx.globalAlpha = 0.52;
                        ctx.drawImage(refImg, rx, ry, rw, rh);
                        ctx.restore();
                    }
                }

                ctx.strokeStyle = bb.color || "#ef4444";
                ctx.lineWidth = isSel ? 2.5 : 1.7;
                ctx.strokeRect(x, y, w, h);

                // Tag badge + optional prompt preview
                const actSuffix = bbAct === "remove" ? " DEL" : (bbAct === "replace" ? " REP" : "");
                const refSuffix = (bb.refPath && bbAct !== "remove") ? " REF" : "";
                const tag = `#${idx + 1}${actSuffix}${refSuffix}`;
                ctx.font = "bold 10px sans-serif";
                const tw = ctx.measureText(tag).width + 8;
                const tagY = Math.max(0, y - 16);
                ctx.fillStyle = bb.color || "#ef4444";
                ctx.fillRect(x, tagY, tw, 16);
                ctx.fillStyle = "#ffffff";
                ctx.fillText(tag, x + 4, tagY + 11);

                const rawPText = String(bb.prompt || "").trim();
                let pText = rawPText;
                if (bbAct === "remove") {
                    pText = rawPText ? `Remove: ${rawPText}` : "Auto-remove & fill";
                } else if (bb.refPath) {
                    const rName = bb.refName || "Ref";
                    pText = rawPText ? `${rName} • ${rawPText}` : `Ref: ${rName}`;
                } else if (bbAct === "replace" && rawPText) {
                    pText = `Replace → ${rawPText}`;
                }
                if (pText) {
                    ctx.font = "10px sans-serif";
                    const maxTextW = Math.max(60, Math.min(220, w - 8));
                    let disp = pText.replace(/\s+/g, " ");
                    while (disp.length > 3 && ctx.measureText(disp + "…").width > maxTextW) {
                        disp = disp.slice(0, -1);
                    }
                    if (disp !== pText.replace(/\s+/g, " ")) disp += "…";
                    const pw = ctx.measureText(disp).width + 8;
                    ctx.fillStyle = "rgba(15, 20, 30, 0.82)";
                    ctx.fillRect(x + tw + 2, tagY, pw, 16);
                    ctx.fillStyle = "#e2e8f0";
                    ctx.fillText(disp, x + tw + 6, tagY + 11);
                }

                if (isSel && tool === "select") {
                    const corners = [
                        [x, y], [x + w, y], [x + w, y + h], [x, y + h],
                    ];
                    ctx.fillStyle = "#ffffff";
                    ctx.strokeStyle = bb.color || "#ef4444";
                    ctx.lineWidth = 1.5;
                    for (const [cx, cy] of corners) {
                        ctx.fillRect(cx - 4, cy - 4, 8, 8);
                        ctx.strokeRect(cx - 4, cy - 4, 8, 8);
                    }
                }
                ctx.restore();
            }
        }

        // Draw selected Layer transform gizmo (scale corners + rotate handle)
        if (tool === "select" && !selectedBBoxId && selectedLayerId) {
            const selLayer = state.layers.find((l) => l.id === selectedLayerId);
            if (selLayer && selLayer.visible !== false) {
                const g = getLayerGeomCanvas(selLayer, t.cw, t.ch);
                const hw = g.w * 0.5;
                const hh = g.h * 0.5;
                const pTL = layerLocalToScreen(-hw, -hh, g, t);
                const pTR = layerLocalToScreen(hw, -hh, g, t);
                const pBR = layerLocalToScreen(hw, hh, g, t);
                const pBL = layerLocalToScreen(-hw, hh, g, t);
                const pTC = layerLocalToScreen(0, -hh, g, t);
                const pRot = layerLocalToScreen(0, -hh - 24 / t.scale, g, t);

                ctx.save();
                ctx.strokeStyle = "#38bdf8";
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.moveTo(pTL.x, pTL.y);
                ctx.lineTo(pTR.x, pTR.y);
                ctx.lineTo(pBR.x, pBR.y);
                ctx.lineTo(pBL.x, pBL.y);
                ctx.closePath();
                ctx.stroke();

                // Rotation stem & knob
                ctx.beginPath();
                ctx.moveTo(pTC.x, pTC.y);
                ctx.lineTo(pRot.x, pRot.y);
                ctx.stroke();
                ctx.beginPath();
                ctx.arc(pRot.x, pRot.y, 6, 0, Math.PI * 2);
                ctx.fillStyle = "#0ea5e9";
                ctx.fill();
                ctx.strokeStyle = "#ffffff";
                ctx.lineWidth = 1.5;
                ctx.stroke();

                // 4 Corner handles
                ctx.fillStyle = "#ffffff";
                ctx.strokeStyle = "#0284c7";
                for (const p of [pTL, pTR, pBR, pBL]) {
                    ctx.fillRect(p.x - 4.5, p.y - 4.5, 9, 9);
                    ctx.strokeRect(p.x - 4.5, p.y - 4.5, 9, 9);
                }
                ctx.restore();
            }
        }

        // Live drag preview for new Text box (same UX as BBox)
        if (dragOp && dragOp.type === "text_new") {
            const rx1 = Math.min(dragOp.startX, dragOp.curX);
            const ry1 = Math.min(dragOp.startY, dragOp.curY);
            const rw = Math.abs(dragOp.curX - dragOp.startX);
            const rh = Math.abs(dragOp.curY - dragOp.startY);
            const sx = t.ox + rx1 * t.drawW;
            const sy = t.oy + ry1 * t.drawH;
            const swPx = rw * t.drawW;
            const shPx = rh * t.drawH;
            ctx.save();
            ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
            ctx.fillRect(sx, sy, swPx, shPx);
            ctx.strokeStyle = "#38bdf8";
            ctx.lineWidth = 1.8;
            ctx.setLineDash([5, 3]);
            ctx.strokeRect(sx, sy, swPx, shPx);
            ctx.setLineDash([]);
            if (swPx > 14 && shPx > 12) {
                const prevFs = clamp(Math.round(Math.min(shPx * 0.62, swPx * 0.38)), 10, 240);
                ctx.font = `bold ${prevFs}px sans-serif`;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillStyle = "rgba(255, 255, 255, 0.82)";
                ctx.fillText("Text", sx + swPx * 0.5, sy + shPx * 0.5);
            }
            ctx.restore();
        }

        // Live Output Finishing Grade split preview in Edit view while dragging sliders
        if (isColorSplitGuideVisible() && colorCompareGuide.scope === "output") {
            const splitX = t.ox + t.drawW * clamp(colorCompareGuide.split, 0, 1);
            const fullAfterSnap = renderGradedCanvasFromSource(canvas, state.outputColor, 1600);
            if (fullAfterSnap) {
                ctx.save();
                ctx.beginPath();
                ctx.rect(splitX, t.oy, Math.max(0, t.ox + t.drawW - splitX), t.drawH);
                ctx.clip();
                ctx.drawImage(fullAfterSnap, 0, 0, sw, sh);
                ctx.restore();
            }
        }

        // Draw split comparison guide line & badges while actively adjusting color sliders
        if (isColorSplitGuideVisible()) {
            const sxLine = t.ox + t.drawW * clamp(colorCompareGuide.split, 0, 1);
            ctx.save();
            ctx.beginPath();
            ctx.rect(t.ox, t.oy, t.drawW, t.drawH);
            ctx.clip();

            ctx.strokeStyle = "#38bdf8";
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.moveTo(sxLine, t.oy);
            ctx.lineTo(sxLine, t.oy + t.drawH);
            ctx.stroke();

            const knobY = t.oy + t.drawH * 0.5;
            ctx.beginPath();
            ctx.arc(sxLine, knobY, 11, 0, Math.PI * 2);
            ctx.fillStyle = "#0ea5e9";
            ctx.fill();
            ctx.strokeStyle = "#f8fafc";
            ctx.lineWidth = 1.6;
            ctx.stroke();
            ctx.fillStyle = "#ffffff";
            ctx.font = "bold 9px sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("◀▶", sxLine, knobY + 0.5);

            const drawPill = (txt, px, alignRight = false) => {
                ctx.font = "bold 10px sans-serif";
                const pad = 6;
                const wBox = ctx.measureText(txt).width + pad * 2;
                const hBox = 18;
                const rx = alignRight ? Math.max(t.ox + 6, px - wBox) : Math.min(t.ox + t.drawW - wBox - 6, px);
                const ry = t.oy + 8;
                ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
                ctx.fillRect(rx, ry, wBox, hBox);
                ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
                ctx.lineWidth = 1;
                ctx.strokeRect(rx, ry, wBox, hBox);
                ctx.fillStyle = "#f8fafc";
                ctx.textAlign = "left";
                ctx.textBaseline = "middle";
                ctx.fillText(txt, rx + pad, ry + hBox * 0.5);
            };
            if (sxLine - t.ox > 66) drawPill("BEFORE", sxLine - 6, true);
            if ((t.ox + t.drawW) - sxLine > 62) drawPill("AFTER", sxLine + 6, false);
            ctx.restore();
        }

        // Brush / Eraser cursor ring (inverted via difference blend: black on white, white on black)
        if ((tool === "brush" || tool === "eraser") && hoverCursor) {
            const r = Math.max(2, (brushSize * t.scale) * 0.5);
            ctx.save();
            if (tool === "eraser") {
                ctx.setLineDash([4, 3]);
            }
            // Non-overlapping subtle contrast guard so the ring remains visible on 50% mid-gray
            ctx.globalCompositeOperation = "source-over";
            ctx.beginPath();
            ctx.arc(hoverCursor.x, hoverCursor.y, r + 1.25, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(0, 0, 0, 0.40)";
            ctx.lineWidth = 1.0;
            ctx.stroke();

            // Main pixel-inverted ring (black on white, white on black, auto-inverts across edges)
            ctx.globalCompositeOperation = "difference";
            ctx.beginPath();
            ctx.arc(hoverCursor.x, hoverCursor.y, r, 0, Math.PI * 2);
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.5;
            ctx.stroke();
            ctx.restore();
        }
    }

    // -----------------------------------------------------------------------
    // Pointer Interaction on Canvas
    // -----------------------------------------------------------------------
    let dragOp = null;
    let ctrlPressed = false;

    function hitTestBBoxHandle(sx, sy, bb, t) {
        const x = t.ox + bb.x * t.drawW;
        const y = t.oy + bb.y * t.drawH;
        const w = bb.w * t.drawW;
        const h = bb.h * t.drawH;
        const pts = [
            ["tl", x, y], ["tr", x + w, y], ["br", x + w, y + h], ["bl", x, y + h],
        ];
        for (const [key, cx, cy] of pts) {
            if (Math.hypot(sx - cx, sy - cy) <= 9) return key;
        }
        return null;
    }

    function hitTestLayerHandle(sx, sy, layer, t) {
        const g = getLayerGeomCanvas(layer, t.cw, t.ch);
        const hw = g.w * 0.5;
        const hh = g.h * 0.5;
        const pRot = layerLocalToScreen(0, -hh - 24 / t.scale, g, t);
        if (Math.hypot(sx - pRot.x, sy - pRot.y) <= 10) return "rotate";
        const corners = [
            ["tl", -hw, -hh], ["tr", hw, -hh], ["br", hw, hh], ["bl", -hw, hh],
        ];
        for (const [key, lx, ly] of corners) {
            const p = layerLocalToScreen(lx, ly, g, t);
            if (Math.hypot(sx - p.x, sy - p.y) <= 9) return key;
        }
        return null;
    }

    function resizeCursorForAngle(deg) {
        const a = ((deg % 180) + 180) % 180;
        if (a < 22.5 || a >= 157.5) return "ew-resize";
        if (a < 67.5) return "nwse-resize";
        if (a < 112.5) return "ns-resize";
        return "nesw-resize";
    }

    function getBBoxHandleCursor(handle) {
        return (handle === "tl" || handle === "br") ? "nwse-resize" : "nesw-resize";
    }

    function getLayerHandleCursor(handle, layer) {
        if (handle === "rotate") return "grab";
        const baseDeg = { tl: 45, br: 45, tr: 135, bl: 135 }[handle] ?? 45;
        return resizeCursorForAngle(baseDeg + Number(layer?.rotation || 0));
    }

    function updateCanvasCursor(sx, sy) {
        if (dragOp) {
            if (dragOp.type === "color_split") {
                canvas.style.cursor = "ew-resize";
                return;
            }
            if (dragOp.type === "pan" || dragOp.type === "layer_rotate") {
                canvas.style.cursor = "grabbing";
            } else if (dragOp.type === "bbox_move" || dragOp.type === "layer_move") {
                canvas.style.cursor = "move";
            } else if (dragOp.type === "bbox_resize") {
                canvas.style.cursor = getBBoxHandleCursor(dragOp.handle);
            } else if (dragOp.type === "layer_scale") {
                canvas.style.cursor = getLayerHandleCursor(dragOp.handle, dragOp.layer);
            } else {
                canvas.style.cursor = "crosshair";
            }
            return;
        }
        if (tool === "brush" || tool === "eraser" || tool === "bbox" || tool === "text" || (tool === "select" && ctrlPressed)) {
            canvas.style.cursor = "crosshair";
            return;
        }
        if (sx == null || sy == null) {
            canvas.style.cursor = "default";
            return;
        }
        const t = getStageTransform();
        // 0. Active color slider split guide handle
        if (isColorSplitGuideVisible()) {
            const tSplit = getStageTransform();
            const lineX = tSplit.ox + tSplit.drawW * clamp(colorCompareGuide.split, 0, 1);
            if (Math.abs(sx - lineX) <= 14 && sy >= tSplit.oy - 8 && sy <= tSplit.oy + tSplit.drawH + 8) {
                canvas.style.cursor = "ew-resize";
                return;
            }
        }
        // 1. Selected BBox resize handles
        if (selectedBBoxId) {
            const bb = state.bboxes.find((b) => b.id === selectedBBoxId && b.visible !== false);
            if (bb) {
                const h = hitTestBBoxHandle(sx, sy, bb, t);
                if (h) {
                    canvas.style.cursor = getBBoxHandleCursor(h);
                    return;
                }
            }
        }
        // 2. Selected Layer scale/rotate handles
        if (!selectedBBoxId && selectedLayerId) {
            const selL = state.layers.find((l) => l.id === selectedLayerId && l.visible !== false);
            if (selL) {
                const h = hitTestLayerHandle(sx, sy, selL, t);
                if (h) {
                    canvas.style.cursor = getLayerHandleCursor(h, selL);
                    return;
                }
            }
        }
        // 3. Hovering inside BBox or Layer in unified front-to-back stack order
        const norm = screenToCanvasNorm(sx, sy);
        const pt = screenToCanvasPx(sx, sy);
        for (const entry of syncStackOrder()) {
            if (entry.kind === "bbox") {
                const bb = entry.item;
                if (bb.visible === false) continue;
                if (norm.x >= bb.x && norm.x <= bb.x + bb.w && norm.y >= bb.y && norm.y <= bb.y + bb.h) {
                    canvas.style.cursor = "move";
                    return;
                }
            } else {
                const l = entry.item;
                if (l.visible === false) continue;
                const g = getLayerGeomCanvas(l, t.cw, t.ch);
                const loc = canvasPtToLayerLocal(pt.x, pt.y, g);
                if (Math.abs(loc.x) <= g.w * 0.5 && Math.abs(loc.y) <= g.h * 0.5) {
                    canvas.style.cursor = "move";
                    return;
                }
            }
        }
        canvas.style.cursor = "default";
    }

    function drawPaintStroke(layer, p1, p2) {
        const rec = ensurePaintCanvas(layer);
        const dims = getCanvasDims();
        const g = getLayerGeomCanvas(layer, dims.w, dims.h);
        const l1 = canvasPtToLayerLocal(p1.x, p1.y, g);
        const l2 = canvasPtToLayerLocal(p2.x, p2.y, g);
        const sx = rec.canvas.width / Math.max(1, g.w);
        const sy = rec.canvas.height / Math.max(1, g.h);
        const x1 = (l1.x + g.w * 0.5) * sx;
        const y1 = (l1.y + g.h * 0.5) * sy;
        const x2 = (l2.x + g.w * 0.5) * sx;
        const y2 = (l2.y + g.h * 0.5) * sy;

        const pctx = rec.ctx;
        pctx.save();
        pctx.lineCap = "round";
        pctx.lineJoin = "round";
        pctx.lineWidth = Math.max(1, brushSize * sx);
        if (tool === "eraser") {
            pctx.globalCompositeOperation = "destination-out";
            pctx.strokeStyle = "rgba(0,0,0,1)";
        } else {
            pctx.globalCompositeOperation = "source-over";
            pctx.globalAlpha = clamp(brushOpacity, 0.05, 1.0);
            pctx.strokeStyle = brushColor;
        }
        pctx.beginPath();
        pctx.moveTo(x1, y1);
        pctx.lineTo(x2, y2);
        pctx.stroke();
        pctx.restore();
        rec.dirty = true;
    }

    canvas.addEventListener("pointerdown", (e) => {
        const hadOpenPop = Boolean(editingBBoxId || editingTextLayerId);
        if (editingBBoxId) closeBBoxPromptPopover();
        if (editingTextLayerId) closeTextLayerPopover();
        const { sx, sy } = clientToStageCss(e.clientX, e.clientY);
        hoverCursor = { x: sx, y: sy };
        const t = getStageTransform();

        // Middle button or Alt+drag -> Pan
        if (e.button === 1 || e.altKey) {
            dragOp = { type: "pan", startX: e.clientX, startY: e.clientY, origPanX: viewPanX, origPanY: viewPanY };
            canvas.setPointerCapture(e.pointerId);
            return;
        }
        if (e.button !== 0) return;

        // Continuous Text placement tool (drag on canvas to place a Text layer, same UX as BBox)
        if (tool === "text") {
            if (hadOpenPop) return;
            const n = screenToCanvasNorm(sx, sy);
            const nx = clamp(n.x, 0, 1);
            const ny = clamp(n.y, 0, 1);
            dragOp = { type: "text_new", startX: nx, startY: ny, curX: nx, curY: ny };
            canvas.setPointerCapture(e.pointerId);
            renderCanvas();
            return;
        }

        // Paint / Eraser tool
        if (tool === "brush" || tool === "eraser") {
            let paintLayer = state.layers.find((l) => l.id === selectedLayerId && l.type === "paint");
            if (!paintLayer) {
                paintLayer = [...state.layers].reverse().find((l) => l.type === "paint");
                if (!paintLayer) paintLayer = addPaintLayer();
                selectedLayerId = paintLayer.id;
                renderSidebar();
            }
            const pt = screenToCanvasPx(sx, sy);
            drawPaintStroke(paintLayer, pt, pt);
            dragOp = { type: "paint", layer: paintLayer, lastPt: pt };
            canvas.setPointerCapture(e.pointerId);
            renderCanvas();
            return;
        }

        // BBox Creation tool (or Ctrl/Cmd+Drag in Select mode)
        if (tool === "bbox" || (tool === "select" && (e.ctrlKey || e.metaKey))) {
            e.preventDefault();
            pushUndo();
            const n = screenToCanvasNorm(sx, sy);
            const nx = clamp(n.x, 0, 1);
            const ny = clamp(n.y, 0, 1);
            const color = BBOX_COLORS[state.bboxes.length % BBOX_COLORS.length];
            const bb = {
                id: uid("bbox"),
                x: nx, y: ny, w: 0.01, h: 0.01,
                color,
                action: "edit",
                strength: 1.0,
                prompt: "",
                visible: true,
            };
            state.bboxes.unshift(bb);
            prependStackOrder(bb.id);
            selectedBBoxId = bb.id;
            selectedLayerId = null;
            dragOp = { type: "bbox_new", bb, startX: nx, startY: ny };
            canvas.setPointerCapture(e.pointerId);
            renderSidebar();
            renderCanvas();
            return;
        }

        // 0) Drag active color comparison split line if grabbed
        if (isColorSplitGuideVisible()) {
            const lineX = t.ox + t.drawW * clamp(colorCompareGuide.split, 0, 1);
            if (Math.abs(sx - lineX) <= 14 && sy >= t.oy - 8 && sy <= t.oy + t.drawH + 8) {
                if (colorCompareGuide.fadeTimer) {
                    clearTimeout(colorCompareGuide.fadeTimer);
                    colorCompareGuide.fadeTimer = null;
                }
                dragOp = { type: "color_split" };
                colorCompareGuide.split = clamp((sx - t.ox) / Math.max(1, t.drawW), 0.02, 0.98);
                canvas.setPointerCapture(e.pointerId);
                renderCanvas();
                return;
            }
        }

        // Select tool: 1) Check selected BBox handles
        if (selectedBBoxId) {
            const bb = state.bboxes.find((b) => b.id === selectedBBoxId && b.visible !== false);
            if (bb) {
                const h = hitTestBBoxHandle(sx, sy, bb, t);
                if (h) {
                    pushUndo();
                    dragOp = { type: "bbox_resize", bb, handle: h, orig: { ...bb } };
                    canvas.setPointerCapture(e.pointerId);
                    return;
                }
            }
        }

        // 2) Check selected Layer handles (rotate / scale)
        if (!selectedBBoxId && selectedLayerId) {
            const selL = state.layers.find((l) => l.id === selectedLayerId && l.visible !== false);
            if (selL) {
                const h = hitTestLayerHandle(sx, sy, selL, t);
                if (h) {
                    pushUndo();
                    const g = getLayerGeomCanvas(selL, t.cw, t.ch);
                    const pt = screenToCanvasPx(sx, sy);
                    const startAngle = Math.atan2(pt.y - g.cy, pt.x - g.cx);
                    const startDist = Math.max(4, Math.hypot(pt.x - g.cx, pt.y - g.cy));
                    dragOp = {
                        type: h === "rotate" ? "layer_rotate" : "layer_scale",
                        layer: selL,
                        handle: h,
                        cx: g.cx, cy: g.cy,
                        startAngle,
                        startDist,
                        origRot: Number(selL.rotation || 0),
                        origSX: Number(selL.scaleX ?? 1.0),
                        origSY: Number(selL.scaleY ?? 1.0),
                    };
                    canvas.setPointerCapture(e.pointerId);
                    return;
                }
            }
        }

        // 3) Hit test BBoxes & Layers in unified front-to-back stack order
        const norm = screenToCanvasNorm(sx, sy);
        const pt = screenToCanvasPx(sx, sy);
        for (const entry of syncStackOrder()) {
            if (entry.kind === "bbox") {
                const bb = entry.item;
                if (bb.visible === false) continue;
                if (norm.x >= bb.x && norm.x <= bb.x + bb.w && norm.y >= bb.y && norm.y <= bb.y + bb.h) {
                    pushUndo();
                    selectedBBoxId = bb.id;
                    selectedLayerId = null;
                    dragOp = { type: "bbox_move", bb, startNormX: norm.x, startNormY: norm.y, origX: bb.x, origY: bb.y };
                    canvas.setPointerCapture(e.pointerId);
                    renderSidebar();
                    renderCanvas();
                    return;
                }
            } else {
                const l = entry.item;
                if (l.visible === false) continue;
                const g = getLayerGeomCanvas(l, t.cw, t.ch);
                const loc = canvasPtToLayerLocal(pt.x, pt.y, g);
                if (Math.abs(loc.x) <= g.w * 0.5 && Math.abs(loc.y) <= g.h * 0.5) {
                    pushUndo();
                    selectedLayerId = l.id;
                    selectedBBoxId = null;
                    dragOp = { type: "layer_move", layer: l, startNormX: norm.x, startNormY: norm.y, origX: l.x, origY: l.y };
                    canvas.setPointerCapture(e.pointerId);
                    renderSidebar();
                    renderCanvas();
                    return;
                }
            }
        }

        // Empty click deselects BBox
        selectedBBoxId = null;
        renderSidebar();
        renderCanvas();
    });

    canvas.addEventListener("pointermove", (e) => {
        ctrlPressed = Boolean(e.ctrlKey || e.metaKey);
        const { sx, sy } = clientToStageCss(e.clientX, e.clientY);
        hoverCursor = { x: sx, y: sy };
        updateCanvasCursor(sx, sy);

        if (!dragOp) {
            if (tool === "brush" || tool === "eraser") renderCanvas();
            return;
        }

        if (dragOp.type === "color_split") {
            const tSp = getStageTransform();
            colorCompareGuide.split = clamp((sx - tSp.ox) / Math.max(1, tSp.drawW), 0.02, 0.98);
            renderCanvas();
            return;
        }

        if (dragOp.type === "pan") {
            const rect = canvas.getBoundingClientRect();
            const { sw, sh } = getStageCssSize();
            const rx = rect.width > 0 ? sw / rect.width : 1;
            const ry = rect.height > 0 ? sh / rect.height : 1;
            viewPanX = dragOp.origPanX + (e.clientX - dragOp.startX) * rx;
            viewPanY = dragOp.origPanY + (e.clientY - dragOp.startY) * ry;
            renderCanvas();
            return;
        }

        if (dragOp.type === "paint") {
            const pt = screenToCanvasPx(sx, sy);
            drawPaintStroke(dragOp.layer, dragOp.lastPt, pt);
            dragOp.lastPt = pt;
            renderCanvas();
            return;
        }

        const norm = screenToCanvasNorm(sx, sy);
        if (dragOp.type === "text_new") {
            dragOp.curX = clamp(norm.x, 0, 1);
            dragOp.curY = clamp(norm.y, 0, 1);
            renderCanvas();
            return;
        }

        if (dragOp.type === "bbox_new") {
            const nx = clamp(norm.x, 0, 1);
            const ny = clamp(norm.y, 0, 1);
            dragOp.bb.x = Math.min(dragOp.startX, nx);
            dragOp.bb.y = Math.min(dragOp.startY, ny);
            dragOp.bb.w = Math.max(0.01, Math.abs(nx - dragOp.startX));
            dragOp.bb.h = Math.max(0.01, Math.abs(ny - dragOp.startY));
            renderCanvas();
            return;
        }

        if (dragOp.type === "bbox_move") {
            dragOp.bb.x = clamp(dragOp.origX + (norm.x - dragOp.startNormX), 0, 1 - dragOp.bb.w);
            dragOp.bb.y = clamp(dragOp.origY + (norm.y - dragOp.startNormY), 0, 1 - dragOp.bb.h);
            renderCanvas();
            return;
        }

        if (dragOp.type === "bbox_resize") {
            const o = dragOp.orig;
            let x1 = o.x, y1 = o.y, x2 = o.x + o.w, y2 = o.y + o.h;
            const nx = clamp(norm.x, 0, 1);
            const ny = clamp(norm.y, 0, 1);
            if (dragOp.handle.includes("l")) x1 = Math.min(x2 - 0.02, nx);
            if (dragOp.handle.includes("r")) x2 = Math.max(x1 + 0.02, nx);
            if (dragOp.handle.includes("t")) y1 = Math.min(y2 - 0.02, ny);
            if (dragOp.handle.includes("b")) y2 = Math.max(y1 + 0.02, ny);
            dragOp.bb.x = x1; dragOp.bb.y = y1;
            dragOp.bb.w = x2 - x1; dragOp.bb.h = y2 - y1;
            renderCanvas();
            return;
        }

        if (dragOp.type === "layer_move") {
            dragOp.layer.x = dragOp.origX + (norm.x - dragOp.startNormX);
            dragOp.layer.y = dragOp.origY + (norm.y - dragOp.startNormY);
            renderCanvas();
            return;
        }

        if (dragOp.type === "layer_rotate") {
            const pt = screenToCanvasPx(sx, sy);
            const ang = Math.atan2(pt.y - dragOp.cy, pt.x - dragOp.cx);
            let deg = dragOp.origRot + ((ang - dragOp.startAngle) * 180) / Math.PI;
            if (e.shiftKey) deg = Math.round(deg / 15) * 15;
            dragOp.layer.rotation = Math.round(deg * 10) / 10;
            renderCanvas();
            return;
        }

        if (dragOp.type === "layer_scale") {
            const pt = screenToCanvasPx(sx, sy);
            const dist = Math.max(4, Math.hypot(pt.x - dragOp.cx, pt.y - dragOp.cy));
            const ratio = clamp(dist / dragOp.startDist, 0.05, 8.0);
            dragOp.layer.scaleX = Math.round(dragOp.origSX * ratio * 1000) / 1000;
            dragOp.layer.scaleY = Math.round(dragOp.origSY * ratio * 1000) / 1000;
            renderCanvas();
            return;
        }
    });

    canvas.addEventListener("pointerup", async (e) => {
        if (!dragOp) return;
        const finished = dragOp;
        dragOp = null;
        try { canvas.releasePointerCapture(e.pointerId); } catch {}
        if (finished.type === "color_split") {
            renderCanvas();
            return;
        }
        if (finished.type === "paint") {
            await flushPaintLayer(finished.layer);
        } else if (finished.type === "text_new") {
            const x1 = Math.min(finished.startX, finished.curX);
            const y1 = Math.min(finished.startY, finished.curY);
            const w = Math.abs(finished.curX - finished.startX);
            const h = Math.abs(finished.curY - finished.startY);
            if (w >= 0.012 || h >= 0.012) {
                const dims = getCanvasDims();
                const boxW = Math.max(24, w * dims.w);
                const boxH = Math.max(16, h * dims.h);
                const fs = clamp(Math.round(Math.min(boxH * 0.62, boxW * 0.38)), 12, 512);
                const cx = clamp(x1 + w * 0.5, 0.02, 0.98);
                const cy = clamp(y1 + h * 0.5, 0.02, 0.98);
                addTextLayer(cx, cy, fs);
            }
            // Stay in Text mode until another tool/button (or Esc) is pressed
            syncToolbar();
        } else if (finished.type === "bbox_new") {
            if (finished.bb && finished.bb.w < 0.012 && finished.bb.h < 0.012) {
                const rmIdx = state.bboxes.findIndex((b) => b.id === finished.bb.id);
                if (rmIdx >= 0) state.bboxes.splice(rmIdx, 1);
                state.stackOrder = (state.stackOrder || []).filter((x) => x !== finished.bb.id);
                if (selectedBBoxId === finished.bb.id) selectedBBoxId = null;
                if (undoStack.length) {
                    undoStack.pop();
                    updateUndoButtons();
                }
            }
            // Stay in BBox mode until another tool/button (or Esc) is pressed
            syncToolbar();
        }
        persistState();
        renderSidebar();
        renderCanvas();
    });

    canvas.addEventListener("pointercancel", (e) => {
        if (!dragOp) return;
        const cancelled = dragOp;
        dragOp = null;
        try { canvas.releasePointerCapture(e.pointerId); } catch {}
        if (cancelled.type === "bbox_new" && cancelled.bb && cancelled.bb.w < 0.012 && cancelled.bb.h < 0.012) {
            const rmIdx = state.bboxes.findIndex((b) => b.id === cancelled.bb.id);
            if (rmIdx >= 0) state.bboxes.splice(rmIdx, 1);
            state.stackOrder = (state.stackOrder || []).filter((x) => x !== cancelled.bb.id);
            if (selectedBBoxId === cancelled.bb.id) selectedBBoxId = null;
            if (undoStack.length) {
                undoStack.pop();
                updateUndoButtons();
            }
        }
        renderSidebar();
        renderCanvas();
    });

    canvas.addEventListener("pointerleave", () => {
        hoverCursor = null;
        if (!dragOp) {
            updateCanvasCursor(null, null);
            renderCanvas();
        }
    });

    canvas.addEventListener("dblclick", (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (viewMode !== "edit") return;
        const { sx, sy } = clientToStageCss(e.clientX, e.clientY);
        const norm = screenToCanvasNorm(sx, sy);
        const t = getStageTransform();
        const pt = screenToCanvasPx(sx, sy);
        for (const entry of syncStackOrder()) {
            if (entry.kind === "bbox") {
                const bb = entry.item;
                if (bb.visible === false) continue;
                if (norm.x >= bb.x && norm.x <= bb.x + bb.w && norm.y >= bb.y && norm.y <= bb.y + bb.h) {
                    selectedBBoxId = bb.id;
                    selectedLayerId = null;
                    renderSidebar();
                    renderCanvas();
                    openBBoxPromptPopover(bb);
                    return;
                }
            } else {
                const l = entry.item;
                if (l.visible === false || l.type !== "text") continue;
                const g = getLayerGeomCanvas(l, t.cw, t.ch);
                const loc = canvasPtToLayerLocal(pt.x, pt.y, g);
                if (Math.abs(loc.x) <= g.w * 0.5 && Math.abs(loc.y) <= g.h * 0.5) {
                    selectedLayerId = l.id;
                    selectedBBoxId = null;
                    renderSidebar();
                    renderCanvas();
                    openTextLayerPopover(l);
                    return;
                }
            }
        }
    });

    const onWindowWheelCapture = (e) => {
        if (!isLiveGraphNode(node) || !root.isConnected) return;
        const target = e.target;
        if (!target || !root.contains(target)) return;

        // Always block ComfyUI / LiteGraph / VueNodes graph zoom while pointer is inside this studio node
        e.stopPropagation();
        if (typeof e.stopImmediatePropagation === "function") {
            e.stopImmediatePropagation();
        }

        // 0) 3D Camera Angle viewport wheel -> Zoom camera distance
        if (viewMode === "angle" && stageWrap.contains(target) && !angleHud.contains(target)) {
            e.preventDefault();
            if (Math.abs(e.deltaY) > 0) {
                const step = e.deltaY > 0 ? 1.08 : (1.0 / 1.08);
                state.multiAngle.enabled = true;
                state.multiAngle.distance = Number(clamp(Number(state.multiAngle.distance ?? 1.0) * step, 0.35, 2.50).toFixed(2));
                persistState();
                syncToolbar();
                syncAngleSlidersLive();
                renderAnglePreview();
            }
            return;
        }

        // 1) 2D Edit canvas wheel -> Zoom studio canvas
        if (
            viewMode === "edit" &&
            stageWrap.contains(target) &&
            !bboxPop.contains(target) &&
            !textPop.contains(target) &&
            !hud.contains(target)
        ) {
            e.preventDefault();
            if (Math.abs(e.deltaY) > 0) {
                const factor = e.deltaY < 0 ? 1.12 : 0.89;
                viewZoom = clamp(viewZoom * factor, 0.2, 6.0);
                renderCanvas();
            }
            return;
        }

        // 3) Sidebar / textareas / scrollable lists -> allow native scrolling, block graph zoom
        const scrollable = target.closest?.(".jvx-ie-pane, .jvx-ie-list, textarea, select");
        if (!scrollable) {
            e.preventDefault();
        }
    };
    window.addEventListener("wheel", onWindowWheelCapture, { capture: true, passive: false });

    const syncCtrlModifier = (nextVal) => {
        const b = Boolean(nextVal);
        if (b === ctrlPressed) return;
        ctrlPressed = b;
        if (!dragOp && viewMode === "edit" && tool === "select") {
            updateCanvasCursor(hoverCursor?.x ?? null, hoverCursor?.y ?? null);
        }
    };
    const onWindowModKeyDown = (e) => {
        if (e.key === "Control" || e.key === "Meta" || e.ctrlKey || e.metaKey) {
            syncCtrlModifier(true);
        }
    };
    const onWindowModKeyUp = (e) => {
        if (e.key === "Control" || e.key === "Meta") {
            syncCtrlModifier(Boolean(e.ctrlKey || e.metaKey));
        }
    };
    const onWindowBlurMod = () => syncCtrlModifier(false);
    window.addEventListener("keydown", onWindowModKeyDown);
    window.addEventListener("keyup", onWindowModKeyUp);
    window.addEventListener("blur", onWindowBlurMod);

    // Keyboard shortcuts (Ctrl+Z / Ctrl+Y / Delete)
    root.tabIndex = -1;
    root.addEventListener("keydown", (e) => {
        const tag = (e.target?.tagName || "").toLowerCase();
        if (tag === "input" || tag === "textarea" || tag === "select") return;
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
            e.preventDefault();
            if (e.shiftKey) doRedo(); else doUndo();
        } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
            e.preventDefault();
            doRedo();
        } else if (e.key === "Escape" && (tool === "bbox" || tool === "text")) {
            e.preventDefault();
            tool = "select";
            syncToolbar();
            renderCanvas();
        }
    });

    // -----------------------------------------------------------------------
    // Sidebar Rendering (Layers / Prompts & BBox / Sampler)
    // -----------------------------------------------------------------------
    function syncToolbar() {
        for (const b of [btnSelect, btnBrush, btnEraser]) {
            b.classList.toggle("active", viewMode === "edit" && b.dataset.tool === tool);
        }
        const sideBBoxBtn = paneLayers.querySelector('[data-bbox-mode-btn="1"]');
        if (sideBBoxBtn) {
            sideBBoxBtn.classList.toggle("active", viewMode === "edit" && tool === "bbox");
        }
        const sideTextBtn = paneLayers.querySelector('[data-text-mode-btn="1"]');
        if (sideTextBtn) {
            sideTextBtn.classList.toggle("active", viewMode === "edit" && tool === "text");
        }
        const angleSup = isAngleSupportedByBackend();
        const activeProfForAngle = getActiveBackendProfile();
        if (!angleSup) {
            if (viewMode === "angle") viewMode = "edit";
            if (activeTab === "angle") {
                activeTab = "layers";
                tabEls.forEach(([tid, el, p]) => {
                    el.classList.toggle("active", tid === activeTab);
                    p.classList.toggle("active", tid === activeTab);
                });
            }
        }
        const angleAct = angleSup && isAngleEffectivelyActive();
        btnEditView.classList.toggle("active", viewMode === "edit");
        btnAngleView.disabled = !angleSup;
        btnAngleView.classList.toggle("active", angleSup && viewMode === "angle");
        btnAngleView.textContent = angleAct ? "🎥 Angle (Beta) ●" : "🎥 Angle (Beta)";
        btnAngleView.style.borderColor = angleAct ? "#f59e0b" : "";
        btnAngleView.title = angleSup
            ? "Interactive 3D Camera Angle (Beta • MiniMax-H3 / Ideogram 4.6 / Qwen 2511 Recommended)"
            : `3D Camera Angle is not supported by ${activeProfForAngle.short}`;
        const angleTabEntry = tabEls.find(([tid]) => tid === "angle");
        if (angleTabEntry) {
            angleTabEntry[1].classList.toggle("disabled", !angleSup);
            angleTabEntry[1].title = angleSup
                ? "3D Camera Angle (Beta • MiniMax-H3 / Ideogram 4.6 / Qwen 2511 Recommended)"
                : `3D Camera Angle is not supported by ${activeProfForAngle.short}`;
            angleTabEntry[1].innerHTML = angleAct
                ? `Angle <span style="font-size:8.5px;font-weight:800;color:#fbbf24;">BETA</span> <span style="color:#4ade80;">●</span>`
                : `Angle <span style="font-size:8.5px;font-weight:800;color:${angleSup ? "#fbbf24" : "#64748b"};">BETA</span>`;
        }
        btnCompareView.classList.toggle("active", viewMode === "compare");
        angleEl.classList.toggle("visible", viewMode === "angle");
        compareEl.classList.toggle("visible", viewMode === "compare");
        hud.style.display = viewMode === "edit" ? "flex" : "none";
        if (viewMode === "angle") {
            closeBBoxPromptPopover();
            closeTextLayerPopover();
            renderAnglePreview();
        } else if (viewMode === "compare") {
            closeBBoxPromptPopover();
            closeTextLayerPopover();
            refreshCompareImages();
            requestAnimationFrame(() => {
                layoutCompareBox();
                updateCompareVisuals();
            });
        }
        updateCanvasCursor(hoverCursor?.x ?? null, hoverCursor?.y ?? null);
    }

    function makeBBoxThumbEl(bb, idx) {
        const thumb = document.createElement("div");
        thumb.className = "jvx-ie-thumb";
        thumb.style.backgroundImage = "none";
        thumb.style.backgroundColor = "#0f141e";
        const c = bb.color || "#ef4444";
        if (bb.refPath) {
            thumb.style.borderColor = c;
            const img = document.createElement("img");
            img.src = imageUrl(bb.refPath, 0);
            img.alt = bb.refName || `BBox #${idx + 1}`;
            img.loading = "lazy";
            thumb.append(img);
            const pill = document.createElement("span");
            pill.className = "jvx-ie-thumb-pill";
            pill.style.background = c;
            pill.style.color = "#ffffff";
            pill.textContent = `#${idx + 1}`;
            thumb.append(pill);
            return thumb;
        }
        thumb.innerHTML = `
            <svg width="30" height="30" viewBox="0 0 30 30" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect x="4" y="5" width="22" height="20" rx="1.5" fill="${c}" fill-opacity="0.18" stroke="${c}" stroke-width="1.8"/>
                <rect x="2.2" y="3.2" width="3.6" height="3.6" fill="#ffffff" stroke="${c}" stroke-width="1"/>
                <rect x="24.2" y="3.2" width="3.6" height="3.6" fill="#ffffff" stroke="${c}" stroke-width="1"/>
                <rect x="2.2" y="23.2" width="3.6" height="3.6" fill="#ffffff" stroke="${c}" stroke-width="1"/>
                <rect x="24.2" y="23.2" width="3.6" height="3.6" fill="#ffffff" stroke="${c}" stroke-width="1"/>
                <text x="15" y="18.5" text-anchor="middle" fill="#ffffff" font-family="sans-serif" font-size="9" font-weight="700">#${idx + 1}</text>
            </svg>
        `;
        return thumb;
    }

    function makeLayerThumbEl(l) {
        const thumb = document.createElement("div");
        thumb.className = "jvx-ie-thumb";
        if (l.type === "paint") {
            const tc = document.createElement("canvas");
            tc.width = 32;
            tc.height = 32;
            const tctx = tc.getContext("2d");
            const rec = ensurePaintCanvas(l);
            if (rec?.canvas && rec.canvas.width > 0 && rec.canvas.height > 0) {
                tctx.drawImage(rec.canvas, 0, 0, 32, 32);
            }
            thumb.append(tc);
            const pill = document.createElement("span");
            pill.className = "jvx-ie-thumb-pill pnt";
            pill.textContent = "PNT";
            thumb.append(pill);
        } else if (l.type === "text") {
            thumb.style.backgroundImage = "none";
            thumb.style.backgroundColor = "#0f172a";
            const fillCol = l.color || "#ffffff";
            thumb.innerHTML = `
                <svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <text x="14" y="19" text-anchor="middle" fill="${fillCol}" font-family="serif" font-size="18" font-weight="700">T</text>
                </svg>
            `;
            const pill = document.createElement("span");
            pill.className = "jvx-ie-thumb-pill txt";
            pill.textContent = "TXT";
            thumb.append(pill);
        } else {
            if (l.path) {
                const img = document.createElement("img");
                img.src = imageUrl(l.path, l.isRaw ? Number(l.rawExposure || 0) : 0);
                img.alt = l.name || "layer";
                img.loading = "lazy";
                thumb.append(img);
            }
            if (l.isRaw) {
                const pill = document.createElement("span");
                pill.className = "jvx-ie-thumb-pill raw";
                pill.textContent = "RAW";
                thumb.append(pill);
            }
        }
        return thumb;
    }


    function buildColorControlsBlock(colorObj, opts = {}) {
        const {
            title = "🎨 Color Adjust",
            includeFinish = false,
            collapsible = true,
            onLive = null,
            onCommit = null,
        } = opts;
        const sec = document.createElement("div");
        sec.className = "jvx-ie-sec";
        const isActive = isColorGradeActive(colorObj);

        const head = document.createElement("div");
        head.className = "jvx-ie-sec-title";
        const titleBtn = document.createElement("span");
        titleBtn.style.cssText = collapsible ? "cursor:pointer;flex:1;" : "flex:1;";
        let expanded = !collapsible || Boolean(colorObj.__uiOpen);
        if (collapsible && expanded) {
            setColorExpandedGuide(colorObj, true);
        }
        const updateTitle = () => {
            const arrow = collapsible ? (expanded ? "▾ " : "▸ ") : "";
            titleBtn.textContent = `${arrow}${title}${isColorGradeActive(colorObj) ? " ●" : ""}`;
            titleBtn.style.color = (isColorGradeActive(colorObj) || expanded) ? "#38bdf8" : "#94a3b8";
        };
        updateTitle();

        const rstBtn = document.createElement("button");
        rstBtn.type = "button";
        rstBtn.className = "jvx-ie-btn";
        rstBtn.style.cssText = "padding:1px 5px;font-size:9.5px;text-transform:none;";
        rstBtn.textContent = "↺ Reset";
        rstBtn.title = "Reset all color adjustments to neutral";
        rstBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            pushUndo();
            Object.assign(colorObj, DEFAULT_COLOR_GRADE);
            updateTitle();
            if (onLive) onLive();
            if (onCommit) onCommit();
            scheduleRenderCanvas();
        });
        head.append(titleBtn, rstBtn);
        sec.append(head);

        const body = document.createElement("div");
        body.style.cssText = `display:${expanded ? "flex" : "none"};flex-direction:column;gap:5px;`;
        if (collapsible) {
            titleBtn.addEventListener("click", () => {
                expanded = !expanded;
                colorObj.__uiOpen = expanded;
                body.style.display = expanded ? "flex" : "none";
                updateTitle();
                setColorExpandedGuide(colorObj, expanded);
            });
        }

        const sliderDefs = [
            ["exposure", "Exposure (EV)", -2.0, 2.0, 0.05, (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)}`],
            ["contrast", "Contrast", -100, 100, 1, (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`],
            ["highlights", "Highlights", -100, 100, 1, (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`],
            ["shadows", "Shadows", -100, 100, 1, (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`],
            ["saturation", "Saturation", -100, 100, 1, (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`],
            ["temperature", "Temp (Blue ↔ Warm)", -100, 100, 1, (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`],
            ["tint", "Tint (Green ↔ Mag)", -100, 100, 1, (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`],
            ["gamma", "Gamma", 0.5, 2.0, 0.02, (v) => Number(v).toFixed(2)],
        ];
        if (includeFinish) {
            sliderDefs.push(
                ["sharpness", "Sharpness", 0, 100, 1, (v) => `${Math.round(v)}`],
                ["vignette", "Vignette", -100, 100, 1, (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`],
            );
        }

        for (const [key, label, min, max, step, fmt] of sliderDefs) {
            const f = document.createElement("div");
            f.className = "jvx-ie-field";
            const lb = document.createElement("label");
            lb.style.cssText = "display:flex;justify-content:space-between;";
            const curVal = Number(colorObj[key] ?? DEFAULT_COLOR_GRADE[key]);
            const valSpan = document.createElement("span");
            valSpan.style.color = "#cbd5e1";
            valSpan.textContent = fmt(curVal);
            const nameSpan = document.createElement("span");
            nameSpan.textContent = label;
            lb.append(nameSpan, valSpan);

            const rng = document.createElement("input");
            rng.type = "range";
            rng.min = String(min);
            rng.max = String(max);
            rng.step = String(step);
            rng.value = String(curVal);
            const initVal = curVal;
            rng.addEventListener("dblclick", () => {
                pushUndo();
                const resetV = initVal;
                colorObj[key] = resetV;
                rng.value = String(resetV);
                valSpan.textContent = fmt(resetV);
                updateTitle();
                if (onLive) onLive();
                if (onCommit) onCommit();
                scheduleRenderCanvas();
            });
            rng.addEventListener("input", () => {
                const nv = Number(rng.value);
                colorObj[key] = step < 1 ? Number(nv.toFixed(2)) : Math.round(nv);
                valSpan.textContent = fmt(colorObj[key]);
                updateTitle();
                if (onLive) onLive();
                scheduleRenderCanvas();
            });
            rng.addEventListener("change", () => {
                if (onCommit) onCommit();
                scheduleRenderCanvas();
            });
            f.append(lb, rng);
            body.append(f);
        }

        sec.append(body);
        return sec;
    }

    function renderLayersPane() {
        const prevPaneScroll = paneLayers.scrollTop || 0;
        const prevListEl = paneLayers.querySelector(".jvx-ie-list");
        const prevListScroll = prevListEl ? prevListEl.scrollTop : 0;
        paneLayers.innerHTML = "";

        // Actions (+ Image / RAW, + Paint, + BBox)
        const actSec = document.createElement("div");
        actSec.className = "jvx-ie-sec";
        const actRow = document.createElement("div");
        actRow.className = "jvx-ie-row";
        actRow.style.gap = "4px";

        const bAddImg = document.createElement("button");
        bAddImg.className = "jvx-ie-btn";
        bAddImg.style.cssText = "flex:1;justify-content:center;padding:3px 4px;";
        bAddImg.textContent = "+ Image";
        bAddImg.title = "Add Image or Camera RAW layer";
        bAddImg.addEventListener("click", () => fileInput.click());

        const bAddPnt = document.createElement("button");
        bAddPnt.className = "jvx-ie-btn";
        bAddPnt.style.cssText = "flex:1;justify-content:center;padding:3px 4px;";
        bAddPnt.textContent = "+ Paint";
        bAddPnt.title = "Add hand-drawn transparent paint layer";
        bAddPnt.addEventListener("click", () => {
            addPaintLayer();
            tool = "brush";
            syncToolbar();
        });

        const bAddBBox = document.createElement("button");
        bAddBBox.className = "jvx-ie-btn" + (viewMode === "edit" && tool === "bbox" ? " active" : "");
        bAddBBox.dataset.bboxModeBtn = "1";
        bAddBBox.style.cssText = "flex:1;justify-content:center;padding:3px 4px;";
        bAddBBox.textContent = "+ BBox";
        bAddBBox.title = "Toggle continuous BBox draw mode (stays active until another tool or Esc is pressed)";
        bAddBBox.addEventListener("click", () => {
            tool = (tool === "bbox" && viewMode === "edit") ? "select" : "bbox";
            viewMode = "edit";
            syncToolbar();
            renderCanvas();
        });

        const bAddTxt = document.createElement("button");
        bAddTxt.className = "jvx-ie-btn" + (viewMode === "edit" && tool === "text" ? " active" : "");
        bAddTxt.dataset.textModeBtn = "1";
        bAddTxt.style.cssText = "flex:1;justify-content:center;padding:3px 3px;font-size:10.5px;";
        bAddTxt.textContent = "+ Text";
        bAddTxt.title = "Toggle continuous Text draw mode (drag on canvas to place text; stays active until another tool or Esc)";
        bAddTxt.addEventListener("click", () => {
            tool = (tool === "text" && viewMode === "edit") ? "select" : "text";
            viewMode = "edit";
            syncToolbar();
            renderCanvas();
        });

        bAddImg.style.cssText = "flex:1;justify-content:center;padding:3px 3px;font-size:10.5px;";
        bAddPnt.style.cssText = "flex:1;justify-content:center;padding:3px 3px;font-size:10.5px;";
        bAddBBox.style.cssText = "flex:1;justify-content:center;padding:3px 3px;font-size:10.5px;";

        actRow.append(bAddImg, bAddPnt, bAddTxt, bAddBBox);
        actSec.append(actRow);

        // Unified Layer Stack (BBox overlays on top, then Paint & Image/RAW layers top-to-bottom)
        const list = document.createElement("div");
        list.className = "jvx-ie-list";

        function attachDragReorder(handleEl, itemEl, dragId) {
            handleEl.addEventListener("pointerdown", (e) => {
                if (e.button !== 0) return;
                e.stopPropagation();
                e.preventDefault();

                // All reorderable rows (BBox + Text + Image + Paint) above BG
                const rows = Array.from(list.querySelectorAll('.jvx-ie-item[data-stack-id]'));
                if (rows.length <= 1) return;

                const srcIdx = rows.findIndex((r) => r.dataset.stackId === dragId);
                if (srcIdx < 0) return;

                try { handleEl.setPointerCapture(e.pointerId); } catch {}

                const startY = e.clientY;
                let dragging = false;
                let insertIdx = srcIdx;

                const clearIndicators = () => {
                    rows.forEach((r) => {
                        r.classList.remove("drop-above", "drop-below");
                    });
                };

                const onMove = (ev) => {
                    ev.stopPropagation();
                    if (!dragging && Math.abs(ev.clientY - startY) >= 3) {
                        dragging = true;
                        itemEl.classList.add("dragging");
                        document.documentElement.style.cursor = "grabbing";
                    }
                    if (!dragging) return;

                    clearIndicators();
                    let target = rows.length;
                    for (let rIdx = 0; rIdx < rows.length; rIdx++) {
                        const rect = rows[rIdx].getBoundingClientRect();
                        const mid = rect.top + rect.height * 0.5;
                        if (ev.clientY < mid) {
                            target = rIdx;
                            break;
                        }
                    }
                    insertIdx = target;
                    if (target < rows.length) {
                        rows[target].classList.add("drop-above");
                    } else if (rows.length > 0) {
                        rows[rows.length - 1].classList.add("drop-below");
                    }
                };

                const cleanup = () => {
                    try { handleEl.releasePointerCapture(e.pointerId); } catch {}
                    handleEl.removeEventListener("pointermove", onMove);
                    handleEl.removeEventListener("pointerup", onUp);
                    handleEl.removeEventListener("pointercancel", onCancel);
                    clearIndicators();
                    itemEl.classList.remove("dragging");
                    document.documentElement.style.cursor = "";
                };

                const onCancel = (ev) => {
                    ev.stopPropagation();
                    cleanup();
                };

                const onUp = (ev) => {
                    ev.stopPropagation();
                    const wasDragging = dragging;
                    const dropIdx = insertIdx;
                    cleanup();

                    if (!wasDragging) return;
                    if (dropIdx === srcIdx || dropIdx === srcIdx + 1) return;

                    pushUndo();
                    const nextOrder = rows.map((r) => r.dataset.stackId);
                    const [movedId] = nextOrder.splice(srcIdx, 1);
                    const destIdx = clamp(dropIdx > srcIdx ? dropIdx - 1 : dropIdx, 0, nextOrder.length);
                    nextOrder.splice(destIdx, 0, movedId);
                    applyStackOrder(nextOrder);
                    persistStateImmediate();
                    renderSidebar();
                    renderCanvas();
                };

                handleEl.addEventListener("pointermove", onMove);
                handleEl.addEventListener("pointerup", onUp);
                handleEl.addEventListener("pointercancel", onCancel);
            });
        }

        // 1 & 2) Unified BBox + Image / RAW / Paint / Text Layers (top-most first; BG stays pinned at bottom)
        const stackEntries = syncStackOrder();
        for (const entry of stackEntries) {
            if (entry.kind === "bbox") {
                const bb = entry.item;
                const idx = entry.bboxIdx;
                const item = document.createElement("div");
                item.className = "jvx-ie-item" + (bb.id === selectedBBoxId ? " selected" : "");
                item.dataset.stackId = bb.id;
                item.addEventListener("click", () => {
                    selectedBBoxId = bb.id;
                    selectedLayerId = null;
                    renderSidebar();
                    renderCanvas();
                });
                item.addEventListener("dblclick", (e) => {
                    e.stopPropagation();
                    selectedBBoxId = bb.id;
                    selectedLayerId = null;
                    viewMode = "edit";
                    syncToolbar();
                    renderSidebar();
                    renderCanvas();
                    openBBoxPromptPopover(bb);
                });

                const dragHandle = document.createElement("span");
                dragHandle.className = "jvx-ie-drag-handle";
                dragHandle.textContent = "⋮⋮";
                dragHandle.title = "Drag to reorder BBox or layer";
                dragHandle.addEventListener("click", (e) => e.stopPropagation());
                attachDragReorder(dragHandle, item, bb.id);

                const eye = document.createElement("button");
                eye.className = "jvx-ie-icon-btn";
                eye.textContent = bb.visible !== false ? "👁" : "🚫";
                eye.title = "Toggle BBox visibility";
                eye.addEventListener("click", (e) => {
                    e.stopPropagation();
                    pushUndo();
                    bb.visible = bb.visible === false;
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });

                const thumb = makeBBoxThumbEl(bb, idx);

                const meta = document.createElement("div");
                meta.className = "jvx-ie-item-meta";
                const bbAct = bb.action || "edit";
                const actTag = bbAct === "remove" ? " • Remove" : (bbAct === "replace" ? " • Replace" : "");
                const refTag = bb.refPath ? " • Ref" : "";
                const titleEl = document.createElement("div");
                titleEl.className = "jvx-ie-item-name";
                titleEl.textContent = `BBox #${idx + 1}${actTag}${refTag}`;
                const subEl = document.createElement("div");
                subEl.className = "jvx-ie-item-sub";
                subEl.dataset.bboxSubId = bb.id;
                const pTxt = String(bb.prompt || "").trim();
                if (bbAct === "remove") {
                    subEl.textContent = pTxt ? `Remove: ${pTxt}` : "Auto-remove object & fill background";
                } else if (bb.refPath) {
                    subEl.textContent = pTxt ? `${bb.refName || "Ref"} • ${pTxt}` : `Ref: ${bb.refName || bb.refPath}`;
                } else if (bbAct === "replace") {
                    subEl.textContent = pTxt ? `Replace → ${pTxt}` : "Enter replacement (dbl-click)";
                } else {
                    subEl.textContent = pTxt || `${Math.round(bb.x * 100)}%,${Math.round(bb.y * 100)}% (dbl-click to edit)`;
                }
                subEl.title = subEl.textContent;
                meta.append(titleEl, subEl);

                const delBtn = document.createElement("button");
                delBtn.className = "jvx-ie-icon-btn";
                delBtn.textContent = "×";
                delBtn.title = "Delete BBox";
                delBtn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    pushUndo();
                    const curIdx = state.bboxes.findIndex((b) => b.id === bb.id);
                    if (curIdx >= 0) state.bboxes.splice(curIdx, 1);
                    state.stackOrder = (state.stackOrder || []).filter((x) => x !== bb.id);
                    if (selectedBBoxId === bb.id) selectedBBoxId = null;
                    if (editingBBoxId === bb.id) closeBBoxPromptPopover();
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });

                item.append(dragHandle, eye, thumb, meta, delBtn);
                list.append(item);
            } else {
                const l = entry.item;
                const item = document.createElement("div");
                item.className = "jvx-ie-item" + (l.id === selectedLayerId && !selectedBBoxId ? " selected" : "");
                item.dataset.stackId = l.id;
                item.addEventListener("click", () => {
                    selectedLayerId = l.id;
                    selectedBBoxId = null;
                    renderSidebar();
                    renderCanvas();
                });
                if (l.type === "text") {
                    item.addEventListener("dblclick", (e) => {
                        e.stopPropagation();
                        selectedLayerId = l.id;
                        selectedBBoxId = null;
                        viewMode = "edit";
                        syncToolbar();
                        renderSidebar();
                        renderCanvas();
                        openTextLayerPopover(l);
                    });
                }

                const dragHandle = document.createElement("span");
                dragHandle.className = "jvx-ie-drag-handle";
                dragHandle.textContent = "⋮⋮";
                dragHandle.title = "Drag to reorder layer or BBox";
                dragHandle.addEventListener("click", (e) => e.stopPropagation());
                attachDragReorder(dragHandle, item, l.id);

                const eye = document.createElement("button");
                eye.className = "jvx-ie-icon-btn";
                eye.textContent = l.visible !== false ? "👁" : "🚫";
                eye.title = "Toggle visibility";
                eye.addEventListener("click", (e) => {
                    e.stopPropagation();
                    pushUndo();
                    l.visible = l.visible === false;
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });

                const thumb = makeLayerThumbEl(l);

                const meta = document.createElement("div");
                meta.className = "jvx-ie-item-meta";
                const name = document.createElement("div");
                name.className = "jvx-ie-item-name";
                name.textContent = l.name || l.id;
                name.title = l.name || l.id;
                const sub = document.createElement("div");
                sub.className = "jvx-ie-item-sub";
                const opPct = Math.round((l.opacity ?? 1) * 100);
                if (l.type === "paint") {
                    sub.textContent = `Paint • ${opPct}%`;
                } else if (l.type === "text") {
                    const rmLabel = (l.renderMode || "ai_blend") === "direct_overlay" ? "Direct" : "AI Blend";
                    sub.textContent = `${rmLabel} • ${Math.round(Number(l.fontSize) || 64)}px`;
                } else {
                    const dimStr = (l.natW && l.natH) ? `${l.natW}×${l.natH}` : "Image";
                    sub.textContent = `${dimStr} • ${opPct}%`;
                }
                meta.append(name, sub);

                const delBtn = document.createElement("button");
                delBtn.className = "jvx-ie-icon-btn";
                delBtn.textContent = "×";
                delBtn.title = "Delete layer";
                delBtn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    pushUndo();
                        if (l.type === "paint") paintCanvases.delete(l.id);
                    const curIdx = state.layers.findIndex((x) => x.id === l.id);
                    if (curIdx >= 0) state.layers.splice(curIdx, 1);
                    state.stackOrder = (state.stackOrder || []).filter((x) => x !== l.id);
                    if (selectedLayerId === l.id) {
                        selectedLayerId = state.layers.length ? state.layers[state.layers.length - 1].id : null;
                    }
                    persistState(); renderSidebar(); renderCanvas();
                });

                item.append(dragHandle, eye, thumb, meta, delBtn);
                list.append(item);
            }
        }

        // 3) Dedicated BG Layer (pinned at the bottom — defines canvas Width × Height)
        const bg = state.bgLayer || defaultBgLayer();
        const hasBg = Boolean(bg.path);
        const bgItem = document.createElement("div");
        bgItem.className = "jvx-ie-item bg-item" + (hasBg ? " has-bg" : "") + (selectedLayerId === "__bg__" && !selectedBBoxId ? " selected" : "");
        bgItem.title = hasBg ? "BG Layer (click to inspect, drop image to replace)" : "Drop or click to load BG image (auto-fits canvas W×H)";
        bgItem.addEventListener("click", () => {
            if (!hasBg) {
                bgFileInput.click();
                return;
            }
            selectedLayerId = "__bg__";
            selectedBBoxId = null;
            renderSidebar();
            renderCanvas();
        });
        bgItem.addEventListener("dragover", (e) => {
            e.preventDefault();
            e.stopPropagation();
            bgItem.classList.add("dragover");
        });
        bgItem.addEventListener("dragleave", (e) => {
            e.preventDefault();
            bgItem.classList.remove("dragover");
        });
        bgItem.addEventListener("drop", (e) => {
            e.preventDefault();
            e.stopPropagation();
            bgItem.classList.remove("dragover");
            const f = e.dataTransfer?.files?.[0];
            if (f) uploadBgFile(f);
        });

        const bgLock = document.createElement("span");
        bgLock.style.cssText = "width:14px;text-align:center;flex-shrink:0;color:#4ade80;font-size:10px;";
        bgLock.textContent = "▣";
        bgLock.title = "Base Background Layer (bottom-most)";

        const bgEye = document.createElement("button");
        bgEye.className = "jvx-ie-icon-btn";
        bgEye.textContent = bg.visible !== false ? "👁" : "🚫";
        bgEye.title = "Toggle BG visibility";
        bgEye.disabled = !hasBg;
        bgEye.addEventListener("click", (e) => {
            e.stopPropagation();
            if (!hasBg) return;
            pushUndo();
            state.bgLayer.visible = state.bgLayer.visible === false;
            persistState();
            renderSidebar();
            renderCanvas();
        });

        const bgThumb = document.createElement("div");
        bgThumb.className = "jvx-ie-thumb";
        if (hasBg) {
            const bImg = document.createElement("img");
            bImg.src = imageUrl(bg.path, bg.isRaw ? Number(bg.rawExposure || 0) : 0);
            bImg.alt = bg.name || "BG";
            bImg.loading = "lazy";
            bgThumb.append(bImg);
        }
        const bgPill = document.createElement("span");
        bgPill.className = "jvx-ie-thumb-pill bg";
        bgPill.textContent = "BG";
        bgThumb.append(bgPill);

        const bgMeta = document.createElement("div");
        bgMeta.className = "jvx-ie-item-meta";
        const bgName = document.createElement("div");
        bgName.className = "jvx-ie-item-name";
        bgName.textContent = hasBg ? (bg.name || "BG Image") : "BG Layer (Empty)";
        bgName.title = bgName.textContent;
        const bgSub = document.createElement("div");
        bgSub.className = "jvx-ie-item-sub";
        if (hasBg) {
            const opPct = Math.round((bg.opacity ?? 1) * 100);
            bgSub.textContent = `${bg.natW || state.canvas.width}×${bg.natH || state.canvas.height}${bg.isRaw ? " RAW" : ""} • ${opPct}%`;
        } else {
            bgSub.textContent = "Drop or click to load BG (auto W×H)";
        }
        bgMeta.append(bgName, bgSub);

        const bgPickBtn = document.createElement("button");
        bgPickBtn.className = "jvx-ie-icon-btn";
        bgPickBtn.textContent = "📂";
        bgPickBtn.title = hasBg ? "Replace BG image" : "Load BG image";
        bgPickBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            bgFileInput.click();
        });

        bgItem.append(bgLock, bgEye, bgThumb, bgMeta, bgPickBtn);
        if (hasBg) {
            const bgClrBtn = document.createElement("button");
            bgClrBtn.className = "jvx-ie-icon-btn";
            bgClrBtn.textContent = "×";
            bgClrBtn.title = "Clear BG image";
            bgClrBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                pushUndo();
                state.bgLayer = defaultBgLayer();
                if (selectedLayerId === "__bg__") {
                    selectedLayerId = state.layers.length ? state.layers[state.layers.length - 1].id : null;
                }
                persistState();
                renderSidebar();
                renderCanvas();
            });
            bgItem.append(bgClrBtn);
        }
        list.append(bgItem);

        actSec.append(list);
        paneLayers.append(actSec);

        // Context-Sensitive Inspector: Selected BBox OR BG Layer OR Selected Image/Paint/Text Layer
        const selBBIdx = selectedBBoxId ? state.bboxes.findIndex((b) => b.id === selectedBBoxId) : -1;
        const selBB = selBBIdx >= 0 ? state.bboxes[selBBIdx] : null;
        const selIsBg = !selBB && selectedLayerId === "__bg__" && Boolean(state.bgLayer?.path);
        const selLayer = (!selBB && !selIsBg) ? state.layers.find((l) => l.id === selectedLayerId) : null;

        if (selIsBg) {
            const bgSec = document.createElement("div");
            bgSec.className = "jvx-ie-sec";
            const head = document.createElement("div");
            head.className = "jvx-ie-sec-title";
            const headSpan = document.createElement("span");
            headSpan.className = "jvx-ie-sec-title-text";
            headSpan.textContent = `BG Layer • ${state.bgLayer.name || "Background"}`;
            headSpan.title = headSpan.textContent;
            head.append(headSpan);
            bgSec.append(head);

            const infoDiv = document.createElement("div");
            infoDiv.style.cssText = "font-size:10px;color:#94a3b8;";
            infoDiv.textContent = `Source: ${state.bgLayer.natW}×${state.bgLayer.natH} • Canvas: ${state.canvas.width}×${state.canvas.height}`;
            bgSec.append(infoDiv);

            const fOp = document.createElement("div");
            fOp.className = "jvx-ie-field";
            const opLb = document.createElement("label");
            opLb.textContent = `Opacity (${Math.round((state.bgLayer.opacity ?? 1) * 100)}%)`;
            const opRng = document.createElement("input");
            opRng.type = "range"; opRng.min = "0"; opRng.max = "100";
            opRng.value = String(Math.round((state.bgLayer.opacity ?? 1) * 100));
            opRng.addEventListener("input", () => {
                state.bgLayer.opacity = Number(opRng.value) / 100;
                opLb.textContent = `Opacity (${opRng.value}%)`;
                renderCanvas();
            });
            opRng.addEventListener("change", () => { persistState(); renderSidebar(); });
            fOp.append(opLb, opRng);
            bgSec.append(fOp);

            if (state.bgLayer.isRaw) {
                const fEv = document.createElement("div");
                fEv.className = "jvx-ie-field";
                const evLb = document.createElement("label");
                evLb.textContent = `RAW Exposure: ${Number(state.bgLayer.rawExposure || 0).toFixed(2)} EV`;
                const evRng = document.createElement("input");
                evRng.type = "range"; evRng.min = "-3"; evRng.max = "3"; evRng.step = "0.1";
                evRng.value = String(state.bgLayer.rawExposure || 0);
                evRng.addEventListener("input", () => {
                    state.bgLayer.rawExposure = Number(evRng.value);
                    evLb.textContent = `RAW Exposure: ${state.bgLayer.rawExposure.toFixed(2)} EV`;
                });
                evRng.addEventListener("change", () => {
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });
                fEv.append(evLb, evRng);
                bgSec.append(fEv);
            }

            const fBgFit = document.createElement("div");
            fBgFit.className = "jvx-ie-field";
            const bgFitLb = document.createElement("label");
            bgFitLb.textContent = "Fit to Canvas";
            const bgFitRow = document.createElement("div");
            bgFitRow.className = "jvx-ie-row";
            bgFitRow.style.gap = "4px";
            const curBgFit = String(state.bgLayer.fitMode || "contain").toLowerCase();
            for (const [fmv, fml, fmtip] of [
                ["contain", "Contain", "Fit entire BG inside canvas (keeps aspect ratio)"],
                ["cover", "Cover", "Fill entire canvas with BG without empty borders (keeps aspect ratio)"],
                ["stretch", "Stretch", "Stretch BG to exact canvas Width x Height"],
            ]) {
                const fb = document.createElement("button");
                fb.type = "button";
                fb.className = "jvx-ie-btn" + (curBgFit === fmv ? " active" : "");
                fb.style.cssText = "flex:1;justify-content:center;padding:2px 4px;font-size:10px;";
                fb.textContent = fml;
                fb.title = fmtip;
                fb.addEventListener("click", () => {
                    pushUndo();
                    state.bgLayer.fitMode = fmv;
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });
                bgFitRow.append(fb);
            }
            fBgFit.append(bgFitLb, bgFitRow);
            bgSec.append(fBgFit);

            const btnRow = document.createElement("div");
            btnRow.className = "jvx-ie-row";
            const bSync = document.createElement("button");
            bSync.className = "jvx-ie-btn";
            bSync.style.flex = "1";
            bSync.textContent = "↺ Match Canvas W×H";
            bSync.addEventListener("click", () => {
                pushUndo();
                syncCanvasToBg();
                persistState();
                renderSidebar();
                renderCanvas();
            });
            const bRep = document.createElement("button");
            bRep.className = "jvx-ie-btn";
            bRep.textContent = "📂 Replace";
            bRep.addEventListener("click", () => bgFileInput.click());
            btnRow.append(bSync, bRep);
            bgSec.append(btnRow);
            paneLayers.append(bgSec);
            if (!state.bgLayer.color) state.bgLayer.color = { ...DEFAULT_COLOR_GRADE };
            paneLayers.append(buildColorControlsBlock(state.bgLayer.color, {
                title: "🎨 BG Color Adjust",
                includeFinish: false,
                collapsible: true,
                onLive: () => scheduleRenderCanvas(),
                onCommit: () => { persistState(); renderLayersPane(); },
            }));
        } else if (selBB) {
            const bbSec = document.createElement("div");
            bbSec.className = "jvx-ie-sec";
            const head = document.createElement("div");
            head.className = "jvx-ie-sec-title";
            const headLbl = document.createElement("span");
            headLbl.textContent = `BBox #${selBBIdx + 1} Inspector`;
            const bbTrBtn = document.createElement("button");
            bbTrBtn.type = "button";
            bbTrBtn.className = "jvx-ie-btn";
            bbTrBtn.style.cssText = "padding:1px 5px;font-size:9.5px;text-transform:none;";
            bbTrBtn.textContent = "🌐 EN";
            bbTrBtn.title = "Translate this BBox prompt to English (preserves <imageN> tags)";
            bbTrBtn.addEventListener("click", async () => {
                if (!String(selBB.prompt || "").trim()) return;
                const translated = await translateTextToEnglish(selBB.prompt, bbTrBtn);
                if (translated !== selBB.prompt) {
                    pushUndo();
                    selBB.prompt = translated;
                    persistState();
                    renderSidebar();
                    renderCanvas();
                }
            });
            head.append(headLbl, bbTrBtn);
            bbSec.append(head);

            const actField = document.createElement("div");
            actField.className = "jvx-ie-field";
            const actLb = document.createElement("label");
            actLb.textContent = "Action";
            const actSel = document.createElement("select");
            actSel.className = "jvx-ie-select";
            for (const [av, atxt] of [
                ["edit", "Add / Edit"],
                ["remove", "Remove (Auto-Fill Background)"],
                ["replace", "Replace Subject"],
            ]) {
                const o = document.createElement("option");
                o.value = av;
                o.textContent = atxt;
                if ((selBB.action || "edit") === av) o.selected = true;
                actSel.append(o);
            }
            actField.append(actLb, actSel);
            bbSec.append(actField);

            // Reference Image (Subject / Character) dropzone
            const refField = document.createElement("div");
            refField.className = "jvx-ie-field";
            const refLb = document.createElement("label");
            refLb.textContent = "Reference Image (Subject / Character)";
            const refDrop = document.createElement("div");
            refDrop.className = "jvx-ie-ref-drop";
            refDrop.title = "Drop or click to attach a reference image to this BBox";
            if (selBB.refPath) {
                const rImg = document.createElement("img");
                rImg.className = "jvx-ie-ref-thumb";
                rImg.src = imageUrl(selBB.refPath, 0);
                const rNm = document.createElement("span");
                rNm.className = "jvx-ie-ref-name";
                rNm.textContent = selBB.refName || selBB.refPath;
                rNm.title = selBB.refName || selBB.refPath;
                const rClr = document.createElement("button");
                rClr.className = "jvx-ie-icon-btn";
                rClr.textContent = "×";
                rClr.title = "Clear reference image";
                rClr.addEventListener("click", (e) => {
                    e.stopPropagation();
                    pushUndo();
                    selBB.refPath = "";
                    selBB.refName = "";
                    selBB.refIsRaw = false;
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });
                refDrop.append(rImg, rNm, rClr);
            } else {
                refDrop.textContent = "📎 Drop or click to attach Ref Image";
            }
            refDrop.addEventListener("click", () => pickRefImageForBBox(selBB));
            refDrop.addEventListener("dragover", (e) => {
                e.preventDefault();
                e.stopPropagation();
                refDrop.classList.add("dragover");
            });
            refDrop.addEventListener("dragleave", (e) => {
                e.preventDefault();
                refDrop.classList.remove("dragover");
            });
            refDrop.addEventListener("drop", (e) => {
                e.preventDefault();
                e.stopPropagation();
                refDrop.classList.remove("dragover");
                const f = e.dataTransfer?.files?.[0];
                if (f) uploadRefImageForBBox(selBB, f);
            });
            refField.append(refLb, refDrop);
            bbSec.append(refField);

            const getDefaultBBStrength = (actVal) => (
                (actVal === "remove" || actVal === "replace") ? 1.25 : 1.0
            );
            const getEffBBStrength = (bbObj) => {
                const a = bbObj.action || "edit";
                const defV = getDefaultBBStrength(a);
                if (bbObj.strength == null || bbObj.strength === "") return defV;
                const n = Number(bbObj.strength);
                return Number.isFinite(n) ? Number(clamp(n, 0.05, 5.0).toFixed(2)) : defV;
            };
            let lastAutoStrength = getEffBBStrength(selBB);

            const pTa = document.createElement("textarea");
            pTa.className = "jvx-ie-textarea";
            pTa.style.minHeight = "56px";
            pTa.placeholder = bboxPromptPlaceholder(selBB.action || "edit", Boolean(selBB.refPath));
            pTa.value = selBB.prompt || "";
            actSel.addEventListener("change", () => {
                pushUndo();
                const wasDefault = (selBB.strength == null || selBB.strength === "")
                    || Math.abs(Number(selBB.strength) - lastAutoStrength) < 0.001;
                selBB.action = actSel.value;
                pTa.placeholder = bboxPromptPlaceholder(selBB.action, Boolean(selBB.refPath));
                if (wasDefault) {
                    const nextDef = getDefaultBBStrength(selBB.action);
                    lastAutoStrength = nextDef;
                    selBB.strength = nextDef;
                }
                persistState();
                renderSidebar();
                renderCanvas();
            });
            pTa.addEventListener("input", () => {
                selBB.prompt = pTa.value;
                const liveSub = paneLayers.querySelector(`[data-bbox-sub-id="${selBB.id}"]`);
                if (liveSub) {
                    const pTxt = String(selBB.prompt || "").trim();
                    liveSub.textContent = pTxt || `${Math.round(selBB.x * 100)}%,${Math.round(selBB.y * 100)}% (dbl-click to edit)`;
                    liveSub.title = liveSub.textContent;
                }
                persistState();
                renderCanvas();
            });
            bbSec.append(pTa);

            // Color swatches
            const swRow = document.createElement("div");
            swRow.className = "jvx-ie-swatch-row";
            for (const c of BBOX_COLORS) {
                const sw = document.createElement("button");
                sw.type = "button";
                sw.className = "jvx-ie-swatch" + ((selBB.color || "#ef4444").toLowerCase() === c ? " active" : "");
                sw.style.background = c;
                sw.title = c;
                sw.addEventListener("click", () => {
                    selBB.color = c;
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });
                swRow.append(sw);
            }
            bbSec.append(swRow);

            const strField = document.createElement("div");
            strField.className = "jvx-ie-field";
            const strLb = document.createElement("label");
            strLb.style.cssText = "display:flex;justify-content:space-between;";
            const strNameSpan = document.createElement("span");
            strNameSpan.textContent = "Strength";
            const strValSpan = document.createElement("span");
            strValSpan.style.color = "#cbd5e1";
            const curStrVal = getEffBBStrength(selBB);
            strValSpan.textContent = curStrVal.toFixed(2);
            strLb.append(strNameSpan, strValSpan);

            const strRow = document.createElement("div");
            strRow.className = "jvx-ie-row";
            strRow.style.gap = "5px";

            const strRng = document.createElement("input");
            strRng.type = "range";
            strRng.style.flex = "1";
            strRng.min = "0.10";
            strRng.max = "3.00";
            strRng.step = "0.05";
            strRng.value = String(clamp(curStrVal, 0.10, 3.00));

            const strInp = document.createElement("input");
            strInp.type = "number";
            strInp.className = "jvx-ie-input";
            strInp.style.cssText = "width:54px;flex-shrink:0;padding:2px 4px;font-size:10px;";
            strInp.min = "0.05";
            strInp.max = "5.00";
            strInp.step = "0.05";
            strInp.value = curStrVal.toFixed(2);

            const strRst = document.createElement("button");
            strRst.type = "button";
            strRst.className = "jvx-ie-btn";
            strRst.style.cssText = "padding:1px 5px;font-size:9.5px;";
            strRst.textContent = "↺";
            strRst.title = "Reset Strength to default for this action (1.00 for Add/Edit, 1.25 for Remove/Replace)";

            const applyStrengthValue = (rawVal, commitState = false) => {
                const n = Number(rawVal);
                if (!Number.isFinite(n)) return;
                const nv = Number(clamp(n, 0.05, 5.0).toFixed(2));
                selBB.strength = nv;
                strValSpan.textContent = nv.toFixed(2);
                strRng.value = String(clamp(nv, 0.10, 3.00));
                strInp.value = nv.toFixed(2);
                if (commitState) persistState();
            };

            strRng.addEventListener("input", () => applyStrengthValue(strRng.value, false));
            strRng.addEventListener("change", () => applyStrengthValue(strRng.value, true));
            strInp.addEventListener("change", () => applyStrengthValue(strInp.value, true));
            strRst.addEventListener("click", (e) => {
                e.stopPropagation();
                pushUndo();
                const defVal = getDefaultBBStrength(selBB.action || "edit");
                lastAutoStrength = defVal;
                applyStrengthValue(defVal, true);
            });

            strRow.append(strRng, strInp, strRst);
            strField.append(strLb, strRow);
            bbSec.append(strField);

            const coords = document.createElement("div");
            coords.style.cssText = "font-size:10px;color:#94a3b8;";
            coords.textContent = `Area: X ${Math.round(selBB.x * 100)}%–${Math.round((selBB.x + selBB.w) * 100)}%, Y ${Math.round(selBB.y * 100)}%–${Math.round((selBB.y + selBB.h) * 100)}%`;
            bbSec.append(coords);

            paneLayers.append(bbSec);
        } else if (selLayer) {
            if (selLayer.type === "text") {
                const txtSec = document.createElement("div");
                txtSec.className = "jvx-ie-sec";
                const tHead = document.createElement("div");
                tHead.className = "jvx-ie-sec-title";
                tHead.textContent = "Text Layer Inspector";
                txtSec.append(tHead);

                const ta = document.createElement("textarea");
                ta.className = "jvx-ie-textarea";
                ta.style.minHeight = "52px";
                ta.placeholder = "Enter text...";
                ta.value = selLayer.text != null ? selLayer.text : "Text";
                ta.addEventListener("input", () => {
                    selLayer.text = ta.value;
                    const firstLine = (ta.value.split(/\r?\n/)[0] || "").trim();
                    selLayer.name = firstLine ? `Text: ${firstLine.slice(0, 24)}` : "Text Layer";
                    measureTextLayerMetrics(selLayer);
                    persistState();
                    renderCanvas();
                });
                ta.addEventListener("change", () => renderSidebar());
                txtSec.append(ta);

                // Render Mode (AI Blend vs Direct Overlay)
                const rmField = document.createElement("div");
                rmField.className = "jvx-ie-field";
                const rmLb = document.createElement("label");
                rmLb.textContent = "Render Mode";
                const rmSel = document.createElement("select");
                rmSel.className = "jvx-ie-select";
                for (const [rv, rtxt] of [
                    ["ai_blend", "AI Blend (Model Integrate)"],
                    ["direct_overlay", "Direct Overlay (Sharp Font)"],
                ]) {
                    const o = document.createElement("option");
                    o.value = rv;
                    o.textContent = rtxt;
                    if ((selLayer.renderMode || "ai_blend") === rv) o.selected = true;
                    rmSel.append(o);
                }
                rmSel.addEventListener("change", () => {
                    pushUndo();
                    selLayer.renderMode = rmSel.value;
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });
                rmField.append(rmLb, rmSel);
                txtSec.append(rmField);

                // OS Font Filter + Dropdown
                const fontField = document.createElement("div");
                fontField.className = "jvx-ie-field";
                const fontLb = document.createElement("label");
                fontLb.textContent = `OS Font (${osFonts.length || "Auto"})`;
                const fontFilter = document.createElement("input");
                fontFilter.type = "text";
                fontFilter.className = "jvx-ie-input";
                fontFilter.placeholder = "Search font (e.g. 游ゴシック, メイリオ, Yu Gothic, Noto)...";
                const fontSel = document.createElement("select");
                fontSel.className = "jvx-ie-select";

                function populateFontOptions(query = "") {
                    fontSel.innerHTML = "";
                    const defOpt = document.createElement("option");
                    defOpt.value = "";
                    defOpt.textContent = "Auto (Default CJK / Sans)";
                    if (!selLayer.fontFamily) defOpt.selected = true;
                    fontSel.append(defOpt);

                    const q = query.trim().toLowerCase();
                    const matches = q
                        ? osFonts.filter((fn) => fn.toLowerCase().includes(q))
                        : osFonts;
                    const limited = matches.slice(0, 600);
                    if (selLayer.fontFamily && !limited.includes(selLayer.fontFamily)) {
                        const curO = document.createElement("option");
                        curO.value = selLayer.fontFamily;
                        curO.textContent = selLayer.fontFamily;
                        curO.selected = true;
                        fontSel.append(curO);
                    }
                    for (const fn of limited) {
                        const o = document.createElement("option");
                        o.value = fn;
                        o.textContent = fn;
                        if (selLayer.fontFamily === fn) o.selected = true;
                        fontSel.append(o);
                    }
                }
                populateFontOptions("");
                fontFilter.addEventListener("input", () => populateFontOptions(fontFilter.value));
                fontSel.addEventListener("change", () => {
                    pushUndo();
                    selLayer.fontFamily = fontSel.value;
                    if (selLayer.fontFamily) ensureBrowserFont(selLayer.fontFamily);
                    measureTextLayerMetrics(selLayer);
                    persistState();
                    renderCanvas();
                });
                fontField.append(fontLb, fontFilter, fontSel);
                txtSec.append(fontField);

                // Font Size & Align
                const gSizeAlign = document.createElement("div");
                gSizeAlign.className = "jvx-ie-grid2";
                const fSz = document.createElement("div");
                fSz.className = "jvx-ie-field";
                const szLb = document.createElement("label");
                szLb.textContent = "Font Size (px)";
                const szInp = document.createElement("input");
                szInp.type = "number";
                szInp.className = "jvx-ie-input";
                szInp.min = "8";
                szInp.max = "512";
                szInp.step = "2";
                szInp.value = String(Math.round(Number(selLayer.fontSize) || 64));
                szInp.addEventListener("change", () => {
                    pushUndo();
                    selLayer.fontSize = clamp(Number(szInp.value) || 64, 8, 512);
                    measureTextLayerMetrics(selLayer);
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });
                fSz.append(szLb, szInp);

                const fAl = document.createElement("div");
                fAl.className = "jvx-ie-field";
                const alLb = document.createElement("label");
                alLb.textContent = "Align";
                const alSel = document.createElement("select");
                alSel.className = "jvx-ie-select";
                for (const [av, atxt] of [["left", "Left"], ["center", "Center"], ["right", "Right"]]) {
                    const o = document.createElement("option");
                    o.value = av;
                    o.textContent = atxt;
                    if ((selLayer.align || "center") === av) o.selected = true;
                    alSel.append(o);
                }
                alSel.addEventListener("change", () => {
                    pushUndo();
                    selLayer.align = alSel.value;
                    persistState();
                    renderCanvas();
                });
                fAl.append(alLb, alSel);
                gSizeAlign.append(fSz, fAl);
                txtSec.append(gSizeAlign);

                // Fill Color, Stroke Color & Stroke Width
                const gStyle = document.createElement("div");
                gStyle.className = "jvx-ie-grid2";
                const fCol = document.createElement("div");
                fCol.className = "jvx-ie-field";
                const colLb = document.createElement("label");
                colLb.textContent = "Text Color";
                const colInp = document.createElement("input");
                colInp.type = "color";
                colInp.value = selLayer.color || "#ffffff";
                colInp.style.cssText = "width:100%;height:24px;border:1px solid #2d3748;border-radius:4px;background:#0f131b;padding:1px;";
                colInp.addEventListener("input", () => {
                    selLayer.color = colInp.value;
                    renderCanvas();
                });
                colInp.addEventListener("change", () => { persistState(); renderSidebar(); });
                fCol.append(colLb, colInp);

                const fStrk = document.createElement("div");
                fStrk.className = "jvx-ie-field";
                const strkLb = document.createElement("label");
                strkLb.textContent = "Outline (Color / px)";
                const strkRow = document.createElement("div");
                strkRow.className = "jvx-ie-row";
                const strkCol = document.createElement("input");
                strkCol.type = "color";
                strkCol.value = selLayer.strokeColor || "#000000";
                strkCol.style.cssText = "width:28px;height:24px;border:1px solid #2d3748;border-radius:4px;background:#0f131b;padding:1px;flex-shrink:0;";
                strkCol.addEventListener("input", () => {
                    selLayer.strokeColor = strkCol.value;
                    renderCanvas();
                });
                strkCol.addEventListener("change", () => persistState());
                const strkW = document.createElement("input");
                strkW.type = "number";
                strkW.className = "jvx-ie-input";
                strkW.min = "0";
                strkW.max = "40";
                strkW.step = "1";
                strkW.value = String(Math.round(Number(selLayer.strokeWidth) || 0));
                strkW.addEventListener("change", () => {
                    pushUndo();
                    selLayer.strokeWidth = clamp(Number(strkW.value) || 0, 0, 40);
                    measureTextLayerMetrics(selLayer);
                    persistState();
                    renderCanvas();
                });
                strkRow.append(strkCol, strkW);
                fStrk.append(strkLb, strkRow);
                gStyle.append(fCol, fStrk);
                txtSec.append(gStyle);

                // Background Box Color & Opacity
                const gBg = document.createElement("div");
                gBg.className = "jvx-ie-grid2";
                const fBgCol = document.createElement("div");
                fBgCol.className = "jvx-ie-field";
                const bgColLb = document.createElement("label");
                bgColLb.textContent = "BG Box Color";
                const bgColInp = document.createElement("input");
                bgColInp.type = "color";
                bgColInp.value = selLayer.bgColor || "#000000";
                bgColInp.style.cssText = "width:100%;height:24px;border:1px solid #2d3748;border-radius:4px;background:#0f131b;padding:1px;";
                bgColInp.addEventListener("input", () => {
                    selLayer.bgColor = bgColInp.value;
                    renderCanvas();
                });
                bgColInp.addEventListener("change", () => persistState());
                fBgCol.append(bgColLb, bgColInp);

                const fBgOp = document.createElement("div");
                fBgOp.className = "jvx-ie-field";
                const bgOpLb = document.createElement("label");
                bgOpLb.textContent = `BG Opacity (${Math.round((selLayer.bgOpacity ?? 0) * 100)}%)`;
                const bgOpRng = document.createElement("input");
                bgOpRng.type = "range";
                bgOpRng.min = "0";
                bgOpRng.max = "100";
                bgOpRng.value = String(Math.round((selLayer.bgOpacity ?? 0) * 100));
                bgOpRng.addEventListener("input", () => {
                    selLayer.bgOpacity = Number(bgOpRng.value) / 100;
                    bgOpLb.textContent = `BG Opacity (${bgOpRng.value}%)`;
                    renderCanvas();
                });
                bgOpRng.addEventListener("change", () => persistState());
                fBgOp.append(bgOpLb, bgOpRng);
                gBg.append(fBgCol, fBgOp);
                txtSec.append(gBg);

                paneLayers.append(txtSec);
            }

            const propSec = document.createElement("div");
            propSec.className = "jvx-ie-sec";
            const head = document.createElement("div");
            head.className = "jvx-ie-sec-title";
            const headSpan = document.createElement("span");
            headSpan.className = "jvx-ie-sec-title-text";
            headSpan.textContent = `Transform • ${selLayer.name}`;
            headSpan.title = headSpan.textContent;
            head.append(headSpan);
            propSec.append(head);

            const mkNum = (label, val, step, onChg) => {
                const f = document.createElement("div");
                f.className = "jvx-ie-field";
                const lb = document.createElement("label");
                lb.textContent = label;
                const inp = document.createElement("input");
                inp.type = "number";
                inp.className = "jvx-ie-input";
                inp.step = String(step);
                inp.value = String(val);
                inp.addEventListener("change", () => {
                    pushUndo();
                    onChg(Number(inp.value));
                    persistState();
                    renderCanvas();
                });
                f.append(lb, inp);
                return f;
            };

            const g2 = document.createElement("div");
            g2.className = "jvx-ie-grid2";
            g2.append(
                mkNum("X (%)", Math.round((selLayer.x ?? 0.5) * 100), 1, (v) => { selLayer.x = v / 100; }),
                mkNum("Y (%)", Math.round((selLayer.y ?? 0.5) * 100), 1, (v) => { selLayer.y = v / 100; }),
                mkNum("Scale (%)", Math.round((selLayer.scaleX ?? 1.0) * 100), 5, (v) => {
                    const s = clamp(v / 100, 0.05, 8.0);
                    selLayer.scaleX = s; selLayer.scaleY = s;
                }),
                mkNum("Rotation (°)", Math.round((selLayer.rotation || 0) * 10) / 10, 5, (v) => { selLayer.rotation = v; }),
            );
            propSec.append(g2);

            // Opacity & Blend
            const gBlend = document.createElement("div");
            gBlend.className = "jvx-ie-grid2";
            const fOp = document.createElement("div");
            fOp.className = "jvx-ie-field";
            const opLb = document.createElement("label");
            opLb.textContent = `Opacity (${Math.round((selLayer.opacity ?? 1) * 100)}%)`;
            const opRng = document.createElement("input");
            opRng.type = "range"; opRng.min = "0"; opRng.max = "100";
            opRng.value = String(Math.round((selLayer.opacity ?? 1) * 100));
            opRng.addEventListener("input", () => {
                selLayer.opacity = Number(opRng.value) / 100;
                opLb.textContent = `Opacity (${opRng.value}%)`;
                renderCanvas();
            });
            opRng.addEventListener("change", () => { persistState(); renderSidebar(); });
            fOp.append(opLb, opRng);

            const fBm = document.createElement("div");
            fBm.className = "jvx-ie-field";
            const bmLb = document.createElement("label");
            bmLb.textContent = "Blend Mode";
            const bmSel = document.createElement("select");
            bmSel.className = "jvx-ie-select";
            for (const [val, txt] of BLEND_MODES) {
                const o = document.createElement("option");
                o.value = val; o.textContent = txt;
                if ((selLayer.blendMode || "normal") === val) o.selected = true;
                bmSel.append(o);
            }
            bmSel.addEventListener("change", () => {
                pushUndo();
                selLayer.blendMode = bmSel.value;
                persistState(); renderCanvas();
            });
            fBm.append(bmLb, bmSel);
            gBlend.append(fOp, fBm);
            propSec.append(gBlend);

            // RAW Exposure Slider
            if (selLayer.isRaw) {
                const fEv = document.createElement("div");
                fEv.className = "jvx-ie-field";
                const evLb = document.createElement("label");
                evLb.textContent = `RAW Exposure: ${Number(selLayer.rawExposure || 0).toFixed(2)} EV`;
                const evRng = document.createElement("input");
                evRng.type = "range"; evRng.min = "-3"; evRng.max = "3"; evRng.step = "0.1";
                evRng.value = String(selLayer.rawExposure || 0);
                evRng.addEventListener("input", () => {
                    selLayer.rawExposure = Number(evRng.value);
                    evLb.textContent = `RAW Exposure: ${selLayer.rawExposure.toFixed(2)} EV`;
                });
                evRng.addEventListener("change", () => {
                    persistState();
                    renderSidebar();
                    renderCanvas();
                });
                fEv.append(evLb, evRng);
                propSec.append(fEv);
            }

            // Fit to Canvas buttons (Fit / Fill / Stretch / 1:1)
            const fitField = document.createElement("div");
            fitField.className = "jvx-ie-field";
            const fitLb = document.createElement("label");
            fitLb.textContent = "Fit to Canvas";
            const fitRow = document.createElement("div");
            fitRow.className = "jvx-ie-row";
            fitRow.style.gap = "3px";

            const applyLayerFit = (mode) => {
                pushUndo();
                const dims = getCanvasDims();
                const cw = Math.max(1, dims.w);
                const ch = Math.max(1, dims.h);
                let sw, sh, baseFitX, baseFitY;
                if (selLayer.type === "text") {
                    const m = measureTextLayerMetrics(selLayer);
                    sw = Math.max(1, m.boxW);
                    sh = Math.max(1, m.boxH);
                    baseFitX = 1.0;
                    baseFitY = 1.0;
                } else if (selLayer.type === "paint") {
                    sw = cw;
                    sh = ch;
                    baseFitX = 1.0;
                    baseFitY = 1.0;
                } else {
                    const img = getLoadedImage(selLayer);
                    sw = Math.max(1, Number(selLayer.natW) || img?.naturalWidth || cw);
                    sh = Math.max(1, Number(selLayer.natH) || img?.naturalHeight || ch);
                    const bf = Math.min(cw / sw, ch / sh);
                    baseFitX = bf;
                    baseFitY = bf;
                }

                let targetSX = 1.0;
                let targetSY = 1.0;
                if (mode === "contain") {
                    const f = Math.min(cw / sw, ch / sh);
                    targetSX = f / baseFitX;
                    targetSY = f / baseFitY;
                } else if (mode === "cover") {
                    const f = Math.max(cw / sw, ch / sh);
                    targetSX = f / baseFitX;
                    targetSY = f / baseFitY;
                } else if (mode === "stretch") {
                    targetSX = (cw / sw) / baseFitX;
                    targetSY = (ch / sh) / baseFitY;
                } else if (mode === "pixel") {
                    targetSX = 1.0 / baseFitX;
                    targetSY = 1.0 / baseFitY;
                }

                selLayer.x = 0.5;
                selLayer.y = 0.5;
                selLayer.rotation = 0;
                selLayer.scaleX = Math.round(clamp(targetSX, 0.05, 16.0) * 1000) / 1000;
                selLayer.scaleY = Math.round(clamp(targetSY, 0.05, 16.0) * 1000) / 1000;
                persistState();
                renderSidebar();
                renderCanvas();
            };

            for (const [mv, ml, mtip] of [
                ["contain", "Fit", "Scale layer up/down to fit inside canvas (keeps aspect ratio)"],
                ["cover", "Fill", "Scale layer to cover entire canvas with no borders (keeps aspect ratio)"],
                ["stretch", "Stretch", "Stretch layer to exact canvas Width x Height"],
                ["pixel", "1:1", "Set layer to its original pixel size on canvas"],
            ]) {
                const fb = document.createElement("button");
                fb.type = "button";
                fb.className = "jvx-ie-btn";
                fb.style.cssText = "flex:1;justify-content:center;padding:2px 3px;font-size:10px;";
                fb.textContent = ml;
                fb.title = mtip;
                fb.addEventListener("click", () => applyLayerFit(mv));
                fitRow.append(fb);
            }
            fitField.append(fitLb, fitRow);
            propSec.append(fitField);

            // Reset Transform
            const rRow = document.createElement("div");
            rRow.className = "jvx-ie-row";
            const bReset = document.createElement("button");
            bReset.type = "button";
            bReset.className = "jvx-ie-btn";
            bReset.style.flex = "1";
            bReset.style.justifyContent = "center";
            bReset.textContent = "↺ Reset Transform";
            bReset.addEventListener("click", () => {
                pushUndo();
                selLayer.x = 0.5; selLayer.y = 0.5; selLayer.scaleX = 1.0; selLayer.scaleY = 1.0; selLayer.rotation = 0;
                persistState(); renderSidebar(); renderCanvas();
            });
            rRow.append(bReset);
            propSec.append(rRow);
            paneLayers.append(propSec);
            if (selLayer.type === "image") {
                if (!selLayer.color || typeof selLayer.color !== "object") selLayer.color = { ...DEFAULT_COLOR_GRADE };
                paneLayers.append(buildColorControlsBlock(selLayer.color, {
                    title: "🎨 Layer Color Adjust",
                    includeFinish: false,
                    collapsible: true,
                    onLive: () => scheduleRenderCanvas(),
                    onCommit: () => { persistState(); renderLayersPane(); },
                }));
            }
        }

        // Brush Settings Section
        const brSec = document.createElement("div");
        brSec.className = "jvx-ie-sec";
        const brTitle = document.createElement("div");
        brTitle.className = "jvx-ie-sec-title";
        brTitle.textContent = "Brush / Paint Canvas";
        brSec.append(brTitle);

        const brRow = document.createElement("div");
        brRow.className = "jvx-ie-row";
        const cPick = document.createElement("input");
        cPick.type = "color";
        cPick.value = brushColor;
        cPick.style.width = "32px"; cPick.style.height = "24px"; cPick.style.border = "none"; cPick.style.background = "none";
        cPick.addEventListener("input", () => { brushColor = cPick.value; });

        const szField = document.createElement("div");
        szField.className = "jvx-ie-field";
        szField.style.flex = "1";
        const szLb = document.createElement("label");
        szLb.textContent = `Size: ${brushSize}px`;
        const szRng = document.createElement("input");
        szRng.type = "range"; szRng.min = "2"; szRng.max = "120"; szRng.value = String(brushSize);
        szRng.addEventListener("input", () => {
            brushSize = Number(szRng.value);
            szLb.textContent = `Size: ${brushSize}px`;
        });
        szField.append(szLb, szRng);
        brRow.append(cPick, szField);
        brSec.append(brRow);

        const activePaintLayer =
            state.layers.find((l) => l.id === selectedLayerId && l.type === "paint") ||
            [...state.layers].reverse().find((l) => l.type === "paint") ||
            null;
        const pmRow = document.createElement("div");
        pmRow.className = "jvx-ie-field";
        const pmLb = document.createElement("label");
        pmLb.textContent = "Paint Mode";
        const pmSel = document.createElement("select");
        pmSel.className = "jvx-ie-select";
        for (const [mv, ml] of [
            ["refine", "✨ Sketch to Refine (AI)"],
            ["direct_paint", "🖌 Direct Paint (As-Is)"],
        ]) {
            const opt = document.createElement("option");
            opt.value = mv;
            opt.textContent = ml;
            pmSel.append(opt);
        }
        const curSm = activePaintLayer ? String(activePaintLayer.sketchMode || "refine") : "refine";
        pmSel.value = curSm === "direct_paint" ? "direct_paint" : "refine";
        pmSel.disabled = !activePaintLayer;
        pmSel.title = "Sketch to Refine: AI refines rough hand-drawn strokes into a finished image. Direct Paint: keeps brush strokes as-is.";
        pmSel.addEventListener("change", () => {
            if (!activePaintLayer) return;
            pushUndo();
            activePaintLayer.sketchMode = pmSel.value;
            persistState();
            renderSidebar();
        });
        pmRow.append(pmLb, pmSel);
        brSec.append(pmRow);

        const bClearPaint = document.createElement("button");
        bClearPaint.className = "jvx-ie-btn danger";
        bClearPaint.textContent = "Clear Active Paint Layer";
        bClearPaint.addEventListener("click", async () => {
            const pLayer = state.layers.find((l) => l.id === selectedLayerId && l.type === "paint");
            if (!pLayer) return;
            const rec = ensurePaintCanvas(pLayer);
            rec.ctx.clearRect(0, 0, rec.canvas.width, rec.canvas.height);
            rec.dirty = true;
            await flushPaintLayer(pLayer);
            renderSidebar();
            renderCanvas();
        });
        brSec.append(bClearPaint);
        paneLayers.append(brSec);

        // Restore scroll positions so selecting/reordering items beyond 6 doesn't jump to top
        list.scrollTop = prevListScroll;
        paneLayers.scrollTop = prevPaneScroll;
    }

    function renderPromptsPane() {
        panePrompts.innerHTML = "";

        // Global Prompt
        const promptInState = getInputLinkState(node, "prompt_in");
        const promptInLinked = promptInState === "active";
        const pSec = document.createElement("div");
        pSec.className = "jvx-ie-sec";
        const pTitle = document.createElement("div");
        pTitle.className = "jvx-ie-sec-title";
        const pTitleTxt = document.createElement("span");
        const _bp = getActiveBackendProfile(); pTitleTxt.textContent = `Global Prompt (${_bp.short})`;
        pTitle.append(pTitleTxt);
        if (promptInLinked) {
            const lBadge = document.createElement("span");
            lBadge.className = "jvx-ie-link-badge";
            lBadge.textContent = "● prompt_in linked";
            pTitle.append(lBadge);
        } else {
            if (promptInState === "bypassed") {
                const bBadge = document.createElement("span");
                bBadge.style.cssText = "font-size:9px;font-weight:700;color:#fbbf24;text-transform:none;margin-right:4px;";
                bBadge.textContent = "○ prompt_in bypassed";
                bBadge.title = "Upstream node connected to prompt_in is bypassed/muted — Global Prompt below is active (leave blank for strict BBox-only edits).";
                pTitle.append(bBadge);
            }
            const gTrBtn = document.createElement("button");
            gTrBtn.type = "button";
            gTrBtn.className = "jvx-ie-btn";
            gTrBtn.style.cssText = "padding:1px 5px;font-size:9.5px;text-transform:none;";
            gTrBtn.textContent = "🌐 EN";
            gTrBtn.title = "Translate Global Prompt to English (preserves <imageN> tags)";
            gTrBtn.addEventListener("click", async () => {
                if (!String(state.prompt.positive || "").trim()) return;
                const translated = await translateTextToEnglish(state.prompt.positive, gTrBtn);
                if (translated !== state.prompt.positive) {
                    state.prompt.positive = translated;
                    posTa.value = translated;
                    persistState();
                }
            });
            pTitle.append(gTrBtn);
        }
        const posTa = document.createElement("textarea");
        posTa.className = "jvx-ie-textarea" + (promptInLinked ? " linked-disabled" : "");
        posTa.style.minHeight = "76px";
        posTa.disabled = promptInLinked;
        const csSupported = _bp.supportsCharSheet !== false;
        const isCs4 = csSupported && (state.prompt.charSheetMode === "4shot" || state.prompt.charSheetMode === "1pass");
        const isCs4Shot = csSupported && state.prompt.charSheetMode === "4shot";
        posTa.placeholder = promptInLinked
            ? "Overridden by connected prompt_in..."
            : (isCs4
                ? "Optional: extra character, outfit, expression, or style notes (4-col layout is applied automatically)..."
                : "Describe global edits... (use <image1>, <image2> for multi-image refs)");
        posTa.value = state.prompt.positive || "";
        posTa.addEventListener("input", () => {
            if (posTa.disabled) return;
            state.prompt.positive = posTa.value;
            persistState();
        });

        const negLb = document.createElement("label");
        negLb.style.fontSize = "10px"; negLb.style.color = "#94a3b8";
        negLb.textContent = _bp.supportsNegative ? "Negative Prompt" : "Negative Prompt (Unused — CFG 1.0 / ZeroOut)";
        const negTa = document.createElement("textarea");
        negTa.className = "jvx-ie-textarea";
        negTa.style.minHeight = "44px";
        negTa.value = state.prompt.negative || "";
        negTa.addEventListener("input", () => {
            state.prompt.negative = negTa.value;
            persistState();
        });
        // 4-Column Character Sheet Optimizer (Option 2: 4-Shot Stitch / Option 1: 1-Pass Prompt)
        const csBar = document.createElement("div");
        csBar.className = "jvx-ie-row";
        csBar.style.cssText = "flex-wrap:wrap;gap:4px;align-items:center;";
        const csBtn = document.createElement("button");
        csBtn.type = "button";
        csBtn.className = "jvx-ie-btn" + (isCs4 ? " active" : "");
        csBtn.style.cssText = "padding:2px 7px;font-size:10px;";
        csBtn.disabled = !csSupported;
        csBtn.textContent = isCs4 ? (isCs4Shot ? "🧍 4-Shot Sheet: ON" : "🧍 4-Col 1-Pass: ON") : "🧍 4-Col Sheet";
        csBtn.title = csSupported
            ? "4-Column Character Sheet [1: Face Close-up | 2: Front Full | 3: Side Full | 4: Back Full]. Defaults to 4-Shot Individual Generation + Auto Stitch for maximum character likeness."
            : `4-Column Character Sheet is not supported by ${_bp.short}`;
        csBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
        csBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            if (!csSupported) return;
            pushUndo();
            const nextOn = !isCs4;
            state.prompt.charSheetMode = nextOn ? "4shot" : "off";
            if (nextOn) {
                const { w: cwCur, h: chCur } = getCanvasDims();
                if (cwCur / Math.max(1, chCur) < 1.55) {
                    const m = getCanvasMultiple();
                    state.canvas.width = snapDim(2048, m);
                    state.canvas.height = snapDim(768, m);
                    statusEl.textContent = `4-Shot Sheet ON — canvas resized to ${state.canvas.width}×${state.canvas.height} (8:3)`;
                    renderCanvas();
                } else {
                    statusEl.textContent = "4-Shot Character Sheet ON (1: Face | 2: Front | 3: Side | 4: Back)";
                }
            } else {
                statusEl.textContent = "4-Col Character Sheet OFF";
            }
            persistState();
            renderSidebar(false);
        });
        const csHintMini = document.createElement("span");
        csHintMini.style.cssText = `font-size:9.5px;color:${csSupported ? "#64748b" : "#475569"};`;
        csHintMini.textContent = !csSupported
            ? `Unavailable on ${_bp.short}`
            : (isCs4 ? (isCs4Shot ? "4-Shot Stitch • Snapback OFF" : "1-Pass • Snapback OFF") : "Preset: Face | Front | Side | Back");
        csBar.append(csBtn, csHintMini);
        pSec.append(pTitle, posTa, csBar);

        if (isCs4) {
            const csBox = document.createElement("div");
            csBox.style.cssText = "background:#12161e;border:1px solid #263042;border-radius:5px;padding:5px 6px;display:flex;flex-direction:column;gap:4px;";
            csBox.addEventListener("pointerdown", (e) => e.stopPropagation());
            csBox.addEventListener("mousedown", (e) => e.stopPropagation());

            const csOrder = document.createElement("div");
            csOrder.style.cssText = "font-size:9.5px;font-weight:600;color:#7dd3fc;letter-spacing:0.01em;";
            csOrder.textContent = "1: Face Close-up  |  2: Front  |  3: Side  |  4: Back";
            csBox.append(csOrder);

            const csModeSel = document.createElement("select");
            csModeSel.className = "jvx-ie-select";
            csModeSel.style.fontSize = "10px";
            for (const [mv, ml] of [
                ["4shot", "Mode: 4-Shot Stitch (High Likeness ★)"],
                ["1pass", "Mode: 1-Pass Prompt (Fast)"],
            ]) {
                const o = document.createElement("option");
                o.value = mv;
                o.textContent = ml;
                if (state.prompt.charSheetMode === mv) o.selected = true;
                csModeSel.append(o);
            }
            csModeSel.addEventListener("change", () => {
                state.prompt.charSheetMode = csModeSel.value;
                persistState();
                renderSidebar(false);
            });
            csBox.append(csModeSel);

            const csRow = document.createElement("div");
            csRow.style.cssText = "display:grid;grid-template-columns:1fr auto auto auto;gap:4px;align-items:center;";
            const csBgSel = document.createElement("select");
            csBgSel.className = "jvx-ie-select";
            csBgSel.style.fontSize = "10px";
            for (const [bv, bl] of [
                ["white", "BG: White"],
                ["light_gray", "BG: Gray"],
                ["neutral", "BG: Neutral"],
            ]) {
                const o = document.createElement("option");
                o.value = bv;
                o.textContent = bl;
                if ((state.prompt.charSheetBg || "white") === bv) o.selected = true;
                csBgSel.append(o);
            }
            csBgSel.addEventListener("change", () => {
                state.prompt.charSheetBg = csBgSel.value;
                persistState();
            });

            const mkCsSizeBtn = (lbl, tw, th) => {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "jvx-ie-btn";
                b.style.cssText = "padding:2px 5px;font-size:9.5px;font-variant-numeric:tabular-nums;";
                const m = getCanvasMultiple();
                const sw = snapDim(tw, m);
                const sh = snapDim(th, m);
                b.textContent = lbl;
                b.title = `Set canvas to ${sw}×${sh} (${lbl})`;
                b.addEventListener("click", (e) => {
                    e.stopPropagation();
                    pushUndo();
                    state.canvas.width = sw;
                    state.canvas.height = sh;
                    statusEl.textContent = `Canvas set to ${sw}×${sh} (${lbl})`;
                    persistState();
                    renderSidebar(false);
                    renderCanvas();
                });
                return b;
            };
            csRow.append(csBgSel, mkCsSizeBtn("8:3", 2048, 768), mkCsSizeBtn("2:1", 1536, 768), mkCsSizeBtn("16:9", 1536, 864));
            csBox.append(csRow);

            const mpRow = document.createElement("label");
            mpRow.className = "jvx-ie-row";
            mpRow.style.cssText = "cursor:pointer;font-size:9.5px;gap:5px;";
            const mpChk = document.createElement("input");
            mpChk.type = "checkbox";
            if (isCs4Shot) {
                mpChk.checked = state.prompt.charSheetMagicPrompt !== false;
                mpChk.addEventListener("change", () => {
                    state.prompt.charSheetMagicPrompt = mpChk.checked;
                    persistState();
                });
                const mpTxt = document.createElement("span");
                mpTxt.textContent = _bp.id === "ideogram_46"
                    ? "Use MagicPrompt for Likeness (Recommended)"
                    : "Use MagicPrompt for Likeness (Ideogram 4.6)";
                mpRow.title = "In 4-Shot mode, Python handles the 4-column layout directly so Ideogram MagicPrompt can read exact face/hair/outfit details from your reference image to preserve likeness";
                mpRow.append(mpChk, mpTxt);
            } else {
                mpChk.checked = state.prompt.charSheetDirectJson !== false;
                mpChk.addEventListener("change", () => {
                    state.prompt.charSheetDirectJson = mpChk.checked;
                    persistState();
                });
                const mpTxt = document.createElement("span");
                mpTxt.textContent = _bp.id === "ideogram_46"
                    ? "Direct JSON / Bypass MagicPrompt (Recommended)"
                    : "Direct JSON / Bypass MagicPrompt (Ideogram 4.6)";
                mpRow.title = "In 1-Pass mode, sends official Ideogram 4.6 instruction_caption JSON directly so column order and rear view facing stay locked";
                mpRow.append(mpChk, mpTxt);
            }
            csBox.append(mpRow);

            if (isCs4Shot) {
                const csNote = document.createElement("div");
                csNote.style.cssText = "font-size:9px;color:#94a3b8;line-height:1.3;";
                csNote.textContent = "Generates 4 portrait panels (Front → Face → Side → Back; ~2 MP on MiniMax H3, ~1 MP + MagicPrompt JSON guard on Ideogram 4.6), aligns height & floor baseline, equalizes studio BG, and exposes 5 tabs in Compare.";
                csBox.append(csNote);
            }

            const { w: curCsW, h: curCsH } = getCanvasDims();
            if (curCsW / Math.max(1, curCsH) < 1.50) {
                const warnEl = document.createElement("div");
                warnEl.style.cssText = "font-size:9.5px;color:#fbbf24;font-variant-numeric:tabular-nums;";
                warnEl.textContent = `⚠ Wide canvas recommended (8:3 / 2:1 / 16:9) — current ${curCsW}×${curCsH}`;
                csBox.append(warnEl);
            }
            pSec.append(csBox);
        }

        pSec.append(negLb, negTa);
        panePrompts.append(pSec);

        // BBox & Regional Options
        const bSec = document.createElement("div");
        bSec.className = "jvx-ie-sec";
        const bTitle = document.createElement("div");
        bTitle.className = "jvx-ie-sec-title";
        bTitle.textContent = "BBox & Regional Options";
        bSec.append(bTitle);

        const gOpts = document.createElement("div");
        gOpts.className = "jvx-ie-grid2";

        const fGuide = document.createElement("div");
        fGuide.className = "jvx-ie-field";
        const glb = document.createElement("label"); glb.textContent = "BBox Guide Mode";
        const gSel = document.createElement("select"); gSel.className = "jvx-ie-select";
        for (const [v, txt] of [["auto", `Auto (${_bp.guideMode === "coords" ? "Coords" : "Annotated"})`], ["annotated", "Annotated + Coords"], ["coords", "Coords Only"]]) {
            const o = document.createElement("option");
            o.value = v; o.textContent = txt;
            if (state.prompt.guideMode === v) o.selected = true;
            gSel.append(o);
        }
        gSel.addEventListener("change", () => { state.prompt.guideMode = gSel.value; persistState(); });
        fGuide.append(glb, gSel);

        const fFeath = document.createElement("div");
        fFeath.className = "jvx-ie-field";
        const flb = document.createElement("label"); flb.textContent = "Region Feather (px)";
        const fInp = document.createElement("input");
        fInp.type = "number"; fInp.className = "jvx-ie-input"; fInp.min = "0"; fInp.max = "64";
        fInp.value = String(state.prompt.maskFeather ?? 8);
        fInp.addEventListener("change", () => { state.prompt.maskFeather = Number(fInp.value) || 0; persistState(); });
        fFeath.append(flb, fInp);
        gOpts.append(fGuide, fFeath);
        bSec.append(gOpts);

        const regCondRow = document.createElement("label");
        regCondRow.className = "jvx-ie-row";
        regCondRow.style.cursor = "pointer";
        const regCondChk = document.createElement("input");
        regCondChk.type = "checkbox";
        regCondChk.checked = state.prompt.regionalConditioning !== false;
        regCondChk.addEventListener("change", () => {
            state.prompt.regionalConditioning = regCondChk.checked;
            persistState();
        });
        const regCondSpan = document.createElement("span");
        regCondSpan.textContent = "Regional Conditioning (ConditioningSetMask)";
        regCondRow.title = "Encode each BBox and AI-Blend Text region separately with masked conditioning";
        regCondRow.append(regCondChk, regCondSpan);
        bSec.append(regCondRow);

        const autoExpRow = document.createElement("label");
        autoExpRow.className = "jvx-ie-row";
        autoExpRow.style.cursor = "pointer";
        const autoExpChk = document.createElement("input");
        autoExpChk.type = "checkbox";
        autoExpChk.checked = state.prompt.autoExpandBBox !== false;
        autoExpChk.addEventListener("change", () => {
            state.prompt.autoExpandBBox = autoExpChk.checked;
            persistState();
        });
        const autoExpSpan = document.createElement("span");
        autoExpSpan.textContent = "Auto-Expand BBox Prompts (Remove / Replace)";
        autoExpRow.title = "Automatically expand short Remove/Replace commands into detailed background-reconstruction instructions";
        autoExpRow.append(autoExpChk, autoExpSpan);
        bSec.append(autoExpRow);

        const fPres = document.createElement("div");
        fPres.className = "jvx-ie-field";
        const plb = document.createElement("label");
        plb.textContent = "Pixel-Shift Lock";
        const pSel = document.createElement("select");
        pSel.className = "jvx-ie-select";
        const curPres = ["auto", "always", "off"].includes(state.prompt.preserveUnmasked)
            ? state.prompt.preserveUnmasked
            : "auto";
        state.prompt.preserveUnmasked = curPres;
        for (const [v, txt] of [
            ["auto", "Auto (Global Align + BBox Lock)"],
            ["always", "Always Lock Outside BBox"],
            ["off", "Off (No Alignment)"],
        ]) {
            const o = document.createElement("option");
            o.value = v; o.textContent = txt;
            if (curPres === v) o.selected = true;
            pSel.append(o);
        }
        pSel.title = "Auto: strictly locks outside BBoxes 100% bit-exact (matching Always Lock Outside BBox) on BBox-only edits in both Per-BBox Crop and Single-Pass, and runs global alignment on full-frame edits. Always: locks outside BBoxes even when Global Prompt is filled.";
        pSel.addEventListener("change", () => {
            state.prompt.preserveUnmasked = pSel.value;
            persistState();
        });
        fPres.append(plb, pSel);
        bSec.append(fPres);

        const fExec = document.createElement("div");
        fExec.className = "jvx-ie-field";
        const exLb = document.createElement("label");
        exLb.textContent = "BBox Execution Mode";
        const exSel = document.createElement("select");
        exSel.className = "jvx-ie-select";
        const curExec = ["auto", "single", "crop"].includes(state.prompt.bboxExecMode)
            ? state.prompt.bboxExecMode
            : "auto";
        state.prompt.bboxExecMode = curExec;
        const autoExecDesc = (_bp.id === "minimax_h3" || _bp.id === "qwen_edit_2511" || _bp.id === "ideogram_46" || _bp.id === "moss_image" || _bp.id === "krea2") ? "Per-BBox Crop" : "Single-Pass";
        for (const [v, txt] of [
            ["auto", `Auto (${autoExecDesc})`],
            ["single", "Single-Pass (1 Sample All BBoxes)"],
            ["crop", "Per-BBox Crop (Isolated High-Res)"],
        ]) {
            const o = document.createElement("option");
            o.value = v; o.textContent = txt;
            if (curExec === v) o.selected = true;
            exSel.append(o);
        }
        exSel.title = "Auto: FLUX 3 uses 1-pass native JSON BBox; Qwen 2.1 uses 1-pass for BBox-only and 2-stage for Global+BBox; MiniMax H3 uses isolated Per-BBox Crop. Single-Pass forces 1 sampling pass for all models.";
        exSel.addEventListener("change", () => {
            state.prompt.bboxExecMode = exSel.value;
            persistState();
        });
        fExec.append(exLb, exSel);
        bSec.append(fExec);

        const trRunRow = document.createElement("label");
        trRunRow.className = "jvx-ie-row";
        trRunRow.style.cursor = "pointer";
        const trRunChk = document.createElement("input");
        trRunChk.type = "checkbox";
        trRunChk.checked = Boolean(state.prompt.translateToEn);
        trRunChk.addEventListener("change", () => {
            state.prompt.translateToEn = trRunChk.checked;
            persistState();
        });
        const trRunSpan = document.createElement("span");
        trRunSpan.textContent = "Translate Prompts to English on Run / Draft";
        trRunRow.title = "Optional: translate non-English Global & BBox prompts to English during Run/Draft while keeping your original text in the editor";
        trRunRow.append(trRunChk, trRunSpan);
        bSec.append(trRunRow);

        const hint = document.createElement("div");
        hint.style.cssText = "font-size:10px;color:#64748b;line-height:1.35;";
        hint.textContent = "Tip: Use + Text for direct typography (AI Blend or Direct Overlay) and double-click any Text or BBox on canvas to edit inline.";
        bSec.append(hint);
        panePrompts.append(bSec);

        // Executed Prompt Display (replaces removed prompt output socket)
        const outSec = document.createElement("div");
        outSec.className = "jvx-ie-sec";
        const outTitle = document.createElement("div");
        outTitle.className = "jvx-ie-sec-title";
        const outTitleTxt = document.createElement("span");
        outTitleTxt.textContent = "Executed Prompt";
        const outMetaWrap = document.createElement("div");
        outMetaWrap.className = "jvx-ie-row";
        outMetaWrap.style.gap = "4px";
        const lastPromptStr = String(state.lastResult?.prompt || "");
        if (state.lastResult?.mode) {
            const mBadge = document.createElement("span");
            mBadge.style.cssText = "font-size:9px;font-weight:600;color:#94a3b8;text-transform:uppercase;";
            mBadge.textContent = state.lastResult.mode === "draft" ? "DRAFT" : "FULL";
            outMetaWrap.append(mBadge);
        }
        const btnCopyExec = document.createElement("button");
        btnCopyExec.type = "button";
        btnCopyExec.className = "jvx-ie-btn";
        btnCopyExec.style.cssText = "padding:1px 5px;font-size:9.5px;text-transform:none;";
        btnCopyExec.textContent = "📋 Copy";
        btnCopyExec.title = "Copy final executed prompt to clipboard";
        btnCopyExec.disabled = !lastPromptStr.trim();
        btnCopyExec.addEventListener("click", () => copyTextToClipboard(lastPromptStr, btnCopyExec));
        outMetaWrap.append(btnCopyExec);
        outTitle.append(outTitleTxt, outMetaWrap);

        const execTa = document.createElement("textarea");
        execTa.className = "jvx-ie-exec-prompt";
        execTa.readOnly = true;
        execTa.placeholder = "Final prompt sent to the active backend will appear here after Run or Draft...";
        execTa.value = lastPromptStr;
        outSec.append(outTitle, execTa);
        panePrompts.append(outSec);
    }

    function renderSamplerPane() {
        paneSampler.innerHTML = "";

        // Canvas & Output Size (Width × Height & Megapixels, auto-synced when BG layer is loaded)
        const cSec = document.createElement("div");
        cSec.className = "jvx-ie-sec";
        const curMp = getCanvasMegapixels();
        cSec.innerHTML = `<div class="jvx-ie-sec-title"><span>Canvas / Output Size</span><span data-mp-badge="1" style="font-weight:500;color:#64748b;text-transform:none;">${curMp.toFixed(2)} MP</span></div>`;

        const curMult = getCanvasMultiple();
        const gWH = document.createElement("div");
        gWH.style.cssText = "display:grid;grid-template-columns:1fr 1fr 64px;gap:5px;";
        const dimInputs = {};
        const mkDim = (lbl, key) => {
            const f = document.createElement("div"); f.className = "jvx-ie-field";
            const l = document.createElement("label"); l.textContent = lbl;
            const inp = document.createElement("input");
            inp.type = "number"; inp.className = "jvx-ie-input";
            inp.step = String(curMult); inp.min = "64"; inp.max = String(MAX_CANVAS_DIM);
            inp.value = String(snapDim(state.canvas[key] || 1024, curMult));
            inp.addEventListener("change", () => {
                pushUndo();
                const m = getCanvasMultiple();
                state.canvas[key] = snapDim(inp.value, m);
                inp.value = String(state.canvas[key]);
                persistState();
                renderSamplerPane();
                renderCanvas();
            });
            dimInputs[key] = inp;
            f.append(l, inp);
            return f;
        };
        const fMult = document.createElement("div"); fMult.className = "jvx-ie-field";
        const lMult = document.createElement("label"); lMult.textContent = "Multiple";
        const inpMult = document.createElement("input");
        inpMult.type = "number"; inpMult.className = "jvx-ie-input";
        inpMult.step = "1"; inpMult.min = "1"; inpMult.max = "256";
        inpMult.value = String(curMult);
        inpMult.title = "Snap canvas Width & Height to multiples of this value (default: 8)";
        inpMult.addEventListener("change", () => {
            pushUndo();
            const m = normalizeMultiple(inpMult.value);
            state.canvas.multiple = m;
            state.canvas.width = snapDim(state.canvas.width || 1024, m);
            state.canvas.height = snapDim(state.canvas.height || 1024, m);
            persistState();
            renderSidebar();
            renderCanvas();
        });
        fMult.append(lMult, inpMult);
        gWH.append(mkDim("Width", "width"), mkDim("Height", "height"), fMult);
        cSec.append(gWH);

        // Megapixels input + quick presets (preserves aspect ratio, snaps W/H to 16)
        const mpField = document.createElement("div");
        mpField.className = "jvx-ie-field";
        const mpLbl = document.createElement("label");
        mpLbl.textContent = "Megapixels (keeps aspect ratio)";
        const mpRow = document.createElement("div");
        mpRow.className = "jvx-ie-row";
        mpRow.style.gap = "4px";
        const mpInp = document.createElement("input");
        mpInp.type = "number";
        mpInp.className = "jvx-ie-input";
        mpInp.style.cssText = "width:64px;flex-shrink:0;";
        mpInp.step = "0.1";
        mpInp.min = "0.1";
        mpInp.max = "32";
        mpInp.value = curMp.toFixed(2);
        const mpPresetBtns = [];
        const commitMpInput = (syncInputValue = true) => {
            const rawVal = parseFloat(mpInp.value);
            if (!Number.isFinite(rawVal)) return;
            pushUndo();
            applyCanvasMegapixels(rawVal);
            persistState();
            const newMp = getCanvasMegapixels();
            if (dimInputs.width) dimInputs.width.value = String(state.canvas.width);
            if (dimInputs.height) dimInputs.height.value = String(state.canvas.height);
            const badge = cSec.querySelector('[data-mp-badge="1"]');
            if (badge) badge.textContent = `${newMp.toFixed(2)} MP`;
            const dBadge = paneSampler.querySelector('[data-draft-dim-badge="1"]');
            if (dBadge) {
                const ds = clamp(Number(state.draft.scale ?? 0.25), 0.25, 1.0);
                const cm = getCanvasMultiple();
                dBadge.textContent = `${snapDim(state.canvas.width * ds, cm)}×${snapDim(state.canvas.height * ds, cm)}`;
            }
            for (const [pv, pb] of mpPresetBtns) {
                pb.classList.toggle("active", Math.abs(newMp - pv) <= 0.05);
            }
            if (syncInputValue) {
                mpInp.value = newMp.toFixed(2);
            }
            renderCanvas();
        };
        mpInp.addEventListener("change", () => commitMpInput(true));
        mpInp.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                commitMpInput(true);
            }
        });
        mpRow.append(mpInp);
        const activeProf = getActiveBackendProfile();
        const activeMpPresets = Array.isArray(activeProf.mpPresets) ? activeProf.mpPresets : MP_PRESETS;
        for (const pv of activeMpPresets) {
            const b = document.createElement("button");
            b.className = "jvx-ie-btn" + (Math.abs(curMp - pv) <= 0.05 ? " active" : "");
            b.style.cssText = "flex:1;justify-content:center;padding:2px 3px;font-size:10px;";
            b.textContent = `${pv}MP`;
            b.title = `Scale canvas to ~${pv} Megapixels keeping aspect ratio`;
            b.addEventListener("click", () => {
                pushUndo();
                applyCanvasMegapixels(pv);
                persistState();
                renderSidebar();
                renderCanvas();
            });
            mpPresetBtns.push([pv, b]);
            mpRow.append(b);
        }
        mpField.append(mpLbl, mpRow);
        cSec.append(mpField);

        const preRow = document.createElement("div");
        preRow.style.cssText = "display:flex;flex-wrap:wrap;gap:3px;";
        for (const [lbl, rw, rh] of ASPECT_PRESETS) {
            const b = document.createElement("button");
            b.className = "jvx-ie-btn";
            b.style.padding = "2px 5px"; b.style.fontSize = "10px";
            b.textContent = lbl;
            b.title = `Set aspect ratio ${lbl} at current Megapixels (${curMp.toFixed(2)} MP)`;
            b.addEventListener("click", () => {
                pushUndo();
                applyCanvasMegapixels(getCanvasMegapixels(), rw / rh);
                persistState(); renderSidebar(); renderCanvas();
            });
            preRow.append(b);
        }
        if (state.bgLayer?.path && state.bgLayer.natW > 0 && state.bgLayer.natH > 0) {
            const bMatch = document.createElement("button");
            bMatch.className = "jvx-ie-btn";
            bMatch.style.padding = "2px 6px"; bMatch.style.fontSize = "10px";
            bMatch.textContent = `↺ BG (${snapDim(state.bgLayer.natW, curMult)}×${snapDim(state.bgLayer.natH, curMult)})`;
            bMatch.title = "Match canvas Width × Height to BG Layer image";
            bMatch.addEventListener("click", () => {
                pushUndo();
                syncCanvasToBg();
                persistState(); renderSidebar(); renderCanvas();
            });
            preRow.append(bMatch);
        }
        cSec.append(preRow);
        paneSampler.append(cSec);

        // Full Run Sampler Settings (Backend-aware)
        const sSec = document.createElement("div");
        sSec.className = "jvx-ie-sec";
        const sHead = document.createElement("div");
        sHead.className = "jvx-ie-sec-title";
        const sHeadTxt = document.createElement("span");
        sHeadTxt.textContent = `▶ Full Run (${activeProf.short})`;
        sHead.append(sHeadTxt);
        if (activeProf.id !== "canvas_only") {
            const bDef = document.createElement("button");
            bDef.type = "button";
            bDef.className = "jvx-ie-btn";
            bDef.style.cssText = "padding:1px 5px;font-size:9.5px;text-transform:none;";
            bDef.textContent = "↺ Defaults";
            bDef.title = `Reset ${activeProf.name} to recommended defaults (${activeProf.steps} steps, CFG ${activeProf.cfg}, multiple ${activeProf.multiple})`;
            bDef.addEventListener("click", () => applyBackendDefaults(activeProf, true));
            sHead.append(bDef);
        }
        sSec.append(sHead);

        const fmtNum = (val, dec = 0) => {
            const n = Number(val);
            if (!Number.isFinite(n)) return dec > 0 ? (0).toFixed(dec) : "0";
            return dec > 0 ? n.toFixed(dec) : String(Math.round(n));
        };

        const mkSNum = (obj, key, lbl, step, min, max, onExtra = null, decimals = 0) => {
            const f = document.createElement("div"); f.className = "jvx-ie-field";
            const l = document.createElement("label"); l.textContent = lbl;
            const inp = document.createElement("input");
            inp.type = "number"; inp.className = "jvx-ie-input";
            inp.step = String(step); inp.min = String(min); inp.max = String(max);
            inp.value = fmtNum(obj[key], decimals);
            const commit = (reformat = true) => {
                const raw = parseFloat(inp.value);
                if (!Number.isFinite(raw)) {
                    if (reformat) inp.value = fmtNum(obj[key], decimals);
                    return;
                }
                const clamped = clamp(raw, min, max);
                const nextVal = decimals > 0 ? Number(clamped.toFixed(decimals)) : Math.round(clamped);
                const changed = nextVal !== obj[key];
                obj[key] = nextVal;
                if (reformat) inp.value = fmtNum(obj[key], decimals);
                if (changed) {
                    persistState();
                    if (onExtra) onExtra();
                }
            };
            inp.addEventListener("input", () => commit(false));
            inp.addEventListener("change", () => commit(true));
            inp.addEventListener("blur", () => commit(true));
            f.append(l, inp);
            return f;
        };

        const mkSCombo = (obj, key, lbl, options) => {
            const f = document.createElement("div"); f.className = "jvx-ie-field";
            const l = document.createElement("label"); l.textContent = lbl;
            const sel = document.createElement("select"); sel.className = "jvx-ie-select";
            const list = options.includes(obj[key]) ? options : [obj[key], ...options];
            for (const v of list) {
                const o = document.createElement("option");
                o.value = v; o.textContent = v;
                if (obj[key] === v) o.selected = true;
                sel.append(o);
            }
            sel.addEventListener("change", () => {
                obj[key] = sel.value;
                if (obj === state.sampler && (key === "sampler" || key === "scheduler")) {
                    state.draft[key] = sel.value;
                }
                persistState();
            });
            f.append(l, sel);
            return f;
        };

        // ComfyUI Native-style Seed Control (number input + cycle mode icon button)
        const SEED_MODES = ["randomize", "fixed", "increment", "decrement"];
        const SEED_ICONS = {
            randomize: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 3 21 3 21 8"/><line x1="4" y1="20" x2="21" y2="3"/><polyline points="21 16 21 21 16 21"/><line x1="15" y1="15" x2="21" y2="21"/><line x1="4" y1="4" x2="9" y2="9"/></svg>`,
            fixed: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>`,
            increment: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>`,
            decrement: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><polyline points="19 12 12 19 5 12"/></svg>`,
        };
        const SEED_TITLES = {
            randomize: "Seed: Randomize after generate (click to switch)",
            fixed: "Seed: Fixed (click to switch)",
            increment: "Seed: Increment +1 after generate (click to switch)",
            decrement: "Seed: Decrement -1 after generate (click to switch)",
        };

        const seedField = document.createElement("div");
        seedField.className = "jvx-ie-field";
        seedField.style.gridColumn = "1 / -1";
        const seedLbl = document.createElement("label");
        seedLbl.textContent = "Seed";
        const seedBox = document.createElement("div");
        seedBox.className = "jvx-ie-seed-box";
        const seedInp = document.createElement("input");
        seedInp.type = "number";
        seedInp.className = "jvx-ie-input";
        seedInp.style.flex = "1 1 0%";
        seedInp.step = "1";
        seedInp.min = "0";
        seedInp.max = "999999999999";
        seedInp.value = String(Math.round(Number(state.sampler.seed || 0)));
        seedInp.addEventListener("change", () => {
            const v = clamp(Math.round(Number(seedInp.value) || 0), 0, 999999999999);
            state.sampler.seed = v;
            seedInp.value = String(v);
            persistState();
        });

        const seedModeBtn = document.createElement("button");
        seedModeBtn.type = "button";
        const syncSeedModeBtn = () => {
            const m = SEED_MODES.includes(state.sampler.seedMode) ? state.sampler.seedMode : "randomize";
            state.sampler.seedMode = m;
            seedModeBtn.className = `jvx-ie-seed-btn mode-${m}`;
            seedModeBtn.innerHTML = SEED_ICONS[m];
            seedModeBtn.title = SEED_TITLES[m];
        };
        syncSeedModeBtn();
        seedModeBtn.addEventListener("click", () => {
            const curIdx = SEED_MODES.indexOf(state.sampler.seedMode);
            const nextMode = SEED_MODES[(curIdx + 1) % SEED_MODES.length];
            state.sampler.seedMode = nextMode;
            syncSeedModeBtn();
            persistState();
        });

        seedBox.append(seedInp, seedModeBtn);
        seedField.append(seedLbl, seedBox);

        const sg = document.createElement("div");
        sg.className = "jvx-ie-grid2";
        sg.append(
            mkSNum(state.sampler, "steps", "Steps", 1, 1, 100, null, 0),
            mkSNum(state.sampler, "cfg", "CFG", 0.1, 0.5, 20, null, 2),
            mkSNum(state.sampler, "denoise", "Denoise", 0.05, 0.05, 1.0, null, 2),
            mkSCombo(state.sampler, "sampler", "Sampler", envInfo.samplers),
            mkSCombo(state.sampler, "scheduler", "Scheduler", envInfo.schedulers),
            (() => {
                const f = document.createElement("div"); f.className = "jvx-ie-field";
                const l = document.createElement("label"); l.textContent = "Sampling Preview";
                const sel = document.createElement("select"); sel.className = "jvx-ie-select";
                for (const [pv, pt] of [
                    ["auto", "Auto (Live)"],
                    ["latent_rgb", "Fast RGB (Live)"],
                    ["off", "Off"],
                ]) {
                    const o = document.createElement("option");
                    o.value = pv; o.textContent = pt;
                    if ((state.sampler.samplingPreview || "auto") === pv) o.selected = true;
                    sel.append(o);
                }
                sel.addEventListener("change", () => {
                    state.sampler.samplingPreview = sel.value;
                    if (sel.value === "off") setLivePreviewVisible(false);
                    persistState();
                });
                f.append(l, sel);
                return f;
            })(),
            seedField,
        );
        sSec.append(sg);
        paneSampler.append(sSec);

        // Draft Preview Settings
        const dSec = document.createElement("div");
        dSec.className = "jvx-ie-sec";
        const dScale = clamp(Number(state.draft.scale ?? 0.25), 0.25, 1.0);
        const dMult = Math.max(curMult, activeProf.multiple || 8, 16);
        const dMinSide = (activeProf.id === "minimax_h3" || activeProf.id === "qwen_edit_2511" || activeProf.id === "ideogram_46" || activeProf.id === "moss_image" || activeProf.id === "krea2") ? 256 : 64;
        const calcDraftBadgeDims = (cw0, ch0) => {
            const ar0 = cw0 / Math.max(1, ch0);
            let iw = cw0 * dScale;
            let ih = ch0 * dScale;
            if (Math.min(iw, ih) < dMinSide) {
                const sc = dMinSide / Math.max(1, Math.min(iw, ih));
                iw *= sc;
                ih *= sc;
            }
            const loMin = Math.max(dMult, Math.ceil(dMinSide / dMult) * dMult);
            const wLo = Math.max(loMin, Math.floor(iw / dMult) * dMult);
            const wHi = wLo + dMult;
            const hLo = Math.max(loMin, Math.floor(ih / dMult) * dMult);
            const hHi = hLo + dMult;
            let best = [snapDim(iw, dMult), snapDim(ih, dMult)];
            let bestCost = Infinity;
            for (const wc of [wLo, wHi]) {
                for (const hc of [hLo, hHi]) {
                    const arErr = Math.abs((wc / Math.max(1, hc)) - ar0) / Math.max(1e-4, ar0);
                    const szErr = (Math.abs(wc - iw) / Math.max(1, iw) + Math.abs(hc - ih) / Math.max(1, ih)) * 0.25;
                    if (arErr + szErr < bestCost) {
                        bestCost = arErr + szErr;
                        best = [wc, hc];
                    }
                }
            }
            return best;
        };
        const [dw, dh] = calcDraftBadgeDims(state.canvas.width, state.canvas.height);
        dSec.innerHTML = `<div class="jvx-ie-sec-title"><span>⚡ Draft Preview</span><span data-draft-dim-badge="1" style="font-weight:500;color:#64748b;text-transform:none;">${dw}×${dh}</span></div>`;
        const dg = document.createElement("div");
        dg.className = "jvx-ie-grid2";
        dg.append(
            mkSNum(state.draft, "scale", "Draft Scale", 0.05, 0.25, 1.0, () => renderSamplerPane(), 2),
            mkSNum(state.draft, "steps", "Draft Steps", 1, 1, 30, null, 0),
            mkSNum(state.draft, "cfg", "Draft CFG", 0.1, 0.5, 10, null, 2),
        );
        dSec.append(dg);

        const blkRow = document.createElement("label");
        blkRow.className = "jvx-ie-row";
        blkRow.style.cursor = "pointer";
        const blkChk = document.createElement("input");
        blkChk.type = "checkbox";
        blkChk.checked = state.draft.blockDownstream !== false;
        blkChk.addEventListener("change", () => {
            state.draft.blockDownstream = blkChk.checked;
            persistState();
        });
        const blkTxt = document.createElement("span");
        blkTxt.textContent = "Block downstream output on Draft";
        blkRow.title = "Prevent downstream Save/Preview nodes from running during Draft preview";
        blkRow.append(blkChk, blkTxt);
        dSec.append(blkRow);
        paneSampler.append(dSec);

        // Automatic Face Detailer (Post-Process)
        if (!state.faceDetailer || typeof state.faceDetailer !== "object") {
            state.faceDetailer = { mode: "auto", steps: 0, denoise: 0.45, maxFacePct: 18, maxFaces: 4, useBBoxRef: true };
        }
        if (state.faceDetailer.steps == null) state.faceDetailer.steps = 0;
        if (state.faceDetailer.denoise == null) state.faceDetailer.denoise = 0.45;
        const fd = state.faceDetailer;
        const fdSec = document.createElement("div");
        fdSec.className = "jvx-ie-sec";
        const detInfo = envInfo.face_detector || {};
        const detTag = detInfo.backend === "yolo" ? `YOLO` : `OpenCV`;
        const fdActive = fd.mode !== "off";
        fdSec.innerHTML = `<div class="jvx-ie-sec-title"><span>🙂 Face Detailer</span><span style="font-weight:600;color:${fdActive ? "#4ade80" : "#64748b"};text-transform:none;">${fd.mode.toUpperCase()} • ${detTag}</span></div>`;

        const fdModeField = document.createElement("div");
        fdModeField.className = "jvx-ie-field";
        const fdModeLb = document.createElement("label");
        fdModeLb.textContent = "Mode (Skipped on Draft & No-Face)";
        const fdModeSel = document.createElement("select");
        fdModeSel.className = "jvx-ie-select";
        for (const [mv, mtxt] of [
            ["auto", "Auto (Small Faces Only)"],
            ["off", "Off"],
        ]) {
            const o = document.createElement("option");
            o.value = mv;
            o.textContent = mtxt;
            if (fd.mode === mv) o.selected = true;
            fdModeSel.append(o);
        }
        fdModeSel.addEventListener("change", () => {
            fd.mode = fdModeSel.value;
            persistState();
            renderSamplerPane();
        });
        fdModeField.append(fdModeLb, fdModeSel);
        fdSec.append(fdModeField);

        if (fd.mode !== "off") {
            const fdAutoSteps = activeProf.id === "minimax_h3"
                ? 6
                : Math.max(1, Math.round(Number(state.sampler?.steps ?? activeProf.steps ?? 8) * 0.5));
            const isH3Fd = activeProf.id === "minimax_h3";
            const fdGrid = document.createElement("div");
            fdGrid.className = "jvx-ie-grid2";
            const fdDenoiseEl = mkSNum(fd, "denoise", "Denoise", 0.05, 0.10, 1.00, null, 2);
            fdDenoiseEl.title = "Masked img2img denoising strength (with latent noise_mask locking outside pixels). Lower values (0.20–0.40) strictly preserve original head angle and expression.";
            fdGrid.append(
                mkSNum(fd, "steps", `Steps (0=Auto:${fdAutoSteps})`, 1, 0, 60, null, 0),
                fdDenoiseEl,
                mkSNum(fd, "maxFacePct", "Trigger < (%)", 1, 5, 65, null, 0),
                mkSNum(fd, "maxFaces", "Max Faces", 1, 1, 8, null, 0),
            );
            fdSec.append(fdGrid);
            if (isH3Fd) {
                const h3FdNote = document.createElement("div");
                h3FdNote.style.cssText = "font-size:9px;color:#7dd3fc;line-height:1.3;margin-top:-2px;";
                h3FdNote.textContent = "ℹ Masked img2img (latent noise_mask + 1280px crop): lower Denoise locks head angle; BBox edits stay clipped inside BBox.";
                fdSec.append(h3FdNote);
            }

            const refRow = document.createElement("label");
            refRow.className = "jvx-ie-row";
            refRow.style.cursor = "pointer";
            const refChk = document.createElement("input");
            refChk.type = "checkbox";
            refChk.checked = fd.useBBoxRef !== false;
            refChk.addEventListener("change", () => {
                fd.useBBoxRef = refChk.checked;
                persistState();
            });
            const refTxt = document.createElement("span");
            refTxt.textContent = "Link BBox Ref Image for Face Identity";
            refRow.title = "When a detected face is inside a BBox with a reference image, pass that reference image to preserve facial identity";
            refRow.append(refChk, refTxt);
            fdSec.append(refRow);
        }
        paneSampler.append(fdSec);
    }

    function renderColorPane() {
        paneColor.innerHTML = "";
        if (!state.outputColor || typeof state.outputColor !== "object") {
            state.outputColor = { enabled: true, ...DEFAULT_COLOR_GRADE };
        }
        const oc = state.outputColor;

        const topSec = document.createElement("div");
        topSec.className = "jvx-ie-sec";
        const isAct = isColorGradeActive(oc);
        const head = document.createElement("div");
        head.className = "jvx-ie-sec-title";
        head.innerHTML = `<span>🎨 Output Finishing Grade</span><span style="font-weight:600;color:${isAct ? "#4ade80" : "#64748b"};text-transform:none;">${isAct ? "ACTIVE" : "NEUTRAL"}</span>`;
        topSec.append(head);

        const enRow = document.createElement("label");
        enRow.className = "jvx-ie-row";
        enRow.style.cursor = "pointer";
        const enChk = document.createElement("input");
        enChk.type = "checkbox";
        enChk.checked = oc.enabled !== false;
        enChk.addEventListener("change", () => {
            oc.enabled = enChk.checked;
            persistState();
            updateCompareGradeOverlay();
            renderColorPane();
        });
        const enTxt = document.createElement("span");
        enTxt.textContent = "Enable Finishing Grade on Run / Draft";
        enRow.append(enChk, enTxt);
        topSec.append(enRow);

        const note = document.createElement("div");
        note.style.cssText = "font-size:9.5px;color:#94a3b8;line-height:1.35;";
        if (state.lastResult?.appliedOutputColor) {
            note.textContent = "Note: Current After image already has output grade baked in. Re-run to apply new grade, or adjust on a clean result for instant Compare preview.";
        } else {
            note.textContent = "Adjust sliders below for instant real-time preview on Compare (After) with zero re-generation. Also applied automatically on Run / Draft.";
        }
        topSec.append(note);

        const pGrid = document.createElement("div");
        pGrid.style.cssText = "display:grid;grid-template-columns:repeat(3,1fr);gap:3px;";
        for (const [pName, pVals] of OUTPUT_COLOR_PRESETS) {
            const pb = document.createElement("button");
            pb.type = "button";
            pb.className = "jvx-ie-btn";
            pb.style.cssText = "justify-content:center;padding:3px 2px;font-size:10px;";
            pb.textContent = pName;
            pb.addEventListener("click", () => {
                Object.assign(oc, pVals, { enabled: true });
                persistState();
                updateCompareGradeOverlay();
                renderColorPane();
                if (viewMode === "edit") scheduleRenderCanvas();
            });
            pGrid.append(pb);
        }
        topSec.append(pGrid);

        if (state.lastResult && getActiveCompareAfterFilename() && isAct && !state.lastResult.appliedOutputColor) {
            const bBake = document.createElement("button");
            bBake.type = "button";
            bBake.className = "jvx-ie-btn active";
            bBake.style.cssText = "justify-content:center;";
            bBake.textContent = "✨ Bake Grade to After Preview";
            bBake.title = "Save graded After image immediately without re-running diffusion";
            bBake.addEventListener("click", async () => {
                const fname = getActiveCompareAfterFilename();
                if (!fname) return;
                bBake.disabled = true;
                try {
                    const resp = await fetchComfyApi("/jvx_image_editor/apply_color", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ filename: fname, color: oc }),
                    });
                    const data = await resp.json();
                    if (!data.ok) throw new Error(data.error || "Grade failed");
                    if (Array.isArray(state.lastResult.shots) && state.lastResult.shots.length > 0) {
                        const sIdx = clamp(activeCompareShotIdx, 0, state.lastResult.shots.length - 1);
                        state.lastResult.shots[sIdx].after = data.filename;
                    }
                    state.lastResult.after = data.filename;
                    state.lastResult.appliedOutputColor = true;
                    persistState();
                    refreshCompareImages();
                    renderColorPane();
                    statusEl.textContent = "✓ Baked color grade into After preview";
                } catch (err) {
                    statusEl.textContent = `Grade error: ${err.message}`;
                } finally {
                    bBake.disabled = false;
                }
            });
            topSec.append(bBake);
        }

        paneColor.append(topSec);

        paneColor.append(buildColorControlsBlock(oc, {
            title: "Tone, Color & Finish",
            includeFinish: true,
            collapsible: false,
            onLive: () => {
                if (viewMode === "compare") {
                    updateCompareGradeOverlay();
                    updateCompareVisuals();
                }
            },
            onCommit: () => {
                persistState();
                renderColorPane();
            },
        }));
    }


    function renderAnglePane() {
        paneAngle.innerHTML = "";
        if (!state.multiAngle || typeof state.multiAngle !== "object") {
            state.multiAngle = defaultState().multiAngle;
        }
        const ma = state.multiAngle;
        const prof = getActiveBackendProfile();
        const maxAz = Number(prof.maxAzimuth || 45);
        ma.azimuth = clamp(Math.round(Number(ma.azimuth || 0)), -maxAz, maxAz);
        ma.elevation = clamp(Math.round(Number(ma.elevation || 0)), -60, 90);
        ma.distance = Number(clamp(Number(ma.distance ?? 1.0), 0.35, 2.50).toFixed(2));
        ma.grayMarginPct = clamp(Math.round(Number(ma.grayMarginPct ?? 25)), 15, 50);
        const isEffAct = isAngleEffectivelyActive();

        // 1) Header + BETA Badge + MiniMax-H3-Image Recommendation Banner
        const topSec = document.createElement("div");
        topSec.className = "jvx-ie-sec";
        const head = document.createElement("div");
        head.className = "jvx-ie-sec-title";
        head.innerHTML = `
            <span style="display:inline-flex;align-items:center;gap:5px;">
                <span>🎥 Camera Angle</span>
                <span class="jvx-ie-beta-pill">BETA</span>
            </span>
            <span style="font-weight:700;color:${isEffAct ? "#4ade80" : "#64748b"};text-transform:none;">${isEffAct ? "ACTIVE" : "OFF"}</span>
        `;
        topSec.append(head);

        const recBanner = document.createElement("div");
        recBanner.className = "jvx-ie-h3-rec-banner";
        recBanner.innerHTML = `
            <div class="jvx-ie-h3-rec-head">
                <span class="jvx-ie-beta-pill">BETA</span>
                <span>MiniMax-H3 / Ideogram 4.6 / Qwen 2511 Recommended</span>
            </div>
        `;
        topSec.append(recBanner);

        const enRow = document.createElement("label");
        enRow.className = "jvx-ie-row";
        enRow.style.cursor = "pointer";
        const enChk = document.createElement("input");
        enChk.type = "checkbox";
        enChk.checked = Boolean(ma.enabled);
        enChk.addEventListener("change", () => {
            ma.enabled = enChk.checked;
            persistState();
            syncToolbar();
            renderAnglePane();
            renderAnglePreview();
        });
        const enTxt = document.createElement("span");
        enTxt.textContent = "Enable Camera Angle on Run / Draft";
        enRow.title = "Automatically turns OFF when switching to another tab (keeps saved angles)";
        enRow.append(enChk, enTxt);
        topSec.append(enRow);

        const vpRow = document.createElement("div");
        vpRow.className = "jvx-ie-row";
        vpRow.style.gap = "4px";
        const bOpen3D = document.createElement("button");
        bOpen3D.type = "button";
        bOpen3D.className = "jvx-ie-btn" + (viewMode === "angle" ? " active" : "");
        bOpen3D.style.cssText = "flex:1;justify-content:center;";
        bOpen3D.textContent = viewMode === "angle" ? "✓ 3D Viewer Open" : "🎥 Open 3D Viewer";
        bOpen3D.addEventListener("click", () => {
            viewMode = viewMode === "angle" ? "edit" : "angle";
            syncToolbar();
            renderAnglePane();
            renderCanvas();
            renderAnglePreview();
        });
        const bRst = document.createElement("button");
        bRst.type = "button";
        bRst.className = "jvx-ie-btn";
        bRst.style.cssText = "justify-content:center;padding:3px 8px;";
        bRst.textContent = "↺ Reset";
        bRst.title = "Reset Azimuth/Elevation/Zoom to 0° and turn Camera Angle OFF";
        bRst.addEventListener("click", () => resetAngleCamera());
        vpRow.append(bOpen3D, bRst);
        topSec.append(vpRow);
        paneAngle.append(topSec);

        // 2) Quick Presets & Viewpoint Sliders (Azimuth backend-aware, Elevation unrestricted -60..+90)
        const cSec = document.createElement("div");
        cSec.className = "jvx-ie-sec";
        const cHead = document.createElement("div");
        cHead.className = "jvx-ie-sec-title";
        cHead.innerHTML = `<span>Camera Viewpoint (${prof.short})</span><span style="font-weight:500;color:#94a3b8;text-transform:none;">Az ±${maxAz}° / El Full</span>`;
        cSec.append(cHead);

        const quickPresets = maxAz >= 180
            ? [
                ["Front 0°", 0, 0],
                ["L 45°", -45, 0],
                ["R 45°", 45, 0],
                ["Back 180°", 180, 0],
                ["L 90°", -90, 0],
                ["R 90°", 90, 0],
                ["Low -35°", null, -35],
                ["Top 80°", null, 80],
            ]
            : [
                ["Front 0°", 0, 0],
                ["L 15°", -15, 0],
                ["R 15°", 15, 0],
                ["Low -35°", null, -35],
                ["L 45°", -45, 0],
                ["R 45°", 45, 0],
                ["High 45°", null, 45],
                ["Top 80°", null, 80],
            ];

        const pGrid = document.createElement("div");
        pGrid.style.cssText = "display:grid;grid-template-columns:repeat(4,1fr);gap:3px;";
        for (const [lbl, pAz, pEl] of quickPresets) {
            const pb = document.createElement("button");
            pb.type = "button";
            const isAct = pAz !== null
                ? (Math.abs(ma.azimuth - pAz) <= 1 && Math.abs(ma.elevation - pEl) <= 3)
                : (Math.abs(ma.elevation - pEl) <= 2);
            pb.className = "jvx-ie-btn" + (isAct ? " active" : "");
            pb.style.cssText = "justify-content:center;padding:3px 2px;font-size:10px;";
            pb.textContent = lbl;
            pb.addEventListener("click", () => {
                if (pAz !== null) ma.azimuth = pAz;
                if (pEl !== null) ma.elevation = pEl;
                ma.enabled = !(ma.azimuth === 0 && ma.elevation === 0 && Math.abs(ma.distance - 1.0) < 0.04 && !ma.multiShot);
                persistState();
                syncToolbar();
                renderAnglePane();
                renderAnglePreview();
            });
            pGrid.append(pb);
        }
        cSec.append(pGrid);

        const mkAngleSlider = (key, label, min, max, step, curVal, defVal, fmt, onVal) => {
            const f = document.createElement("div");
            f.className = "jvx-ie-field";
            const lb = document.createElement("label");
            lb.style.cssText = "display:flex;justify-content:space-between;";
            const nm = document.createElement("span");
            nm.textContent = label;
            const vs = document.createElement("span");
            vs.dataset.angleVal = key;
            vs.style.color = "#cbd5e1";
            vs.textContent = fmt(curVal);
            lb.append(nm, vs);

            const rng = document.createElement("input");
            rng.type = "range";
            rng.dataset.angleKey = key;
            rng.min = String(min);
            rng.max = String(max);
            rng.step = String(step);
            rng.value = String(curVal);
            rng.title = "Double-click to reset";
            rng.addEventListener("dblclick", () => {
                onVal(defVal);
                rng.value = String(defVal);
                vs.textContent = fmt(defVal);
                if (ma.azimuth === 0 && ma.elevation === 0 && Math.abs(ma.distance - 1.0) < 0.04 && !ma.multiShot) {
                    ma.enabled = false;
                }
                persistState();
                syncToolbar();
                renderAnglePane();
                renderAnglePreview();
            });
            rng.addEventListener("input", () => {
                const nv = Number(rng.value);
                ma.enabled = true;
                onVal(nv);
                vs.textContent = fmt(nv);
                if (key === "az") {
                    const gmSpan = cSec.querySelector('span[data-angle-val="gm"]');
                    if (gmSpan) gmSpan.textContent = formatGrayMarginReadout(ma.grayMarginPct, ma.azimuth, prof);
                }
                syncToolbar();
                renderAnglePreview();
            });
            rng.addEventListener("change", () => {
                persistState();
                syncToolbar();
                renderAnglePane();
            });
            f.append(lb, rng);
            return f;
        };

        cSec.append(
            mkAngleSlider(
                "az",
                `Azimuth (Left / Right ±${maxAz}°)`,
                -maxAz,
                maxAz,
                1,
                ma.azimuth,
                0,
                (v) => formatAzimuthReadout(v, prof),
                (v) => { ma.azimuth = Math.round(v); },
            ),
            mkAngleSlider(
                "el",
                "Elevation (Low -60° .. Top +90°)",
                -60,
                90,
                1,
                ma.elevation,
                0,
                (v) => `${Math.round(v) > 0 ? "+" : ""}${Math.round(v)}°`,
                (v) => { ma.elevation = Math.round(v); },
            ),
            mkAngleSlider(
                "dist",
                "Distance (Zoom)",
                0.35,
                2.50,
                0.05,
                ma.distance,
                1.00,
                (v) => `${Math.round((1.0 / v) * 100)}% (${Number(v).toFixed(2)}x)`,
                (v) => { ma.distance = Number(v.toFixed(2)); },
            ),
        );

        // Outpaint Gray Margin Slider (15%..50%, default 25% = 1/4 width per pass; Qwen 2.1 / FLUX 3)
        const gmField = document.createElement("div");
        gmField.className = "jvx-ie-field";
        if (prof.angleMode === "native_360") {
            gmField.style.opacity = "0.55";
        }
        const gmLb = document.createElement("label");
        gmLb.style.cssText = "display:flex;justify-content:space-between;";
        const gmName = document.createElement("span");
        gmName.textContent = "Outpaint Gray Margin (Max 50%)";
        const gmValSpan = document.createElement("span");
        gmValSpan.dataset.angleVal = "gm";
        gmValSpan.style.color = "#cbd5e1";
        gmValSpan.textContent = formatGrayMarginReadout(ma.grayMarginPct, ma.azimuth, prof);
        gmLb.append(gmName, gmValSpan);

        const gmRng = document.createElement("input");
        gmRng.type = "range";
        gmRng.dataset.angleKey = "gm";
        gmRng.min = "15";
        gmRng.max = "50";
        gmRng.step = "1";
        gmRng.value = String(ma.grayMarginPct);
        gmRng.title = "Max #808080 gray outpaint margin per relay pass on Qwen 2.1 / FLUX 3 (Default: 25% = 1 pass up to ±22.5° / 2 passes × 25% at ±45°, Max: 50% = 1 pass × 50% at ±45° (2x scaling)). Double-click to reset to 25%.";
        const refreshGmReadouts = () => {
            gmValSpan.textContent = formatGrayMarginReadout(ma.grayMarginPct, ma.azimuth, prof);
            const azSpan = cSec.querySelector('span[data-angle-val="az"]');
            if (azSpan) azSpan.textContent = formatAzimuthReadout(ma.azimuth, prof);
        };
        gmRng.addEventListener("dblclick", () => {
            ma.grayMarginPct = 25;
            gmRng.value = "25";
            refreshGmReadouts();
            persistState();
        });
        gmRng.addEventListener("input", () => {
            ma.grayMarginPct = clamp(Math.round(Number(gmRng.value)), 15, 50);
            refreshGmReadouts();
        });
        gmRng.addEventListener("change", () => {
            persistState();
            renderAnglePane();
        });
        gmField.append(gmLb, gmRng);
        cSec.append(gmField);

        const vlKpRow = document.createElement("label");
        vlKpRow.className = "jvx-ie-row";
        vlKpRow.style.cursor = "pointer";
        vlKpRow.addEventListener("pointerdown", (e) => e.stopPropagation());
        const vlKpChk = document.createElement("input");
        vlKpChk.type = "checkbox";
        vlKpChk.checked = ma.vlKeypointHint !== false;
        vlKpChk.addEventListener("change", () => {
            ma.vlKeypointHint = vlKpChk.checked;
            persistState();
        });
        const vlKpTxt = document.createElement("span");
        vlKpTxt.textContent = "VL Keypoint Hint (Auto Landmark Framing)";
        vlKpRow.title = "Uses the connected VLM CLIP (or optional vl_clip) to classify the scene (object/street/building/crowd), identify the dominant landmark, and infer its new framing at the target angle (cached per image & angle; on Qwen 2.1 / FLUX 3 applies to vertical pitch & zoom while horizontal stays Pan-Outpaint).";
        const vlClipLinked = isVlClipConnected(node);
        vlKpRow.append(vlKpChk, vlKpTxt);
        if (vlClipLinked) {
            const vlBadge = document.createElement("span");
            vlBadge.style.cssText = "margin-left:auto;font-size:9px;font-weight:700;color:#4ade80;";
            vlBadge.textContent = "● vl_clip";
            vlKpRow.append(vlBadge);
        }
        cSec.append(vlKpRow);
        if (ma.vlKeypointHint !== false && prof.id === "minimax_h3" && !vlClipLinked) {
            const vlWarn = document.createElement("div");
            vlWarn.style.cssText = "font-size:9px;color:#fbbf24;line-height:1.3;margin-top:-2px;";
            vlWarn.textContent = "ℹ MiniMax-H3 CLIP is text-only — connect vl_clip (Qwen-VL / Qwen3-VL / Qwen3.5) on Editor or H3 Backend.";
            cSec.append(vlWarn);
        }

        const hintField = document.createElement("div");
        hintField.className = "jvx-ie-field";
        const hintLb = document.createElement("label");
        hintLb.textContent = "Background Environment Hint (Optional)";
        const hintTa = document.createElement("textarea");
        hintTa.className = "jvx-ie-textarea";
        hintTa.style.minHeight = "42px";
        hintTa.placeholder = "Walls, floor, lighting only (avoid furniture/object names so objects aren't duplicated)...";
        hintTa.value = ma.backgroundHint || "";
        hintTa.addEventListener("input", () => {
            ma.backgroundHint = hintTa.value;
            persistState();
        });
        hintField.append(hintLb, hintTa);
        cSec.append(hintField);
        paneAngle.append(cSec);

        // 3) Multi-Shot Batch Queue
        const msSec = document.createElement("div");
        msSec.className = "jvx-ie-sec";
        const shotsArr = Array.isArray(ma.shots) ? ma.shots : (ma.shots = []);
        const msHead = document.createElement("div");
        msHead.className = "jvx-ie-sec-title";
        msHead.innerHTML = `<span>🎞 Multi-Shot Batch</span><span style="font-weight:600;color:${ma.multiShot && shotsArr.length ? "#38bdf8" : "#64748b"};text-transform:none;">${shotsArr.length} shot${shotsArr.length === 1 ? "" : "s"}</span>`;
        msSec.append(msHead);

        const msRow = document.createElement("label");
        msRow.className = "jvx-ie-row";
        msRow.style.cursor = "pointer";
        const msChk = document.createElement("input");
        msChk.type = "checkbox";
        msChk.checked = Boolean(ma.multiShot);
        msChk.addEventListener("change", () => {
            ma.multiShot = msChk.checked;
            if (ma.multiShot && shotsArr.length > 0) ma.enabled = true;
            persistState();
            syncToolbar();
            renderAnglePane();
        });
        const msSpan = document.createElement("span");
        msSpan.textContent = "Enable Multi-Shot Batch Output";
        msRow.append(msChk, msSpan);
        msSec.append(msRow);

        const msBtns = document.createElement("div");
        msBtns.className = "jvx-ie-row";
        msBtns.style.gap = "4px";
        const bAddShot = document.createElement("button");
        bAddShot.type = "button";
        bAddShot.className = "jvx-ie-btn active";
        bAddShot.style.cssText = "flex:1;justify-content:center;font-size:10px;";
        bAddShot.textContent = "+ Add Current Angle";
        bAddShot.addEventListener("click", () => {
            const zPct = Math.round((1.0 / ma.distance) * 100);
            shotsArr.push({
                id: uid("shot"),
                label: `Az ${ma.azimuth >= 0 ? "+" : ""}${ma.azimuth}° / El ${ma.elevation >= 0 ? "+" : ""}${ma.elevation}°${zPct !== 100 ? ` / ${zPct}%` : ""}`,
                azimuth: ma.azimuth,
                elevation: ma.elevation,
                distance: ma.distance,
                hint: "",
            });
            ma.multiShot = true;
            ma.enabled = true;
            persistState();
            syncToolbar();
            renderAnglePane();
        });
        const bClrShots = document.createElement("button");
        bClrShots.type = "button";
        bClrShots.className = "jvx-ie-btn danger";
        bClrShots.style.cssText = "padding:3px 7px;font-size:10px;";
        bClrShots.textContent = "Clear";
        bClrShots.disabled = shotsArr.length === 0;
        bClrShots.addEventListener("click", () => {
            ma.shots = [];
            ma.multiShot = false;
            persistState();
            syncToolbar();
            renderAnglePane();
        });
        msBtns.append(bAddShot, bClrShots);
        msSec.append(msBtns);

        const shotSets = maxAz >= 180
            ? [
                ["4-Way", [["Front 0°", 0, 0, 1.0], ["Right +90°", 90, 0, 1.0], ["Back 180°", 180, 0, 1.0], ["Left -90°", -90, 0, 1.0]]],
                ["3/4 Trio", [["Left -45°", -45, 0, 1.0], ["Front 0°", 0, 0, 1.0], ["Right +45°", 45, 0, 1.0]]],
                ["Pitch 3", [["Low -35°", 0, -35, 1.0], ["Eye 0°", 0, 0, 1.0], ["Top +75°", 0, 75, 1.0]]],
            ]
            : [
                ["3/4 Trio", [["Left -45°", -45, 0, 1.0], ["Front 0°", 0, 0, 1.0], ["Right +45°", 45, 0, 1.0]]],
                ["Pan 5", [["L -45°", -45, 0, 1.0], ["L -22°", -22, 0, 1.0], ["Front 0°", 0, 0, 1.0], ["R +22°", 22, 0, 1.0], ["R +45°", 45, 0, 1.0]]],
                ["Pitch 3", [["Low -35°", 0, -35, 1.0], ["Eye 0°", 0, 0, 1.0], ["Top +75°", 0, 75, 1.0]]],
            ];
        const msPresets = document.createElement("div");
        msPresets.style.cssText = "display:grid;grid-template-columns:repeat(3,1fr);gap:3px;";
        for (const [setLbl, entries] of shotSets) {
            const sb = document.createElement("button");
            sb.type = "button";
            sb.className = "jvx-ie-btn";
            sb.style.cssText = "justify-content:center;padding:2px 3px;font-size:9.5px;";
            sb.textContent = setLbl;
            sb.addEventListener("click", () => {
                ma.shots = entries.map(([l, a, e, d]) => ({
                    id: uid("shot"),
                    label: l,
                    azimuth: a,
                    elevation: e,
                    distance: d,
                    hint: "",
                }));
                ma.multiShot = true;
                ma.enabled = true;
                persistState();
                syncToolbar();
                renderAnglePane();
            });
            msPresets.append(sb);
        }
        msSec.append(msPresets);

        if (shotsArr.length > 0) {
            const sList = document.createElement("div");
            sList.className = "jvx-ie-shot-list";
            shotsArr.forEach((sh, idx) => {
                const row = document.createElement("div");
                const isCur = Math.abs(ma.azimuth - sh.azimuth) <= 1 && Math.abs(ma.elevation - sh.elevation) <= 1;
                row.className = "jvx-ie-shot-item" + (isCur ? " active" : "");
                const lbl = document.createElement("span");
                lbl.style.cssText = "flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
                const effAz = clamp(sh.azimuth, -maxAz, maxAz);
                const clampNote = effAz !== sh.azimuth ? ` (→${effAz}°)` : "";
                lbl.textContent = `#${idx + 1} ${sh.label || `Az ${sh.azimuth}° / El ${sh.elevation}°`}${clampNote}`;
                row.addEventListener("click", () => {
                    ma.azimuth = clamp(sh.azimuth, -maxAz, maxAz);
                    ma.elevation = clamp(sh.elevation, -60, 90);
                    ma.distance = sh.distance;
                    persistState();
                    renderAnglePane();
                    renderAnglePreview();
                });
                const del = document.createElement("button");
                del.type = "button";
                del.className = "jvx-ie-icon-btn";
                del.textContent = "×";
                del.addEventListener("click", (e) => {
                    e.stopPropagation();
                    shotsArr.splice(idx, 1);
                    if (shotsArr.length === 0) ma.multiShot = false;
                    persistState();
                    syncToolbar();
                    renderAnglePane();
                });
                row.append(lbl, del);
                sList.append(row);
            });
            msSec.append(sList);
        }
        paneAngle.append(msSec);
    }

    function renderSidebar(forceAll = false) {
        if (forceAll) {
            renderLayersPane();
            renderPromptsPane();
            renderAnglePane();
            renderColorPane();
            renderSamplerPane();
            return;
        }
        if (activeTab === "layers") renderLayersPane();
        else if (activeTab === "prompts") renderPromptsPane();
        else if (activeTab === "angle") renderAnglePane();
        else if (activeTab === "color") renderColorPane();
        else if (activeTab === "sampler") renderSamplerPane();
    }

    // -----------------------------------------------------------------------
    // Queue Execution: Draft Preview & Full Run
    // -----------------------------------------------------------------------
    async function triggerRun(mode) {
        try {
            btnDraft.disabled = true;
            btnRun.disabled = true;
            execState.active = true;
            execState.stageIdx = 0;
            execState.stageTotal = 1;
            execState.stageLabel = mode === "draft" ? "⚡ Draft" : "▶ Full";
            setProgressUI("indeterminate", 0, mode === "draft" ? "⚡ Running Draft Preview..." : "▶ Running Full Generation...");
            syncBackendBadge(true);
            await flushAllPaintLayers();
            state.runMode = mode;
            state.runNonce = (Number(state.runNonce) || 0) + 1;
            persistStateImmediate();
            if (app?.queuePrompt) {
                await app.queuePrompt(0, 1);
            } else {
                statusEl.textContent = "app.queuePrompt unavailable";
            }
        } catch (err) {
            execState.active = false;
            setProgressUI("error", 0, `Queue error: ${err.message}`);
        } finally {
            setTimeout(() => {
                btnDraft.disabled = false;
                btnRun.disabled = false;
            }, 400);
        }
    }

    btnDraft.addEventListener("click", () => triggerRun("draft"));
    btnRun.addEventListener("click", () => triggerRun("full"));

    // -----------------------------------------------------------------------
    // DOM Widget Registration (Nodes 2.0 & 1.0 Safe)
    // -----------------------------------------------------------------------
    const domWidget = node.addDOMWidget("jvx_image_editor_ui", "JVX_IMAGE_EDITOR_UI", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => MIN_DOM_H,
    });

    // Constant min size (never read node.size[1]!)
    domWidget.computeSize = () => [MIN_DOM_W, MIN_DOM_H];
    domWidget.computeLayoutSize = () => ({
        minWidth: MIN_DOM_W,
        minHeight: MIN_DOM_H,
        maxHeight: undefined,
    });

    const origDraw = domWidget.draw;
    if (typeof origDraw === "function") {
        domWidget.draw = function (ctx, targetNode, widgetWidth, y, widgetHeight) {
            if (isVueNodesMode()) {
                root.style.height = "100%";
                return origDraw.apply(this, arguments);
            }
            const nodeH = isSizePair(targetNode?.size) ? Number(targetNode.size[1]) || 0 : 0;
            const yNum = Number.isFinite(Number(y)) ? Number(y) : 0;
            const availH = nodeH > 0
                ? Math.max(MIN_DOM_H, Math.round(nodeH - Math.max(0, yNum) - 10))
                : Math.max(MIN_DOM_H, Math.round(Number(widgetHeight) || MIN_DOM_H));
            this.computedHeight = availH;
            return origDraw.call(this, ctx, targetNode, widgetWidth, yNum, availH);
        };
    }

    let _lastStageW = 0;
    let _lastStageH = 0;
    const ro = new ResizeObserver(() => {
        if (!isLiveGraphNode(node)) return;
        const sw = Math.round(stageWrap.clientWidth || 0);
        const sh = Math.round(stageWrap.clientHeight || 0);
        if (sw === _lastStageW && sh === _lastStageH) return;
        _lastStageW = sw;
        _lastStageH = sh;
        scheduleRenderCanvas();
        if (viewMode === "angle") renderAnglePreview();
        if (viewMode === "compare") {
            layoutCompareBox();
            updateCompareVisuals();
        }
    });
    ro.observe(stageWrap);

    // Initial node size
    if (isSizePair(state.uiSize)) {
        node.size = [
            Math.round(clamp(Number(state.uiSize[0]) || DEFAULT_W, MIN_W, MAX_W)),
            Math.round(clamp(Number(state.uiSize[1]) || DEFAULT_H, MIN_H, MAX_H)),
        ];
    } else {
        node.size = [DEFAULT_W, DEFAULT_H];
    }



    // Fetch backend environment info (samplers / schedulers / rawpy)
    fetchComfyApi("/jvx_image_editor/env_info")
        .then((r) => r.json())
        .then((info) => {
            if (info && Array.isArray(info.samplers)) {
                envInfo = { ...envInfo, ...info };
                renderSamplerPane();
            }
        })
        .catch(() => {});

    // Lifecycle Hooks
    const origOnAdded = node.onAdded;
    node.onAdded = function (...args) {
        const r = origOnAdded?.apply(this, args);
        ensureRegistered();
        syncBackendBadge(true);
        renderSidebar();
        requestAnimationFrame(() => renderCanvas());
        return r;
    };

    const origOnConnChange = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const r = origOnConnChange?.apply(this, args);
        updateIoBtnLabel();
        if (isLiveGraphNode(this)) {
            syncBackendBadge(true);
            renderSidebar(true);
            if (viewMode === "angle") renderAnglePreview();
            requestAnimationFrame(() => {
                if (isLiveGraphNode(this)) {
                    syncBackendBadge(true);
                }
            });
        }
        return r;
    };

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        const r = origOnConfigure?.apply(this, arguments);
        sanitizeNodeProperties(this);
        let parsedProp = (this.properties && this.properties[PROP_KEY]) ? this.properties[PROP_KEY] : null;
        let parsedWidget = null;
        if (stateWidget && typeof stateWidget.value === "string" && stateWidget.value.trim().startsWith("{")) {
            try { parsedWidget = JSON.parse(stateWidget.value); } catch {}
        }
        const parsed = parsedProp || parsedWidget;
        if (parsed) {
            state = normalizeState(parsed);
            if (parsedProp && parsedWidget && (parsedProp.slotsCollapsed || parsedWidget.slotsCollapsed)) {
                state.slotsCollapsed = Boolean(parsedProp.slotsCollapsed || parsedWidget.slotsCollapsed);
            }
            if (isSizePair(state.uiSize)) {
                const sw = Math.round(clamp(Number(state.uiSize[0]) || DEFAULT_W, MIN_W, MAX_W));
                const sh = Math.round(clamp(Number(state.uiSize[1]) || DEFAULT_H, MIN_H, MAX_H));
                this.size = [sw, sh];
                if (typeof this.setSize === "function" && isLiveGraphNode(this)) {
                    this.setSize([sw, sh]);
                }
            }
            if (activeTab !== "angle" && state.multiAngle && state.multiAngle.enabled) {
                state.multiAngle.enabled = false;
            }
            if (!state.backendSettings || typeof state.backendSettings !== "object") {
                state.backendSettings = {};
            }
            const cfgProf = getActiveBackendProfile();
            const cfgKey = getBackendKey(cfgProf);
            if (cfgKey) {
                _pendingAdoptFromLegacyCustom = false;
                if (!state.lastBackendId || state.lastBackendId === "custom" || state.lastBackendId === cfgKey) {
                    state.lastBackendId = cfgKey;
                    const curSnap = captureBackendSettingsFromState(state);
                    state.backendSettings[cfgKey] = curSnap;
                    saveStoredBackendSettingEntry(cfgKey, curSnap);
                } else {
                    // Save previous backend's settings before switching to cfgKey (NEVER overwrite cfgKey with old backend's values!)
                    const prevSnap = captureBackendSettingsFromState(state);
                    state.backendSettings[state.lastBackendId] = prevSnap;
                    saveStoredBackendSettingEntry(state.lastBackendId, prevSnap);
                    const restored = state.backendSettings[cfgKey] || loadStoredBackendSettingsMap()[cfgKey];
                    if (restored && typeof restored === "object") {
                        applyBackendSettingsSnapshot(restored, cfgProf.multiple);
                    } else {
                        applyBackendSettingsSnapshot({
                            steps: cfgProf.steps,
                            cfg: cfgProf.cfg,
                            denoise: 1.0,
                            sampler: cfgProf.sampler,
                            scheduler: cfgProf.scheduler,
                            draftScale: cfgProf.draftScale,
                            draftSteps: cfgProf.draftSteps,
                            draftCfg: clamp(Number(cfgProf.cfg ?? 1.0), 0.5, 10),
                            draftSampler: cfgProf.sampler,
                            draftScheduler: cfgProf.scheduler,
                            multiple: cfgProf.multiple,
                            guideMode: "auto",
                        }, cfgProf.multiple);
                    }
                    state.lastBackendId = cfgKey;
                }
                _activeSettingsBackendKey = cfgKey;
            } else {
                _activeSettingsBackendKey = "";
                if (state.lastBackendId === "custom") {
                    _pendingAdoptFromLegacyCustom = true;
                } else {
                    _pendingAdoptFromLegacyCustom = false;
                    if (state.lastBackendId && state.lastBackendId !== "canvas_only" && !state.backendSettings[state.lastBackendId]) {
                        state.backendSettings[state.lastBackendId] = captureBackendSettingsFromState(state);
                    }
                }
            }
            selectedLayerId = state.layers.length ? state.layers[state.layers.length - 1].id : null;
            selectedBBoxId = null;
            persistStateImmediate();
            syncBackendBadge(false);
            renderSidebar(true);
            refreshCompareImages();
            ensureRegistered();
            requestAnimationFrame(() => renderCanvas());
        }
        return r;
    };

    const origOnSerialize = node.onSerialize;
    node.onSerialize = function (o) {
        persistStateImmediate();
        const r = origOnSerialize?.apply(this, arguments);
        if (o && o.properties) {
            for (const k of ["aux_id", "cnr_id", "ver"]) {
                if (o.properties[k] === null) delete o.properties[k];
            }
        }
        return r;
    };

    function clearNativeNodePreview(targetNode) {
        if (!targetNode) return;
        try { targetNode.imgs = null; } catch {}
        try { targetNode.imageIndex = null; } catch {}
        try {
            if (app?.nodeOutputs) {
                delete app.nodeOutputs[targetNode.id];
                delete app.nodeOutputs[String(targetNode.id)];
            }
        } catch {}
        try {
            if (app?.nodePreviewImages) {
                delete app.nodePreviewImages[targetNode.id];
                delete app.nodePreviewImages[String(targetNode.id)];
            }
        } catch {}
    }

    // Live progress, stage status, and native preview suppression
    const onLivePreview = (e) => {
        if (!isLiveGraphNode(node)) return;
        clearNativeNodePreview(node);
        updateLivePreviewFromEvent(e);
    };

    const isForThisNode = (nodeIdVal) => {
        if (nodeIdVal == null) return false;
        return String(nodeIdVal) === String(node.id);
    };

    const onExecuting = (e) => {
        if (!isLiveGraphNode(node)) return;
        const execId = e?.detail;
        if (isForThisNode(execId)) {
            execState.active = true;
            if (!progFill.classList.contains("active")) {
                setProgressUI("indeterminate", 0, execState.stageLabel || "Running...");
            }
        } else if (execId == null && execState.active) {
            execState.active = false;
            setLivePreviewVisible(false);
            if (!progFill.classList.contains("done") && !progFill.classList.contains("error")) {
                setProgressUI("idle");
            }
        }
    };

    const onStudioStatus = (e) => {
        if (!isLiveGraphNode(node)) return;
        const d = e?.detail;
        if (!d || !isForThisNode(d.node)) return;
        execState.active = true;
        execState.stageIdx = Math.max(0, Number(d.stage_idx || 0));
        execState.stageTotal = Math.max(1, Number(d.stage_total || 1));
        execState.stageLabel = String(d.text || "Running...");
        if (execState.stageTotal > 1 && execState.stageIdx > 0) {
            const basePct = Math.round((execState.stageIdx / execState.stageTotal) * 100);
            setProgressUI("determinate", basePct, execState.stageLabel);
        } else {
            setProgressUI("indeterminate", 0, execState.stageLabel);
        }
    };

    const applyStepProgress = (val, max) => {
        const v = Number(val);
        const m = Number(max);
        if (!Number.isFinite(v) || !Number.isFinite(m) || m <= 0) return;
        const stepFrac = clamp(v / m, 0, 1);
        const totalFrac = (execState.stageIdx + stepFrac) / Math.max(1, execState.stageTotal);
        const pct = Math.round(clamp(totalFrac, 0, 1) * 100);
        const prefix = execState.stageLabel ? `${execState.stageLabel} • ` : "Sampling ";
        setProgressUI("determinate", pct, `${prefix}${Math.round(v)}/${Math.round(m)}`);
    };

    const onProgress = (e) => {
        if (!isLiveGraphNode(node)) return;
        const d = e?.detail;
        if (!d) return;
        const targetMatch = d.node != null ? isForThisNode(d.node) : execState.active;
        if (!targetMatch) return;
        execState.active = true;
        applyStepProgress(d.value, d.max);
    };

    const onProgressState = (e) => {
        if (!isLiveGraphNode(node)) return;
        const nodesMap = e?.detail?.nodes;
        if (!nodesMap || typeof nodesMap !== "object") return;
        const info = nodesMap[String(node.id)];
        if (!info) return;
        if (info.state === "running") {
            execState.active = true;
            if (Number(info.max) > 0) {
                applyStepProgress(info.value, info.max);
            } else if (!progFill.classList.contains("active")) {
                setProgressUI("indeterminate", 0, execState.stageLabel || "Running...");
            }
        }
    };

    const onExecError = (e) => {
        if (!isLiveGraphNode(node)) return;
        if (execState.active || isForThisNode(e?.detail?.node_id)) {
            execState.active = false;
            setLivePreviewVisible(false);
            setProgressUI("error", 0, "Execution error");
        }
    };

    const onExecInterrupted = () => {
        if (!isLiveGraphNode(node)) return;
        if (execState.active) {
            execState.active = false;
            setLivePreviewVisible(false);
            setProgressUI("idle", 0, "Interrupted");
        }
    };

    try {
        api?.addEventListener?.("b_preview", onLivePreview);
        api?.addEventListener?.("executing", onExecuting);
        api?.addEventListener?.("jvx_image_editor_status", onStudioStatus);
        api?.addEventListener?.("progress", onProgress);
        api?.addEventListener?.("progress_state", onProgressState);
        api?.addEventListener?.("execution_error", onExecError);
        api?.addEventListener?.("execution_interrupted", onExecInterrupted);
    } catch {}

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        try { window.removeEventListener("wheel", onWindowWheelCapture, { capture: true }); } catch {}
        try { window.removeEventListener("keydown", onWindowModKeyDown); } catch {}
        try { window.removeEventListener("keyup", onWindowModKeyUp); } catch {}
        try { window.removeEventListener("blur", onWindowBlurMod); } catch {}
        if (_renderRafId) { cancelAnimationFrame(_renderRafId); _renderRafId = 0; }
        _ioRegistry.delete(node);
        if (_persistTimer) { clearTimeout(_persistTimer); _persistTimer = null; }
        if (_progFadeTimer) clearTimeout(_progFadeTimer);
        imgCache.clear();
        gradedImgCache.clear();
        paintCanvases.clear();
        if (_livePrevUrl) { try { URL.revokeObjectURL(_livePrevUrl); } catch {} _livePrevUrl = null; }
        try {
            api?.removeEventListener?.("b_preview", onLivePreview);
            api?.removeEventListener?.("executing", onExecuting);
            api?.removeEventListener?.("jvx_image_editor_status", onStudioStatus);
            api?.removeEventListener?.("progress", onProgress);
            api?.removeEventListener?.("progress_state", onProgressState);
            api?.removeEventListener?.("execution_error", onExecError);
            api?.removeEventListener?.("execution_interrupted", onExecInterrupted);
        } catch {}
        try { ro.disconnect(); } catch {}
        return origOnRemoved?.apply(this, arguments);
    };

    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (message) {
        clearNativeNodePreview(this);
        const filtered = message && typeof message === "object" ? { ...message } : message;
        if (filtered && typeof filtered === "object") {
            delete filtered.images;
            delete filtered.animated;
        }
        const r = origOnExecuted?.call(this, filtered);
        clearNativeNodePreview(this);
        const list = message?.jvx_image_editor_result;
        if (Array.isArray(list) && list.length > 0) {
            const res = list[0];
            state.lastResult = res;
            const sm = state.sampler.seedMode || "randomize";
            const curSeed = Math.round(Number(state.sampler.seed || 0));
            if (sm === "randomize" || sm === "random") {
                state.sampler.seed = Math.floor(Math.random() * 999999999999);
            } else if (sm === "increment") {
                state.sampler.seed = Math.min(999999999999, curSeed + 1);
            } else if (sm === "decrement") {
                state.sampler.seed = Math.max(0, curSeed - 1);
            }
            compareSplit = 0.5;
            activeCompareShotIdx = 0;
            persistStateImmediate();
            renderSidebar(true);
            refreshCompareImages();
            updateCompareGradeOverlay();
            viewMode = "compare";
            syncToolbar();
            execState.active = false;
            const tag = res.mode === "draft" ? "Draft" : "Full";
            setLivePreviewVisible(false);
            setProgressUI("done", 100, `✓ ${tag} done (${res.width}×${res.height}, ${res.elapsed}s)`);
        }
        return r;
    };

    const origOnResize = node.onResize;
    node.onResize = function (size) {
        if (isSizePair(size)) {
            const nw = Math.round(clamp(Number(size[0]) || DEFAULT_W, MIN_W, MAX_W));
            const nh = Math.round(clamp(Number(size[1]) || DEFAULT_H, MIN_H, MAX_H));
            size[0] = nw;
            size[1] = nh;
            state.uiSize = [nw, nh];
            persistState();
        }
        if (!isVueNodesMode() && state.slotsCollapsed) {
            applyIoCollapseCanvas10(this, true);
        }
        scheduleRenderCanvas();
        return origOnResize?.apply(this, arguments);
    };

    if (activeTab !== "angle" && state.multiAngle && state.multiAngle.enabled) {
        state.multiAngle.enabled = false;
    }
    {
        const initProf = getActiveBackendProfile();
        const initKey = getBackendKey(initProf);
        if (initKey) {
            _activeSettingsBackendKey = initKey;
            if (!state.lastBackendId || state.lastBackendId === "custom") {
                state.lastBackendId = initKey;
            }
            if (!state.backendSettings || typeof state.backendSettings !== "object") {
                state.backendSettings = {};
            }
            if (!state.backendSettings[initKey]) {
                state.backendSettings[initKey] = captureBackendSettingsFromState(state);
            }
        }
    }
    syncBackendBadge(false);
    syncToolbar();
    updateUndoButtons();
    renderSidebar();
    refreshCompareImages();
    persistState();
    ensureRegistered();
    requestAnimationFrame(() => renderCanvas());
}

app.registerExtension({
    name: EXT_NAME,
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            if (!this.__jvxImageEditorAttached) {
                this.__jvxImageEditorAttached = true;
                attachImageEditorUI(this);
            }
            return r;
        };
    },
});
