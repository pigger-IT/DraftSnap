import {
	App,
	Component,
	MarkdownRenderer,
	Modal,
	Notice,
	Platform,
	setIcon,
} from "obsidian";
import { callVisionLLM, validateLLMSettings } from "../ai/llmClient";
import { sanitizeObsidianMarkdown } from "../ai/obsidianSanitizer";
import {
	buildInitialRecognitionPrompt,
	buildMathErrorRepairPrompt,
	buildRefinementPrompt,
} from "../ai/prompts";
import {
	canvasToArrayBuffer,
	canvasToVisionDataUrl,
	loadImageToCanvas,
	renderScannedCanvas,
	rotateCanvas90CW,
} from "../scanner/canvasPipeline";
import {
	createFullQuad,
	detectDocumentQuad,
	isFullAxisAlignedQuad,
	orderQuadClockwise,
	warpPerspectiveRGBA,
} from "../scanner/perspective";
import { enhanceDocumentRGBA } from "../scanner/docEnhancer";
import {
	ChatTurn,
	DraftSnapSettings,
	NormalizedQuad,
	Point2D,
	PRESET_DEFAULT_PARAMS,
	ScanEnhanceOptions,
	ScanFilterPreset,
} from "../types";
import { triggerImageInput } from "./cameraTrigger";

export interface DraftSnapModalCallbacks {
	getSettings: () => DraftSnapSettings;
	getActiveSourcePath: () => string;
	onInsertImage: (pngBuffer: ArrayBuffer, mimeType: "image/png" | "image/jpeg") => Promise<void>;
	onInsertMarkdown: (markdown: string) => Promise<void>;
	onOpenSettings: () => void;
}

type WorkbenchStage = "scan" | "richtext";
type ScanSubTab = "crop" | "enhance";
type RichTextSubTab = "preview" | "source";

type DragHandleKind =
	| { type: "corner"; index: 0 | 1 | 2 | 3 }
	| { type: "edge"; edgeIndex: 0 | 1 | 2 | 3 };

const QUICK_TWEAK_PRESETS: Array<{ label: string; prompt: string }> = [
	{
		label: "大括号 → 层级列表",
		prompt: "把草稿中用于文字/知识点分类的大括号统一改为清晰的 Obsidian 多级缩进列表（加粗分类标题），仅纯数学方程组保留 cases 公式。",
	},
	{
		label: "大括号 → LaTeX 公式组",
		prompt: "把分类大括号结构统一改写为标准的块级 $$\\begin{cases} ... \\end{cases}$$ 公式组（中文务必包裹 \\text{}）。",
	},
	{
		label: "大括号 → Mermaid导图",
		prompt: "把草稿中的大括号树状分类结构转化为一个清晰的 ```mermaid\\nflowchart LR\\n...\\n``` 思维导图代码块，下方保留关键公式。",
	},
	{
		label: "包装为 Callout 卡片",
		prompt: "将整段内容整理进结构化的 Obsidian Callout 笔记卡片（例如 > [!note] 或 > [!summary] 标题），注意块内多行 $$ 公式每行开头都必须保留 > 前缀。",
	},
	{
		label: "理顺并精简步骤",
		prompt: "保持所有核心公式与结论准确不变，理顺手写推导逻辑，去除重复凌乱的草稿碎语，添加简洁的小标题。",
	},
];

export class DraftSnapModal extends Modal {
	private callbacks: DraftSnapModalCallbacks;
	private initialFile: File;
	private renderComponent: Component;

	// Image & Scan state
	private workingCanvas: HTMLCanvasElement | null = null;
	private quad: NormalizedQuad = createFullQuad();
	private scanOptions: ScanEnhanceOptions;
	private stage: WorkbenchStage = "scan";
	private scanSubTab: ScanSubTab = "crop";

	// Cached intermediate warped buffer for instant 60fps filter slider updates
	private cachedWarpedRgba: Uint8ClampedArray | null = null;
	private cachedWarpedW = 0;
	private cachedWarpedH = 0;
	private cachedQuadSignature = "";
	private previewCanvas: HTMLCanvasElement | null = null;

	// Crop canvas interaction state
	private cropCanvasEl: HTMLCanvasElement | null = null;
	private activeDrag: DragHandleKind | null = null;
	private lastDragPointerImgNorm: Point2D | null = null;
	private cropLayout = { offsetX: 0, offsetY: 0, drawW: 1, drawH: 1 };

	// Enhance preview zoom & pan state
	private zoomScale = 1;
	private panX = 0;
	private panY = 0;
	private activePointers = new Map<number, { x: number; y: number }>();
	private pinchInitialDist = 0;
	private pinchInitialScale = 1;
	private panLastPos: { x: number; y: number } | null = null;

	// Rich-text AI state
	private richSubTab: RichTextSubTab = "preview";
	private markdownText = "";
	private markdownHistory: string[] = [];
	private chatTurns: ChatTurn[] = [];
	private visionImageUrl = "";
	private isBusy = false;
	private busyMessage = "";
	private showReferenceImage = false;
	private autoRepairedCurrentTurn = false;
	private detectedMathErrors: string[] = [];

	private sliderRafId: number | null = null;
	private resizeObserver: ResizeObserver | null = null;

	constructor(app: App, initialFile: File, callbacks: DraftSnapModalCallbacks) {
		super(app);
		this.initialFile = initialFile;
		this.callbacks = callbacks;
		this.renderComponent = new Component();

		const settings = callbacks.getSettings();
		const preset = settings.defaultScanPreset || "magic";
		this.scanOptions = {
			preset,
			...PRESET_DEFAULT_PARAMS[preset],
		};
	}

	async onOpen(): Promise<void> {
		this.renderComponent.load();
		this.modalEl.addClass("draftsnap-modal");
		if (Platform.isMobile) {
			this.modalEl.addClass("draftsnap-is-mobile");
		}
		this.contentEl.empty();
		this.contentEl.addClass("draftsnap-content");

		await this.loadNewFile(this.initialFile);
	}

	onClose(): void {
		if (this.sliderRafId !== null) {
			cancelAnimationFrame(this.sliderRafId);
			this.sliderRafId = null;
		}
		if (this.resizeObserver) {
			this.resizeObserver.disconnect();
			this.resizeObserver = null;
		}
		this.renderComponent.unload();
		this.contentEl.empty();
	}

	private async loadNewFile(file: File): Promise<void> {
		try {
			this.setBusy(true, "正在加载高清草稿图像...");
			const maxDim = this.callbacks.getSettings().maxWorkingDimension || 2200;
			this.workingCanvas = await loadImageToCanvas(file, maxDim);
			this.invalidateWarpedCache();

			// Try smart paper boundary detection; falls back cleanly to full/inset quad
			const ctx = this.workingCanvas.getContext("2d", { willReadFrequently: true });
			if (ctx) {
				const imgData = ctx.getImageData(
					0,
					0,
					this.workingCanvas.width,
					this.workingCanvas.height
				);
				this.quad = detectDocumentQuad(
					imgData.data,
					this.workingCanvas.width,
					this.workingCanvas.height
				);
			} else {
				this.quad = createFullQuad();
			}

			this.stage = "scan";
			this.scanSubTab = "crop";
			this.resetZoomPan();
		} catch (err) {
			new Notice(`加载图片失败：${err instanceof Error ? err.message : String(err)}`);
		} finally {
			this.setBusy(false);
			this.renderUI();
		}
	}

	private invalidateWarpedCache(): void {
		this.cachedWarpedRgba = null;
		this.cachedQuadSignature = "";
	}

	private resetZoomPan(): void {
		this.zoomScale = 1;
		this.panX = 0;
		this.panY = 0;
	}

	private setBusy(busy: boolean, message = ""): void {
		this.isBusy = busy;
		this.busyMessage = message;
		this.renderUI();
	}

	private renderUI(): void {
		if (this.resizeObserver) {
			this.resizeObserver.disconnect();
			this.resizeObserver = null;
		}

		const { contentEl } = this;
		contentEl.empty();

		// Header Bar
		const header = contentEl.createDiv({ cls: "draftsnap-header" });
		const titleArea = header.createDiv({ cls: "draftsnap-title-group" });
		const iconSpan = titleArea.createSpan({ cls: "draftsnap-logo-icon" });
		setIcon(iconSpan, this.stage === "scan" ? "scan" : "sparkles");
		titleArea.createSpan({
			cls: "draftsnap-title",
			text: this.stage === "scan" ? "草稿裁剪与全能扫描" : "Obsidian 富文本预览与 AI 微调",
		});

		const headerActions = header.createDiv({ cls: "draftsnap-header-actions" });
		const settingsBtn = headerActions.createEl("button", {
			cls: "clickable-icon draftsnap-icon-btn",
			attr: { "aria-label": "打开大模型设置" },
		});
		setIcon(settingsBtn, "settings");
		settingsBtn.addEventListener("click", () => {
			this.callbacks.onOpenSettings();
		});

		const closeBtn = headerActions.createEl("button", {
			cls: "clickable-icon draftsnap-icon-btn",
			attr: { "aria-label": "关闭" },
		});
		setIcon(closeBtn, "x");
		closeBtn.addEventListener("click", () => this.close());

		if (!this.workingCanvas) {
			const emptyBox = contentEl.createDiv({ cls: "draftsnap-empty-state" });
			emptyBox.createEl("p", { text: this.isBusy ? this.busyMessage : "尚未加载草稿图片" });
			return;
		}

		if (this.stage === "scan") {
			this.renderScanStage(contentEl);
		} else {
			this.renderRichTextStage(contentEl);
		}

		// Busy Overlay
		if (this.isBusy) {
			const overlay = contentEl.createDiv({ cls: "draftsnap-busy-overlay" });
			const card = overlay.createDiv({ cls: "draftsnap-busy-card" });
			card.createDiv({ cls: "draftsnap-spinner" });
			card.createDiv({ cls: "draftsnap-busy-text", text: this.busyMessage || "处理中..." });
		}
	}

	// =========================================================================
	// STAGE 1: PERSPECTIVE CROP + CAMSCANNER ENHANCEMENT WORKBENCH
	// =========================================================================

	private renderScanStage(root: HTMLElement): void {
		// Top Segmented Switcher + Quick Tool Buttons
		const topBar = root.createDiv({ cls: "draftsnap-subbar" });

		const segGroup = topBar.createDiv({ cls: "draftsnap-segmented" });
		const cropTabBtn = segGroup.createEl("button", {
			cls: `draftsnap-seg-btn ${this.scanSubTab === "crop" ? "is-active" : ""}`,
			text: "1. 裁剪与透视",
		});
		cropTabBtn.addEventListener("click", () => {
			this.scanSubTab = "crop";
			this.renderUI();
		});

		const enhanceTabBtn = segGroup.createEl("button", {
			cls: `draftsnap-seg-btn ${this.scanSubTab === "enhance" ? "is-active" : ""}`,
			text: "2. 扫描增强与放大",
		});
		enhanceTabBtn.addEventListener("click", () => {
			this.scanSubTab = "enhance";
			this.renderUI();
		});

		const toolsRow = topBar.createDiv({ cls: "draftsnap-tool-chips" });

		this.createSmallToolBtn(toolsRow, "camera", "重拍", () => {
			triggerImageInput("camera", (f) => this.loadNewFile(f));
		});
		this.createSmallToolBtn(toolsRow, "image", "相册", () => {
			triggerImageInput("gallery", (f) => this.loadNewFile(f));
		});
		this.createSmallToolBtn(toolsRow, "rotate-cw", "旋转90°", () => {
			if (!this.workingCanvas) return;
			this.workingCanvas = rotateCanvas90CW(this.workingCanvas);
			this.invalidateWarpedCache();
			// Rotate normalized quad 90° clockwise: (x, y) -> (1 - y, x)
			this.quad = orderQuadClockwise([
				{ x: 1 - this.quad[3].y, y: this.quad[3].x },
				{ x: 1 - this.quad[0].y, y: this.quad[0].x },
				{ x: 1 - this.quad[1].y, y: this.quad[1].x },
				{ x: 1 - this.quad[2].y, y: this.quad[2].x },
			]);
			this.renderUI();
		});

		if (this.scanSubTab === "crop") {
			this.createSmallToolBtn(toolsRow, "scan-line", "自动寻边", () => {
				if (!this.workingCanvas) return;
				const ctx = this.workingCanvas.getContext("2d", { willReadFrequently: true });
				if (ctx) {
					const raw = ctx.getImageData(
						0,
						0,
						this.workingCanvas.width,
						this.workingCanvas.height
					);
					this.quad = detectDocumentQuad(
						raw.data,
						this.workingCanvas.width,
						this.workingCanvas.height
					);
					this.invalidateWarpedCache();
					this.drawCropCanvas();
				}
			});
			this.createSmallToolBtn(toolsRow, "maximize", "全图", () => {
				this.quad = createFullQuad();
				this.invalidateWarpedCache();
				this.drawCropCanvas();
			});
		} else {
			this.createSmallToolBtn(toolsRow, "zoom-in", "放大", () => {
				this.zoomScale = Math.min(4, +(this.zoomScale + 0.5).toFixed(2));
				this.applyPreviewTransform();
			});
			this.createSmallToolBtn(toolsRow, "minimize-2", "复位视图", () => {
				this.resetZoomPan();
				this.applyPreviewTransform();
			});
		}

		// Center Viewport
		const viewport = root.createDiv({ cls: "draftsnap-viewport" });
		if (this.scanSubTab === "crop") {
			this.mountInteractiveCropCanvas(viewport);
		} else {
			this.mountEnhancedPreviewViewport(viewport);
		}

		// Filter Preset & Sliders Panel
		const filterPanel = root.createDiv({ cls: "draftsnap-filter-panel" });
		const presetRow = filterPanel.createDiv({ cls: "draftsnap-preset-row" });

		const presets: Array<{ id: ScanFilterPreset; label: string; badge?: string }> = [
			{ id: "magic", label: "✨ 增强锐化", badge: "全能王" },
			{ id: "lighten", label: "☀️ 柔和增亮" },
			{ id: "bw", label: "◐ 高清黑白" },
			{ id: "original", label: "🖼️ 原图" },
		];

		for (const p of presets) {
			const btn = presetRow.createEl("button", {
				cls: `draftsnap-preset-pill ${this.scanOptions.preset === p.id ? "is-selected" : ""}`,
			});
			btn.createSpan({ text: p.label });
			if (p.badge) {
				btn.createSpan({ cls: "draftsnap-pill-badge", text: p.badge });
			}
			btn.addEventListener("click", () => {
				this.scanOptions = {
					preset: p.id,
					...PRESET_DEFAULT_PARAMS[p.id],
				};
				// Automatically switch to enhance preview so user immediately sees the CamScanner effect!
				this.scanSubTab = "enhance";
				this.renderUI();
			});
		}

		// Fine-tune Sliders + Optional AI Auto-Tune for Scan Parameters
		if (this.scanSubTab === "enhance" && this.scanOptions.preset !== "original") {
			const slidersRow = filterPanel.createDiv({ cls: "draftsnap-sliders-row" });

			this.createCompactSlider(
				slidersRow,
				"去阴影漂白",
				this.scanOptions.whitenStrength,
				(val) => {
					this.scanOptions.whitenStrength = val;
					this.schedulePreviewRefresh();
				}
			);

			this.createCompactSlider(
				slidersRow,
				"笔画加深",
				this.scanOptions.contrastStrength,
				(val) => {
					this.scanOptions.contrastStrength = val;
					this.schedulePreviewRefresh();
				}
			);

			const aiTuneBtn = slidersRow.createEl("button", {
				cls: "draftsnap-chip-btn draftsnap-ai-tune-btn",
				text: "🪄 AI 自动调参",
				attr: { title: "让大模型根据纸张光影与字迹深浅推荐最佳扫描参数" },
			});
			aiTuneBtn.addEventListener("click", () => this.runAIScanParameterTuning());
		} else if (this.scanSubTab === "crop") {
			const hintEl = filterPanel.createDiv({ cls: "draftsnap-crop-hint" });
			hintEl.setText("💡 拖动四角可拉正斜拍草稿（带放大镜）；拖动四边中点可快速平移裁剪，点击上方滤镜立即查看扫描王效果。");
		}

		// Bottom Primary Action Bar
		const footer = root.createDiv({ cls: "draftsnap-footer" });

		const insertImgBtn = footer.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-secondary",
		});
		const imgIcon = insertImgBtn.createSpan({ cls: "draftsnap-btn-icon" });
		setIcon(imgIcon, "image-down");
		insertImgBtn.createSpan({ text: "直接插入扫描图（电路图等）" });
		insertImgBtn.addEventListener("click", () => this.handleExportAndInsertImage());

		const toRichTextBtn = footer.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-primary mod-cta",
		});
		const aiIcon = toRichTextBtn.createSpan({ cls: "draftsnap-btn-icon" });
		setIcon(aiIcon, "sparkles");
		toRichTextBtn.createSpan({ text: "AI 转为富文本（公式/大括号）" });
		toRichTextBtn.addEventListener("click", () => this.handleConvertToRichText());
	}

	private previewImgWrapEl: HTMLElement | null = null;

	private mountEnhancedPreviewViewport(viewport: HTMLElement): void {
		viewport.addClass("is-zoomable");
		const wrap = viewport.createDiv({ cls: "draftsnap-preview-canvas-wrap" });
		this.previewImgWrapEl = wrap;

		this.previewCanvas = wrap.createEl("canvas", { cls: "draftsnap-enhanced-canvas" });
		this.refreshEnhancedPreviewSync();
		this.applyPreviewTransform();

		// Wheel zoom for desktop
		viewport.addEventListener(
			"wheel",
			(e: WheelEvent) => {
				e.preventDefault();
				const delta = e.deltaY < 0 ? 0.22 : -0.22;
				this.zoomScale = Math.min(4.5, Math.max(1, +(this.zoomScale + delta).toFixed(2)));
				if (this.zoomScale <= 1.02) {
					this.panX = 0;
					this.panY = 0;
				}
				this.applyPreviewTransform();
			},
			{ passive: false }
		);

		// Multi-pointer pinch-to-zoom + single-finger pan
		viewport.addEventListener("pointerdown", (e: PointerEvent) => {
			viewport.setPointerCapture(e.pointerId);
			this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
			if (this.activePointers.size === 2) {
				const pts = Array.from(this.activePointers.values());
				this.pinchInitialDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
				this.pinchInitialScale = this.zoomScale;
				this.panLastPos = null;
			} else if (this.activePointers.size === 1) {
				this.panLastPos = { x: e.clientX, y: e.clientY };
			}
		});

		viewport.addEventListener("pointermove", (e: PointerEvent) => {
			if (!this.activePointers.has(e.pointerId)) return;
			this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

			if (this.activePointers.size === 2) {
				const pts = Array.from(this.activePointers.values());
				const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
				if (this.pinchInitialDist > 10) {
					const nextScale = this.pinchInitialScale * (dist / this.pinchInitialDist);
					this.zoomScale = Math.min(4.5, Math.max(1, nextScale));
					if (this.zoomScale <= 1.02) {
						this.panX = 0;
						this.panY = 0;
					}
					this.applyPreviewTransform();
				}
			} else if (this.activePointers.size === 1 && this.panLastPos && this.zoomScale > 1.01) {
				const dx = e.clientX - this.panLastPos.x;
				const dy = e.clientY - this.panLastPos.y;
				this.panX += dx;
				this.panY += dy;
				this.panLastPos = { x: e.clientX, y: e.clientY };
				this.applyPreviewTransform();
			}
		});

		const endPointer = (e: PointerEvent) => {
			this.activePointers.delete(e.pointerId);
			if (this.activePointers.size === 1) {
				const remaining = Array.from(this.activePointers.values())[0];
				this.panLastPos = { x: remaining.x, y: remaining.y };
			} else {
				this.panLastPos = null;
			}
		};
		viewport.addEventListener("pointerup", endPointer);
		viewport.addEventListener("pointercancel", endPointer);
	}

	private applyPreviewTransform(): void {
		if (!this.previewImgWrapEl) return;
		this.previewImgWrapEl.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoomScale})`;
	}

	private schedulePreviewRefresh(): void {
		if (this.sliderRafId !== null) return;
		this.sliderRafId = requestAnimationFrame(() => {
			this.sliderRafId = null;
			this.refreshEnhancedPreviewSync();
		});
	}

	private refreshEnhancedPreviewSync(): void {
		if (!this.workingCanvas || !this.previewCanvas) return;

		const PREVIEW_MAX_DIM = 1050;
		const quadSig = JSON.stringify(this.quad) + `_${this.workingCanvas.width}x${this.workingCanvas.height}`;

		if (!this.cachedWarpedRgba || this.cachedQuadSignature !== quadSig) {
			const ctx = this.workingCanvas.getContext("2d", { willReadFrequently: true });
			if (!ctx) return;
			const srcW = this.workingCanvas.width;
			const srcH = this.workingCanvas.height;

			if (isFullAxisAlignedQuad(this.quad) && Math.max(srcW, srcH) <= PREVIEW_MAX_DIM) {
				const raw = ctx.getImageData(0, 0, srcW, srcH);
				this.cachedWarpedRgba = raw.data;
				this.cachedWarpedW = srcW;
				this.cachedWarpedH = srcH;
			} else {
				const raw = ctx.getImageData(0, 0, srcW, srcH);
				const warped = warpPerspectiveRGBA(raw.data, srcW, srcH, this.quad, PREVIEW_MAX_DIM);
				this.cachedWarpedRgba = warped.data;
				this.cachedWarpedW = warped.width;
				this.cachedWarpedH = warped.height;
			}
			this.cachedQuadSignature = quadSig;
		}

		const enhanced = enhanceDocumentRGBA(
			this.cachedWarpedRgba,
			this.cachedWarpedW,
			this.cachedWarpedH,
			this.scanOptions
		);

		this.previewCanvas.width = this.cachedWarpedW;
		this.previewCanvas.height = this.cachedWarpedH;
		const pCtx = this.previewCanvas.getContext("2d");
		if (pCtx) {
			pCtx.putImageData(
				new ImageData(new Uint8ClampedArray(enhanced), this.cachedWarpedW, this.cachedWarpedH),
				0,
				0
			);
		}
	}

	// =========================================================================
	// INTERACTIVE 4-POINT PERSPECTIVE CROP CANVAS + TOUCH MAGNIFIER LOUPE
	// =========================================================================

	private mountInteractiveCropCanvas(viewport: HTMLElement): void {
		const canvas = viewport.createEl("canvas", { cls: "draftsnap-crop-canvas" });
		this.cropCanvasEl = canvas;

		const resizeAndDraw = () => {
			if (!this.cropCanvasEl) return;
			const rect = viewport.getBoundingClientRect();
			const dpr = window.devicePixelRatio || 1;
			const cssW = Math.max(240, Math.floor(rect.width));
			const cssH = Math.max(220, Math.floor(rect.height));
			canvas.width = Math.round(cssW * dpr);
			canvas.height = Math.round(cssH * dpr);
			canvas.style.width = `${cssW}px`;
			canvas.style.height = `${cssH}px`;
			this.drawCropCanvas();
		};

		this.resizeObserver = new ResizeObserver(() => resizeAndDraw());
		this.resizeObserver.observe(viewport);
		requestAnimationFrame(resizeAndDraw);

		const toNormalizedImgCoords = (clientX: number, clientY: number): Point2D => {
			const rect = canvas.getBoundingClientRect();
			const px = clientX - rect.left;
			const py = clientY - rect.top;
			const { offsetX, offsetY, drawW, drawH } = this.cropLayout;
			return {
				x: Math.max(0, Math.min(1, (px - offsetX) / Math.max(1, drawW))),
				y: Math.max(0, Math.min(1, (py - offsetY) / Math.max(1, drawH))),
			};
		};

		canvas.addEventListener("pointerdown", (e: PointerEvent) => {
			const rect = canvas.getBoundingClientRect();
			const px = e.clientX - rect.left;
			const py = e.clientY - rect.top;
			const hit = this.hitTestCropHandles(px, py);
			if (!hit) return;

			e.preventDefault();
			canvas.setPointerCapture(e.pointerId);
			this.activeDrag = hit;
			this.lastDragPointerImgNorm = toNormalizedImgCoords(e.clientX, e.clientY);
			this.drawCropCanvas();
		});

		canvas.addEventListener("pointermove", (e: PointerEvent) => {
			if (!this.activeDrag) return;
			e.preventDefault();
			const normPt = toNormalizedImgCoords(e.clientX, e.clientY);

			if (this.activeDrag.type === "corner") {
				this.quad[this.activeDrag.index] = normPt;
			} else if (this.activeDrag.type === "edge" && this.lastDragPointerImgNorm) {
				const dx = normPt.x - this.lastDragPointerImgNorm.x;
				const dy = normPt.y - this.lastDragPointerImgNorm.y;
				const i1 = this.activeDrag.edgeIndex;
				const i2 = ((i1 + 1) % 4) as 0 | 1 | 2 | 3;
				this.quad[i1] = {
					x: Math.max(0, Math.min(1, this.quad[i1].x + dx)),
					y: Math.max(0, Math.min(1, this.quad[i1].y + dy)),
				};
				this.quad[i2] = {
					x: Math.max(0, Math.min(1, this.quad[i2].x + dx)),
					y: Math.max(0, Math.min(1, this.quad[i2].y + dy)),
				};
				this.lastDragPointerImgNorm = normPt;
			}

			this.invalidateWarpedCache();
			this.drawCropCanvas();
		});

		const finishDrag = () => {
			if (!this.activeDrag) return;
			this.activeDrag = null;
			this.lastDragPointerImgNorm = null;
			this.quad = orderQuadClockwise(this.quad);
			this.drawCropCanvas();
		};

		canvas.addEventListener("pointerup", finishDrag);
		canvas.addEventListener("pointercancel", finishDrag);
	}

	private hitTestCropHandles(cssX: number, cssY: number): DragHandleKind | null {
		const { offsetX, offsetY, drawW, drawH } = this.cropLayout;
		const cornersCss = this.quad.map((p) => ({
			x: offsetX + p.x * drawW,
			y: offsetY + p.y * drawH,
		}));

		// Generous 32px touch radius on mobile, 22px on desktop
		const hitRadius = Platform.isMobile ? 34 : 24;

		let bestCorner: 0 | 1 | 2 | 3 | null = null;
		let bestDist = hitRadius;
		for (let i = 0; i < 4; i++) {
			const d = Math.hypot(cssX - cornersCss[i].x, cssY - cornersCss[i].y);
			if (d <= bestDist) {
				bestDist = d;
				bestCorner = i as 0 | 1 | 2 | 3;
			}
		}
		if (bestCorner !== null) {
			return { type: "corner", index: bestCorner };
		}

		// Test 4 edge midpoint handles
		let bestEdge: 0 | 1 | 2 | 3 | null = null;
		bestDist = hitRadius;
		for (let i = 0; i < 4; i++) {
			const j = (i + 1) % 4;
			const mx = (cornersCss[i].x + cornersCss[j].x) * 0.5;
			const my = (cornersCss[i].y + cornersCss[j].y) * 0.5;
			const d = Math.hypot(cssX - mx, cssY - my);
			if (d <= bestDist) {
				bestDist = d;
				bestEdge = i as 0 | 1 | 2 | 3;
			}
		}
		if (bestEdge !== null) {
			return { type: "edge", edgeIndex: bestEdge };
		}

		return null;
	}

	private drawCropCanvas(): void {
		const canvas = this.cropCanvasEl;
		const src = this.workingCanvas;
		if (!canvas || !src) return;

		const ctx = canvas.getContext("2d");
		if (!ctx) return;

		const dpr = window.devicePixelRatio || 1;
		const cssW = canvas.width / dpr;
		const cssH = canvas.height / dpr;

		ctx.save();
		ctx.scale(dpr, dpr);
		ctx.clearRect(0, 0, cssW, cssH);

		const pad = Platform.isMobile ? 22 : 20;
		const availW = Math.max(40, cssW - pad * 2);
		const availH = Math.max(40, cssH - pad * 2);
		const scale = Math.min(availW / src.width, availH / src.height);
		const drawW = src.width * scale;
		const drawH = src.height * scale;
		const offsetX = (cssW - drawW) * 0.5;
		const offsetY = (cssH - drawH) * 0.5;

		this.cropLayout = { offsetX, offsetY, drawW, drawH };

		// Draw base photo
		ctx.drawImage(src, offsetX, offsetY, drawW, drawH);

		const pts = this.quad.map((p) => ({
			x: offsetX + p.x * drawW,
			y: offsetY + p.y * drawH,
		}));

		// Draw darkened exterior mask using even-odd rule
		ctx.save();
		ctx.fillStyle = "rgba(0, 0, 0, 0.52)";
		ctx.beginPath();
		ctx.rect(offsetX, offsetY, drawW, drawH);
		ctx.moveTo(pts[0].x, pts[0].y);
		ctx.lineTo(pts[1].x, pts[1].y);
		ctx.lineTo(pts[2].x, pts[2].y);
		ctx.lineTo(pts[3].x, pts[3].y);
		ctx.closePath();
		ctx.fill("evenodd");
		ctx.restore();

		// Draw subtle 3x3 alignment grid inside quad
		ctx.save();
		ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
		ctx.lineWidth = 1;
		for (const frac of [1 / 3, 2 / 3]) {
			const left = {
				x: pts[0].x + (pts[3].x - pts[0].x) * frac,
				y: pts[0].y + (pts[3].y - pts[0].y) * frac,
			};
			const right = {
				x: pts[1].x + (pts[2].x - pts[1].x) * frac,
				y: pts[1].y + (pts[2].y - pts[1].y) * frac,
			};
			ctx.beginPath();
			ctx.moveTo(left.x, left.y);
			ctx.lineTo(right.x, right.y);
			ctx.stroke();

			const top = {
				x: pts[0].x + (pts[1].x - pts[0].x) * frac,
				y: pts[0].y + (pts[1].y - pts[0].y) * frac,
			};
			const bot = {
				x: pts[3].x + (pts[2].x - pts[3].x) * frac,
				y: pts[3].y + (pts[2].y - pts[3].y) * frac,
			};
			ctx.beginPath();
			ctx.moveTo(top.x, top.y);
			ctx.lineTo(bot.x, bot.y);
			ctx.stroke();
		}
		ctx.restore();

		// Draw quad outline
		ctx.strokeStyle = "#18c99e";
		ctx.lineWidth = 2.4;
		ctx.beginPath();
		ctx.moveTo(pts[0].x, pts[0].y);
		ctx.lineTo(pts[1].x, pts[1].y);
		ctx.lineTo(pts[2].x, pts[2].y);
		ctx.lineTo(pts[3].x, pts[3].y);
		ctx.closePath();
		ctx.stroke();

		// Draw 4 edge-midpoint pill handles
		for (let i = 0; i < 4; i++) {
			const j = (i + 1) % 4;
			const mx = (pts[i].x + pts[j].x) * 0.5;
			const my = (pts[i].y + pts[j].y) * 0.5;
			const isActive = this.activeDrag?.type === "edge" && this.activeDrag.edgeIndex === i;

			ctx.beginPath();
			ctx.arc(mx, my, isActive ? 7.5 : 5.5, 0, Math.PI * 2);
			ctx.fillStyle = isActive ? "#18c99e" : "#ffffff";
			ctx.fill();
			ctx.lineWidth = 2;
			ctx.strokeStyle = "#18c99e";
			ctx.stroke();
		}

		// Draw 4 corner handles
		const cornerR = Platform.isMobile ? 10 : 8.5;
		for (let i = 0; i < 4; i++) {
			const isActive = this.activeDrag?.type === "corner" && this.activeDrag.index === i;
			ctx.beginPath();
			ctx.arc(pts[i].x, pts[i].y, isActive ? cornerR + 3 : cornerR, 0, Math.PI * 2);
			ctx.fillStyle = isActive ? "rgba(24, 201, 158, 0.35)" : "rgba(255, 255, 255, 0.92)";
			ctx.fill();
			ctx.lineWidth = 3;
			ctx.strokeStyle = "#18c99e";
			ctx.stroke();

			ctx.beginPath();
			ctx.arc(pts[i].x, pts[i].y, 2.5, 0, Math.PI * 2);
			ctx.fillStyle = "#0e876a";
			ctx.fill();
		}

		// CamScanner Touch Magnifier Loupe when dragging a corner handle!
		if (this.activeDrag && this.activeDrag.type === "corner") {
			const cornerNorm = this.quad[this.activeDrag.index];
			const cornerCss = pts[this.activeDrag.index];
			const loupeR = 48;
			// Place loupe top-left unless finger is near top-left, then place top-right
			const loupeCx = cornerCss.x < cssW * 0.45 && cornerCss.y < cssH * 0.45 ? cssW - loupeR - 14 : loupeR + 14;
			const loupeCy = loupeR + 14;

			ctx.save();
			ctx.beginPath();
			ctx.arc(loupeCx, loupeCy, loupeR, 0, Math.PI * 2);
			ctx.clip();

			ctx.fillStyle = "#1a1a1a";
			ctx.fillRect(loupeCx - loupeR, loupeCy - loupeR, loupeR * 2, loupeR * 2);

			const zoom = 2.6;
			const sampleHalfW = loupeR / (scale * zoom);
			const sampleCx = cornerNorm.x * src.width;
			const sampleCy = cornerNorm.y * src.height;

			ctx.drawImage(
				src,
				sampleCx - sampleHalfW,
				sampleCy - sampleHalfW,
				sampleHalfW * 2,
				sampleHalfW * 2,
				loupeCx - loupeR,
				loupeCy - loupeR,
				loupeR * 2,
				loupeR * 2
			);

			// Crosshair inside loupe
			ctx.strokeStyle = "#18c99e";
			ctx.lineWidth = 1.6;
			ctx.beginPath();
			ctx.moveTo(loupeCx - 14, loupeCy);
			ctx.lineTo(loupeCx + 14, loupeCy);
			ctx.moveTo(loupeCx, loupeCy - 14);
			ctx.lineTo(loupeCx, loupeCy + 14);
			ctx.stroke();
			ctx.restore();

			// Loupe outer border ring
			ctx.beginPath();
			ctx.arc(loupeCx, loupeCy, loupeR, 0, Math.PI * 2);
			ctx.lineWidth = 3;
			ctx.strokeStyle = "#ffffff";
			ctx.stroke();
		}

		ctx.restore();
	}

	// =========================================================================
	// AI AUTO-TUNE FOR CAMSCANNER PARAMETERS (PURE IMAGE TRACK)
	// =========================================================================

	private async runAIScanParameterTuning(): Promise<void> {
		if (!this.workingCanvas) return;
		const settings = this.callbacks.getSettings();
		const err = validateLLMSettings(settings);
		if (err) {
			new Notice(err);
			this.callbacks.onOpenSettings();
			return;
		}

		try {
			this.setBusy(true, "AI 正在分析纸张光影与笔迹浓度...");
			// Send current cropped raw view (compact 1000px) so LLM inspects true shadow & pencil lightness
			const rawCropped = renderScannedCanvas(
				this.workingCanvas,
				this.quad,
				{ preset: "original", whitenStrength: 0, contrastStrength: 0, sharpenStrength: 0 },
				1000
			);
			const dataUrl = canvasToVisionDataUrl(rawCropped, 1000);
			const reply = await callVisionLLM(
				settings,
				[
					{
						role: "user",
						imageDataUrl: dataUrl,
						text: `分析这张手写草稿的纸底阴影程度、是否有彩色批注笔（红/蓝笔）、以及铅笔/墨水线条深浅。
请只返回一个 JSON 对象推荐最佳扫描增强参数，格式严格如下：
{"preset":"magic"|"lighten"|"bw","whitenStrength":40到92的整数,"contrastStrength":30到90的整数,"sharpenStrength":30到80的整数}
规则：有红蓝彩笔或普通电路手稿优先 "magic"；极浅铅笔稿且怕断线用适当高 contrastStrength；纯黑水笔高反差文档可用 "magic" 或 "bw"。只输出 JSON。`,
					},
				],
				"You are an image document scanner calibration assistant. Output valid JSON only."
			);

			const jsonMatch = reply.match(/\{[\s\S]*?\}/);
			if (jsonMatch) {
				const parsed = JSON.parse(jsonMatch[0]);
				const validPresets: ScanFilterPreset[] = ["magic", "lighten", "bw"];
				const p: ScanFilterPreset = validPresets.includes(parsed.preset) ? parsed.preset : "magic";
				this.scanOptions = {
					preset: p,
					whitenStrength: Math.max(25, Math.min(95, Number(parsed.whitenStrength) || 72)),
					contrastStrength: Math.max(20, Math.min(95, Number(parsed.contrastStrength) || 68)),
					sharpenStrength: Math.max(20, Math.min(85, Number(parsed.sharpenStrength) || 60)),
				};
				new Notice("已应用 AI 推荐的最佳扫描参数");
			}
		} catch (e) {
			new Notice(`AI 调参失败：${e instanceof Error ? e.message : String(e)}`);
		} finally {
			this.setBusy(false);
		}
	}

	// =========================================================================
	// EXPORT & INSERT PURE SCANNED IMAGE
	// =========================================================================

	private async handleExportAndInsertImage(): Promise<void> {
		if (!this.workingCanvas) return;
		try {
			this.setBusy(true, "正在生成全能高清扫描件并写入笔记...");
			const maxDim = this.callbacks.getSettings().maxWorkingDimension || 2200;
			const finalCanvas = renderScannedCanvas(
				this.workingCanvas,
				this.quad,
				this.scanOptions,
				maxDim
			);
			const buffer = await canvasToArrayBuffer(finalCanvas, "image/png");
			await this.callbacks.onInsertImage(buffer, "image/png");
			new Notice("✅ 高清扫描草稿图已插入当前笔记");
			this.close();
		} catch (err) {
			this.setBusy(false);
			new Notice(`插入图片失败：${err instanceof Error ? err.message : String(err)}`);
		}
	}

	// =========================================================================
	// STAGE 2: AI VISION -> OBSIDIAN RICH TEXT PREVIEW & REFINEMENT WORKBENCH
	// =========================================================================

	private async handleConvertToRichText(): Promise<void> {
		if (!this.workingCanvas) return;
		const settings = this.callbacks.getSettings();
		const validationErr = validateLLMSettings(settings);
		if (validationErr) {
			new Notice(validationErr);
			this.callbacks.onOpenSettings();
			return;
		}

		try {
			this.setBusy(true, `正在使用 ${settings.modelName} 识别草稿公式与结构...`);
			// Render high-clarity CamScanner enhanced canvas so faint pencil subscripts & curly braces are crystal clear to Vision LLM!
			const cleanCanvas = renderScannedCanvas(
				this.workingCanvas,
				this.quad,
				this.scanOptions.preset === "original"
					? { preset: "magic", ...PRESET_DEFAULT_PARAMS.magic }
					: this.scanOptions,
				1800
			);
			this.visionImageUrl = canvasToVisionDataUrl(cleanCanvas, 1800);

			const firstUserTurn: ChatTurn = {
				role: "user",
				text: buildInitialRecognitionPrompt(),
				imageDataUrl: this.visionImageUrl,
			};

			const rawMd = await callVisionLLM(settings, [firstUserTurn]);
			const sanitized = sanitizeObsidianMarkdown(rawMd);

			this.chatTurns = [
				firstUserTurn,
				{ role: "assistant", text: sanitized },
			];
			this.markdownHistory = [];
			this.markdownText = sanitized;
			this.autoRepairedCurrentTurn = false;
			this.stage = "richtext";
			this.richSubTab = "preview";
		} catch (err) {
			new Notice(`AI 识别失败：${err instanceof Error ? err.message : String(err)}`);
		} finally {
			this.setBusy(false);
		}
	}

	private renderRichTextStage(root: HTMLElement): void {
		// Top Navigation & View Mode Switcher
		const topBar = root.createDiv({ cls: "draftsnap-subbar" });

		const backBtn = topBar.createEl("button", {
			cls: "draftsnap-chip-btn",
		});
		const backIcon = backBtn.createSpan({ cls: "draftsnap-chip-icon" });
		setIcon(backIcon, "arrow-left");
		backBtn.createSpan({ text: "返回改图/存纯图" });
		backBtn.addEventListener("click", () => {
			this.stage = "scan";
			this.renderUI();
		});

		const segGroup = topBar.createDiv({ cls: "draftsnap-segmented" });
		const previewTabBtn = segGroup.createEl("button", {
			cls: `draftsnap-seg-btn ${this.richSubTab === "preview" ? "is-active" : ""}`,
			text: "👁️ Obsidian 渲染预览",
		});
		previewTabBtn.addEventListener("click", () => {
			this.richSubTab = "preview";
			this.renderUI();
		});

		const sourceTabBtn = segGroup.createEl("button", {
			cls: `draftsnap-seg-btn ${this.richSubTab === "source" ? "is-active" : ""}`,
			text: "✏️ Markdown 源码",
		});
		sourceTabBtn.addEventListener("click", () => {
			this.richSubTab = "source";
			this.renderUI();
		});

		const refToggleBtn = topBar.createEl("button", {
			cls: `draftsnap-chip-btn ${this.showReferenceImage ? "is-active" : ""}`,
			text: this.showReferenceImage ? "隐藏原图" : "对照原图",
		});
		refToggleBtn.addEventListener("click", () => {
			this.showReferenceImage = !this.showReferenceImage;
			this.renderUI();
		});

		// Optional Collapsible Reference Image Strip
		if (this.showReferenceImage && this.visionImageUrl) {
			const refBox = root.createDiv({ cls: "draftsnap-ref-image-box" });
			refBox.createEl("img", {
				cls: "draftsnap-ref-img",
				attr: { src: this.visionImageUrl, alt: "扫描草稿对照" },
			});
		}

		// MathJax Error Self-Repair Banner (if any residual errors remain)
		const errorBannerHost = root.createDiv({ cls: "draftsnap-error-banner-host" });

		// Main Content Area: Native Obsidian Markdown Preview OR Direct Source Editor
		const mainArea = root.createDiv({ cls: "draftsnap-richtext-body" });

		if (this.richSubTab === "preview") {
			const renderedBox = mainArea.createDiv({
				cls: "draftsnap-markdown-preview markdown-rendered",
			});
			void this.renderObsidianPreviewAndVerifyMath(renderedBox, errorBannerHost);
		} else {
			const textarea = mainArea.createEl("textarea", {
				cls: "draftsnap-source-editor",
				attr: {
					spellcheck: "false",
					placeholder: "在此可直接手动编辑 Markdown 与 LaTeX 公式...",
				},
			});
			textarea.value = this.markdownText;
			textarea.addEventListener("input", () => {
				this.markdownText = textarea.value;
			});
		}

		// Quick Tweak Chips + AI Conversational Refinement Input
		const aiTweakPanel = root.createDiv({ cls: "draftsnap-ai-panel" });

		const quickChipsRow = aiTweakPanel.createDiv({ cls: "draftsnap-quick-chips" });
		for (const item of QUICK_TWEAK_PRESETS) {
			const chip = quickChipsRow.createEl("button", {
				cls: "draftsnap-quick-pill",
				text: item.label,
			});
			chip.addEventListener("click", () => {
				void this.applyAIRefinement(item.prompt);
			});
		}

		const chatRow = aiTweakPanel.createDiv({ cls: "draftsnap-chat-row" });
		const chatInput = chatRow.createEl("input", {
			type: "text",
			cls: "draftsnap-chat-input",
			attr: {
				placeholder: "告诉 AI 怎么微调（例如：把第2个公式下标改为 V_GS、补充推导说明）...",
			},
		});

		const sendBtn = chatRow.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-accent",
			text: "AI 微调",
		});

		const triggerSend = () => {
			const instruction = chatInput.value.trim();
			if (!instruction) {
				new Notice("请输入微调要求，或点击上方快捷指令标签");
				return;
			}
			chatInput.value = "";
			void this.applyAIRefinement(instruction);
		};

		sendBtn.addEventListener("click", triggerSend);
		chatInput.addEventListener("keydown", (e: KeyboardEvent) => {
			if (e.key === "Enter" && !e.isComposing) {
				e.preventDefault();
				triggerSend();
			}
		});

		if (this.markdownHistory.length > 0) {
			const undoBtn = chatRow.createEl("button", {
				cls: "draftsnap-chip-btn",
				text: "↩ 撤销",
				attr: { title: "退回上一次修改前的内容" },
			});
			undoBtn.addEventListener("click", () => {
				const prev = this.markdownHistory.pop();
				if (prev !== undefined) {
					this.markdownText = prev;
					this.renderUI();
				}
			});
		}

		// Bottom Footer Actions
		const footer = root.createDiv({ cls: "draftsnap-footer" });

		const copyBtn = footer.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-secondary",
		});
		const copyIcon = copyBtn.createSpan({ cls: "draftsnap-btn-icon" });
		setIcon(copyIcon, "copy");
		copyBtn.createSpan({ text: "复制 Markdown" });
		copyBtn.addEventListener("click", async () => {
			await navigator.clipboard.writeText(this.markdownText);
			new Notice("已复制到剪贴板");
		});

		const insertMdBtn = footer.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-primary mod-cta",
		});
		const checkIcon = insertMdBtn.createSpan({ cls: "draftsnap-btn-icon" });
		setIcon(checkIcon, "check");
		insertMdBtn.createSpan({ text: "确认插入当前笔记" });
		insertMdBtn.addEventListener("click", async () => {
			try {
				const finalClean = sanitizeObsidianMarkdown(this.markdownText);
				await this.callbacks.onInsertMarkdown(finalClean);
				new Notice("✅ 富文本笔记已插入光标位置");
				this.close();
			} catch (err) {
				new Notice(`插入笔记失败：${err instanceof Error ? err.message : String(err)}`);
			}
		});
	}

	/**
	 * Renders Markdown via Obsidian's native MarkdownRenderer and inspects DOM for MathJax errors (`mjx-merror`).
	 * Automatically runs 1-shot AI self-healing if broken LaTeX is detected!
	 */
	private async renderObsidianPreviewAndVerifyMath(
		container: HTMLElement,
		bannerHost: HTMLElement
	): Promise<void> {
		container.empty();
		bannerHost.empty();

		const sourcePath = this.callbacks.getActiveSourcePath();
		await MarkdownRenderer.render(
			this.app,
			this.markdownText || "*（暂无内容）*",
			container,
			sourcePath,
			this.renderComponent
		);

		// Allow MathJax async typesetting microtask to settle
		await new Promise((r) => window.setTimeout(r, 80));

		const errorNodes = Array.from(
			container.querySelectorAll("mjx-merror, .math-error, span.mjx-error")
		);
		const brokenSnippets = errorNodes
			.map((el) => (el.getAttribute("title") || el.textContent || "").trim())
			.filter(Boolean);

		this.detectedMathErrors = brokenSnippets;

		if (brokenSnippets.length > 0) {
			if (!this.autoRepairedCurrentTurn && !this.isBusy) {
				this.autoRepairedCurrentTurn = true;
				void this.autoRepairBrokenMath(brokenSnippets);
				return;
			}

			const warnBar = bannerHost.createDiv({ cls: "draftsnap-math-warn" });
			warnBar.createSpan({
				text: `⚠️ 检测到 ${brokenSnippets.length} 处公式语法异常`,
			});
			const fixBtn = warnBar.createEl("button", {
				cls: "draftsnap-chip-btn",
				text: "🔧 让 AI 定点修复公式",
			});
			fixBtn.addEventListener("click", () => {
				void this.autoRepairBrokenMath(brokenSnippets);
			});
		}
	}

	private async autoRepairBrokenMath(brokenSnippets: string[]): Promise<void> {
		const settings = this.callbacks.getSettings();
		try {
			this.setBusy(true, "检测到公式语法异常，正在自动修复 LaTeX...");
			const repairPrompt = buildMathErrorRepairPrompt(this.markdownText, brokenSnippets);
			const turns: ChatTurn[] = [
				...this.chatTurns,
				{ role: "user", text: repairPrompt },
			];
			const repairedRaw = await callVisionLLM(settings, turns);
			const sanitized = sanitizeObsidianMarkdown(repairedRaw);

			this.markdownHistory.push(this.markdownText);
			this.markdownText = sanitized;
			this.chatTurns = [...turns, { role: "assistant", text: sanitized }];
			new Notice("已自动修复公式语法");
		} catch (err) {
			new Notice(`公式自动修复未成功，可切换至源码手动微调：${err instanceof Error ? err.message : String(err)}`);
		} finally {
			this.setBusy(false);
		}
	}

	private async applyAIRefinement(instruction: string): Promise<void> {
		const settings = this.callbacks.getSettings();
		const err = validateLLMSettings(settings);
		if (err) {
			new Notice(err);
			return;
		}

		try {
			this.setBusy(true, "AI 正在根据你的要求调整排版与内容...");
			const prompt = buildRefinementPrompt(this.markdownText, instruction);
			// Keep original image turn + latest refinement context concise so token usage stays fast and lean
			const baseImageTurn: ChatTurn[] = this.visionImageUrl
				? [{ role: "user", text: buildInitialRecognitionPrompt(), imageDataUrl: this.visionImageUrl }]
				: [];

			const turns: ChatTurn[] = [
				...baseImageTurn,
				...(baseImageTurn.length > 0 ? [{ role: "assistant" as const, text: this.markdownText }] : []),
				{ role: "user", text: prompt },
			];

			const updatedRaw = await callVisionLLM(settings, turns);
			const sanitized = sanitizeObsidianMarkdown(updatedRaw);

			this.markdownHistory.push(this.markdownText);
			this.markdownText = sanitized;
			this.chatTurns = [...turns, { role: "assistant", text: sanitized }];
			this.autoRepairedCurrentTurn = false;
			this.richSubTab = "preview";
		} catch (e) {
			new Notice(`AI 微调失败：${e instanceof Error ? e.message : String(e)}`);
		} finally {
			this.setBusy(false);
		}
	}

	// =========================================================================
	// UI WIDGET HELPERS
	// =========================================================================

	private createSmallToolBtn(
		parent: HTMLElement,
		iconName: string,
		label: string,
		onClick: () => void
	): HTMLButtonElement {
		const btn = parent.createEl("button", { cls: "draftsnap-chip-btn" });
		const ic = btn.createSpan({ cls: "draftsnap-chip-icon" });
		setIcon(ic, iconName);
		btn.createSpan({ text: label });
		btn.addEventListener("click", onClick);
		return btn;
	}

	private createCompactSlider(
		parent: HTMLElement,
		label: string,
		initialValue: number,
		onChange: (v: number) => void
	): void {
		const group = parent.createDiv({ cls: "draftsnap-slider-group" });
		const lbl = group.createSpan({
			cls: "draftsnap-slider-label",
			text: `${label} ${initialValue}`,
		});
		const input = group.createEl("input", {
			type: "range",
			cls: "draftsnap-slider",
			attr: {
				min: "0",
				max: "100",
				value: String(initialValue),
			},
		});
		input.addEventListener("input", () => {
			const v = Number(input.value);
			lbl.setText(`${label} ${v}`);
			onChange(v);
		});
	}
}
