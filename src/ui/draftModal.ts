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
import { enhanceDocumentRGBA } from "../scanner/docEnhancer";
import {
	createFullQuad,
	detectDocumentQuad,
	isFullAxisAlignedQuad,
	orderQuadClockwise,
	warpPerspectiveRGBA,
} from "../scanner/perspective";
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
type RichTextSubTab = "preview" | "chat" | "source";

type DragHandleKind =
	| { type: "corner"; index: 0 | 1 | 2 | 3 }
	| { type: "edge"; edgeIndex: 0 | 1 | 2 | 3 };

export interface DraftVersionItem {
	versionNumber: number;
	userInstruction: string;
	markdown: string;
	createdAt: string;
	autoRepaired: boolean;
}

const QUICK_PROMPT_CHIPS: Array<{ label: string; prompt: string }> = [
	{
		label: "大括号→层级列表",
		prompt: "把草稿中用于文字或概念分类的大括号统一转为清晰的 Obsidian 多级缩进列表（加粗分类标题），仅纯数学方程组保留 cases 公式。",
	},
	{
		label: "大括号→cases公式",
		prompt: "把草稿中的大括号分类结构统一转为块级 $$\\begin{cases} ... \\end{cases}$$ 公式组（所有中文包裹 \\text{}）。",
	},
	{
		label: "大括号→Mermaid导图",
		prompt: "把草稿中的大括号树状分类结构转化为 ```mermaid\\nflowchart LR\\n...\\n``` 思维导图代码块，并在下方保留核心公式。",
	},
	{
		label: "整理为Callout卡片",
		prompt: "将内容整理进结构化的 Obsidian Callout 卡片（如 > [!note] 标题），块内多行 $$ 公式每一行开头保留 > 前缀。",
	},
	{
		label: "理顺并精简推导",
		prompt: "保持所有公式与符号准确不变，理顺手写推导逻辑顺序，去除涂改碎语，添加清晰小标题。",
	},
];

export class DraftSnapModal extends Modal {
	private callbacks: DraftSnapModalCallbacks;
	private initialFile: File;
	private renderComponent: Component;

	// Stage 1: Scan & Crop state
	private workingCanvas: HTMLCanvasElement | null = null;
	private quad: NormalizedQuad = createFullQuad();
	private scanOptions: ScanEnhanceOptions;
	private stage: WorkbenchStage = "scan";
	private scanSubTab: ScanSubTab = "crop";

	// Cached warped RGBA buffer for smooth slider response
	private cachedWarpedRgba: Uint8ClampedArray | null = null;
	private cachedWarpedW = 0;
	private cachedWarpedH = 0;
	private cachedQuadSignature = "";
	private previewCanvas: HTMLCanvasElement | null = null;
	private previewImgWrapEl: HTMLElement | null = null;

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

	// Stage 2: Conversational Multi-Version AI Rich Text state
	private richSubTab: RichTextSubTab = "preview";
	private versions: DraftVersionItem[] = [];
	private selectedVersionIdx = -1;
	private pendingPromptInput = "";
	private visionImageUrl = "";
	private visionImageDirty = true; // Re-generates scanned image thumbnail whenever user edits crop/filter in Stage 1
	private showReferenceImage = false;

	private isBusy = false;
	private busyMessage = "";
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
			this.setBusy(true, "正在加载草稿图像...");
			const maxDim = this.callbacks.getSettings().maxWorkingDimension || 2200;
			this.workingCanvas = await loadImageToCanvas(file, maxDim);
			this.invalidateWarpedCache();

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
		this.visionImageDirty = true;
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

	private getSelectedVersion(): DraftVersionItem | null {
		if (
			this.selectedVersionIdx >= 0 &&
			this.selectedVersionIdx < this.versions.length
		) {
			return this.versions[this.selectedVersionIdx];
		}
		return null;
	}

	/**
	 * Ensures `this.visionImageUrl` reflects the latest crop & CamScanner filter adjustments from Stage 1
	 * without making any network calls.
	 */
	private ensureVisionSnapshotReady(): void {
		if (!this.workingCanvas) return;
		if (!this.visionImageDirty && this.visionImageUrl) return;

		const effectiveOpts: ScanEnhanceOptions =
			this.scanOptions.preset === "original"
				? { preset: "magic", ...PRESET_DEFAULT_PARAMS.magic }
				: this.scanOptions;
		const cleanCanvas = renderScannedCanvas(
			this.workingCanvas,
			this.quad,
			effectiveOpts,
			1800
		);
		this.visionImageUrl = canvasToVisionDataUrl(cleanCanvas, 1800);
		this.visionImageDirty = false;
	}

	private renderUI(): void {
		if (this.resizeObserver) {
			this.resizeObserver.disconnect();
			this.resizeObserver = null;
		}

		const { contentEl } = this;
		contentEl.empty();

		// Compact Top Header
		const header = contentEl.createDiv({ cls: "draftsnap-header" });
		const titleArea = header.createDiv({ cls: "draftsnap-title-group" });
		const iconSpan = titleArea.createSpan({ cls: "draftsnap-logo-icon" });
		setIcon(iconSpan, this.stage === "scan" ? "scan" : "sparkles");
		titleArea.createSpan({
			cls: "draftsnap-title",
			text: this.stage === "scan" ? "草稿裁剪与扫描修改区" : "AI 富文本对话与多版精修",
		});

		const headerActions = header.createDiv({ cls: "draftsnap-header-actions" });
		const settingsBtn = headerActions.createEl("button", {
			cls: "clickable-icon draftsnap-icon-btn",
			attr: { "aria-label": "打开大模型设置" },
		});
		setIcon(settingsBtn, "settings");
		settingsBtn.addEventListener("click", () => this.callbacks.onOpenSettings());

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

		if (this.isBusy) {
			const overlay = contentEl.createDiv({ cls: "draftsnap-busy-overlay" });
			const card = overlay.createDiv({ cls: "draftsnap-busy-card" });
			card.createDiv({ cls: "draftsnap-spinner" });
			card.createDiv({ cls: "draftsnap-busy-text", text: this.busyMessage || "处理中..." });
		}
	}

	// =========================================================================
	// STAGE 1: SCAN & CROP MODIFICATION AREA (修改区)
	// =========================================================================

	private renderScanStage(root: HTMLElement): void {
		const topBar = root.createDiv({ cls: "draftsnap-subbar" });

		const segGroup = topBar.createDiv({ cls: "draftsnap-segmented" });
		const cropTabBtn = segGroup.createEl("button", {
			cls: `draftsnap-seg-btn ${this.scanSubTab === "crop" ? "is-active" : ""}`,
			text: "1.裁剪透视",
		});
		cropTabBtn.addEventListener("click", () => {
			this.scanSubTab = "crop";
			this.renderUI();
		});

		const enhanceTabBtn = segGroup.createEl("button", {
			cls: `draftsnap-seg-btn ${this.scanSubTab === "enhance" ? "is-active" : ""}`,
			text: "2.扫描缩放",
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
		this.createSmallToolBtn(toolsRow, "rotate-cw", "旋转", () => {
			if (!this.workingCanvas) return;
			this.workingCanvas = rotateCanvas90CW(this.workingCanvas);
			this.invalidateWarpedCache();
			this.quad = orderQuadClockwise([
				{ x: 1 - this.quad[3].y, y: this.quad[3].x },
				{ x: 1 - this.quad[0].y, y: this.quad[0].x },
				{ x: 1 - this.quad[1].y, y: this.quad[1].x },
				{ x: 1 - this.quad[2].y, y: this.quad[2].x },
			]);
			this.renderUI();
		});

		if (this.scanSubTab === "crop") {
			this.createSmallToolBtn(toolsRow, "scan-line", "寻边", () => {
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
			this.createSmallToolBtn(toolsRow, "minimize-2", "复位", () => {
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
				this.visionImageDirty = true;
				this.scanSubTab = "enhance";
				this.renderUI();
			});
		}

		if (this.scanSubTab === "enhance" && this.scanOptions.preset !== "original") {
			const slidersRow = filterPanel.createDiv({ cls: "draftsnap-sliders-row" });

			this.createCompactSlider(
				slidersRow,
				"去阴影",
				this.scanOptions.whitenStrength,
				(val) => {
					this.scanOptions.whitenStrength = val;
					this.visionImageDirty = true;
					this.schedulePreviewRefresh();
				}
			);

			this.createCompactSlider(
				slidersRow,
				"加深",
				this.scanOptions.contrastStrength,
				(val) => {
					this.scanOptions.contrastStrength = val;
					this.visionImageDirty = true;
					this.schedulePreviewRefresh();
				}
			);

			const aiTuneBtn = slidersRow.createEl("button", {
				cls: "draftsnap-chip-btn draftsnap-ai-tune-btn",
				text: "🪄 AI调参",
			});
			aiTuneBtn.addEventListener("click", () => this.runAIScanParameterTuning());
		} else if (this.scanSubTab === "crop") {
			const hintEl = filterPanel.createDiv({ cls: "draftsnap-crop-hint" });
			hintEl.setText("拖动四角可梯形拉正（带放大镜），点上方滤镜预览全能扫描效果。");
		}

		// Bottom Two Purple Primary Buttons (Strictly Equal 50/50 Grid, Zero Overflow)
		const footer = root.createDiv({ cls: "draftsnap-footer" });

		const insertImgBtn = footer.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-purple",
		});
		const imgIcon = insertImgBtn.createSpan({ cls: "draftsnap-btn-icon" });
		setIcon(imgIcon, "image-down");
		insertImgBtn.createSpan({ cls: "draftsnap-btn-label", text: "直接插入扫描图" });
		insertImgBtn.addEventListener("click", () => this.handleExportAndInsertImage());

		const enterRichTextBtn = footer.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-purple",
		});
		const aiIcon = enterRichTextBtn.createSpan({ cls: "draftsnap-btn-icon" });
		setIcon(aiIcon, "message-square-plus");
		enterRichTextBtn.createSpan({
			cls: "draftsnap-btn-label",
			text: this.versions.length > 0 ? `AI 富文本 (${this.versions.length}版)` : "AI 富文本对话",
		});
		// Enters conversational AI workbench WAITING to send (does NOT auto-fire API!)
		enterRichTextBtn.addEventListener("click", () => {
			this.ensureVisionSnapshotReady();
			this.stage = "richtext";
			this.renderUI();
		});
	}

	// =========================================================================
	// STAGE 2: AI CONVERSATIONAL WORKBENCH + MULTI-VERSION PICKER
	// =========================================================================

	private renderRichTextStage(root: HTMLElement): void {
		this.ensureVisionSnapshotReady();
		const selectedVer = this.getSelectedVersion();

		// Subbar: View Mode Tabs + Reference Draft Toggle + Copy
		const topBar = root.createDiv({ cls: "draftsnap-subbar" });

		if (this.versions.length > 0) {
			const segGroup = topBar.createDiv({ cls: "draftsnap-segmented" });

			const previewTabBtn = segGroup.createEl("button", {
				cls: `draftsnap-seg-btn ${this.richSubTab === "preview" ? "is-active" : ""}`,
				text: "👁️ 预览",
			});
			previewTabBtn.addEventListener("click", () => {
				this.richSubTab = "preview";
				this.renderUI();
			});

			const chatTabBtn = segGroup.createEl("button", {
				cls: `draftsnap-seg-btn ${this.richSubTab === "chat" ? "is-active" : ""}`,
				text: `💬 历史(${this.versions.length})`,
			});
			chatTabBtn.addEventListener("click", () => {
				this.richSubTab = "chat";
				this.renderUI();
			});

			const sourceTabBtn = segGroup.createEl("button", {
				cls: `draftsnap-seg-btn ${this.richSubTab === "source" ? "is-active" : ""}`,
				text: "✏️ 源码",
			});
			sourceTabBtn.addEventListener("click", () => {
				this.richSubTab = "source";
				this.renderUI();
			});
		} else {
			topBar.createSpan({
				cls: "draftsnap-waiting-badge",
				text: "✨ 待发送：可先输入排版要求，或直接点击发送开始识别",
			});
		}

		const rightTools = topBar.createDiv({ cls: "draftsnap-tool-chips" });
		const refToggleBtn = rightTools.createEl("button", {
			cls: `draftsnap-chip-btn ${this.showReferenceImage ? "is-active" : ""}`,
			text: this.showReferenceImage ? "收起草稿" : "查看草稿",
		});
		refToggleBtn.addEventListener("click", () => {
			this.showReferenceImage = !this.showReferenceImage;
			this.renderUI();
		});

		if (selectedVer) {
			this.createSmallToolBtn(rightTools, "copy", "复制此版", async () => {
				await navigator.clipboard.writeText(selectedVer.markdown);
				new Notice(`已复制第 ${selectedVer.versionNumber} 版 Markdown`);
			});
		}

		// Multi-Version Selector Pill Bar (Freely select ANY generated version V1, V2, V3...)
		if (this.versions.length > 0) {
			const verBar = root.createDiv({ cls: "draftsnap-version-bar" });
			verBar.createSpan({ cls: "draftsnap-version-bar-label", text: "选择版本：" });
			const verList = verBar.createDiv({ cls: "draftsnap-version-pills" });

			this.versions.forEach((v, idx) => {
				const isCurrent = idx === this.selectedVersionIdx;
				const pill = verList.createEl("button", {
					cls: `draftsnap-version-pill ${isCurrent ? "is-selected" : ""}`,
					text: `第 ${v.versionNumber} 版`,
					attr: {
						title: `${v.createdAt} - ${v.userInstruction}`,
					},
				});
				pill.addEventListener("click", () => {
					this.selectedVersionIdx = idx;
					if (this.richSubTab === "chat") {
						this.richSubTab = "preview";
					}
					this.renderUI();
				});
			});
		}

		// Collapsible Reference Image Strip
		if ((this.showReferenceImage || this.versions.length === 0) && this.visionImageUrl) {
			const refBox = root.createDiv({
				cls: `draftsnap-ref-image-box ${this.versions.length === 0 ? "is-initial" : ""}`,
			});
			refBox.createEl("img", {
				cls: "draftsnap-ref-img",
				attr: { src: this.visionImageUrl, alt: "待识别扫描草稿" },
			});
		}

		const errorBannerHost = root.createDiv({ cls: "draftsnap-error-banner-host" });

		// Center Body
		const mainArea = root.createDiv({ cls: "draftsnap-richtext-body" });

		if (this.versions.length === 0) {
			// Waiting-to-send empty conversational welcome card
			const welcome = mainArea.createDiv({ cls: "draftsnap-chat-welcome" });
			welcome.createEl("div", {
				cls: "draftsnap-welcome-title",
				text: "草稿扫描图已就绪，等待你的指令",
			});
			welcome.createEl("div", {
				cls: "draftsnap-welcome-desc",
				text: "你可以先在下方输入补充说明（或点选快捷标签），再点「发送」；不填直接点「发送」则自动按标准 Obsidian 公式与大括号规范识别全文。生成后可多轮精修，并自由挑选任意一版插入笔记。",
			});
		} else if (this.richSubTab === "chat") {
			// Full Multi-Turn Conversation Timeline with Per-Version Pick & Insert buttons
			const timeline = mainArea.createDiv({ cls: "draftsnap-chat-timeline" });
			this.versions.forEach((ver, idx) => {
				const isSelected = idx === this.selectedVersionIdx;
				const turnGroup = timeline.createDiv({ cls: "draftsnap-turn-group" });

				// User instruction bubble
				const userBubble = turnGroup.createDiv({ cls: "draftsnap-bubble-user" });
				userBubble.createSpan({
					cls: "draftsnap-bubble-meta",
					text: `你 · ${ver.createdAt}`,
				});
				userBubble.createDiv({
					cls: "draftsnap-bubble-text",
					text: ver.userInstruction,
				});

				// Assistant version card
				const aiCard = turnGroup.createDiv({
					cls: `draftsnap-version-card ${isSelected ? "is-selected" : ""}`,
				});
				const cardHead = aiCard.createDiv({ cls: "draftsnap-version-card-head" });
				cardHead.createSpan({
					cls: "draftsnap-version-card-title",
					text: `✨ 第 ${ver.versionNumber} 版 ${isSelected ? "（当前选中）" : ""}`,
				});

				const cardBtns = cardHead.createDiv({ cls: "draftsnap-version-card-actions" });
				const previewThisBtn = cardBtns.createEl("button", {
					cls: "draftsnap-chip-btn",
					text: "预览此版",
				});
				previewThisBtn.addEventListener("click", () => {
					this.selectedVersionIdx = idx;
					this.richSubTab = "preview";
					this.renderUI();
				});

				const useThisBtn = cardBtns.createEl("button", {
					cls: "draftsnap-chip-btn is-active",
					text: "插入此版",
				});
				useThisBtn.addEventListener("click", () => {
					void this.insertVersionToNote(ver);
				});

				const snippet = aiCard.createEl("pre", { cls: "draftsnap-version-snippet" });
				snippet.setText(
					ver.markdown.length > 260
						? ver.markdown.slice(0, 260) + "\n..."
						: ver.markdown
				);
			});
		} else if (this.richSubTab === "preview" && selectedVer) {
			const verNote = mainArea.createDiv({ cls: "draftsnap-current-ver-banner" });
			verNote.setText(
				`当前预览：第 ${selectedVer.versionNumber} 版（指令：${selectedVer.userInstruction}）`
			);
			const renderedBox = mainArea.createDiv({
				cls: "draftsnap-markdown-preview markdown-rendered",
			});
			void this.renderObsidianPreviewAndVerifyMath(renderedBox, errorBannerHost, selectedVer);
		} else if (this.richSubTab === "source" && selectedVer) {
			const verNote = mainArea.createDiv({ cls: "draftsnap-current-ver-banner" });
			verNote.setText(`正在编辑第 ${selectedVer.versionNumber} 版 Markdown 源码（修改实时保存在此版中）`);
			const textarea = mainArea.createEl("textarea", {
				cls: "draftsnap-source-editor",
				attr: {
					spellcheck: "false",
					placeholder: "在此直接手动微调当前版本的 Markdown 与 LaTeX 公式...",
				},
			});
			textarea.value = selectedVer.markdown;
			textarea.addEventListener("input", () => {
				selectedVer.markdown = textarea.value;
			});
		}

		// Conversational Input & Quick Chips Panel
		const aiTweakPanel = root.createDiv({ cls: "draftsnap-ai-panel" });

		const quickChipsRow = aiTweakPanel.createDiv({ cls: "draftsnap-quick-chips" });
		for (const item of QUICK_PROMPT_CHIPS) {
			const chip = quickChipsRow.createEl("button", {
				cls: "draftsnap-quick-pill",
				text: `+ ${item.label}`,
				attr: { title: "点击填入输入框，可继续补充后再点发送" },
			});
			chip.addEventListener("click", () => {
				this.pendingPromptInput = this.pendingPromptInput.trim()
					? `${this.pendingPromptInput.trim()}；${item.prompt}`
					: item.prompt;
				chatInput.value = this.pendingPromptInput;
				chatInput.focus();
			});
		}

		const chatRow = aiTweakPanel.createDiv({ cls: "draftsnap-chat-row" });
		const chatInput = chatRow.createEl("input", {
			type: "text",
			cls: "draftsnap-chat-input",
			attr: {
				placeholder:
					this.versions.length === 0
						? "可选填要求（留空点发送即默认识别全文）..."
						: `基于第 ${selectedVer?.versionNumber ?? this.versions.length} 版继续提要求生成新版...`,
			},
		});
		chatInput.value = this.pendingPromptInput;
		chatInput.addEventListener("input", () => {
			this.pendingPromptInput = chatInput.value;
		});

		const sendBtn = chatRow.createEl("button", {
			cls: "draftsnap-send-btn draftsnap-btn-purple",
			text: this.versions.length === 0 ? "发送识别" : "发送精修",
		});

		const handleSend = () => {
			const rawInstruction = this.pendingPromptInput.trim();
			void this.handleSendConversationTurn(rawInstruction);
		};

		sendBtn.addEventListener("click", handleSend);
		chatInput.addEventListener("keydown", (e: KeyboardEvent) => {
			if (e.key === "Enter" && !e.isComposing) {
				e.preventDefault();
				handleSend();
			}
		});

		// Bottom Two Purple Primary Buttons (Left: Return to Modify Area; Right: Insert Selected Version / Start Send)
		const footer = root.createDiv({ cls: "draftsnap-footer" });

		const backToModifyBtn = footer.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-purple",
		});
		const backIcon = backToModifyBtn.createSpan({ cls: "draftsnap-btn-icon" });
		setIcon(backIcon, "arrow-left");
		backToModifyBtn.createSpan({ cls: "draftsnap-btn-label", text: "返回修改区" });
		backToModifyBtn.addEventListener("click", () => {
			this.stage = "scan";
			this.renderUI();
		});

		const rightActionBtn = footer.createEl("button", {
			cls: "draftsnap-btn draftsnap-btn-purple",
		});
		if (selectedVer) {
			const checkIcon = rightActionBtn.createSpan({ cls: "draftsnap-btn-icon" });
			setIcon(checkIcon, "check");
			rightActionBtn.createSpan({
				cls: "draftsnap-btn-label",
				text: `插入第 ${selectedVer.versionNumber} 版`,
			});
			rightActionBtn.addEventListener("click", () => {
				void this.insertVersionToNote(selectedVer);
			});
		} else {
			const sparkIcon = rightActionBtn.createSpan({ cls: "draftsnap-btn-icon" });
			setIcon(sparkIcon, "send");
			rightActionBtn.createSpan({
				cls: "draftsnap-btn-label",
				text: "开始 AI 识别",
			});
			rightActionBtn.addEventListener("click", handleSend);
		}
	}

	/**
	 * Executes either the initial recognition turn (creating Version 1)
	 * or a refinement turn based on the currently selected version (creating Version N+1).
	 */
	private async handleSendConversationTurn(userInstruction: string): Promise<void> {
		const settings = this.callbacks.getSettings();
		const validationErr = validateLLMSettings(settings);
		if (validationErr) {
			new Notice(validationErr);
			this.callbacks.onOpenSettings();
			return;
		}

		this.ensureVisionSnapshotReady();
		if (!this.visionImageUrl) {
			new Notice("草稿图像尚未准备好");
			return;
		}

		const baseVer = this.getSelectedVersion();
		const isFirstTurn = !baseVer;

		if (!isFirstTurn && !userInstruction) {
			new Notice("请输入本轮精修要求，或点选上方快捷标签后再发送");
			return;
		}

		const nextVerNum = this.versions.length + 1;
		const displayInstruction = isFirstTurn
			? userInstruction || "默认智能识别（公式 + 文字 + 大括号排版）"
			: `基于第 ${baseVer.versionNumber} 版：${userInstruction}`;

		try {
			this.setBusy(
				true,
				isFirstTurn
					? `正在使用 ${settings.modelName} 生成第 1 版富文本...`
					: `正在基于第 ${baseVer.versionNumber} 版精修生成第 ${nextVerNum} 版...`
			);

			let turns: ChatTurn[];
			if (isFirstTurn) {
				turns = [
					{
						role: "user",
						text: buildInitialRecognitionPrompt(userInstruction),
						imageDataUrl: this.visionImageUrl,
					},
				];
			} else {
				turns = [
					{
						role: "user",
						text: buildInitialRecognitionPrompt(),
						imageDataUrl: this.visionImageUrl,
					},
					{
						role: "assistant",
						text: baseVer.markdown,
					},
					{
						role: "user",
						text: buildRefinementPrompt(baseVer.markdown, userInstruction),
					},
				];
			}

			const rawMd = await callVisionLLM(settings, turns);
			const sanitized = sanitizeObsidianMarkdown(rawMd);

			const newVer: DraftVersionItem = {
				versionNumber: nextVerNum,
				userInstruction: displayInstruction,
				markdown: sanitized,
				createdAt: formatTimeHHMM(),
				autoRepaired: false,
			};

			this.versions.push(newVer);
			this.selectedVersionIdx = this.versions.length - 1;
			this.pendingPromptInput = "";
			this.showReferenceImage = false;
			this.richSubTab = "preview";
		} catch (err) {
			new Notice(`AI 请求失败：${err instanceof Error ? err.message : String(err)}`);
		} finally {
			this.setBusy(false);
		}
	}

	private async insertVersionToNote(ver: DraftVersionItem): Promise<void> {
		try {
			const finalClean = sanitizeObsidianMarkdown(ver.markdown);
			await this.callbacks.onInsertMarkdown(finalClean);
			new Notice(`✅ 已将第 ${ver.versionNumber} 版富文本插入当前笔记`);
			this.close();
		} catch (err) {
			new Notice(`插入笔记失败：${err instanceof Error ? err.message : String(err)}`);
		}
	}

	private async renderObsidianPreviewAndVerifyMath(
		container: HTMLElement,
		bannerHost: HTMLElement,
		ver: DraftVersionItem
	): Promise<void> {
		container.empty();
		bannerHost.empty();

		const sourcePath = this.callbacks.getActiveSourcePath();
		await MarkdownRenderer.render(
			this.app,
			ver.markdown || "*（暂无内容）*",
			container,
			sourcePath,
			this.renderComponent
		);

		await new Promise((r) => window.setTimeout(r, 80));

		const errorNodes = Array.from(
			container.querySelectorAll("mjx-merror, .math-error, span.mjx-error")
		);
		const brokenSnippets = errorNodes
			.map((el) => (el.getAttribute("title") || el.textContent || "").trim())
			.filter(Boolean);

		if (brokenSnippets.length > 0) {
			if (!ver.autoRepaired && !this.isBusy) {
				ver.autoRepaired = true;
				void this.repairMathForVersion(ver, brokenSnippets);
				return;
			}

			const warnBar = bannerHost.createDiv({ cls: "draftsnap-math-warn" });
			warnBar.createSpan({
				text: `⚠️ 第 ${ver.versionNumber} 版检测到 ${brokenSnippets.length} 处公式语法异常`,
			});
			const fixBtn = warnBar.createEl("button", {
				cls: "draftsnap-chip-btn",
				text: "🔧 AI 修复此版公式",
			});
			fixBtn.addEventListener("click", () => {
				void this.repairMathForVersion(ver, brokenSnippets);
			});
		}
	}

	private async repairMathForVersion(
		ver: DraftVersionItem,
		brokenSnippets: string[]
	): Promise<void> {
		const settings = this.callbacks.getSettings();
		try {
			this.setBusy(true, `正在自动修复第 ${ver.versionNumber} 版的 LaTeX 公式语法...`);
			const repairPrompt = buildMathErrorRepairPrompt(ver.markdown, brokenSnippets);
			const turns: ChatTurn[] = [
				...(this.visionImageUrl
					? [
							{
								role: "user" as const,
								text: buildInitialRecognitionPrompt(),
								imageDataUrl: this.visionImageUrl,
							},
						]
					: []),
				{ role: "assistant", text: ver.markdown },
				{ role: "user", text: repairPrompt },
			];
			const repairedRaw = await callVisionLLM(settings, turns);
			ver.markdown = sanitizeObsidianMarkdown(repairedRaw);
			new Notice(`已自动修复第 ${ver.versionNumber} 版公式语法`);
		} catch (err) {
			new Notice(`公式自动修复未成功，可切换源码微调：${err instanceof Error ? err.message : String(err)}`);
		} finally {
			this.setBusy(false);
		}
	}

	// =========================================================================
	// ENHANCE PREVIEW ZOOM / PAN & CROP CANVAS LOGIC
	// =========================================================================

	private mountEnhancedPreviewViewport(viewport: HTMLElement): void {
		viewport.addClass("is-zoomable");
		const wrap = viewport.createDiv({ cls: "draftsnap-preview-canvas-wrap" });
		this.previewImgWrapEl = wrap;

		this.previewCanvas = wrap.createEl("canvas", { cls: "draftsnap-enhanced-canvas" });
		this.refreshEnhancedPreviewSync();
		this.applyPreviewTransform();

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
		const quadSig =
			JSON.stringify(this.quad) + `_${this.workingCanvas.width}x${this.workingCanvas.height}`;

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
				new ImageData(
					new Uint8ClampedArray(enhanced),
					this.cachedWarpedW,
					this.cachedWarpedH
				),
				0,
				0
			);
		}
	}

	private mountInteractiveCropCanvas(viewport: HTMLElement): void {
		const canvas = viewport.createEl("canvas", { cls: "draftsnap-crop-canvas" });
		this.cropCanvasEl = canvas;

		const resizeAndDraw = () => {
			if (!this.cropCanvasEl) return;
			const rect = viewport.getBoundingClientRect();
			const dpr = window.devicePixelRatio || 1;
			const cssW = Math.max(200, Math.floor(rect.width));
			const cssH = Math.max(180, Math.floor(rect.height));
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

		const pad = Platform.isMobile ? 18 : 20;
		const availW = Math.max(40, cssW - pad * 2);
		const availH = Math.max(40, cssH - pad * 2);
		const scale = Math.min(availW / src.width, availH / src.height);
		const drawW = src.width * scale;
		const drawH = src.height * scale;
		const offsetX = (cssW - drawW) * 0.5;
		const offsetY = (cssH - drawH) * 0.5;

		this.cropLayout = { offsetX, offsetY, drawW, drawH };

		ctx.drawImage(src, offsetX, offsetY, drawW, drawH);

		const pts = this.quad.map((p) => ({
			x: offsetX + p.x * drawW,
			y: offsetY + p.y * drawH,
		}));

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

		ctx.strokeStyle = "#a855f7";
		ctx.lineWidth = 2.4;
		ctx.beginPath();
		ctx.moveTo(pts[0].x, pts[0].y);
		ctx.lineTo(pts[1].x, pts[1].y);
		ctx.lineTo(pts[2].x, pts[2].y);
		ctx.lineTo(pts[3].x, pts[3].y);
		ctx.closePath();
		ctx.stroke();

		for (let i = 0; i < 4; i++) {
			const j = (i + 1) % 4;
			const mx = (pts[i].x + pts[j].x) * 0.5;
			const my = (pts[i].y + pts[j].y) * 0.5;
			const isActive = this.activeDrag?.type === "edge" && this.activeDrag.edgeIndex === i;

			ctx.beginPath();
			ctx.arc(mx, my, isActive ? 7.5 : 5.5, 0, Math.PI * 2);
			ctx.fillStyle = isActive ? "#9333ea" : "#ffffff";
			ctx.fill();
			ctx.lineWidth = 2;
			ctx.strokeStyle = "#9333ea";
			ctx.stroke();
		}

		const cornerR = Platform.isMobile ? 10 : 8.5;
		for (let i = 0; i < 4; i++) {
			const isActive = this.activeDrag?.type === "corner" && this.activeDrag.index === i;
			ctx.beginPath();
			ctx.arc(pts[i].x, pts[i].y, isActive ? cornerR + 3 : cornerR, 0, Math.PI * 2);
			ctx.fillStyle = isActive ? "rgba(168, 85, 247, 0.35)" : "rgba(255, 255, 255, 0.92)";
			ctx.fill();
			ctx.lineWidth = 3;
			ctx.strokeStyle = "#9333ea";
			ctx.stroke();

			ctx.beginPath();
			ctx.arc(pts[i].x, pts[i].y, 2.5, 0, Math.PI * 2);
			ctx.fillStyle = "#6b21a8";
			ctx.fill();
		}

		if (this.activeDrag && this.activeDrag.type === "corner") {
			const cornerNorm = this.quad[this.activeDrag.index];
			const cornerCss = pts[this.activeDrag.index];
			const loupeR = 46;
			const loupeCx =
				cornerCss.x < cssW * 0.45 && cornerCss.y < cssH * 0.45
					? cssW - loupeR - 12
					: loupeR + 12;
			const loupeCy = loupeR + 12;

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

			ctx.strokeStyle = "#a855f7";
			ctx.lineWidth = 1.6;
			ctx.beginPath();
			ctx.moveTo(loupeCx - 14, loupeCy);
			ctx.lineTo(loupeCx + 14, loupeCy);
			ctx.moveTo(loupeCx, loupeCy - 14);
			ctx.lineTo(loupeCx, loupeCy + 14);
			ctx.stroke();
			ctx.restore();

			ctx.beginPath();
			ctx.arc(loupeCx, loupeCy, loupeR, 0, Math.PI * 2);
			ctx.lineWidth = 3;
			ctx.strokeStyle = "#ffffff";
			ctx.stroke();
		}

		ctx.restore();
	}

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
只输出 JSON。`,
					},
				],
				"You are an image document scanner calibration assistant. Output valid JSON only."
			);

			const jsonMatch = reply.match(/\{[\s\S]*?\}/);
			if (jsonMatch) {
				const parsed = JSON.parse(jsonMatch[0]);
				const validPresets: ScanFilterPreset[] = ["magic", "lighten", "bw"];
				const p: ScanFilterPreset = validPresets.includes(parsed.preset)
					? parsed.preset
					: "magic";
				this.scanOptions = {
					preset: p,
					whitenStrength: Math.max(25, Math.min(95, Number(parsed.whitenStrength) || 72)),
					contrastStrength: Math.max(
						20,
						Math.min(95, Number(parsed.contrastStrength) || 68)
					),
					sharpenStrength: Math.max(
						20,
						Math.min(85, Number(parsed.sharpenStrength) || 60)
					),
				};
				this.visionImageDirty = true;
				new Notice("已应用 AI 推荐扫描参数");
			}
		} catch (e) {
			new Notice(`AI 调参失败：${e instanceof Error ? e.message : String(e)}`);
		} finally {
			this.setBusy(false);
		}
	}

	private async handleExportAndInsertImage(): Promise<void> {
		if (!this.workingCanvas) return;
		try {
			this.setBusy(true, "正在生成高清扫描图并写入笔记...");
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

function formatTimeHHMM(): string {
	const d = new Date();
	const pad = (n: number) => String(n).padStart(2, "0");
	return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}
