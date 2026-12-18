import {
	Editor,
	EditorPosition,
	MarkdownView,
	normalizePath,
	Plugin,
	TFile,
} from "obsidian";
import { DEFAULT_SETTINGS, DraftSnapSettings } from "./types";
import { triggerImageInput } from "./ui/cameraTrigger";
import { DraftSnapModal } from "./ui/draftModal";
import { DraftSnapSettingTab } from "./ui/settingTab";

interface InsertionAnchor {
	file: TFile | null;
	cursor: EditorPosition | null;
}

export default class DraftSnapPlugin extends Plugin {
	settings: DraftSnapSettings = DEFAULT_SETTINGS;

	async onload(): Promise<void> {
		await this.loadSettings();

		// 1. Sidebar / Mobile Ribbon Camera Icon -> Directly opens system camera!
		this.addRibbonIcon("camera", "拍草稿插入笔记 (DraftSnap)", () => {
			this.startCaptureFlow("camera");
		});

		// 2. Commands (can also be pinned to Obsidian Mobile Editor Toolbar above keyboard!)
		this.addCommand({
			id: "capture-draft-camera",
			name: "拍照扫描或识别手写草稿（唤起相机）",
			icon: "camera",
			callback: () => {
				this.startCaptureFlow("camera");
			},
		});

		this.addCommand({
			id: "import-draft-gallery",
			name: "从相册选择草稿图片扫描或转富文本",
			icon: "image",
			callback: () => {
				this.startCaptureFlow("gallery");
			},
		});

		// 3. Settings Tab
		this.addSettingTab(new DraftSnapSettingTab(this.app, this));
	}

	onunload(): void {}

	async loadSettings(): Promise<void> {
		this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
	}

	async saveSettings(): Promise<void> {
		await this.saveData(this.settings);
	}

	/**
	 * Records current note & cursor BEFORE launching the phone camera app,
	 * then immediately opens native camera / file picker synchronously inside user tap stack.
	 */
	private startCaptureFlow(mode: "camera" | "gallery"): void {
		const anchor = this.captureCurrentAnchor();

		triggerImageInput(mode, (file) => {
			const modal = new DraftSnapModal(this.app, file, {
				getSettings: () => this.settings,
				getActiveSourcePath: () => anchor.file?.path || this.app.workspace.getActiveFile()?.path || "",
				onInsertImage: async (buffer, mimeType) => {
					await this.insertScannedImageAtAnchor(anchor, buffer, mimeType);
				},
				onInsertMarkdown: async (markdown) => {
					await this.insertTextAtAnchor(anchor, markdown);
				},
				onOpenSettings: () => {
					// Open Obsidian Settings directly to DraftSnap tab
					const appWithSetting = this.app as unknown as {
						setting?: { open: () => void; openTabById: (id: string) => void };
					};
					if (appWithSetting.setting) {
						appWithSetting.setting.open();
						appWithSetting.setting.openTabById(this.manifest.id);
					}
				},
			});
			modal.open();
		});
	}

	private captureCurrentAnchor(): InsertionAnchor {
		const mdView = this.app.workspace.getActiveViewOfType(MarkdownView);
		if (mdView && mdView.file) {
			return {
				file: mdView.file,
				cursor: mdView.editor.getCursor(),
			};
		}
		return {
			file: this.app.workspace.getActiveFile(),
			cursor: null,
		};
	}

	private async insertScannedImageAtAnchor(
		anchor: InsertionAnchor,
		buffer: ArrayBuffer,
		mimeType: "image/png" | "image/jpeg"
	): Promise<void> {
		const ext = mimeType === "image/jpeg" ? "jpg" : "png";
		const filename = `draft_${formatTimestamp()}.${ext}`;
		const targetNote = await this.ensureTargetMarkdownFile(anchor.file);

		const attachmentPath = await this.app.fileManager.getAvailablePathForAttachment(
			filename,
			targetNote.path
		);
		const createdImgFile = await this.app.vault.createBinary(
			normalizePath(attachmentPath),
			buffer
		);

		const widthAlias = this.settings.defaultImageWidth?.trim() || undefined;
		let linkText = this.app.fileManager.generateMarkdownLink(
			createdImgFile,
			targetNote.path,
			undefined,
			widthAlias
		);
		if (!linkText.startsWith("!")) {
			linkText = `!${linkText}`;
		}

		await this.insertTextIntoFile({ file: targetNote, cursor: anchor.cursor }, linkText);
	}

	private async insertTextAtAnchor(anchor: InsertionAnchor, markdown: string): Promise<void> {
		const targetNote = await this.ensureTargetMarkdownFile(anchor.file);
		await this.insertTextIntoFile({ file: targetNote, cursor: anchor.cursor }, markdown);
	}

	private async ensureTargetMarkdownFile(candidate: TFile | null): Promise<TFile> {
		const activeNow = this.app.workspace.getActiveFile();
		if (activeNow && activeNow.extension === "md") {
			return activeNow;
		}
		if (candidate && candidate.extension === "md") {
			return candidate;
		}

		// No markdown note open: create a fresh draft note automatically
		const newNoteName = normalizePath(`草稿笔记_${formatTimestamp()}.md`);
		const created = await this.app.vault.create(newNoteName, "");
		const leaf = this.app.workspace.getLeaf(false);
		await leaf.openFile(created);
		return created;
	}

	private async insertTextIntoFile(
		anchor: { file: TFile; cursor: EditorPosition | null },
		content: string
	): Promise<void> {
		// Try active MarkdownView first if it matches our target file
		let mdView = this.app.workspace.getActiveViewOfType(MarkdownView);
		if (!mdView || mdView.file?.path !== anchor.file.path) {
			// Find any open leaf holding anchor.file, or open it
			const leaves = this.app.workspace.getLeavesOfType("markdown");
			for (const leaf of leaves) {
				const v = leaf.view;
				if (v instanceof MarkdownView && v.file?.path === anchor.file.path) {
					this.app.workspace.setActiveLeaf(leaf, { focus: true });
					mdView = v;
					break;
				}
			}
		}

		if (mdView && mdView.file?.path === anchor.file.path) {
			this.insertIntoEditor(mdView.editor, content, anchor.cursor);
			return;
		}

		// Fallback: append via vault.process and open file
		await this.app.vault.process(anchor.file, (existing) => {
			if (!existing.trim()) return content + "\n";
			const sep = existing.endsWith("\n\n") ? "" : existing.endsWith("\n") ? "\n" : "\n\n";
			return `${existing}${sep}${content}\n`;
		});
		const leaf = this.app.workspace.getLeaf(false);
		await leaf.openFile(anchor.file);
	}

	private insertIntoEditor(
		editor: Editor,
		content: string,
		fallbackCursor: EditorPosition | null
	): void {
		const pos = editor.getCursor() ?? fallbackCursor ?? { line: editor.lastLine(), ch: 0 };
		const currentLineText = editor.getLine(pos.line) ?? "";

		// If content contains display blocks ($$) or headings/lists and cursor is mid-text on a non-empty line,
		// automatically pad a leading newline so block Markdown/MathJax renders cleanly!
		const needsBlockLineBreak =
			pos.ch > 0 &&
			currentLineText.slice(0, pos.ch).trim().length > 0 &&
			(/\$\$|^#{1,6}\s|^[-*+]\s|^>\s|^```/m.test(content) || content.includes("\n"));

		const prefix = needsBlockLineBreak ? "\n\n" : "";
		const suffix = content.endsWith("\n") ? "" : "\n";
		const payload = `${prefix}${content}${suffix}`;

		editor.replaceRange(payload, pos);

		// Move cursor to the end of inserted content
		const insertedLines = payload.split("\n");
		const endLine = pos.line + insertedLines.length - 1;
		const endCh =
			insertedLines.length === 1
				? pos.ch + insertedLines[0].length
				: insertedLines[insertedLines.length - 1].length;
		editor.setCursor({ line: endLine, ch: endCh });
		editor.focus();
	}
}

function formatTimestamp(): string {
	const d = new Date();
	const pad = (n: number) => String(n).padStart(2, "0");
	return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(
		d.getMinutes()
	)}${pad(d.getSeconds())}`;
}
