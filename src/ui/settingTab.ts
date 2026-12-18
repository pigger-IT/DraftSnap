import { App, Notice, PluginSettingTab, Setting } from "obsidian";
import { resolveApiEndpoint, testLLMConnection } from "../ai/llmClient";
import type DraftSnapPlugin from "../main";
import { LLMProviderType, ScanFilterPreset } from "../types";

export class DraftSnapSettingTab extends PluginSettingTab {
	plugin: DraftSnapPlugin;

	constructor(app: App, plugin: DraftSnapPlugin) {
		super(app, plugin);
		this.plugin = plugin;
	}

	display(): void {
		const { containerEl } = this;
		containerEl.empty();

		containerEl.createEl("h2", { text: "DraftSnap 拍草稿 - 大模型配置" });

		let urlDescEl: HTMLElement | null = null;
		const updateResolvedUrlHint = () => {
			if (!urlDescEl) return;
			const resolved = resolveApiEndpoint(
				this.plugin.settings.apiUrl,
				this.plugin.settings.providerType
			);
			urlDescEl.setText(`填写基础地址或完整接口地址均可。当前实际请求端点：${resolved}`);
		};

		new Setting(containerEl)
			.setName("接口类型")
			.setDesc("选择 GPT（所有 OpenAI 兼容格式接口）或 Claude（Anthropic 格式接口）")
			.addDropdown((drop) =>
				drop
					.addOption("gpt", "GPT（OpenAI 兼容类型）")
					.addOption("claude", "Claude（Anthropic 类型）")
					.setValue(this.plugin.settings.providerType)
					.onChange(async (value) => {
						const nextType = value as LLMProviderType;
						const prevUrl = this.plugin.settings.apiUrl.trim();
						this.plugin.settings.providerType = nextType;

						if (
							nextType === "claude" &&
							(!prevUrl || prevUrl === "https://api.openai.com/v1")
						) {
							this.plugin.settings.apiUrl = "https://api.anthropic.com";
						} else if (
							nextType === "gpt" &&
							(!prevUrl || prevUrl === "https://api.anthropic.com")
						) {
							this.plugin.settings.apiUrl = "https://api.openai.com/v1";
						}

						await this.plugin.saveSettings();
						this.display();
					})
			);

		new Setting(containerEl)
			.setName("模型名称")
			.setDesc("需要支持视觉识图（Vision）的模型，例如 gpt-4o、claude-3-7-sonnet-latest、qwen-vl-max 等")
			.addText((text) =>
				text
					.setPlaceholder(
						this.plugin.settings.providerType === "claude"
							? "claude-3-7-sonnet-latest"
							: "gpt-4o"
					)
					.setValue(this.plugin.settings.modelName)
					.onChange(async (value) => {
						this.plugin.settings.modelName = value.trim();
						await this.plugin.saveSettings();
					})
			);

		const urlSetting = new Setting(containerEl)
			.setName("URL")
			.addText((text) => {
				text.inputEl.style.width = "100%";
				text.inputEl.style.minWidth = "240px";
				text
					.setPlaceholder(
						this.plugin.settings.providerType === "claude"
							? "https://api.anthropic.com"
							: "https://api.openai.com/v1"
					)
					.setValue(this.plugin.settings.apiUrl)
					.onChange(async (value) => {
						this.plugin.settings.apiUrl = value.trim();
						updateResolvedUrlHint();
						await this.plugin.saveSettings();
					});
			});
		urlDescEl = urlSetting.descEl;
		updateResolvedUrlHint();

		new Setting(containerEl)
			.setName("API 密钥")
			.setDesc("密钥仅保存在你本地库的插件配置中")
			.addText((text) => {
				text.inputEl.type = "password";
				text.inputEl.style.minWidth = "240px";
				text
					.setPlaceholder("sk-...")
					.setValue(this.plugin.settings.apiKey)
					.onChange(async (value) => {
						this.plugin.settings.apiKey = value.trim();
						await this.plugin.saveSettings();
					});
			})
			.addButton((btn) =>
				btn.setButtonText("测试连接").onClick(async () => {
					btn.setDisabled(true);
					btn.setButtonText("测试中...");
					try {
						const res = await testLLMConnection(this.plugin.settings);
						new Notice(`✅ 连接成功！模型响应：${res}`);
					} catch (err) {
						new Notice(`❌ 连接失败：${err instanceof Error ? err.message : String(err)}`, 7000);
					} finally {
						btn.setDisabled(false);
						btn.setButtonText("测试连接");
					}
				})
			);

		containerEl.createEl("h3", { text: "扫描与插入默认偏好" });

		new Setting(containerEl)
			.setName("默认扫描增强模式")
			.setDesc("拍完草稿后默认应用的图像扫描档位（随时可在弹窗内切换）")
			.addDropdown((drop) =>
				drop
					.addOption("magic", "✨ 增强锐化（全能扫描王效果：白底去阴影+保留彩笔）")
					.addOption("lighten", "☀️ 柔和增亮（保留铅笔细腻层次）")
					.addOption("bw", "◐ 高清黑白（纯黑白印刷感）")
					.addOption("original", "🖼️ 原图（仅裁剪透视，不调色）")
					.setValue(this.plugin.settings.defaultScanPreset)
					.onChange(async (val) => {
						this.plugin.settings.defaultScanPreset = val as ScanFilterPreset;
						await this.plugin.saveSettings();
					})
			);

		new Setting(containerEl)
			.setName("插入图片默认显示宽度（可选）")
			.setDesc("留空则按笔记默认宽度显示；若填写数字（如 500），将生成 ![[draft_xxx.png|500]]")
			.addText((text) =>
				text
					.setPlaceholder("留空自适应，例如：500")
					.setValue(this.plugin.settings.defaultImageWidth)
					.onChange(async (val) => {
						this.plugin.settings.defaultImageWidth = val.replace(/[^\d]/g, "");
						await this.plugin.saveSettings();
					})
			);
	}
}
