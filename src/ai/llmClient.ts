import { requestUrl } from "obsidian";
import { ChatTurn, DraftSnapSettings, LLMProviderType } from "../types";
import { HANDWRITING_TO_OBSIDIAN_SYSTEM_PROMPT } from "./prompts";

/**
 * Smartly resolves user-provided Base URL or full Endpoint URL
 * for both GPT (OpenAI-compatible) and Claude (Anthropic-compatible) protocols.
 */
export function resolveApiEndpoint(rawUrl: string, providerType: LLMProviderType): string {
	const cleaned = (rawUrl || "").trim().replace(/\/+$/, "");
	if (!cleaned) {
		return providerType === "claude"
			? "https://api.anthropic.com/v1/messages"
			: "https://api.openai.com/v1/chat/completions";
	}

	if (providerType === "claude") {
		if (cleaned.endsWith("/messages")) return cleaned;
		if (cleaned.endsWith("/v1")) return `${cleaned}/messages`;
		return `${cleaned}/v1/messages`;
	} else {
		if (cleaned.endsWith("/chat/completions")) return cleaned;
		if (/\/v\d+(?:beta)?(?:\/openai|\/compatible-mode)?$/i.test(cleaned) || cleaned.endsWith("/compatible-mode/v1")) {
			return `${cleaned}/chat/completions`;
		}
		return `${cleaned}/v1/chat/completions`;
	}
}

function parseDataUrl(dataUrl: string): { mediaType: string; base64Data: string } {
	const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,([\s\S]+)$/);
	if (!match) {
		throw new Error("无效的图片 Base64 数据格式");
	}
	return {
		mediaType: match[1],
		base64Data: match[2],
	};
}

export function validateLLMSettings(settings: DraftSnapSettings): string | null {
	if (!settings.apiKey || !settings.apiKey.trim()) {
		return "请先在 DraftSnap 插件设置中填写 API 密钥（API Key）";
	}
	if (!settings.modelName || !settings.modelName.trim()) {
		return "请先在 DraftSnap 插件设置中填写模型名称（例如 gpt-4o 或 claude-3-7-sonnet-latest）";
	}
	if (!settings.apiUrl || !settings.apiUrl.trim()) {
		return "请先在 DraftSnap 插件设置中填写 API URL";
	}
	return null;
}

/**
 * Sends a multi-turn multimodal request using Obsidian's mobile-safe `requestUrl` (bypasses WebView CORS).
 */
export async function callVisionLLM(
	settings: DraftSnapSettings,
	turns: ChatTurn[],
	systemPrompt: string = HANDWRITING_TO_OBSIDIAN_SYSTEM_PROMPT
): Promise<string> {
	const validationError = validateLLMSettings(settings);
	if (validationError) {
		throw new Error(validationError);
	}

	const endpoint = resolveApiEndpoint(settings.apiUrl, settings.providerType);
	const apiKey = settings.apiKey.trim();
	const model = settings.modelName.trim();

	if (settings.providerType === "claude") {
		const messages = turns.map((turn) => {
			if (turn.role === "user" && turn.imageDataUrl) {
				const { mediaType, base64Data } = parseDataUrl(turn.imageDataUrl);
				return {
					role: "user",
					content: [
						{
							type: "image",
							source: {
								type: "base64",
								media_type: mediaType,
								data: base64Data,
							},
						},
						{
							type: "text",
							text: turn.text,
						},
					],
				};
			}
			return {
				role: turn.role,
				content: turn.text,
			};
		});

		const response = await requestUrl({
			url: endpoint,
			method: "POST",
			headers: {
				"Content-Type": "application/json",
				"x-api-key": apiKey,
				"anthropic-version": "2023-06-01",
			},
			body: JSON.stringify({
				model,
				max_tokens: 4096,
				temperature: 0.15,
				system: systemPrompt,
				messages,
			}),
			throw: false,
		});

		if (response.status < 200 || response.status >= 300) {
			throw new Error(formatHttpError("Claude", response.status, response.text));
		}

		const data = response.json;
		const contentBlocks = Array.isArray(data?.content) ? data.content : [];
		const textOut = contentBlocks
			.filter((b: { type?: string; text?: string }) => b && b.type === "text" && typeof b.text === "string")
			.map((b: { text: string }) => b.text)
			.join("\n")
			.trim();

		if (!textOut) {
			throw new Error("Claude 接口返回成功但内容为空，请检查模型名称是否支持视觉识别");
		}
		return textOut;
	} else {
		// GPT / OpenAI-compatible multimodal format
		const messages: Array<Record<string, unknown>> = [
			{
				role: "system",
				content: systemPrompt,
			},
		];

		for (const turn of turns) {
			if (turn.role === "user" && turn.imageDataUrl) {
				messages.push({
					role: "user",
					content: [
						{
							type: "text",
							text: turn.text,
						},
						{
							type: "image_url",
							image_url: {
								url: turn.imageDataUrl,
								detail: "high",
							},
						},
					],
				});
			} else {
				messages.push({
					role: turn.role,
					content: turn.text,
				});
			}
		}

		const response = await requestUrl({
			url: endpoint,
			method: "POST",
			headers: {
				"Content-Type": "application/json",
				Authorization: `Bearer ${apiKey}`,
			},
			body: JSON.stringify({
				model,
				temperature: 0.15,
				max_tokens: 4096,
				messages,
			}),
			throw: false,
		});

		if (response.status < 200 || response.status >= 300) {
			throw new Error(formatHttpError("GPT/OpenAI", response.status, response.text));
		}

		const data = response.json;
		const choiceContent = data?.choices?.[0]?.message?.content;
		let textOut = "";
		if (typeof choiceContent === "string") {
			textOut = choiceContent.trim();
		} else if (Array.isArray(choiceContent)) {
			textOut = choiceContent
				.map((part: { text?: string }) => (typeof part?.text === "string" ? part.text : ""))
				.join("\n")
				.trim();
		}

		if (!textOut) {
			throw new Error("大模型返回内容为空，请检查所填模型名称是否支持图片输入（Vision）");
		}
		return textOut;
	}
}

/**
 * Lightweight connectivity check for the Settings "测试连接" button.
 */
export async function testLLMConnection(settings: DraftSnapSettings): Promise<string> {
	const reply = await callVisionLLM(
		settings,
		[{ role: "user", text: "请仅回复 OK 两个字母。" }],
		"You are a helpful assistant."
	);
	return reply.slice(0, 60);
}

function formatHttpError(providerLabel: string, status: number, bodyText: string): string {
	let detail = bodyText || "";
	try {
		const parsed = JSON.parse(bodyText);
		const msg =
			parsed?.error?.message ||
			parsed?.message ||
			(typeof parsed?.error === "string" ? parsed.error : "");
		if (msg) detail = msg;
	} catch {
		detail = detail.slice(0, 240);
	}
	return `${providerLabel} 接口请求失败 (HTTP ${status})${detail ? `：${detail}` : ""}`;
}
