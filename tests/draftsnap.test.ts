import { describe, expect, it } from "vitest";
import { sanitizeObsidianMarkdown } from "../src/ai/obsidianSanitizer";
import { resolveApiEndpoint } from "../src/ai/llmClient";
import { enhanceDocumentRGBA } from "../src/scanner/docEnhancer";
import { orderQuadClockwise, warpPerspectiveRGBA } from "../src/scanner/perspective";
import { PRESET_DEFAULT_PARAMS } from "../src/types";

describe("ObsidianSyntaxSanitizer (Messy Draft -> 100% Valid Obsidian Markdown)", () => {
	it("strips outer ```markdown fence while keeping inner mermaid code fences intact", () => {
		const raw = [
			"```markdown",
			"# 微电子场效应管总结",
			"",
			"```mermaid",
			"flowchart LR",
			"  A[MOSFET] --> B[增强型]",
			"  A --> C[耗尽型]",
			"```",
			"",
			"其中阈值电压为 $ V_{TH} $。",
			"```",
		].join("\n");

		const out = sanitizeObsidianMarkdown(raw);
		expect(out.startsWith("# 微电子场效应管总结")).toBe(true);
		expect(out).toContain("```mermaid\nflowchart LR");
		expect(out).toContain("$V_{TH}$");
		expect(out.endsWith("```")).toBe(false);
	});

	it("wraps bare \\begin{cases} into $$...$$, wraps bare Chinese in \\text{}, and balances \\left\\{", () => {
		const raw = `工作区域分类：
\\begin{cases}
I_{DS} = 0, & V_{GS} < V_{TH} 截止区 \\\\
I_{DS} = \\frac{1}{2}\\mu_n C_{ox}\\frac{W}{L}(V_{GS}-V_{TH})^2, & \\text{饱和区}
\\end{cases}

单边大括号推导：$\\left\\{ x + y = 1$`;

		const out = sanitizeObsidianMarkdown(raw);
		expect(out).toContain("$$\n\\begin{cases}");
		expect(out).toContain("\\text{截止区}");
		// Existing \text{饱和区} should NOT be double-wrapped as \text{\text{饱和区}}
		expect(out).toContain("\\text{饱和区}");
		expect(out).not.toContain("\\text{\\text{");
		// Unmatched \left\{ should get \right.
		expect(out).toContain("\\right.$");
	});

	it("converts \\[ ... \\] and \\( ... \\) and normalizes align* to aligned", () => {
		const raw = `根据基尔霍夫定律 \\( I_D = I_S \\) 可得：
\\[
\\begin{align*}
V_{OV} &= V_{GS} - V_{TH} \\\\
g_m &= \\frac{\\partial I_D}{\\partial V_{GS}
\\end{align*}
\\]`;

		const out = sanitizeObsidianMarkdown(raw);
		expect(out).toContain("$I_D = I_S$");
		expect(out).toContain("$$\n\\begin{aligned}");
		expect(out).toContain("\\end{aligned}\n$$");
		// Unclosed {\partial V_{GS} should be auto-balanced with '}'
		expect(out).toContain("\\partial V_{GS}}");
	});

	it("escapes raw pipes '|' inside inline math on Markdown table rows without breaking columns", () => {
		const raw = [
			"| 参数 | 表达式 | 条件 |",
			"| --- | --- | --- |",
			"| 厄尔利电压 | $|V_A| + V_{DS}$ | $P(A | B) > 0$ |",
		].join("\n");

		const out = sanitizeObsidianMarkdown(raw);
		expect(out).toContain("$\\lvert V_A \\rvert + V_{DS}$");
		expect(out).toContain("$P(A \\mid B) > 0$");
	});

	it("preserves '> ' blockquote prefixes across every line of multi-line $$ formulas inside Obsidian Callouts", () => {
		const raw = [
			"> [!summary] 沟道长度调制效应",
			"> $$",
			"I_{DS} = \\frac{1}{2}\\mu_n C_{ox}\\frac{W}{L}(V_{GS}-V_{TH})^2(1 + \\lambda V_{DS})",
			"$$",
		].join("\n");

		const out = sanitizeObsidianMarkdown(raw);
		const lines = out.split("\n");
		for (const line of lines) {
			expect(line.startsWith(">")).toBe(true);
		}
	});
});

describe("LLM Endpoint URL Resolution (GPT & Claude)", () => {
	it("resolves GPT / OpenAI-compatible URLs flexibly", () => {
		expect(resolveApiEndpoint("https://api.openai.com", "gpt")).toBe(
			"https://api.openai.com/v1/chat/completions"
		);
		expect(resolveApiEndpoint("https://api.siliconflow.cn/v1/", "gpt")).toBe(
			"https://api.siliconflow.cn/v1/chat/completions"
		);
		expect(
			resolveApiEndpoint("https://dashscope.aliyuncs.com/compatible-mode/v1", "gpt")
		).toBe("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions");
		expect(resolveApiEndpoint("https://custom.proxy/v1/chat/completions", "gpt")).toBe(
			"https://custom.proxy/v1/chat/completions"
		);
	});

	it("resolves Claude / Anthropic URLs flexibly", () => {
		expect(resolveApiEndpoint("https://api.anthropic.com", "claude")).toBe(
			"https://api.anthropic.com/v1/messages"
		);
		expect(resolveApiEndpoint("https://claude-proxy.example.com/v1", "claude")).toBe(
			"https://claude-proxy.example.com/v1/messages"
		);
		expect(resolveApiEndpoint("https://claude-proxy.example.com/v1/messages", "claude")).toBe(
			"https://claude-proxy.example.com/v1/messages"
		);
	});
});

describe("CamScanner-grade Document Enhancer & Perspective Homography", () => {
	it("removes heavy uneven shadows, whitens warm paper to #FFFFFF, darkens pencil strokes, and preserves red pen", () => {
		const w = 240;
		const h = 160;
		const src = new Uint8ClampedArray(w * h * 4);

		// Simulate warm yellowish paper with a strong diagonal phone shadow across the right side:
		// Left paper ~(235, 226, 205), Right shadowed paper ~(112, 108, 98)
		for (let y = 0; y < h; y++) {
			for (let x = 0; x < w; x++) {
				const shadowFactor = x < w * 0.45 ? 1.0 : x > w * 0.65 ? 0.48 : 1.0 - ((x - w * 0.45) / (w * 0.2)) * 0.52;
				const idx = (y * w + x) * 4;
				src[idx] = Math.round(235 * shadowFactor);
				src[idx + 1] = Math.round(226 * shadowFactor);
				src[idx + 2] = Math.round(205 * shadowFactor);
				src[idx + 3] = 255;
			}
		}

		// Draw a horizontal faint grey pencil circuit wire at y = 50 across BOTH bright and shadowed regions
		for (let x = 20; x < 220; x++) {
			const shadowFactor = x < w * 0.45 ? 1.0 : x > w * 0.65 ? 0.48 : 0.74;
			for (let dy = -1; dy <= 1; dy++) {
				const idx = ((50 + dy) * w + x) * 4;
				src[idx] = Math.round(115 * shadowFactor);
				src[idx + 1] = Math.round(112 * shadowFactor);
				src[idx + 2] = Math.round(105 * shadowFactor);
			}
		}

		// Draw a red pen annotation inside the shadowed right half at (x=180..195, y=100)
		for (let x = 180; x <= 195; x++) {
			for (let dy = -1; dy <= 1; dy++) {
				const idx = ((100 + dy) * w + x) * 4;
				src[idx] = 98; // shadowed red ink
				src[idx + 1] = 22;
				src[idx + 2] = 22;
			}
		}

		const out = enhanceDocumentRGBA(src, w, h, {
			preset: "magic",
			...PRESET_DEFAULT_PARAMS.magic,
		});

		// 1. Bright paper background pixel (30, 20) -> pure white 255,255,255
		const bgBrightIdx = (20 * w + 30) * 4;
		expect(out[bgBrightIdx]).toBe(255);
		expect(out[bgBrightIdx + 1]).toBe(255);
		expect(out[bgBrightIdx + 2]).toBe(255);

		// 2. Heavily shadowed paper background pixel (200, 20) -> ALSO pure white 255,255,255!
		const bgShadowIdx = (20 * w + 200) * 4;
		expect(out[bgShadowIdx]).toBe(255);
		expect(out[bgShadowIdx + 1]).toBe(255);
		expect(out[bgShadowIdx + 2]).toBe(255);

		// 3. Pencil stroke inside shadow (190, 50) -> crisply darkened (< 115) instead of washed out
		const pencilShadowIdx = (50 * w + 190) * 4;
		expect(out[pencilShadowIdx]).toBeLessThan(115);

		// 4. Red pen stroke inside shadow (188, 100) -> vivid red hue preserved (R >> G, B)
		const redShadowIdx = (100 * w + 188) * 4;
		expect(out[redShadowIdx] - out[redShadowIdx + 1]).toBeGreaterThan(75);
	});

	it("orders arbitrary scrambled 4 corners clockwise and warps accurately", () => {
		const ordered = orderQuadClockwise([
			{ x: 0.9, y: 0.9 }, // BR
			{ x: 0.1, y: 0.9 }, // BL
			{ x: 0.9, y: 0.1 }, // TR
			{ x: 0.1, y: 0.1 }, // TL
		]);
		expect(ordered[0]).toEqual({ x: 0.1, y: 0.1 });
		expect(ordered[1]).toEqual({ x: 0.9, y: 0.1 });
		expect(ordered[2]).toEqual({ x: 0.9, y: 0.9 });
		expect(ordered[3]).toEqual({ x: 0.1, y: 0.9 });

		const w = 100;
		const h = 100;
		const src = new Uint8ClampedArray(w * h * 4).fill(255);
		// Put a 2x2 black marker dot around (10, 10) which is TL (0.1, 0.1) of our quad
		for (const py of [9, 10]) {
			for (const px of [9, 10]) {
				const tlIdx = (py * w + px) * 4;
				src[tlIdx] = 0;
				src[tlIdx + 1] = 0;
				src[tlIdx + 2] = 0;
			}
		}

		const warped = warpPerspectiveRGBA(src, w, h, ordered);
		expect(warped.width).toBeGreaterThan(70);
		expect(warped.data[0]).toBeLessThan(40); // Top-left pixel of warped output maps to (10,10)
	});
});
