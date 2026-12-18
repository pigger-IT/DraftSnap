/**
 * Deterministic Obsidian Markdown + MathJax 3 Syntax Sanitizer.
 * Guarantees LLM output renders cleanly inside Obsidian without broken formulas,
 * shattered tables, unrendered `$ expr $`, or broken Callout blocks.
 */

const BARE_ENV_NAMES =
	"cases|aligned|align\\*?|gather\\*?|equation\\*?|matrix|pmatrix|bmatrix|vmatrix|Bmatrix|Vmatrix|array";

/**
 * Strips outer ```markdown ... ``` fence ONLY when the model wrapped its entire answer in a single fence.
 */
export function stripOuterMarkdownFence(raw: string): string {
	const trimmed = raw.trim();
	const match = trimmed.match(/^```(?:markdown|md|latex|tex)?\s*\r?\n([\s\S]*?)\r?\n```$/i);
	if (!match) return trimmed;

	const inner = match[1];
	// Make sure there wasn't an earlier closing ``` inside (which would mean multiple separate code blocks)
	if (/^```/m.test(inner)) {
		// Check fence balance inside `inner`: if inner fences are balanced in pairs (e.g. a mermaid block inside outer fence), stripping is still valid!
		const fences = inner.match(/^`{3,}/gm) || [];
		if (fences.length % 2 !== 0) {
			return trimmed;
		}
	}
	return inner.trim();
}

/**
 * Wraps bare Chinese character runs inside a LaTeX math expression with \text{...},
 * skipping characters already inside \text{...}, \mbox{...}, \mathrm{...}, etc.
 */
export function wrapBareChineseInMath(mathBody: string): string {
	const TEXT_MACROS = ["\\text", "\\textbf", "\\textit", "\\textrm", "\\mbox", "\\operatorname", "\\mathrm"];
	let result = "";
	let i = 0;
	const n = mathBody.length;

	while (i < n) {
		// Check if we are entering a text-capable macro like \text{...}
		let matchedMacro = "";
		for (const macro of TEXT_MACROS) {
			if (mathBody.startsWith(macro, i)) {
				const after = mathBody[i + macro.length];
				if (!after || !/[a-zA-Z]/.test(after)) {
					matchedMacro = macro;
					break;
				}
			}
		}

		if (matchedMacro) {
			result += matchedMacro;
			i += matchedMacro.length;
			// Copy optional whitespace before '{'
			while (i < n && (mathBody[i] === " " || mathBody[i] === "\t")) {
				result += mathBody[i++];
			}
			if (i < n && mathBody[i] === "{") {
				let depth = 0;
				while (i < n) {
					const ch = mathBody[i];
					if (ch === "\\" && i + 1 < n) {
						result += ch + mathBody[i + 1];
						i += 2;
						continue;
					}
					if (ch === "{") depth++;
					else if (ch === "}") {
						depth--;
						result += ch;
						i++;
						if (depth <= 0) break;
						continue;
					}
					result += ch;
					i++;
				}
			}
			continue;
		}

		const ch = mathBody[i];
		if (isCJKChar(ch)) {
			let run = "";
			while (i < n && (isCJKChar(mathBody[i]) || isCJKPunct(mathBody[i]))) {
				run += mathBody[i++];
			}
			result += `\\text{${run}}`;
			continue;
		}

		result += ch;
		i++;
	}

	return result;
}

function isCJKChar(ch: string): boolean {
	const code = ch.charCodeAt(0);
	return code >= 0x4e00 && code <= 0x9fff;
}

function isCJKPunct(ch: string): boolean {
	return "，。、；：？！（）【】《》“”‘’—…·".includes(ch);
}

function balanceLineBracesAndLeftRight(segment: string): string {
	let fixed = segment;

	const leftMatches = fixed.match(/\\left(?![a-zA-Z])/g) || [];
	const rightMatches = fixed.match(/\\right(?![a-zA-Z])/g) || [];
	if (leftMatches.length > rightMatches.length) {
		const diff = leftMatches.length - rightMatches.length;
		fixed = fixed.trimEnd() + " " + Array(diff).fill("\\right.").join(" ");
	}

	let braceDepth = 0;
	for (let i = 0; i < fixed.length; i++) {
		if (fixed[i] === "\\" && i + 1 < fixed.length) {
			i++;
			continue;
		}
		if (fixed[i] === "{") braceDepth++;
		else if (fixed[i] === "}") {
			if (braceDepth > 0) braceDepth--;
		}
	}
	if (braceDepth > 0) {
		const trailingWs = fixed.match(/\s*$/)?.[0] ?? "";
		fixed =
			fixed.slice(0, fixed.length - trailingWs.length) +
			"}".repeat(braceDepth) +
			trailingWs;
	}
	return fixed;
}

/**
 * Balances unmatched \left and \right delimiters and unclosed '{' inside a LaTeX math block,
 * placing repairs BEFORE \end{...} or row breaks '\\' so environments remain syntactically valid.
 */
export function balanceMathDelimiters(mathBody: string): string {
	let fixed = mathBody
		.replace(/\\begin\{align\*?\}/g, "\\begin{aligned}")
		.replace(/\\end\{align\*?\}/g, "\\end{aligned}")
		.replace(/\\begin\{gather\*?\}/g, "\\begin{gathered}")
		.replace(/\\end\{gather\*?\}/g, "\\end{gathered}");

	// If wrapped in an outer \begin{env} ... \end{env}, balance the inner rows BEFORE \end{env}
	const outerEnvMatch = fixed.match(/^(\s*\\begin\{([a-zA-Z*]+)\})([\s\S]*?)(\\end\{\2\}\s*)$/);
	if (outerEnvMatch) {
		const [, openTag, , innerContent, closeTag] = outerEnvMatch;
		const repairedRows = innerContent
			.split(/(\\\\)/)
			.map((part) => (part === "\\\\" ? part : balanceLineBracesAndLeftRight(part)))
			.join("");
		return `${openTag}${repairedRows}${closeTag}`;
	}

	return balanceLineBracesAndLeftRight(fixed);
}

/**
 * Protects fenced code blocks and inline code spans before math transformations.
 */
function protectCodeSegments(md: string): { text: string; restore: (s: string) => string } {
	const store: string[] = [];
	const token = (idx: number) => `\u0000CODE_SEG_${idx}\u0000`;

	// 1. Fenced code blocks (``` ... ``` or ~~~ ... ~~~)
	let protectedText = md.replace(/^(?:>\s*)?(`{3,}|~{3,})[^\n]*\n[\s\S]*?\n(?:>\s*)?\1\s*$/gm, (m) => {
		const id = store.length;
		store.push(m);
		return token(id);
	});

	// 2. Inline code spans (`...`)
	protectedText = protectedText.replace(/`+[^`\n]+`+/g, (m) => {
		const id = store.length;
		store.push(m);
		return token(id);
	});

	return {
		text: protectedText,
		restore: (input: string) =>
			input.replace(/\u0000CODE_SEG_(\d+)\u0000/g, (_, idxStr) => store[Number(idxStr)] ?? ""),
	};
}

/**
 * Escapes raw '|' inside inline $...$ within Markdown table lines so Obsidian tables don't split mid-formula.
 */
function sanitizeTableInlinePipes(md: string): string {
	const lines = md.split("\n");
	for (let idx = 0; idx < lines.length; idx++) {
		const line = lines[idx];
		const trimmed = line.replace(/^>\s*/, "").trim();
		// Quick check: table rows contain at least two '|' (or start with '|')
		const pipeCount = (trimmed.match(/\|/g) || []).length;
		if (pipeCount < 2) continue;

		// Replace raw '|' inside single-$ inline math on this line
		lines[idx] = line.replace(/(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)/g, (_full, inner: string) => {
			if (!inner.includes("|")) return `$${inner}$`;
			// Replace unescaped '|' (not \|)
			let barToggle = 0;
			let out = "";
			for (let i = 0; i < inner.length; i++) {
				if (inner[i] === "\\" && i + 1 < inner.length) {
					out += inner[i] + inner[i + 1];
					i++;
					continue;
				}
				if (inner[i] === "|") {
					// Check if double bar || (norm)
					if (inner[i + 1] === "|") {
						out += "\\|";
						i++;
						continue;
					}
					// Check if surrounded by spaces on BOTH sides (and not closing an open \lvert) like P(A | B) -> \mid
					const prevSpace = i > 0 && inner[i - 1] === " ";
					const nextSpace = i + 1 < inner.length && inner[i + 1] === " ";
					if (barToggle % 2 === 0 && prevSpace && nextSpace) {
						out += "\\mid";
					} else {
						out += barToggle % 2 === 0 ? "\\lvert " : " \\rvert";
						barToggle++;
					}
					continue;
				}
				out += inner[i];
			}
			return `$${out}$`;
		});
	}
	return lines.join("\n");
}

/**
 * Main entry point: cleans and repairs LLM Markdown/LaTeX output for 100% valid Obsidian rendering.
 */
export function sanitizeObsidianMarkdown(rawInput: string): string {
	if (!rawInput || !rawInput.trim()) return "";

	let text = stripOuterMarkdownFence(rawInput).replace(/\r\n/g, "\n");

	const codeGuard = protectCodeSegments(text);
	text = codeGuard.text;

	// 1. Convert \[ ... \] -> $$ ... $$ and \( ... \) -> $...$
	text = text.replace(/\\\[([\s\S]*?)\\\]/g, (_m, body: string) => `\n$$\n${body.trim()}\n$$\n`);
	text = text.replace(/\\\(([\s\S]*?)\\\)/g, (_m, body: string) => `$${body.trim()}$`);

	// 2. Temporarily protect existing $$...$$ blocks while checking for bare \begin{cases|aligned|...}
	const displayBlocks: { prefix: string; body: string }[] = [];
	const dispToken = (idx: number) => `\u0000DISP_MATH_${idx}\u0000`;

	text = text.replace(/(^>[>\s]*)?\$\$([\s\S]*?)\$\$/gm, (_m, quotePrefix: string | undefined, body: string) => {
		const id = displayBlocks.length;
		// Strip leading blockquote '>' inside multi-line display block so we can clean pure math and re-prefix cleanly
		const cleanLines = body.split("\n").map((l) => l.replace(/^\s*>[>\s]?/, ""));
		displayBlocks.push({
			prefix: quotePrefix ? quotePrefix.replace(/\s*$/, " ") : "",
			body: cleanLines.join("\n").trim(),
		});
		return dispToken(id);
	});

	// 3. Wrap bare \begin{env}...\end{env} outside $$...$$ (and outside inline $...$) into displayBlocks
	const bareEnvRegex = new RegExp(
		`(^>[>\\s]*)?\\\\begin\\{(${BARE_ENV_NAMES})\\}([\\s\\S]*?)\\\\end\\{\\2\\}`,
		"gm"
	);
	text = text.replace(
		bareEnvRegex,
		(fullMatch, quotePrefix: string | undefined, envName: string, inner: string, offset: number) => {
			// Verify not inside an inline $...$ on the same line
			const lineStart = text.lastIndexOf("\n", offset) + 1;
			const beforeOnLine = text.slice(lineStart, offset);
			const dollarCount = (beforeOnLine.match(/(?<!\\)\$/g) || []).length;
			if (dollarCount % 2 === 1) return fullMatch;

			const cleanInner = inner
				.split("\n")
				.map((l) => l.replace(/^\s*>[>\s]?/, ""))
				.join("\n");
			const id = displayBlocks.length;
			displayBlocks.push({
				prefix: quotePrefix ? quotePrefix.replace(/\s*$/, " ") : "",
				body: `\\begin{${envName}}${cleanInner}\\end{${envName}}`,
			});
			return dispToken(id);
		}
	);

	// 4. Sanitize inline $...$ spans line-by-line (trim inner spaces, wrap CJK in \text{}, balance delimiters)
	text = text
		.split("\n")
		.map((line) => {
			// Process paired unescaped single '$' on the same line
			return line.replace(/(?<![\\$])\$(?!\$)([^$\n]+?)(?<![\\$])\$(?!\$)/g, (full, inner: string) => {
				const trimmedInner = inner.trim();
				if (!trimmedInner) return full;
				// Avoid false-positive currency pairs like "$10 and $20"
				if (/^\d+(?:\.\d+)?\s+[a-zA-Z\u4e00-\u9fff]/.test(trimmedInner) && !/[=+\-*/^_\\{}]/.test(trimmedInner)) {
					return full;
				}
				let cleaned = wrapBareChineseInMath(trimmedInner);
				cleaned = balanceMathDelimiters(cleaned);
				return `$${cleaned}$`;
			});
		})
		.join("\n");

	// 5. Sanitize table pipes inside inline math
	text = sanitizeTableInlinePipes(text);

	// 6. Sanitize & restore $$...$$ display math blocks with proper line & blockquote/Callout formatting
	text = text.replace(/\u0000DISP_MATH_(\d+)\u0000/g, (_m, idxStr: string) => {
		const item = displayBlocks[Number(idxStr)];
		if (!item) return "";
		let cleanedBody = wrapBareChineseInMath(item.body);
		cleanedBody = balanceMathDelimiters(cleanedBody);

		if (item.prefix) {
			const p = item.prefix; // e.g. "> "
			const prefixedBody = cleanedBody
				.split("\n")
				.map((l) => `${p}${l}`)
				.join("\n");
			return `${p}$$\n${prefixedBody}\n${p}$$`;
		}

		return `\n$$\n${cleanedBody}\n$$\n`;
	});

	// Collapse excessive 3+ blank lines down to clean single blank line
	text = text.replace(/\n{3,}/g, "\n\n").trim();

	// 7. Restore fenced & inline code segments
	return codeGuard.restore(text);
}
