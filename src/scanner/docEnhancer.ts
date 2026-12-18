import { ScanEnhanceOptions } from "../types";

/**
 * 1D Van Herk / Gil-Werman O(1)-per-pixel sliding window maximum.
 */
function maxFilter1D(src: Float32Array, dst: Float32Array, len: number, radius: number): void {
	if (radius <= 0 || len <= 1) {
		dst.set(src);
		return;
	}
	const win = 2 * radius + 1;
	if (win >= len) {
		let m = -Infinity;
		for (let i = 0; i < len; i++) if (src[i] > m) m = src[i];
		dst.fill(m);
		return;
	}

	const g = new Float32Array(len);
	const h = new Float32Array(len);

	for (let i = 0; i < len; i++) {
		if (i % win === 0) {
			g[i] = src[i];
		} else {
			g[i] = src[i] > g[i - 1] ? src[i] : g[i - 1];
		}
	}

	h[len - 1] = src[len - 1];
	for (let i = len - 2; i >= 0; i--) {
		if ((i + 1) % win === 0) {
			h[i] = src[i];
		} else {
			h[i] = src[i] > h[i + 1] ? src[i] : h[i + 1];
		}
	}

	for (let i = 0; i < len; i++) {
		const left = i - radius;
		const right = i + radius;
		if (left < 0) {
			dst[i] = g[Math.min(len - 1, right)];
		} else if (right >= len) {
			dst[i] = h[left];
		} else {
			dst[i] = h[left] > g[right] ? h[left] : g[right];
		}
	}
}

function dilate2D(grid: Float32Array, w: number, h: number, radius: number): Float32Array {
	const tmp = new Float32Array(w * h);
	const out = new Float32Array(w * h);

	const rowIn = new Float32Array(w);
	const rowOut = new Float32Array(w);
	for (let y = 0; y < h; y++) {
		const offset = y * w;
		for (let x = 0; x < w; x++) rowIn[x] = grid[offset + x];
		maxFilter1D(rowIn, rowOut, w, radius);
		for (let x = 0; x < w; x++) tmp[offset + x] = rowOut[x];
	}

	const colIn = new Float32Array(h);
	const colOut = new Float32Array(h);
	for (let x = 0; x < w; x++) {
		for (let y = 0; y < h; y++) colIn[y] = tmp[y * w + x];
		maxFilter1D(colIn, colOut, h, radius);
		for (let y = 0; y < h; y++) out[y * w + x] = colOut[y];
	}

	return out;
}

function boxBlur2D(grid: Float32Array, w: number, h: number, radius: number): Float32Array {
	if (radius <= 0) return new Float32Array(grid);
	const tmp = new Float32Array(w * h);
	const out = new Float32Array(w * h);

	// Horizontal running sum
	for (let y = 0; y < h; y++) {
		const rowOff = y * w;
		let sum = 0;
		let count = 0;
		for (let x = 0; x <= Math.min(w - 1, radius); x++) {
			sum += grid[rowOff + x];
			count++;
		}
		for (let x = 0; x < w; x++) {
			tmp[rowOff + x] = sum / count;
			const removeIdx = x - radius;
			const addIdx = x + radius + 1;
			if (removeIdx >= 0) {
				sum -= grid[rowOff + removeIdx];
				count--;
			}
			if (addIdx < w) {
				sum += grid[rowOff + addIdx];
				count++;
			}
		}
	}

	// Vertical running sum
	for (let x = 0; x < w; x++) {
		let sum = 0;
		let count = 0;
		for (let y = 0; y <= Math.min(h - 1, radius); y++) {
			sum += tmp[y * w + x];
			count++;
		}
		for (let y = 0; y < h; y++) {
			out[y * w + x] = sum / count;
			const removeIdx = y - radius;
			const addIdx = y + radius + 1;
			if (removeIdx >= 0) {
				sum -= tmp[removeIdx * w + x];
				count--;
			}
			if (addIdx < h) {
				sum += tmp[addIdx * w + x];
				count++;
			}
		}
	}

	return out;
}

/**
 * Estimates smooth 2D illumination background field (R, G, B) at 1/4 scale
 * using block-max pooling + morphological dilation + dual-pass box blur (Gaussian approx).
 */
function estimateIlluminationGrid(
	rgba: Uint8ClampedArray,
	w: number,
	h: number
): { bgR: Float32Array; bgG: Float32Array; bgB: Float32Array; gw: number; gh: number; floor: number } {
	const scale = 4;
	const gw = Math.max(4, Math.ceil(w / scale));
	const gh = Math.max(4, Math.ceil(h / scale));
	const total = gw * gh;

	let gridR: Float32Array = new Float32Array(total);
	let gridG: Float32Array = new Float32Array(total);
	let gridB: Float32Array = new Float32Array(total);
	const lumaHist = new Uint32Array(256);

	for (let gy = 0; gy < gh; gy++) {
		const yStart = gy * scale;
		const yEnd = Math.min(h, yStart + scale);
		for (let gx = 0; gx < gw; gx++) {
			const xStart = gx * scale;
			const xEnd = Math.min(w, xStart + scale);

			let maxL = -1;
			let bestR = 255,
				bestG = 255,
				bestB = 255;

			for (let y = yStart; y < yEnd; y++) {
				let idx = (y * w + xStart) * 4;
				for (let x = xStart; x < xEnd; x++) {
					const r = rgba[idx];
					const g = rgba[idx + 1];
					const b = rgba[idx + 2];
					const l = 0.299 * r + 0.587 * g + 0.114 * b;
					if (l > maxL) {
						maxL = l;
						bestR = r;
						bestG = g;
						bestB = b;
					}
					idx += 4;
				}
			}

			const gIdx = gy * gw + gx;
			gridR[gIdx] = bestR;
			gridG[gIdx] = bestG;
			gridB[gIdx] = bestB;
			lumaHist[Math.min(255, Math.max(0, Math.round(maxL)))]++;
		}
	}

	// Find 75th percentile paper luminance so genuinely dark exterior borders don't get inverted to white
	let acc = 0;
	let p75 = 180;
	const target75 = total * 0.75;
	for (let i = 0; i < 256; i++) {
		acc += lumaHist[i];
		if (acc >= target75) {
			p75 = i;
			break;
		}
	}
	const floor = Math.max(48, p75 * 0.34);

	const minSide = Math.min(gw, gh);
	const dilateRadius = Math.max(2, Math.round(minSide * 0.025));
	const blurRadius = Math.max(3, Math.round(minSide * 0.065));

	gridR = dilate2D(gridR, gw, gh, dilateRadius);
	gridG = dilate2D(gridG, gw, gh, dilateRadius);
	gridB = dilate2D(gridB, gw, gh, dilateRadius);

	// Dual-pass box blur -> smooth tent/Gaussian kernel eliminating stroke halos
	gridR = boxBlur2D(boxBlur2D(gridR, gw, gh, blurRadius), gw, gh, blurRadius);
	gridG = boxBlur2D(boxBlur2D(gridG, gw, gh, blurRadius), gw, gh, blurRadius);
	gridB = boxBlur2D(boxBlur2D(gridB, gw, gh, blurRadius), gw, gh, blurRadius);

	return { bgR: gridR, bgG: gridG, bgB: gridB, gw, gh, floor };
}

function applyUnsharpMaskInPlace(
	rgba: Uint8ClampedArray,
	w: number,
	h: number,
	strength0to100: number
): void {
	if (strength0to100 <= 2 || w < 3 || h < 3) return;
	const amount = (strength0to100 / 100) * 0.85;
	const copy = new Uint8ClampedArray(rgba);
	const stride = w * 4;

	for (let y = 1; y < h - 1; y++) {
		let idx = (y * w + 1) * 4;
		for (let x = 1; x < w - 1; x++) {
			const r = copy[idx];
			const g = copy[idx + 1];
			const b = copy[idx + 2];

			// Skip pure white background pixels (huge speedup + zero paper dust amplification)
			if (r >= 253 && g >= 253 && b >= 253) {
				idx += 4;
				continue;
			}

			for (let c = 0; c < 3; c++) {
				const center = copy[idx + c];
				const lap =
					4 * center -
					copy[idx - 4 + c] -
					copy[idx + 4 + c] -
					copy[idx - stride + c] -
					copy[idx + stride + c];
				const val = center + amount * lap;
				rgba[idx + c] = val < 0 ? 0 : val > 255 ? 255 : val;
			}
			idx += 4;
		}
	}
}

/**
 * CamScanner-grade ("全能扫描王") Document Enhancement Pipeline.
 * Works directly on raw RGBA pixel arrays so it runs identically in browsers, mobile WebViews, and unit tests.
 */
export function enhanceDocumentRGBA(
	srcRgba: Uint8ClampedArray,
	w: number,
	h: number,
	options: ScanEnhanceOptions
): Uint8ClampedArray {
	const out = new Uint8ClampedArray(srcRgba.length);
	if (options.preset === "original") {
		out.set(srcRgba);
		return out;
	}

	const { bgR, bgG, bgB, gw, gh, floor } = estimateIlluminationGrid(srcRgba, w, h);

	const whiten = Math.max(0, Math.min(100, options.whitenStrength));
	const contrast = Math.max(0, Math.min(100, options.contrastStrength));

	// Tone mapping parameters
	const whiteCut =
		options.preset === "lighten"
			? 255 - whiten * 0.36
			: 255 - whiten * 0.54; // magic @ 72 -> ~216
	const blackCut =
		options.preset === "lighten"
			? contrast * 0.35
			: contrast * 0.78; // magic @ 68 -> ~53
	const invSpan = 1 / Math.max(12, whiteCut - blackCut);
	const gamma =
		options.preset === "lighten"
			? 1 + (contrast / 100) * 0.35
			: 1 + (contrast / 100) * 1.15; // pushes faint grey pencil lines decisively darker

	// Adaptive anti-aliased B&W sigmoid center & slope
	const bwMid = whiteCut - 34;
	const bwHalfBand = Math.max(8, 28 - contrast * 0.18);

	const scaleX = (gw - 1) / Math.max(1, w - 1);
	const scaleY = (gh - 1) / Math.max(1, h - 1);

	let idx = 0;
	for (let y = 0; y < h; y++) {
		const gy = y * scaleY;
		const gy0 = gy | 0;
		const gy1 = gy0 < gh - 1 ? gy0 + 1 : gy0;
		const fy = gy - gy0;
		const ify = 1 - fy;

		const row0 = gy0 * gw;
		const row1 = gy1 * gw;

		for (let x = 0; x < w; x++) {
			const gx = x * scaleX;
			const gx0 = gx | 0;
			const gx1 = gx0 < gw - 1 ? gx0 + 1 : gx0;
			const fx = gx - gx0;
			const ifx = 1 - fx;

			const w00 = ifx * ify;
			const w10 = fx * ify;
			const w01 = ifx * fy;
			const w11 = fx * fy;

			const i00 = row0 + gx0;
			const i10 = row0 + gx1;
			const i01 = row1 + gx0;
			const i11 = row1 + gx1;

			const locR = Math.max(floor, bgR[i00] * w00 + bgR[i10] * w10 + bgR[i01] * w01 + bgR[i11] * w11);
			const locG = Math.max(floor, bgG[i00] * w00 + bgG[i10] * w10 + bgG[i01] * w01 + bgG[i11] * w11);
			const locB = Math.max(floor, bgB[i00] * w00 + bgB[i10] * w10 + bgB[i01] * w01 + bgB[i11] * w11);

			const sr = srcRgba[idx];
			const sg = srcRgba[idx + 1];
			const sb = srcRgba[idx + 2];

			// Channel-wise illumination division (simultaneously removes shadows AND neutralizes warm/cool color casts!)
			const rn = sr >= locR ? 255 : (sr * 255) / locR;
			const gn = sg >= locG ? 255 : (sg * 255) / locG;
			const bn = sb >= locB ? 255 : (sb * 255) / locB;

			const luma = 0.299 * rn + 0.587 * gn + 0.114 * bn;

			if (options.preset === "bw") {
				// Smooth anti-aliased high-contrast B&W document
				let gray: number;
				if (luma >= bwMid + bwHalfBand) {
					gray = 255;
				} else if (luma <= bwMid - bwHalfBand) {
					gray = 0;
				} else {
					const u = (luma - (bwMid - bwHalfBand)) / (2 * bwHalfBand);
					gray = Math.round(255 * u * u * (3 - 2 * u));
				}
				out[idx] = gray;
				out[idx + 1] = gray;
				out[idx + 2] = gray;
				out[idx + 3] = 255;
				idx += 4;
				continue;
			}

			// Magic Color & Lighten modes
			const maxC = rn > gn ? (rn > bn ? rn : bn) : gn > bn ? gn : bn;
			const minC = rn < gn ? (rn < bn ? rn : bn) : gn < bn ? gn : bn;
			const chroma = maxC - minC;

			// Pure paper background snap (suppresses paper fiber grain when chroma is low)
			if (luma >= whiteCut && chroma < 26) {
				out[idx] = 255;
				out[idx + 1] = 255;
				out[idx + 2] = 255;
				out[idx + 3] = 255;
				idx += 4;
				continue;
			}

			if (chroma < 18 && options.preset === "magic") {
				// Neutral pencil / black ink: apply S-curve darkening & clean neutral tone without chromatic paper noise
				let t = (luma - blackCut) * invSpan;
				if (t <= 0) t = 0;
				else if (t >= 1) t = 1;
				else {
					const tg = Math.pow(t, gamma);
					t = 0.65 * tg + 0.35 * (tg * tg * (3 - 2 * tg));
				}
				const gVal = Math.round(t * 255);
				out[idx] = gVal;
				out[idx + 1] = gVal;
				out[idx + 2] = gVal;
			} else {
				// Colored ink (red/blue/green pen) or gentle lighten mode:
				// Pure vivid red (255,0,0) naturally has luma ~76, so blend luma with maxC for chromatic ink
				// to prevent dark-pencil gamma from crushing bright red/blue annotations into dark brown!
				const colorWeight = Math.min(1, Math.max(0, (chroma - 18) / 80));
				const effectiveToneIn = luma * (1 - colorWeight * 0.68) + maxC * (colorWeight * 0.68);

				let t = (effectiveToneIn - blackCut * (1 - colorWeight * 0.6)) * invSpan;
				if (t <= 0) t = 0;
				else if (t >= 1) t = 1;
				else {
					const effGamma = gamma * (1 - colorWeight * 0.45);
					t = Math.pow(t, Math.max(1, effGamma));
				}

				const targetPeak = t * 255;
				const satBoost = options.preset === "magic" ? 1.38 : 1.08;
				const refLevel = effectiveToneIn > 1e-3 ? targetPeak / effectiveToneIn : 0;

				const baseR = rn * refLevel;
				const baseG = gn * refLevel;
				const baseB = bn * refLevel;
				const baseLuma = 0.299 * baseR + 0.587 * baseG + 0.114 * baseB;

				const outR = baseLuma + (baseR - baseLuma) * satBoost;
				const outG = baseLuma + (baseG - baseLuma) * satBoost;
				const outB = baseLuma + (baseB - baseLuma) * satBoost;

				out[idx] = outR < 0 ? 0 : outR > 255 ? 255 : outR;
				out[idx + 1] = outG < 0 ? 0 : outG > 255 ? 255 : outG;
				out[idx + 2] = outB < 0 ? 0 : outB > 255 ? 255 : outB;
			}

			out[idx + 3] = 255;
			idx += 4;
		}
	}

	if (options.sharpenStrength > 0) {
		applyUnsharpMaskInPlace(out, w, h, options.sharpenStrength);
	}

	return out;
}
