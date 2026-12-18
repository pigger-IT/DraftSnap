import { NormalizedQuad, Point2D } from "../types";

export function createFullQuad(): NormalizedQuad {
	return [
		{ x: 0, y: 0 },
		{ x: 1, y: 0 },
		{ x: 1, y: 1 },
		{ x: 0, y: 1 },
	];
}

export function isFullAxisAlignedQuad(quad: NormalizedQuad, eps = 0.002): boolean {
	return (
		Math.abs(quad[0].x) <= eps &&
		Math.abs(quad[0].y) <= eps &&
		Math.abs(quad[1].x - 1) <= eps &&
		Math.abs(quad[1].y) <= eps &&
		Math.abs(quad[2].x - 1) <= eps &&
		Math.abs(quad[2].y - 1) <= eps &&
		Math.abs(quad[3].x) <= eps &&
		Math.abs(quad[3].y - 1) <= eps
	);
}

/**
 * Ensures 4 points are ordered clockwise as [TL, TR, BR, BL]
 * so dragging a handle past another never inverts the homography.
 */
export function orderQuadClockwise(pts: [Point2D, Point2D, Point2D, Point2D]): NormalizedQuad {
	const cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) / 4;
	const cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) / 4;

	const sorted = [...pts].sort(
		(a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx)
	);

	// atan2 in screen coordinates (y down):
	// top-left is around -3pi/4, top-right around -pi/4, bottom-right around +pi/4, bottom-left around +3pi/4.
	// Find index with smallest (x + y) as definite TL anchor, then walk clockwise.
	let tlIdx = 0;
	let bestScore = Infinity;
	for (let i = 0; i < 4; i++) {
		const score = sorted[i].x + sorted[i].y;
		if (score < bestScore) {
			bestScore = score;
			tlIdx = i;
		}
	}

	return [
		sorted[tlIdx],
		sorted[(tlIdx + 1) % 4],
		sorted[(tlIdx + 2) % 4],
		sorted[(tlIdx + 3) % 4],
	];
}

/**
 * Solves 8x8 linear system for 3x3 projective homography H (with h8 = 1)
 * mapping destination rectangle (0..dstW-1, 0..dstH-1) -> source quad [TL, TR, BR, BL].
 */
export function computeInverseHomography(
	dstW: number,
	dstH: number,
	srcQuadPx: [Point2D, Point2D, Point2D, Point2D]
): Float64Array {
	const w = Math.max(1, dstW - 1);
	const h = Math.max(1, dstH - 1);
	const dstPts: [Point2D, Point2D, Point2D, Point2D] = [
		{ x: 0, y: 0 },
		{ x: w, y: 0 },
		{ x: w, y: h },
		{ x: 0, y: h },
	];

	// Augmented matrix 8 x 9
	const M = new Float64Array(8 * 9);
	for (let i = 0; i < 4; i++) {
		const u = dstPts[i].x;
		const v = dstPts[i].y;
		const x = srcQuadPx[i].x;
		const y = srcQuadPx[i].y;

		const r1 = (i * 2) * 9;
		M[r1 + 0] = u;
		M[r1 + 1] = v;
		M[r1 + 2] = 1;
		M[r1 + 3] = 0;
		M[r1 + 4] = 0;
		M[r1 + 5] = 0;
		M[r1 + 6] = -u * x;
		M[r1 + 7] = -v * x;
		M[r1 + 8] = x;

		const r2 = (i * 2 + 1) * 9;
		M[r2 + 0] = 0;
		M[r2 + 1] = 0;
		M[r2 + 2] = 0;
		M[r2 + 3] = u;
		M[r2 + 4] = v;
		M[r2 + 5] = 1;
		M[r2 + 6] = -u * y;
		M[r2 + 7] = -v * y;
		M[r2 + 8] = y;
	}

	// Gaussian elimination with partial pivoting
	for (let col = 0; col < 8; col++) {
		let pivotRow = col;
		let maxAbs = Math.abs(M[col * 9 + col]);
		for (let row = col + 1; row < 8; row++) {
			const val = Math.abs(M[row * 9 + col]);
			if (val > maxAbs) {
				maxAbs = val;
				pivotRow = row;
			}
		}

		if (pivotRow !== col) {
			for (let k = col; k < 9; k++) {
				const tmp = M[col * 9 + k];
				M[col * 9 + k] = M[pivotRow * 9 + k];
				M[pivotRow * 9 + k] = tmp;
			}
		}

		const pivot = M[col * 9 + col];
		if (Math.abs(pivot) < 1e-12) {
			continue;
		}

		for (let row = col + 1; row < 8; row++) {
			const factor = M[row * 9 + col] / pivot;
			if (factor === 0) continue;
			for (let k = col; k < 9; k++) {
				M[row * 9 + k] -= factor * M[col * 9 + k];
			}
		}
	}

	const H = new Float64Array(9);
	H[8] = 1;
	for (let row = 7; row >= 0; row--) {
		let sum = M[row * 9 + 8];
		for (let col = row + 1; col < 8; col++) {
			sum -= M[row * 9 + col] * H[col];
		}
		const diag = M[row * 9 + row];
		H[row] = Math.abs(diag) < 1e-12 ? 0 : sum / diag;
	}

	return H;
}

export function estimateWarpedDimensions(
	srcW: number,
	srcH: number,
	normQuad: NormalizedQuad,
	maxDimension?: number
): { width: number; height: number; srcQuadPx: [Point2D, Point2D, Point2D, Point2D] } {
	const ordered = orderQuadClockwise(normQuad);
	const srcQuadPx: [Point2D, Point2D, Point2D, Point2D] = [
		{ x: ordered[0].x * (srcW - 1), y: ordered[0].y * (srcH - 1) },
		{ x: ordered[1].x * (srcW - 1), y: ordered[1].y * (srcH - 1) },
		{ x: ordered[2].x * (srcW - 1), y: ordered[2].y * (srcH - 1) },
		{ x: ordered[3].x * (srcW - 1), y: ordered[3].y * (srcH - 1) },
	];

	const topW = Math.hypot(srcQuadPx[1].x - srcQuadPx[0].x, srcQuadPx[1].y - srcQuadPx[0].y);
	const botW = Math.hypot(srcQuadPx[2].x - srcQuadPx[3].x, srcQuadPx[2].y - srcQuadPx[3].y);
	const leftH = Math.hypot(srcQuadPx[3].x - srcQuadPx[0].x, srcQuadPx[3].y - srcQuadPx[0].y);
	const rightH = Math.hypot(srcQuadPx[2].x - srcQuadPx[1].x, srcQuadPx[2].y - srcQuadPx[1].y);

	let width = Math.max(32, Math.round(Math.max(topW, botW)));
	let height = Math.max(32, Math.round(Math.max(leftH, rightH)));

	if (maxDimension && Math.max(width, height) > maxDimension) {
		const scale = maxDimension / Math.max(width, height);
		width = Math.max(32, Math.round(width * scale));
		height = Math.max(32, Math.round(height * scale));
	}

	return { width, height, srcQuadPx };
}

/**
 * Pure RGBA buffer perspective warp using bilinear interpolation (no DOM dependency for core math).
 */
export function warpPerspectiveRGBA(
	srcData: Uint8ClampedArray,
	srcW: number,
	srcH: number,
	normQuad: NormalizedQuad,
	maxDimension?: number
): { data: Uint8ClampedArray; width: number; height: number } {
	const { width: dstW, height: dstH, srcQuadPx } = estimateWarpedDimensions(
		srcW,
		srcH,
		normQuad,
		maxDimension
	);
	const H = computeInverseHomography(dstW, dstH, srcQuadPx);
	const dstData = new Uint8ClampedArray(dstW * dstH * 4);

	const h0 = H[0],
		h1 = H[1],
		h2 = H[2];
	const h3 = H[3],
		h4 = H[4],
		h5 = H[5];
	const h6 = H[6],
		h7 = H[7];

	const maxX = srcW - 1;
	const maxY = srcH - 1;

	let dstOffset = 0;
	for (let v = 0; v < dstH; v++) {
		let numX = h1 * v + h2;
		let numY = h4 * v + h5;
		let den = h7 * v + 1;

		for (let u = 0; u < dstW; u++) {
			const invDen = 1 / den;
			let sx = numX * invDen;
			let sy = numY * invDen;

			if (sx < 0) sx = 0;
			else if (sx > maxX) sx = maxX;
			if (sy < 0) sy = 0;
			else if (sy > maxY) sy = maxY;

			const x0 = sx | 0;
			const y0 = sy | 0;
			const x1 = x0 < maxX ? x0 + 1 : x0;
			const y1 = y0 < maxY ? y0 + 1 : y0;

			const fx = sx - x0;
			const fy = sy - y0;
			const ifx = 1 - fx;
			const ify = 1 - fy;

			const w00 = ifx * ify;
			const w10 = fx * ify;
			const w01 = ifx * fy;
			const w11 = fx * fy;

			const i00 = (y0 * srcW + x0) * 4;
			const i10 = (y0 * srcW + x1) * 4;
			const i01 = (y1 * srcW + x0) * 4;
			const i11 = (y1 * srcW + x1) * 4;

			dstData[dstOffset] =
				srcData[i00] * w00 + srcData[i10] * w10 + srcData[i01] * w01 + srcData[i11] * w11;
			dstData[dstOffset + 1] =
				srcData[i00 + 1] * w00 +
				srcData[i10 + 1] * w10 +
				srcData[i01 + 1] * w01 +
				srcData[i11 + 1] * w11;
			dstData[dstOffset + 2] =
				srcData[i00 + 2] * w00 +
				srcData[i10 + 2] * w10 +
				srcData[i01 + 2] * w01 +
				srcData[i11 + 2] * w11;
			dstData[dstOffset + 3] = 255;

			dstOffset += 4;
			numX += h0;
			numY += h3;
			den += h6;
		}
	}

	return { data: dstData, width: dstW, height: dstH };
}

/**
 * Heuristic document sheet quad detector:
 * Finds a bright paper region placed against a darker desk background.
 * If the image is already full-bleed paper, returns a slightly inset or full quad.
 */
export function detectDocumentQuad(
	srcData: Uint8ClampedArray,
	srcW: number,
	srcH: number
): NormalizedQuad {
	const step = Math.max(1, Math.floor(Math.max(srcW, srcH) / 160));
	const gw = Math.max(8, Math.floor(srcW / step));
	const gh = Math.max(8, Math.floor(srcH / step));
	const luma = new Float32Array(gw * gh);
	const hist = new Uint32Array(256);

	for (let gy = 0; gy < gh; gy++) {
		const sy = Math.min(srcH - 1, gy * step);
		for (let gx = 0; gx < gw; gx++) {
			const sx = Math.min(srcW - 1, gx * step);
			const idx = (sy * srcW + sx) * 4;
			const y = Math.round(
				0.299 * srcData[idx] + 0.587 * srcData[idx + 1] + 0.114 * srcData[idx + 2]
			);
			luma[gy * gw + gx] = y;
			hist[Math.min(255, Math.max(0, y))]++;
		}
	}

	// Otsu threshold between darker desk and lighter paper
	const total = gw * gh;
	let sumAll = 0;
	for (let i = 0; i < 256; i++) sumAll += i * hist[i];

	let sumB = 0;
	let wB = 0;
	let maxVar = 0;
	let threshold = 128;

	for (let t = 0; t < 256; t++) {
		wB += hist[t];
		if (wB === 0) continue;
		const wF = total - wB;
		if (wF === 0) break;

		sumB += t * hist[t];
		const mB = sumB / wB;
		const mF = (sumAll - sumB) / wF;
		const between = wB * wF * (mB - mF) * (mB - mF);
		if (between > maxVar) {
			maxVar = between;
			threshold = t;
		}
	}

	// Check border brightness ratio: if > 78% of border pixels are already above threshold,
	// the user zoomed inside the paper directly -> return comfortable 3% inset quad for easy tweaking
	let borderBright = 0;
	let borderCount = 0;
	for (let gx = 0; gx < gw; gx++) {
		if (luma[gx] >= threshold) borderBright++;
		if (luma[(gh - 1) * gw + gx] >= threshold) borderBright++;
		borderCount += 2;
	}
	for (let gy = 1; gy < gh - 1; gy++) {
		if (luma[gy * gw] >= threshold) borderBright++;
		if (luma[gy * gw + (gw - 1)] >= threshold) borderBright++;
		borderCount += 2;
	}

	if (borderBright / Math.max(1, borderCount) > 0.78) {
		return [
			{ x: 0.03, y: 0.03 },
			{ x: 0.97, y: 0.03 },
			{ x: 0.97, y: 0.97 },
			{ x: 0.03, y: 0.97 },
		];
	}

	// Find largest 4-extreme corners among foreground pixels that have >=5 bright 3x3 neighbors (noise rejection)
	let tlScore = Infinity,
		trScore = -Infinity,
		brScore = -Infinity,
		blScore = Infinity;
	let tl: Point2D = { x: 0.04, y: 0.04 };
	let tr: Point2D = { x: 0.96, y: 0.04 };
	let br: Point2D = { x: 0.96, y: 0.96 };
	let bl: Point2D = { x: 0.04, y: 0.96 };
	let foundCount = 0;

	for (let gy = 1; gy < gh - 1; gy++) {
		for (let gx = 1; gx < gw - 1; gx++) {
			if (luma[gy * gw + gx] < threshold) continue;
			let neighbors = 0;
			for (let dy = -1; dy <= 1; dy++) {
				for (let dx = -1; dx <= 1; dx++) {
					if (luma[(gy + dy) * gw + (gx + dx)] >= threshold) neighbors++;
				}
			}
			if (neighbors < 6) continue;

			foundCount++;
			const nx = gx / (gw - 1);
			const ny = gy / (gh - 1);

			if (nx + ny < tlScore) {
				tlScore = nx + ny;
				tl = { x: nx, y: ny };
			}
			if (nx - ny > trScore) {
				trScore = nx - ny;
				tr = { x: nx, y: ny };
			}
			if (nx + ny > brScore) {
				brScore = nx + ny;
				br = { x: nx, y: ny };
			}
			if (nx - ny < blScore) {
				blScore = nx - ny;
				bl = { x: nx, y: ny };
			}
		}
	}

	// Sanity check area (> 12% of frame)
	const quad = orderQuadClockwise([tl, tr, br, bl]);
	const area =
		0.5 *
		Math.abs(
			quad[0].x * quad[1].y -
				quad[1].x * quad[0].y +
				quad[1].x * quad[2].y -
				quad[2].x * quad[1].y +
				quad[2].x * quad[3].y -
				quad[3].x * quad[2].y +
				quad[3].x * quad[0].y -
				quad[0].x * quad[3].y
		);

	if (foundCount < total * 0.1 || area < 0.12) {
		return createFullQuad();
	}

	return quad;
}
