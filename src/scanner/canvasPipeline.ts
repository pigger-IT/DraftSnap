import { NormalizedQuad, ScanEnhanceOptions } from "../types";
import { enhanceDocumentRGBA } from "./docEnhancer";
import { isFullAxisAlignedQuad, warpPerspectiveRGBA } from "./perspective";

/**
 * Loads an image File/Blob onto an offscreen working HTMLCanvasElement,
 * respecting EXIF orientation and capping max side length to protect mobile WebView memory.
 */
export async function loadImageToCanvas(
	file: Blob,
	maxWorkingDim = 2200
): Promise<HTMLCanvasElement> {
	let width: number;
	let height: number;
	let source: CanvasImageSource;
	let cleanup: (() => void) | null = null;

	if (typeof createImageBitmap === "function") {
		try {
			const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
			width = bmp.width;
			height = bmp.height;
			source = bmp;
			cleanup = () => bmp.close();
		} catch {
			const loaded = await loadViaImgElement(file);
			width = loaded.img.naturalWidth || loaded.img.width;
			height = loaded.img.naturalHeight || loaded.img.height;
			source = loaded.img;
			cleanup = loaded.revoke;
		}
	} else {
		const loaded = await loadViaImgElement(file);
		width = loaded.img.naturalWidth || loaded.img.width;
		height = loaded.img.naturalHeight || loaded.img.height;
		source = loaded.img;
		cleanup = loaded.revoke;
	}

	try {
		const maxSide = Math.max(width, height);
		const scale = maxSide > maxWorkingDim ? maxWorkingDim / maxSide : 1;
		const targetW = Math.max(16, Math.round(width * scale));
		const targetH = Math.max(16, Math.round(height * scale));

		const canvas = document.createElement("canvas");
		canvas.width = targetW;
		canvas.height = targetH;
		const ctx = canvas.getContext("2d", { willReadFrequently: true });
		if (!ctx) throw new Error("无法创建 2D Canvas 上下文");
		ctx.imageSmoothingEnabled = true;
		ctx.imageSmoothingQuality = "high";
		ctx.drawImage(source, 0, 0, targetW, targetH);
		return canvas;
	} finally {
		if (cleanup) cleanup();
	}
}

function loadViaImgElement(file: Blob): Promise<{ img: HTMLImageElement; revoke: () => void }> {
	return new Promise((resolve, reject) => {
		const url = URL.createObjectURL(file);
		const img = new Image();
		img.onload = () => resolve({ img, revoke: () => URL.revokeObjectURL(url) });
		img.onerror = () => {
			URL.revokeObjectURL(url);
			reject(new Error("无法解码所选图片"));
		};
		img.src = url;
	});
}

/**
 * Rotates a canvas by 90 degrees clockwise.
 */
export function rotateCanvas90CW(src: HTMLCanvasElement): HTMLCanvasElement {
	const dst = document.createElement("canvas");
	dst.width = src.height;
	dst.height = src.width;
	const ctx = dst.getContext("2d", { willReadFrequently: true });
	if (!ctx) throw new Error("无法创建旋转 Canvas 上下文");
	ctx.translate(dst.width, 0);
	ctx.rotate(Math.PI / 2);
	ctx.drawImage(src, 0, 0);
	return dst;
}

/**
 * Executes 4-point perspective warp + CamScanner document enhancement
 * and returns a newly rendered HTMLCanvasElement.
 */
export function renderScannedCanvas(
	srcCanvas: HTMLCanvasElement,
	quad: NormalizedQuad,
	options: ScanEnhanceOptions,
	maxOutputDim?: number
): HTMLCanvasElement {
	const srcCtx = srcCanvas.getContext("2d", { willReadFrequently: true });
	if (!srcCtx) throw new Error("无法读取源图像素");

	const srcW = srcCanvas.width;
	const srcH = srcCanvas.height;

	let warpedData: Uint8ClampedArray;
	let outW: number;
	let outH: number;

	if (isFullAxisAlignedQuad(quad) && (!maxOutputDim || Math.max(srcW, srcH) <= maxOutputDim)) {
		const raw = srcCtx.getImageData(0, 0, srcW, srcH);
		warpedData = raw.data;
		outW = srcW;
		outH = srcH;
	} else {
		const raw = srcCtx.getImageData(0, 0, srcW, srcH);
		const warped = warpPerspectiveRGBA(raw.data, srcW, srcH, quad, maxOutputDim);
		warpedData = warped.data;
		outW = warped.width;
		outH = warped.height;
	}

	const enhanced = enhanceDocumentRGBA(warpedData, outW, outH, options);

	const outCanvas = document.createElement("canvas");
	outCanvas.width = outW;
	outCanvas.height = outH;
	const outCtx = outCanvas.getContext("2d");
	if (!outCtx) throw new Error("无法创建输出 Canvas 上下文");
	const imgData = new ImageData(new Uint8ClampedArray(enhanced), outW, outH);
	outCtx.putImageData(imgData, 0, 0);
	return outCanvas;
}

export function canvasToArrayBuffer(
	canvas: HTMLCanvasElement,
	mimeType: "image/png" | "image/jpeg" = "image/png",
	quality = 0.9
): Promise<ArrayBuffer> {
	return new Promise((resolve, reject) => {
		canvas.toBlob(
			(blob) => {
				if (!blob) {
					reject(new Error("导出图片失败"));
					return;
				}
				blob.arrayBuffer().then(resolve, reject);
			},
			mimeType,
			quality
		);
	});
}

/**
 * Exports a compact JPEG base64 data URL (capped around 1800px) ideal for fast mobile LLM vision requests.
 */
export function canvasToVisionDataUrl(canvas: HTMLCanvasElement, maxVisionDim = 1800): string {
	let target = canvas;
	const maxSide = Math.max(canvas.width, canvas.height);
	if (maxSide > maxVisionDim) {
		const scale = maxVisionDim / maxSide;
		const tmp = document.createElement("canvas");
		tmp.width = Math.max(32, Math.round(canvas.width * scale));
		tmp.height = Math.max(32, Math.round(canvas.height * scale));
		const ctx = tmp.getContext("2d");
		if (ctx) {
			ctx.fillStyle = "#FFFFFF";
			ctx.fillRect(0, 0, tmp.width, tmp.height);
			ctx.drawImage(canvas, 0, 0, tmp.width, tmp.height);
			target = tmp;
		}
	}
	return target.toDataURL("image/jpeg", 0.86);
}
