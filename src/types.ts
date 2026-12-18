export type LLMProviderType = "gpt" | "claude";

export type ScanFilterPreset = "magic" | "lighten" | "bw" | "original";

export interface Point2D {
	x: number;
	y: number;
}

/**
 * Quad corners ordered clockwise:
 * [topLeft, topRight, bottomRight, bottomLeft]
 * Coordinates are normalized in [0, 1] relative to the rotated working image dimensions.
 */
export type NormalizedQuad = [Point2D, Point2D, Point2D, Point2D];

export interface ScanEnhanceOptions {
	preset: ScanFilterPreset;
	/** 0..100: shadow removal & paper background whitening threshold */
	whitenStrength: number;
	/** 0..100: stroke darkening & S-curve contrast */
	contrastStrength: number;
	/** 0..100: unsharp mask edge crispness */
	sharpenStrength: number;
}

export interface DraftSnapSettings {
	// User-configured LLM fields (strictly the 4 core fields requested)
	modelName: string;
	providerType: LLMProviderType;
	apiUrl: string;
	apiKey: string;

	// Scan & output convenience defaults
	defaultScanPreset: ScanFilterPreset;
	defaultImageWidth: string; // e.g. "" (auto) or "500" for ![[img.png|500]]
	maxWorkingDimension: number; // e.g. 2200px to balance crisp handwriting & mobile speed
}

export const DEFAULT_SETTINGS: DraftSnapSettings = {
	modelName: "gpt-4o",
	providerType: "gpt",
	apiUrl: "https://api.openai.com/v1",
	apiKey: "",
	defaultScanPreset: "magic",
	defaultImageWidth: "",
	maxWorkingDimension: 2200,
};

export const PRESET_DEFAULT_PARAMS: Record<
	ScanFilterPreset,
	Omit<ScanEnhanceOptions, "preset">
> = {
	magic: {
		whitenStrength: 72,
		contrastStrength: 68,
		sharpenStrength: 60,
	},
	lighten: {
		whitenStrength: 55,
		contrastStrength: 35,
		sharpenStrength: 30,
	},
	bw: {
		whitenStrength: 78,
		contrastStrength: 85,
		sharpenStrength: 55,
	},
	original: {
		whitenStrength: 0,
		contrastStrength: 0,
		sharpenStrength: 0,
	},
};

export interface ChatTurn {
	role: "user" | "assistant";
	text: string;
	/** Base64 data URL (e.g. data:image/jpeg;base64,...) included on the initial vision turn */
	imageDataUrl?: string;
}
