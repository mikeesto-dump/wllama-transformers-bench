export type RunnerId = 'wllama' | 'transformers';

export type RunnerDevice = 'wasm' | 'webgpu';

export type TransformersDtype =
	| 'auto'
	| 'fp32'
	| 'fp16'
	| 'q8'
	| 'int8'
	| 'uint8'
	| 'q4'
	| 'bnb4'
	| 'q4f16'
	| 'q2'
	| 'q2f16'
	| 'q1'
	| 'q1f16';

export type RunnerPhase = 'idle' | 'loading' | 'ready' | 'running' | 'error';

export interface LoadProgress {
	loaded: number;
	total: number;
	file?: string;
	status?: string;
}

export interface RunnerLoadOptions {
	device: RunnerDevice;
	nCtx: number;
	nThreads: number;
	dtype: TransformersDtype;
}

export interface GenerateOptions {
	prompt: string;
	maxNewTokens: number;
	temperature: number;
	topP: number;
	seed: number;
}

export interface TokenEvent {
	text: string;
	tokenCount: number;
	elapsedMs: number;
}

export interface NativeTimings {
	cachedTokens?: number;
	promptTokens?: number;
	promptMs?: number;
	promptTokensPerSecond?: number;
	predictedTokens?: number;
	predictedMs?: number;
	predictedTokensPerSecond?: number;
}

export interface BenchmarkMetrics {
	loadTimeMs: number | null;
	firstTokenLatencyMs: number | null;
	prefillIshTokensPerSecond: number | null;
	decodeTimeMs: number | null;
	decodeTokensPerSecond: number | null;
	totalTokensPerSecond: number | null;
	totalGenerationTimeMs: number;
	generatedTokens: number;
	promptTokens: number | null;
	peakJsHeapBytes: number | null;
	nativeTimings?: NativeTimings;
}

export interface GenerateResult {
	text: string;
	metrics: BenchmarkMetrics;
}

export interface RunnerSnapshot {
	id: RunnerId;
	label: string;
	phase: RunnerPhase;
	modelId: string;
	device: RunnerDevice | null;
	status: string;
	error: string | null;
	progress: LoadProgress | null;
	loadTimeMs: number | null;
	output: string;
	metrics: BenchmarkMetrics | null;
}

export interface BenchmarkRunner {
	id: RunnerId;
	label: string;
	modelId: string;
	isLoaded(): boolean;
	load(options: RunnerLoadOptions, onProgress?: (progress: LoadProgress) => void): Promise<void>;
	generate(
		options: GenerateOptions,
		onToken?: (event: TokenEvent) => void,
		abortSignal?: AbortSignal
	): Promise<GenerateResult>;
	dispose(): Promise<void>;
}

export const DEFAULT_PROMPT =
	'Write a concise explanation of why browser-side local language model inference is useful for private applications.';

export const WARMUP_PROMPT =
	'List three colors in a comma-separated sequence. Answer with only the list.';

export const PROMPT_PRESETS = {
	short: 'Explain local browser AI in one paragraph.',
	default: DEFAULT_PROMPT,
	long: `${DEFAULT_PROMPT}\n\nInclude practical notes about privacy, latency, offline access, cost control, and what tradeoffs developers should expect when choosing between WASM, WebGPU, GGUF, and ONNX runtimes.`,
	veryLong: `${DEFAULT_PROMPT}\n\nCompare this approach against calling a hosted API. Discuss privacy, latency, offline use, model download size, browser cache behavior, GPU support, memory limits, initialization time, repeated warm runs, and how product teams should decide whether the tradeoff is worthwhile. Structure the answer as a concise technical memo for an engineering lead.`,
	oneK: `${DEFAULT_PROMPT}\n\n${Array(18)
		.fill(
			'Browser-side inference keeps sensitive text on the device, removes network round trips after initialization, and lets product teams offer offline or low-connectivity workflows. The tradeoff is that users pay the model download, cache storage, memory pressure, and hardware variability costs locally.'
		)
		.join(' ')}`,
	twoK: `${DEFAULT_PROMPT}\n\n${Array(36)
		.fill(
			'Browser-side inference keeps sensitive text on the device, removes network round trips after initialization, and lets product teams offer offline or low-connectivity workflows. The tradeoff is that users pay the model download, cache storage, memory pressure, and hardware variability costs locally.'
		)
		.join(' ')}`,
	fourK: `${DEFAULT_PROMPT}\n\n${Array(72)
		.fill(
			'Browser-side inference keeps sensitive text on the device, removes network round trips after initialization, and lets product teams offer offline or low-connectivity workflows. The tradeoff is that users pay the model download, cache storage, memory pressure, and hardware variability costs locally.'
		)
		.join(' ')}`
} as const;

export const OUTPUT_TOKEN_SWEEP = [64, 128, 256, 512] as const;

export const MODEL_IDS = {
	wllama: 'bonsai-1.7b-gguf-q1',
	transformers: 'bonsai-1.7b-onnx-q1'
} as const;

export const WLLAMA_MODEL = {
	id: MODEL_IDS.wllama,
	repo: 'prism-ml/Bonsai-1.7B-gguf',
	filename: 'Bonsai-1.7B-Q1_0.gguf',
	url: 'https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/resolve/main/Bonsai-1.7B-Q1_0.gguf'
} as const;

export const TRANSFORMERS_MODEL = {
	id: MODEL_IDS.transformers,
	model: 'onnx-community/Bonsai-1.7B-ONNX',
	task: 'text-generation',
	device: 'webgpu',
	dtype: 'q1'
} as const;
