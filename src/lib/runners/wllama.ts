import { Wllama, type RawCompletionChunk } from '@wllama/wllama';

import { BenchmarkTimer } from './metrics';
import {
	WLLAMA_MODEL,
	type BenchmarkRunner,
	type GenerateOptions,
	type LoadProgress,
	type NativeTimings
} from './types';

const MODEL_ID = WLLAMA_MODEL.id;
const WLLAMA_WASM_URL = 'https://cdn.jsdelivr.net/npm/@wllama/wllama@3.1.1/src/wasm/wllama.wasm';

export class WllamaRunner implements BenchmarkRunner {
	id = 'wllama' as const;
	label = 'wllama';
	modelId = MODEL_ID;

	private runtime: Wllama | null = null;

	isLoaded() {
		return this.runtime?.isModelLoaded() ?? false;
	}

	async load(
		options: { device: 'wasm' | 'webgpu'; nCtx: number; nThreads: number },
		onProgress?: (progress: LoadProgress) => void
	) {
		await this.dispose();

		const runtime = new Wllama(
			{
				default: WLLAMA_WASM_URL
			},
			{
				allowOffline: true,
				logger: {
					debug: () => {},
					log: console.log,
					warn: console.warn,
					error: console.error
				}
			}
		);

		this.runtime = runtime;

		await runtime.loadModelFromUrl(WLLAMA_MODEL.url, {
			n_ctx: options.nCtx,
			n_threads: options.nThreads,
			n_gpu_layers: options.device === 'webgpu' ? -1 : 0,
			useCache: true,
			progressCallback: ({ loaded, total }) => {
				onProgress?.({
					loaded,
					total,
					file: WLLAMA_MODEL.filename,
					status: 'Downloading Bonsai Q1_0 GGUF model'
				});
			}
		});
	}

	async generate(
		options: GenerateOptions,
		onToken?: (event: { text: string; tokenCount: number; elapsedMs: number }) => void,
		abortSignal?: AbortSignal
	) {
		if (!this.runtime?.isModelLoaded()) {
			throw new Error('wllama model is not loaded.');
		}

		const timer = new BenchmarkTimer();
		let output = '';
		let lastTimings: RawCompletionChunk['timings'] | undefined;

		timer.start();
		const stream = await this.runtime.createCompletion({
			prompt: options.prompt,
			max_tokens: options.maxNewTokens,
			temperature: options.temperature,
			top_p: options.topP,
			seed: options.seed,
			stream: true,
			abortSignal,
			onData: (chunk) => {
				lastTimings = chunk.timings;
				const text = chunk.choices[0]?.text ?? '';
				if (!text) return;

				output += text;
				const event = timer.recordToken(1);
				onToken?.({ text, ...event });
			}
		});

		for await (const chunk of stream) {
			lastTimings = chunk.timings ?? lastTimings;
		}

		timer.finish();
		const nativeTimings = normalizeNativeTimings(lastTimings);

		return {
			text: output,
			metrics: timer.toMetrics(nativeTimings.promptTokens ?? null, nativeTimings)
		};
	}

	async dispose() {
		if (!this.runtime) return;
		await this.runtime.exit();
		this.runtime = null;
	}
}

function normalizeNativeTimings(timings: RawCompletionChunk['timings'] | undefined): NativeTimings {
	if (!timings) return {};

	const promptTokens = timings.prompt_n > 1 ? timings.prompt_n : undefined;

	return {
		cachedTokens: timings.cache_n,
		promptTokens,
		promptMs: promptTokens ? timings.prompt_ms : undefined,
		promptTokensPerSecond: promptTokens ? timings.prompt_per_second : undefined,
		predictedTokens: timings.predicted_n,
		predictedMs: timings.predicted_ms,
		predictedTokensPerSecond: timings.predicted_per_second
	};
}
