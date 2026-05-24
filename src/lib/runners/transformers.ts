import { pipeline, TextStreamer } from '@huggingface/transformers';

import { BenchmarkTimer } from './metrics';
import {
	TRANSFORMERS_MODEL,
	type BenchmarkRunner,
	type GenerateOptions,
	type LoadProgress,
	type RunnerLoadOptions
} from './types';

type TextGenerator = Awaited<ReturnType<typeof pipeline<'text-generation'>>>;

export class TransformersRunner implements BenchmarkRunner {
	id = 'transformers' as const;
	label = 'Transformers.js';
	modelId = TRANSFORMERS_MODEL.id;

	private generator: TextGenerator | null = null;

	isLoaded() {
		return this.generator !== null;
	}

	async load(options: RunnerLoadOptions, onProgress?: (progress: LoadProgress) => void) {
		await this.dispose();

		this.generator = await pipeline(TRANSFORMERS_MODEL.task, TRANSFORMERS_MODEL.model, {
			device: options.device === 'webgpu' ? 'webgpu' : 'wasm',
			dtype: options.dtype,
			progress_callback: (progress) => {
				const loaded = 'loaded' in progress ? Number(progress.loaded) : 0;
				const total = 'total' in progress ? Number(progress.total) : 0;
				const file = 'file' in progress ? String(progress.file) : undefined;
				const status = 'status' in progress ? String(progress.status) : 'Loading model';

				onProgress?.({ loaded, total, file, status });
			}
		});
	}

	async generate(
		options: GenerateOptions,
		onToken?: (event: { text: string; tokenCount: number; elapsedMs: number }) => void
	) {
		if (!this.generator) {
			throw new Error('Transformers.js model is not loaded.');
		}

		const timer = new BenchmarkTimer();
		let output = '';
		let tokenCount = 0;
		let lastTokenEvent = { tokenCount: 0, elapsedMs: 0 };
		const promptTokens = this.generator.tokenizer.encode(options.prompt).length;

		timer.start();
		const streamer = new TextStreamer(this.generator.tokenizer, {
			skip_prompt: true,
			skip_special_tokens: true,
			callback_function: (text) => {
				output += text;
				onToken?.({ text, ...lastTokenEvent });
			},
			token_callback_function: (tokens) => {
				const increment = Math.max(1, tokens.length);
				tokenCount += increment;
				lastTokenEvent = timer.recordToken(increment);
			}
		});

		const result = await this.generator(options.prompt, {
			max_new_tokens: options.maxNewTokens,
			temperature: options.temperature,
			top_p: options.topP,
			do_sample: options.temperature > 0,
			return_full_text: false,
			streamer
		});

		timer.finish();

		if (!output) {
			output = result[0]?.generated_text ?? '';
		}

		return {
			text: output,
			metrics: timer.toMetrics(promptTokens, {
				predictedTokens: tokenCount || undefined
			})
		};
	}

	async dispose() {
		await this.generator?.dispose();
		this.generator = null;
	}
}
