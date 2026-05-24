<script lang="ts">
	import { onDestroy, onMount } from 'svelte';

	import { formatBytes, formatMetric, hasJsHeapMemory, hasWebGpu } from '$lib/runners/metrics';
	import { TransformersRunner } from '$lib/runners/transformers';
	import {
		DEFAULT_PROMPT,
		OUTPUT_TOKEN_SWEEP,
		PROMPT_PRESETS,
		WARMUP_PROMPT,
		type BenchmarkMetrics,
		type BenchmarkRunner,
		type LoadProgress,
		type RunnerDevice,
		type RunnerId,
		type RunnerSnapshot,
		type TransformersDtype
	} from '$lib/runners/types';
	import { WllamaRunner } from '$lib/runners/wllama';

	interface HistoryRow {
		id: string;
		round: number | null;
		position: number | null;
		runner: string;
		device: RunnerDevice | null;
		maxTokens: number;
		promptChars: number;
		metrics: BenchmarkMetrics;
	}

	interface SummaryRow {
		key: string;
		runner: string;
		maxTokens: number;
		samples: number;
		loadMs: Stats;
		firstOutputMs: Stats;
		decodeTokensPerSecond: Stats;
		totalTokensPerSecond: Stats;
		generationMs: Stats;
	}

	interface Stats {
		median: number | null;
		min: number | null;
		max: number | null;
	}

	const runners: Record<RunnerId, BenchmarkRunner> = {
		wllama: new WllamaRunner(),
		transformers: new TransformersRunner()
	};

	let prompt = $state(DEFAULT_PROMPT);
	let maxNewTokens = $state(64);
	let temperature = $state(0);
	let topP = $state(0.95);
	let seed = $state(42);
	let device = $state<RunnerDevice>('webgpu');
	let dtype = $state<TransformersDtype>('q1');
	let nCtx = $state(2048);
	let nThreads = $state(4);
	let webGpuAvailable = $state(false);
	let jsHeapAvailable = $state(false);
	let isolated = $state(false);
	let isBatchRunning = $state(false);
	let benchmarkRound = $state(0);
	let trialsPerToken = $state(5);
	let history = $state<HistoryRow[]>([]);

	let snapshots = $state<Record<RunnerId, RunnerSnapshot>>({
		wllama: initialSnapshot('wllama'),
		transformers: initialSnapshot('transformers')
	});

	onMount(() => {
		webGpuAvailable = hasWebGpu();
		jsHeapAvailable = hasJsHeapMemory();
		isolated = globalThis.crossOriginIsolated;
		if (!webGpuAvailable) device = 'wasm';
	});

	onDestroy(() => {
		void Promise.all(Object.values(runners).map((runner) => runner.dispose()));
	});

	function initialSnapshot(id: RunnerId): RunnerSnapshot {
		const runner = runners[id];
		return {
			id,
			label: runner.label,
			modelId: runner.modelId,
			phase: 'idle',
			device: null,
			status: 'Not loaded',
			error: null,
			progress: null,
			loadTimeMs: null,
			output: '',
			metrics: null
		};
	}

	function patchSnapshot(id: RunnerId, patch: Partial<RunnerSnapshot>) {
		snapshots = {
			...snapshots,
			[id]: {
				...snapshots[id],
				...patch
			}
		};
	}

	function progressText(progress: LoadProgress | null) {
		if (!progress) return '';
		if (!progress.total) return progress.status ?? 'Working';
		const pct = (progress.loaded / progress.total) * 100;
		return `${pct.toFixed(1)}% · ${formatBytes(progress.loaded)} / ${formatBytes(progress.total)}`;
	}

	function progressPercent(progress: LoadProgress | null) {
		if (!progress?.total) return 0;
		return Math.min(100, Math.max(0, (progress.loaded / progress.total) * 100));
	}

	async function loadRunner(id: RunnerId) {
		const runner = runners[id];
		patchSnapshot(id, {
			phase: 'loading',
			device,
			status: 'Loading model',
			error: null,
			progress: null,
			loadTimeMs: null,
			metrics: null,
			output: ''
		});

		try {
			const loadStart = performance.now();
			await runner.load({ device, nCtx, nThreads, dtype }, (progress) =>
				patchSnapshot(id, { progress, status: progress.status ?? 'Loading model' })
			);
			const loadTimeMs = performance.now() - loadStart;
			patchSnapshot(id, {
				phase: 'ready',
				status: 'Ready',
				progress: null,
				loadTimeMs
			});
			return true;
		} catch (error) {
			patchSnapshot(id, {
				phase: 'error',
				status: 'Load failed',
				error: error instanceof Error ? error.message : String(error)
			});
			return false;
		}
	}

	async function runRunner(id: RunnerId) {
		const runner = runners[id];
		if (!runner.isLoaded()) {
			await loadRunner(id);
			if (!runner.isLoaded()) return;
		}

		await runTrial(id, maxNewTokens, null, null);
	}

	async function runTrial(
		id: RunnerId,
		tokenCount: number,
		round: number | null,
		position: number | null
	) {
		const runner = runners[id];
		patchSnapshot(id, {
			phase: 'running',
			status: round === null ? 'Generating' : `Round ${round + 1} trial`,
			error: null,
			output: '',
			metrics: null
		});

		try {
			const result = await runner.generate(
				{ prompt, maxNewTokens: tokenCount, temperature, topP, seed },
				(event) => {
					if (!event.text) return;
					patchSnapshot(id, { output: snapshots[id].output + event.text });
				}
			);
			const metrics = {
				...result.metrics,
				loadTimeMs: snapshots[id].loadTimeMs
			};

			patchSnapshot(id, {
				phase: 'ready',
				status: 'Ready',
				output: result.text,
				metrics
			});
			addHistory(id, metrics, tokenCount, round, position);
		} catch (error) {
			patchSnapshot(id, {
				phase: 'error',
				status: 'Run failed',
				error: error instanceof Error ? error.message : String(error)
			});
		}
	}

	async function loadBoth() {
		await loadRunner('wllama');
		await loadRunner('transformers');
	}

	async function runBoth() {
		isBatchRunning = true;
		try {
			await runBenchmarkRound(maxNewTokens, benchmarkRound);
			benchmarkRound += 1;
		} finally {
			isBatchRunning = false;
		}
	}

	async function runTokenSweep() {
		isBatchRunning = true;
		try {
			for (const tokenCount of OUTPUT_TOKEN_SWEEP) {
				maxNewTokens = tokenCount;
				for (let trial = 0; trial < trialsPerToken; trial += 1) {
					await runBenchmarkRound(tokenCount, benchmarkRound);
					benchmarkRound += 1;
				}
			}
		} finally {
			isBatchRunning = false;
		}
	}

	async function runBenchmarkRound(tokenCount: number, round: number) {
		const order: RunnerId[] =
			round % 2 === 0 ? ['wllama', 'transformers'] : ['transformers', 'wllama'];

		for (const [index, runtime] of order.entries()) {
			await runColdRuntimeTrial(runtime, tokenCount, round, index + 1);
			await sleep(2000);
		}
	}

	async function runColdRuntimeTrial(
		id: RunnerId,
		tokenCount: number,
		round: number,
		position: number
	) {
		await runners[id].dispose();
		patchSnapshot(id, initialSnapshot(id));

		const loaded = await loadRunner(id);
		if (!loaded) return;

		try {
			await warmupRuntime(id);
			await runTrial(id, tokenCount, round, position);
		} catch (error) {
			patchSnapshot(id, {
				phase: 'error',
				status: 'Benchmark failed',
				error: error instanceof Error ? error.message : String(error)
			});
		} finally {
			patchSnapshot(id, { status: 'Disposing' });
			await runners[id].dispose();
			patchSnapshot(id, { phase: 'idle', status: 'Disposed' });
		}
	}

	async function warmupRuntime(id: RunnerId) {
		patchSnapshot(id, {
			phase: 'running',
			status: 'Warmup',
			error: null,
			output: '',
			metrics: null
		});

		await runners[id].generate({
			prompt: WARMUP_PROMPT,
			maxNewTokens: 8,
			temperature,
			topP,
			seed
		});
	}

	function sleep(ms: number) {
		return new Promise((resolve) => window.setTimeout(resolve, ms));
	}

	function addHistory(
		id: RunnerId,
		metrics: BenchmarkMetrics,
		tokenCount: number,
		round: number | null,
		position: number | null
	) {
		const row: HistoryRow = {
			id: `${id}-${Date.now()}-${history.length}`,
			round,
			position,
			runner: runners[id].label,
			device: snapshots[id].device,
			maxTokens: tokenCount,
			promptChars: prompt.length,
			metrics
		};
		history = [row, ...history].slice(0, 40);
	}

	function metricRows(metrics: BenchmarkMetrics | null) {
		return [
			['Load/init', formatMetric(metrics?.loadTimeMs ?? null, ' ms')],
			['First callback / emit', formatMetric(metrics?.firstTokenLatencyMs ?? null, ' ms')],
			['Prefill-ish', formatMetric(metrics?.prefillIshTokensPerSecond ?? null, ' tok/s')],
			['Decode time', formatMetric(metrics?.decodeTimeMs ?? null, ' ms')],
			['Decode', formatMetric(metrics?.decodeTokensPerSecond ?? null, ' tok/s')],
			['Total throughput', formatMetric(metrics?.totalTokensPerSecond ?? null, ' tok/s')],
			['Generation time', formatMetric(metrics?.totalGenerationTimeMs ?? null, ' ms')],
			['Generated', metrics ? String(metrics.generatedTokens) : 'n/a'],
			[
				'Prompt tokens',
				metrics?.promptTokens === null || !metrics ? 'n/a' : String(metrics.promptTokens)
			],
			['Peak JS heap', formatBytes(metrics?.peakJsHeapBytes ?? null)]
		];
	}

	function summaryRows(rows: HistoryRow[]): SummaryRow[] {
		const groups: Array<{ key: string; rows: HistoryRow[] }> = [];

		for (const row of rows) {
			const key = `${row.runner}:${row.maxTokens}`;
			const group = groups.find((item) => item.key === key);
			if (group) {
				group.rows = [...group.rows, row];
			} else {
				groups.push({ key, rows: [row] });
			}
		}

		return groups
			.map(({ key, rows: group }) => ({
				key,
				runner: group[0].runner,
				maxTokens: group[0].maxTokens,
				samples: group.length,
				loadMs: stats(group.map((row) => row.metrics.loadTimeMs)),
				firstOutputMs: stats(group.map((row) => row.metrics.firstTokenLatencyMs)),
				decodeTokensPerSecond: stats(group.map((row) => row.metrics.decodeTokensPerSecond)),
				totalTokensPerSecond: stats(group.map((row) => row.metrics.totalTokensPerSecond)),
				generationMs: stats(group.map((row) => row.metrics.totalGenerationTimeMs))
			}))
			.sort((a, b) => a.maxTokens - b.maxTokens || a.runner.localeCompare(b.runner));
	}

	function stats(values: Array<number | null>): Stats {
		const sorted = values
			.filter((value): value is number => value !== null && Number.isFinite(value))
			.sort((a, b) => a - b);

		if (!sorted.length) {
			return { median: null, min: null, max: null };
		}

		const middle = Math.floor(sorted.length / 2);
		const median =
			sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];

		return {
			median,
			min: sorted[0],
			max: sorted[sorted.length - 1]
		};
	}

	function formatStats(statsValue: Stats, suffix = '') {
		if (statsValue.median === null) return 'n/a';
		return `${formatMetric(statsValue.median, suffix)} (${formatMetric(statsValue.min, suffix)}-${formatMetric(statsValue.max, suffix)})`;
	}
</script>

<svelte:head>
	<title>Bonsai browser benchmark</title>
</svelte:head>

<main class="min-h-screen px-4 py-5 sm:px-6 lg:px-8">
	<div class="mx-auto flex max-w-7xl flex-col gap-5">
		<header
			class="flex flex-col gap-3 border-b border-stone-300 pb-4 lg:flex-row lg:items-end lg:justify-between"
		>
			<div>
				<h1 class="text-2xl font-semibold tracking-normal text-stone-950">
					Bonsai browser benchmark
				</h1>
				<p class="mt-1 max-w-3xl text-sm text-stone-600">
					Compare wllama GGUF against Transformers.js ONNX in the same browser session.
				</p>
			</div>
			<div class="flex flex-wrap gap-2 text-xs text-stone-600">
				<span class="border border-stone-300 px-2 py-1"
					>WebGPU: {webGpuAvailable ? 'available' : 'unavailable'}</span
				>
				<span class="border border-stone-300 px-2 py-1"
					>JS heap: {jsHeapAvailable ? 'available' : 'unavailable'}</span
				>
				<span class="border border-stone-300 px-2 py-1">Isolated: {isolated ? 'yes' : 'no'}</span>
			</div>
		</header>

		<section class="grid gap-4 lg:grid-cols-[minmax(0,1fr)_340px]">
			<div class="flex flex-col gap-3">
				<div class="flex flex-wrap items-center justify-between gap-2">
					<label class="text-sm font-medium text-stone-800" for="prompt">Prompt</label>
					<div class="flex flex-wrap gap-2">
						<button
							class="border border-stone-300 px-2 py-1 text-xs text-stone-700"
							onclick={() => (prompt = PROMPT_PRESETS.short)}>Short</button
						>
						<button
							class="border border-stone-300 px-2 py-1 text-xs text-stone-700"
							onclick={() => (prompt = PROMPT_PRESETS.default)}>Default</button
						>
						<button
							class="border border-stone-300 px-2 py-1 text-xs text-stone-700"
							onclick={() => (prompt = PROMPT_PRESETS.long)}>Long</button
						>
						<button
							class="border border-stone-300 px-2 py-1 text-xs text-stone-700"
							onclick={() => (prompt = PROMPT_PRESETS.veryLong)}>Very long</button
						>
						<button
							class="border border-stone-300 px-2 py-1 text-xs text-stone-700"
							onclick={() => (prompt = PROMPT_PRESETS.oneK)}>~1k</button
						>
						<button
							class="border border-stone-300 px-2 py-1 text-xs text-stone-700"
							onclick={() => (prompt = PROMPT_PRESETS.twoK)}>~2k</button
						>
						<button
							class="border border-stone-300 px-2 py-1 text-xs text-stone-700"
							onclick={() => (prompt = PROMPT_PRESETS.fourK)}>~4k</button
						>
					</div>
				</div>
				<textarea
					id="prompt"
					class="min-h-36 w-full resize-y border border-stone-300 bg-white p-3 text-sm leading-6 outline-none focus:border-emerald-700"
					bind:value={prompt}
				></textarea>
			</div>

			<div class="grid gap-3 border border-stone-300 bg-white p-3">
				<div class="grid grid-cols-2 gap-3">
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>Device</span>
						<select
							class="border border-stone-300 bg-white px-2 py-2 text-sm text-stone-900 normal-case"
							bind:value={device}
						>
							<option value="webgpu" disabled={!webGpuAvailable}>WebGPU</option>
							<option value="wasm">WASM</option>
						</select>
					</label>
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>ONNX dtype</span>
						<select
							class="border border-stone-300 bg-white px-2 py-2 text-sm text-stone-900 normal-case"
							bind:value={dtype}
						>
							<option value="q1">q1</option>
							<option value="q1f16">q1f16</option>
							<option value="q4f16">q4f16</option>
							<option value="q4">q4</option>
							<option value="q8">q8</option>
							<option value="fp16">fp16</option>
							<option value="fp32">fp32</option>
						</select>
					</label>
				</div>

				<div class="grid grid-cols-2 gap-3">
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>Max tokens</span>
						<input
							class="border border-stone-300 px-2 py-2 text-sm text-stone-900 normal-case"
							type="number"
							min="1"
							max="1024"
							bind:value={maxNewTokens}
						/>
					</label>
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>Temperature</span>
						<input
							class="border border-stone-300 px-2 py-2 text-sm text-stone-900 normal-case"
							type="number"
							min="0"
							max="2"
							step="0.05"
							bind:value={temperature}
						/>
					</label>
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>Top P</span>
						<input
							class="border border-stone-300 px-2 py-2 text-sm text-stone-900 normal-case"
							type="number"
							min="0.01"
							max="1"
							step="0.01"
							bind:value={topP}
						/>
					</label>
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>Seed</span>
						<input
							class="border border-stone-300 px-2 py-2 text-sm text-stone-900 normal-case"
							type="number"
							bind:value={seed}
						/>
					</label>
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>wllama ctx</span>
						<input
							class="border border-stone-300 px-2 py-2 text-sm text-stone-900 normal-case"
							type="number"
							min="512"
							step="512"
							bind:value={nCtx}
						/>
					</label>
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>Threads</span>
						<input
							class="border border-stone-300 px-2 py-2 text-sm text-stone-900 normal-case"
							type="number"
							min="1"
							max="16"
							bind:value={nThreads}
						/>
					</label>
					<label class="grid gap-1 text-xs font-medium text-stone-500 uppercase">
						<span>Trials/token</span>
						<input
							class="border border-stone-300 px-2 py-2 text-sm text-stone-900 normal-case"
							type="number"
							min="1"
							max="20"
							bind:value={trialsPerToken}
						/>
					</label>
				</div>

				<div class="grid grid-cols-2 gap-2">
					<button
						class="bg-stone-900 px-3 py-2 text-sm font-medium text-white disabled:bg-stone-400"
						disabled={snapshots.wllama.phase === 'loading' ||
							snapshots.transformers.phase === 'loading' ||
							isBatchRunning}
						onclick={loadBoth}>Load both</button
					>
					<button
						class="bg-emerald-700 px-3 py-2 text-sm font-medium text-white disabled:bg-stone-400"
						disabled={snapshots.wllama.phase === 'running' ||
							snapshots.transformers.phase === 'running' ||
							isBatchRunning}
						onclick={runBoth}>Benchmark round</button
					>
				</div>
				<button
					class="border border-emerald-700 px-3 py-2 text-sm font-medium text-emerald-800 disabled:border-stone-300 disabled:text-stone-400"
					disabled={snapshots.wllama.phase === 'loading' ||
						snapshots.transformers.phase === 'loading' ||
						snapshots.wllama.phase === 'running' ||
						snapshots.transformers.phase === 'running' ||
						isBatchRunning}
					onclick={runTokenSweep}>Run 64/128/256/512 sweep</button
				>
				<p class="text-xs leading-5 text-stone-500">
					Benchmark rounds alternate runtime order, load fresh, warm up, run the trial, dispose,
					then pause for 2 seconds. Sweeps run {trialsPerToken} repeated rounds for each token length.
				</p>
			</div>
		</section>

		{#if history.length}
			<section class="border border-stone-300 bg-white p-4">
				<h2 class="mb-3 text-lg font-semibold text-stone-950">Median summary</h2>
				<div class="overflow-x-auto">
					<table class="w-full min-w-[980px] border-collapse text-left text-sm">
						<thead>
							<tr class="border-b border-stone-300 text-xs text-stone-500 uppercase">
								<th class="py-2 pr-3 font-medium">Runtime</th>
								<th class="py-2 pr-3 font-medium">Max</th>
								<th class="py-2 pr-3 font-medium">Samples</th>
								<th class="py-2 pr-3 font-medium">Load med (min-max)</th>
								<th class="py-2 pr-3 font-medium">First emit med</th>
								<th class="py-2 pr-3 font-medium">Decode med</th>
								<th class="py-2 pr-3 font-medium">Total med</th>
								<th class="py-2 pr-3 font-medium">Gen time med</th>
							</tr>
						</thead>
						<tbody>
							{#each summaryRows(history) as row (row.key)}
								<tr class="border-b border-stone-200 last:border-b-0">
									<td class="py-2 pr-3 text-stone-950">{row.runner}</td>
									<td class="py-2 pr-3 text-stone-700">{row.maxTokens}</td>
									<td class="py-2 pr-3 text-stone-700">{row.samples}</td>
									<td class="py-2 pr-3 text-stone-700">{formatStats(row.loadMs, ' ms')}</td>
									<td class="py-2 pr-3 text-stone-700">{formatStats(row.firstOutputMs, ' ms')}</td>
									<td class="py-2 pr-3 text-stone-700"
										>{formatStats(row.decodeTokensPerSecond, ' tok/s')}</td
									>
									<td class="py-2 pr-3 text-stone-700"
										>{formatStats(row.totalTokensPerSecond, ' tok/s')}</td
									>
									<td class="py-2 pr-3 text-stone-700">{formatStats(row.generationMs, ' ms')}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</section>

			<section class="border border-stone-300 bg-white p-4">
				<div class="mb-3 flex items-center justify-between gap-3">
					<h2 class="text-lg font-semibold text-stone-950">Result history</h2>
					<button
						class="border border-stone-300 px-2 py-1 text-xs text-stone-700"
						onclick={() => {
							history = [];
							benchmarkRound = 0;
						}}>Clear</button
					>
				</div>
				<div class="overflow-x-auto">
					<table class="w-full min-w-[920px] border-collapse text-left text-sm">
						<thead>
							<tr class="border-b border-stone-300 text-xs text-stone-500 uppercase">
								<th class="py-2 pr-3 font-medium">Runtime</th>
								<th class="py-2 pr-3 font-medium">Round</th>
								<th class="py-2 pr-3 font-medium">Pos</th>
								<th class="py-2 pr-3 font-medium">Device</th>
								<th class="py-2 pr-3 font-medium">Max</th>
								<th class="py-2 pr-3 font-medium">Prompt</th>
								<th class="py-2 pr-3 font-medium">Prompt toks</th>
								<th class="py-2 pr-3 font-medium">Generated</th>
								<th class="py-2 pr-3 font-medium">Load</th>
								<th class="py-2 pr-3 font-medium">First emit</th>
								<th class="py-2 pr-3 font-medium">Decode</th>
								<th class="py-2 pr-3 font-medium">Total</th>
								<th class="py-2 pr-3 font-medium">Gen time</th>
							</tr>
						</thead>
						<tbody>
							{#each history as row (row.id)}
								<tr class="border-b border-stone-200 last:border-b-0">
									<td class="py-2 pr-3 text-stone-950">{row.runner}</td>
									<td class="py-2 pr-3 text-stone-700"
										>{row.round === null ? 'manual' : row.round + 1}</td
									>
									<td class="py-2 pr-3 text-stone-700">{row.position ?? 'n/a'}</td>
									<td class="py-2 pr-3 text-stone-700">{row.device ?? 'n/a'}</td>
									<td class="py-2 pr-3 text-stone-700">{row.maxTokens}</td>
									<td class="py-2 pr-3 text-stone-700">{row.promptChars} chars</td>
									<td class="py-2 pr-3 text-stone-700">{row.metrics.promptTokens ?? 'n/a'}</td>
									<td class="py-2 pr-3 text-stone-700">{row.metrics.generatedTokens}</td>
									<td class="py-2 pr-3 text-stone-700"
										>{formatMetric(row.metrics.loadTimeMs, ' ms')}</td
									>
									<td class="py-2 pr-3 text-stone-700"
										>{formatMetric(row.metrics.firstTokenLatencyMs, ' ms')}</td
									>
									<td class="py-2 pr-3 text-stone-700"
										>{formatMetric(row.metrics.decodeTokensPerSecond, ' tok/s')}</td
									>
									<td class="py-2 pr-3 text-stone-700"
										>{formatMetric(row.metrics.totalTokensPerSecond, ' tok/s')}</td
									>
									<td class="py-2 pr-3 text-stone-700"
										>{formatMetric(row.metrics.totalGenerationTimeMs, ' ms')}</td
									>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</section>
		{/if}

		<section class="grid gap-4 lg:grid-cols-2">
			{#each Object.values(snapshots) as snapshot (snapshot.id)}
				<article class="flex min-h-[520px] flex-col border border-stone-300 bg-white">
					<div
						class="flex flex-wrap items-start justify-between gap-3 border-b border-stone-200 p-4"
					>
						<div>
							<h2 class="text-lg font-semibold text-stone-950">{snapshot.label}</h2>
							<p class="mt-1 text-xs break-all text-stone-500">{snapshot.modelId}</p>
						</div>
						<div class="flex gap-2">
							<button
								class="border border-stone-300 px-3 py-2 text-sm font-medium disabled:text-stone-400"
								disabled={snapshot.phase === 'loading' || snapshot.phase === 'running'}
								onclick={() => loadRunner(snapshot.id)}>Load</button
							>
							<button
								class="border border-emerald-700 px-3 py-2 text-sm font-medium text-emerald-800 disabled:border-stone-300 disabled:text-stone-400"
								disabled={snapshot.phase === 'loading' || snapshot.phase === 'running'}
								onclick={() => runRunner(snapshot.id)}>Run</button
							>
						</div>
					</div>

					<div class="grid gap-3 p-4">
						<div class="flex flex-wrap items-center gap-2 text-xs text-stone-600">
							<span class="bg-stone-100 px-2 py-1">{snapshot.status}</span>
							{#if snapshot.device}
								<span class="bg-stone-100 px-2 py-1">{snapshot.device}</span>
							{/if}
						</div>

						{#if snapshot.progress}
							<div class="grid gap-1">
								<div class="h-2 overflow-hidden bg-stone-200">
									<div
										class="h-full bg-emerald-700"
										style={`width: ${progressPercent(snapshot.progress)}%`}
									></div>
								</div>
								<p class="text-xs text-stone-500">{progressText(snapshot.progress)}</p>
							</div>
						{/if}

						{#if snapshot.error}
							<p class="border border-red-300 bg-red-50 p-3 text-sm text-red-800">
								{snapshot.error}
							</p>
						{/if}

						<pre
							class="min-h-40 border border-stone-200 bg-stone-50 p-3 text-sm leading-6 whitespace-pre-wrap text-stone-900">{snapshot.output ||
								'Output will appear here.'}</pre>

						<div class="overflow-x-auto">
							<table class="w-full border-collapse text-left text-sm">
								<tbody>
									{#each metricRows(snapshot.metrics) as row (row[0])}
										<tr class="border-b border-stone-200 last:border-b-0">
											<th class="w-44 py-2 pr-3 font-medium text-stone-500">{row[0]}</th>
											<td class="py-2 text-stone-950">{row[1]}</td>
										</tr>
									{/each}
									{#if snapshot.metrics?.nativeTimings?.promptTokensPerSecond}
										<tr class="border-b border-stone-200">
											<th class="w-44 py-2 pr-3 font-medium text-stone-500">Native prefill</th>
											<td class="py-2 text-stone-950"
												>{formatMetric(
													snapshot.metrics.nativeTimings.promptTokensPerSecond,
													' tok/s'
												)}</td
											>
										</tr>
									{/if}
									{#if snapshot.metrics?.nativeTimings?.cachedTokens !== undefined}
										<tr class="border-b border-stone-200">
											<th class="w-44 py-2 pr-3 font-medium text-stone-500">Native cache</th>
											<td class="py-2 text-stone-950"
												>{snapshot.metrics.nativeTimings.cachedTokens} tokens</td
											>
										</tr>
									{/if}
									{#if snapshot.metrics?.nativeTimings?.predictedTokensPerSecond}
										<tr>
											<th class="w-44 py-2 pr-3 font-medium text-stone-500">Native decode</th>
											<td class="py-2 text-stone-950"
												>{formatMetric(
													snapshot.metrics.nativeTimings.predictedTokensPerSecond,
													' tok/s'
												)}</td
											>
										</tr>
									{/if}
								</tbody>
							</table>
						</div>
					</div>
				</article>
			{/each}
		</section>
	</div>
</main>
