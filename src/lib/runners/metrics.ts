import type { BenchmarkMetrics, NativeTimings } from './types';

interface Sample {
	usedJsHeapSize?: number;
}

interface MemoryPerformance extends Performance {
	memory?: Sample;
}

export class BenchmarkTimer {
	private startMs = 0;
	private firstTokenMs: number | null = null;
	private endMs = 0;
	private tokenCount = 0;
	private peakJsHeapBytes: number | null = null;

	start() {
		this.startMs = performance.now();
		this.endMs = this.startMs;
		this.firstTokenMs = null;
		this.tokenCount = 0;
		this.sampleHeap();
	}

	recordToken(increment = 1) {
		this.tokenCount += increment;
		const now = performance.now();
		if (this.firstTokenMs === null) {
			this.firstTokenMs = now;
		}
		this.endMs = now;
		this.sampleHeap();

		return {
			tokenCount: this.tokenCount,
			elapsedMs: now - this.startMs
		};
	}

	finish() {
		this.endMs = performance.now();
		this.sampleHeap();
	}

	toMetrics(promptTokens: number | null, nativeTimings?: NativeTimings): BenchmarkMetrics {
		const totalGenerationTimeMs = Math.max(0, this.endMs - this.startMs);
		const firstTokenLatencyMs =
			this.firstTokenMs === null ? null : Math.max(0, this.firstTokenMs - this.startMs);
		const decodeTimeMs =
			this.firstTokenMs === null ? null : Math.max(0, this.endMs - this.firstTokenMs);
		const decodeTokens = this.firstTokenMs === null ? 0 : Math.max(0, this.tokenCount - 1);

		return {
			loadTimeMs: null,
			firstTokenLatencyMs,
			prefillIshTokensPerSecond:
				promptTokens !== null && firstTokenLatencyMs && firstTokenLatencyMs > 0
					? promptTokens / (firstTokenLatencyMs / 1000)
					: null,
			decodeTimeMs,
			decodeTokensPerSecond:
				decodeTimeMs !== null && decodeTimeMs > 0 ? decodeTokens / (decodeTimeMs / 1000) : null,
			totalTokensPerSecond:
				totalGenerationTimeMs > 0 ? this.tokenCount / (totalGenerationTimeMs / 1000) : null,
			totalGenerationTimeMs,
			generatedTokens: this.tokenCount,
			promptTokens,
			peakJsHeapBytes: this.peakJsHeapBytes,
			nativeTimings
		};
	}

	private sampleHeap() {
		const memory = (performance as MemoryPerformance).memory;
		if (!memory?.usedJsHeapSize) return;
		this.peakJsHeapBytes = Math.max(this.peakJsHeapBytes ?? 0, memory.usedJsHeapSize);
	}
}

export function hasWebGpu() {
	return typeof navigator !== 'undefined' && 'gpu' in navigator;
}

export function hasJsHeapMemory() {
	return typeof performance !== 'undefined' && 'memory' in performance;
}

export function formatBytes(bytes: number | null) {
	if (bytes === null) return 'n/a';
	const units = ['B', 'KB', 'MB', 'GB'];
	let value = bytes;
	let unit = 0;
	while (value >= 1024 && unit < units.length - 1) {
		value /= 1024;
		unit += 1;
	}
	return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

export function formatMetric(value: number | null, suffix = '') {
	if (value === null || Number.isNaN(value)) return 'n/a';
	return `${value.toFixed(value >= 100 ? 0 : 2)}${suffix}`;
}
