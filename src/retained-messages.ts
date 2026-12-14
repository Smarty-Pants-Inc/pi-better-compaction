/**
 * V2 compaction retained-message filtering.
 *
 * After the API returns an encrypted compaction blob, V2 keeps a window of recent
 * user/developer/system messages alongside the blob so the model retains explicit
 * user instructions and context anchors. This module mirrors the filtering and
 * budget logic from codex-rs `compact_remote_v2.rs`.
 */

/** Pi's compaction summary frame, as Pi shows its own summary to the model (core/messages COMPACTION_SUMMARY_PREFIX). */
export const PI_COMPACTION_SUMMARY_PREFIX = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";

/** Whether an input item is a Pi compaction summary as Pi sends it (a user item in Pi's summary frame). */
export function isCheckpointSummaryItem(item: unknown): boolean {
	if (!isRecord(item) || item.role !== "user") return false;
	const { content } = item;
	const first = typeof content === "string" ? content : Array.isArray(content) && isRecord(content[0]) ? content[0].text : undefined;
	return typeof first === "string" && first.startsWith(PI_COMPACTION_SUMMARY_PREFIX);
}

/** Token budget for retained messages (matches codex-rs RETAINED_MESSAGE_TOKEN_BUDGET). */
export const RETAINED_MESSAGE_TOKEN_BUDGET = 65_536;

/**
 * Default per-item cap: messages larger than this are excluded even if they are of a retained role.
 * codex-rs uses 10_000; hosts that wrap the first prompt in a large envelope (Paperclip's is ~11k
 * estimated tokens) would lose their first message, so the default is higher and configurable
 * (`retainedMessageMaxItemTokens`).
 */
export const MAX_SINGLE_ITEM_TOKENS = 32_768;

/** Rough chars-per-token ratio for budget estimation. */
const CHARS_PER_TOKEN = 4;

function isRecord(value: unknown): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value);
}

/**
 * Estimate the token count of an opaque input item by serializing to JSON and
 * dividing by the chars-per-token ratio. This is intentionally rough — codex-rs
 * uses a real tokenizer but we don't have one in the extension runtime.
 */
export function estimateItemTokens(item: unknown): number {
	try {
		const length = JSON.stringify(item).length;
		return Math.ceil(length / CHARS_PER_TOKEN);
	} catch {
		return 0;
	}
}

/**
 * Whether an input item should be retained alongside the compaction blob.
 *
 * Retained roles (matching codex-rs `is_retained_for_remote_compaction_v2`):
 * - `user` messages
 * - `developer` messages
 * - `system` messages
 *
 * Everything else (assistant, function_call, function_call_output, reasoning,
 * compaction, etc.) is excluded.
 */
export function isRetainedItem(item: unknown): boolean {
	if (!isRecord(item)) {
		return false;
	}

	const role = item.role;
	if (typeof role === "string") {
		return role === "user" || role === "developer" || role === "system";
	}

	return false;
}

/** Marks where the middle of an oversized newest user message was cut. */
export function retainedCutMarker(cutChars: number): string {
	return `\n\n[... ${cutChars} characters cut here so this message fits beside the compaction ...]\n\n`;
}

/**
 * The newest user message cut to `maxTokens`: each text part keeps its start and end around a marked cut,
 * in proportion to its length. Other parts (images) stay whole.
 */
function truncateUserMessage(item: Record<string, unknown>, maxTokens: number): Record<string, unknown> {
	const copy = structuredClone(item);
	const parts: Array<{ get: () => string; set: (text: string) => void }> = [];
	if (typeof copy.content === "string") {
		parts.push({ get: () => copy.content as string, set: (text) => { copy.content = text; } });
	} else if (Array.isArray(copy.content)) {
		for (const part of copy.content) {
			if (isRecord(part) && typeof part.text === "string") parts.push({ get: () => part.text as string, set: (text) => { part.text = text; } });
		}
	}
	const originals = parts.map((part) => part.get());
	const total = originals.reduce((sum, text) => sum + text.length, 0);
	if (total === 0) return copy;
	// JSON escaping makes the estimate larger than the text, so shrink until the estimate fits.
	let ratio = Math.min(1, maxTokens / estimateItemTokens(item));
	for (let attempt = 0; attempt < 8; attempt++) {
		parts.forEach((part, index) => {
			const text = originals[index]!;
			const keep = Math.floor(text.length * ratio);
			if (keep >= text.length) return part.set(text);
			const head = Math.ceil(keep / 2), tail = Math.floor(keep / 2);
			part.set(text.slice(0, head) + retainedCutMarker(text.length - head - tail) + text.slice(text.length - tail));
		});
		const tokens = estimateItemTokens(copy);
		if (tokens <= maxTokens) break;
		ratio *= (maxTokens / tokens) * 0.98;
	}
	return copy;
}

/**
 * From a list of Responses API input items, select the most recent retained
 * messages that fit within the token budget. Items are selected newest-first
 * (reverse order) and returned in their original chronological order.
 *
 * The newest user message is always kept: when it is larger than `maxItemTokens` it is cut to that size,
 * start and end kept around a marked cut, never skipped. Otherwise the model would see, after the checkpoint,
 * an older instruction as the latest one and answer it (tracker #25624 take 3; current codex-rs likewise
 * truncates rather than drops the newest retained message, compact_remote_v2.rs). Other oversized individual
 * items (> maxItemTokens) are skipped.
 */
export function buildRetainedMessages(
	input: readonly unknown[],
	budget: number = RETAINED_MESSAGE_TOKEN_BUDGET,
	maxItemTokens: number = MAX_SINGLE_ITEM_TOKENS,
): unknown[] {
	return selectRetained(input, budget, maxItemTokens, 0, false)!;
}

/**
 * The retained messages beside a new text summary of `summaryTokens`. The protected newest user message is
 * reserved first, exactly as without a summary; the summary takes what it leaves, and older messages get the
 * rest. Undefined when the summary does not fit beside the protected message: the caller keeps the window
 * without a summary rather than lose the newest instruction. An earlier summary the new one replaces is never
 * retained (the newest user message aside).
 */
export function buildRetainedMessagesBesideSummary(
	input: readonly unknown[],
	summaryTokens: number,
	maxItemTokens: number = MAX_SINGLE_ITEM_TOKENS,
	budget: number = RETAINED_MESSAGE_TOKEN_BUDGET,
): unknown[] | undefined {
	return selectRetained(input, budget, maxItemTokens, summaryTokens, true);
}

function selectRetained(
	input: readonly unknown[],
	budget: number,
	maxItemTokens: number,
	reserve: number,
	dropSummaries: boolean,
): unknown[] | undefined {
	let newestUser = -1;
	for (let i = 0; i < input.length; i++) {
		if (!isRecord(input[i]) || (input[i] as Record<string, unknown>).role !== "user") continue;
		// Beside a new summary, an earlier summary is no message a person wrote.
		if (dropSummaries && isCheckpointSummaryItem(input[i])) continue;
		newestUser = i;
	}
	// Filter to retained roles first.
	const retained: Array<{ index: number; item: unknown; tokens: number }> = [];
	for (let i = 0; i < input.length; i++) {
		let item = input[i];
		if (!isRetainedItem(item)) continue;
		// A previous checkpoint's text summary is carried by the new checkpoint's summary, not retained again.
		if (dropSummaries && i !== newestUser && isCheckpointSummaryItem(item)) continue;

		let tokens = estimateItemTokens(item);
		if (i === newestUser && tokens > Math.min(maxItemTokens, budget)) {
			item = truncateUserMessage(item as Record<string, unknown>, Math.min(maxItemTokens, budget));
			tokens = estimateItemTokens(item);
			if (tokens > budget) continue; // A budget too small for even its frame keeps nothing.
		} else if (tokens > maxItemTokens) continue;

		retained.push({ index: i, item, tokens });
	}

	// Select from newest to oldest within what the newest user message (and a summary beside it) leaves; that
	// message is always kept.
	const kept = retained.find((entry) => entry.index === newestUser);
	let remaining = budget - (kept?.tokens ?? 0) - reserve;
	if (remaining < 0) return reserve > 0 ? undefined : [];
	const selected: typeof retained = kept ? [kept] : [];

	for (let i = retained.length - 1; i >= 0; i--) {
		const entry = retained[i]!;
		if (entry === kept) continue;
		if (entry.tokens > remaining) break;
		remaining -= entry.tokens;
		selected.push(entry);
	}

	// Return in original chronological order.
	selected.sort((left, right) => left.index - right.index);
	return selected.map((entry) => structuredClone(entry.item));
}
