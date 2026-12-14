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
 * Default per-item cap for older retained messages: one larger than this is excluded even if it is of a retained
 * role. The newest user message a person wrote (chosen by provenance, or on a re-compaction with none written
 * since, the previous checkpoint's last user item) is exempt: it stays whole while it fits
 * RETAINED_MESSAGE_TOKEN_BUDGET and is cut, on character boundaries, only beyond it.
 * codex-rs uses 10_000; hosts that wrap the first prompt in a large envelope (Paperclip's is ~11k
 * estimated tokens) would lose their first message, so the default is higher and configurable
 * (`retainedMessageMaxItemTokens`).
 */
export const MAX_SINGLE_ITEM_TOKENS = 32_768;

/** Rough chars-per-token ratio for budget estimation. */
const CHARS_PER_TOKEN = 4;

/** The fixed size an inline image counts as (fitting-prefix.ts inputChars). */
const INLINE_IMAGE_CHARS = 4800;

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
		// An inline image is counted at a fixed size, as the compaction request sizing does (fitting-prefix.ts
		// inputChars), never by its base64 length: a large image must not crowd out the message it belongs to.
		const length = JSON.stringify(item, (key, value) =>
			key === "image_url" && typeof value === "string" && value.startsWith("data:") ? " ".repeat(INLINE_IMAGE_CHARS) : value,
		).length;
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

const isHighSurrogate = (code: number) => code >= 0xd800 && code <= 0xdbff;
const isLowSurrogate = (code: number) => code >= 0xdc00 && code <= 0xdfff;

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
			let head = Math.ceil(keep / 2), from = text.length - Math.floor(keep / 2);
			// Never split both halves of a surrogate: a lone half is not valid text.
			if (head > 0 && isHighSurrogate(text.charCodeAt(head - 1))) head--;
			if (from < text.length && isLowSurrogate(text.charCodeAt(from))) from++;
			part.set(text.slice(0, head) + retainedCutMarker(from - head) + text.slice(from));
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
 * The newest user message a person wrote (not a custom message, bash execution or summary that Pi serializes
 * as a user item; the caller names it by provenance, or on a re-compaction with no message written since, as the
 * previous checkpoint's last user item) is always kept, never skipped. It stays whole while it fits
 * `budget`, even when it is larger than `maxItemTokens`: Pi re-sends a kept user message unchanged. Only beyond
 * the budget is it cut, start and end kept around a marked cut on character boundaries. Otherwise the model
 * would see, after the checkpoint, an older instruction as the latest one and answer it (current codex-rs
 * likewise keeps rather than drops the newest retained message, truncating only against its budget,
 * compact_remote_v2.rs). Other oversized individual items (> maxItemTokens) are skipped.
 */
export function buildRetainedMessages(
	input: readonly unknown[],
	budget: number = RETAINED_MESSAGE_TOKEN_BUDGET,
	maxItemTokens: number = MAX_SINGLE_ITEM_TOKENS,
	/** Index of the newest message a person wrote; by default the last user item. -1: none to keep. */
	newestUserIndex?: number,
	/** Filled with the input index of each returned item, in order. */
	selectedIndices?: number[],
	/** A new text summary replaces any earlier one: never retain a Pi summary item (the newest user item aside). */
	dropSummaries = false,
): unknown[] {
	let newestUser = newestUserIndex ?? -1;
	if (newestUserIndex === undefined) {
		for (let i = 0; i < input.length; i++) if (isRecord(input[i]) && (input[i] as Record<string, unknown>).role === "user") newestUser = i;
	}
	// Filter to retained roles first.
	const retained: Array<{ index: number; item: unknown; tokens: number }> = [];
	for (let i = 0; i < input.length; i++) {
		let item = input[i];
		if (!isRetainedItem(item)) continue;
		// A previous checkpoint's text summary is carried by the new checkpoint's summary, not retained again.
		if (dropSummaries && i !== newestUser && isCheckpointSummaryItem(item)) continue;

		let tokens = estimateItemTokens(item);
		// The per-item cap only keeps one large older message from crowding out the rest; the newest user
		// message stays whole while it fits the budget, and is cut only beyond it.
		if (i === newestUser) {
			if (tokens > budget) {
				item = truncateUserMessage(item as Record<string, unknown>, budget);
				tokens = estimateItemTokens(item);
				if (tokens > budget) continue; // A budget too small for even its frame keeps nothing.
			}
		} else if (tokens > maxItemTokens) continue;

		retained.push({ index: i, item, tokens });
	}

	// Select from newest to oldest within what the newest user message leaves; that message is always kept.
	const kept = retained.find((entry) => entry.index === newestUser);
	let remaining = Math.max(0, budget - (kept?.tokens ?? 0));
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
	selectedIndices?.push(...selected.map((entry) => entry.index));
	return selected.map((entry) => structuredClone(entry.item));
}
