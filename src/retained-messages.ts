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

/**
 * Whether an item this extension serialized from a summary has Pi's summary shape. A shape check for its own
 * output only: an item in a request is a generated summary by its recorded source or window position, never by
 * its text, because a person can paste the same frame into a message.
 */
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
		// An inline image counts as its encoded size, at most what the request estimate charges for one image.
		const length = JSON.stringify(item, (key, value) =>
			key === "image_url" && typeof value === "string" && value.startsWith("data:") && value.length > INLINE_IMAGE_CHARS
				? " ".repeat(INLINE_IMAGE_CHARS) : value,
		).length;
		return Math.ceil(length / CHARS_PER_TOKEN);
	} catch {
		return 0;
	}
}

/** The request estimate's charge for one inline image (fitting-prefix inputChars). */
const INLINE_IMAGE_CHARS = 4800;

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
 * The newest user message cut to fit: each text part keeps its start and end around a marked cut, in proportion
 * to its length. Other parts (images) and the framing stay whole, so the text is fitted to the room they leave:
 * within `maxTokens`, or, when they alone exceed that cap, within the whole `budget`. Undefined when they alone
 * (with the cut markers) exceed the budget: the message cannot be kept.
 */
function truncateUserMessage(item: Record<string, unknown>, cap: number, budget: number): Record<string, unknown> | undefined {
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
	const cut = (ratio: number) => parts.forEach((part, index) => {
		const text = originals[index]!;
		const keep = Math.floor(text.length * ratio);
		if (keep >= text.length) return part.set(text);
		const head = Math.ceil(keep / 2), tail = Math.floor(keep / 2);
		part.set(text.slice(0, head) + retainedCutMarker(text.length - head - tail) + text.slice(text.length - tail));
	});
	// The fixed size: every text part cut to its marker alone.
	cut(0);
	const fixed = estimateItemTokens(copy);
	if (!originals.some((text) => text.length) || fixed > budget) return undefined;
	const maxTokens = fixed < cap ? cap : budget;
	const variable = (tokens: number) => Math.max(1, tokens - fixed);
	// JSON escaping makes the estimate larger than the text, so shrink until the estimate fits.
	let ratio = Math.min(1, (maxTokens - fixed) / variable(estimateItemTokens(item)));
	for (let attempt = 0; attempt < 8; attempt++) {
		cut(ratio);
		const tokens = estimateItemTokens(copy);
		if (tokens <= maxTokens) return copy;
		ratio *= ((maxTokens - fixed) / variable(tokens)) * 0.98;
	}
	cut(0);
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
 * items (> maxItemTokens) are skipped. A newest message whose images and framing alone exceed the budget keeps
 * nothing here; `selectRetainedMessages` reports it instead.
 */
export function buildRetainedMessages(
	input: readonly unknown[],
	budget: number = RETAINED_MESSAGE_TOKEN_BUDGET,
	maxItemTokens: number = MAX_SINGLE_ITEM_TOKENS,
): unknown[] {
	const selection = selectRetainedMessages(input, { budget, maxItemTokens });
	return selection.ok ? selection.items : [];
}

export type RetainedSelection =
	/** `sources`: the input position of each selected item. */
	| { ok: true; items: unknown[]; sources: number[] }
	/**
	 * `protected-message-too-large`: the newest user message cannot be kept even cut (its images and framing alone
	 * exceed the budget). `over-budget`: it can, but not beside a summary of `summaryTokens`.
	 */
	| { ok: false; reason: "protected-message-too-large" | "over-budget" };

/**
 * The retained messages beside a checkpoint. The protected newest user message is reserved first; a new text
 * summary of `summaryTokens`, if any, takes what it leaves, and older messages get the rest.
 *
 * `summaries` are the input positions of generated summary items, known from their source (a summary message
 * Pi projected, or a previous checkpoint's recorded `textSummaryIndex`), never from their text: such an item is
 * never the newest user message. Beside a new summary that incorporates it (`dropSummaries`) it is not retained
 * again; without one, the latest is kept next after the newest user message, so a native-only window still
 * carries the last readable summary. A message a person wrote, whatever it starts with, is an ordinary user
 * message.
 */
export function selectRetainedMessages(
	input: readonly unknown[],
	options: {
		budget?: number;
		maxItemTokens?: number;
		summaryTokens?: number;
		summaries?: ReadonlySet<number>;
		dropSummaries?: boolean;
	} = {},
): RetainedSelection {
	const budget = options.budget ?? RETAINED_MESSAGE_TOKEN_BUDGET;
	const maxItemTokens = options.maxItemTokens ?? MAX_SINGLE_ITEM_TOKENS;
	const reserve = options.summaryTokens ?? 0;
	const summaries = options.summaries ?? new Set<number>();
	let newestUser = -1;
	for (let i = 0; i < input.length; i++) {
		if (!isRecord(input[i]) || (input[i] as Record<string, unknown>).role !== "user" || summaries.has(i)) continue;
		newestUser = i;
	}
	// Without a new summary, the latest earlier summary is the only readable record of what the opaque items
	// replaced: it is kept next, after the newest user message, if it fits what that leaves.
	let pinned = -1;
	if (!options.dropSummaries) for (const i of summaries) if (i > pinned && isRetainedItem(input[i])) pinned = i;
	// Filter to retained roles first.
	const retained: Array<{ index: number; item: unknown; tokens: number }> = [];
	for (let i = 0; i < input.length; i++) {
		let item = input[i];
		if (!isRetainedItem(item)) continue;
		// A summary the new checkpoint's summary incorporates is not retained again.
		if (options.dropSummaries && summaries.has(i)) continue;

		let tokens = estimateItemTokens(item);
		if (i === newestUser && tokens > Math.min(maxItemTokens, budget)) {
			const cut = truncateUserMessage(item as Record<string, unknown>, Math.min(maxItemTokens, budget), budget);
			// Never a window silently without its newest instruction.
			if (!cut) return { ok: false, reason: "protected-message-too-large" };
			item = cut;
			tokens = estimateItemTokens(item);
		} else if (tokens > maxItemTokens && i !== pinned) continue;

		retained.push({ index: i, item, tokens });
	}

	// Select from newest to oldest within what the newest user message (and a summary beside it) leaves; that
	// message is always kept.
	const kept = retained.find((entry) => entry.index === newestUser);
	let remaining = budget - (kept?.tokens ?? 0) - reserve;
	if (remaining < 0) return { ok: false, reason: reserve > 0 ? "over-budget" : "protected-message-too-large" };
	const selected: typeof retained = kept ? [kept] : [];
	const summary = retained.find((entry) => entry.index === pinned);
	if (summary && summary.tokens <= remaining) {
		remaining -= summary.tokens;
		selected.push(summary);
	}

	for (let i = retained.length - 1; i >= 0; i--) {
		const entry = retained[i]!;
		if (entry === kept || entry === summary) continue;
		if (entry.tokens > remaining) break;
		remaining -= entry.tokens;
		selected.push(entry);
	}

	// Return in original chronological order.
	selected.sort((left, right) => left.index - right.index);
	return { ok: true, items: selected.map((entry) => structuredClone(entry.item)), sources: selected.map((entry) => entry.index) };
}
