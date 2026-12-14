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

/**
 * Fabric's inbound instructions to an agent: Pi `custom_message` entries of these types, delivered as follow-ups or
 * steers (Fabric's mesh backend reads exactly these two as inbound messages). A task agent's instructions arrive
 * this way, so the newest of them is protected beside the person's newest message.
 */
export const FABRIC_INSTRUCTION_TYPES: readonly string[] = ["pi-fabric-agent-message", "pi-fabric-inbox"];

/**
 * From a list of Responses API input items, select the most recent retained
 * messages that fit within the token budget. Items are selected newest-first
 * (reverse order) and returned in their original chronological order.
 *
 * The protected messages are kept whole, whatever their size, or the selection fails: never cut, never skipped.
 * Other oversized individual items (> maxItemTokens) are skipped.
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
	/**
	 * `sources`: the input position of each selected item. `summaryDropped`: the latest earlier summary (kept when
	 * there is no new one) did not fit beside the protected messages, so the selection carries no readable summary.
	 */
	| { ok: true; items: unknown[]; sources: number[]; summaryDropped?: true }
	/**
	 * `protected-message-too-large`: the protected messages alone exceed the budget. `over-budget`: they fit, but not
	 * beside a summary of `summaryTokens`.
	 */
	| { ok: false; reason: "protected-message-too-large" | "over-budget" };

/**
 * The retained messages beside a checkpoint. The protected messages are reserved first, whole; a new text summary
 * of `summaryTokens`, if any, takes what they leave, and older messages get the rest.
 *
 * Protected: the newest message the person wrote and the newest Fabric instruction, each known from its source.
 * `people` are the input positions of the person's messages (Pi's `message` entries with role user, before
 * conversion, or a previous checkpoint's record); `instructions` those of Fabric's inbound instructions. Pi shows
 * extension messages, bash output and branch summaries as user items too: they are ordinary retained messages and
 * never protected. Without `people` (no sources known), the newest user item is protected.
 *
 * `summaries` are the input positions of generated summary items, known from their source (a summary message
 * Pi projected, or a previous checkpoint's recorded `textSummaryIndex`), never from their text: such an item is
 * never protected. Beside a new summary that incorporates it (`dropSummaries`) it is not retained again; without
 * one, the latest is kept next after the protected messages, so a native-only window still carries the last
 * readable summary, and `summaryDropped` reports when it cannot.
 */
export function selectRetainedMessages(
	input: readonly unknown[],
	options: {
		budget?: number;
		maxItemTokens?: number;
		summaryTokens?: number;
		summaries?: ReadonlySet<number>;
		dropSummaries?: boolean;
		people?: ReadonlySet<number>;
		instructions?: ReadonlySet<number>;
	} = {},
): RetainedSelection {
	const budget = options.budget ?? RETAINED_MESSAGE_TOKEN_BUDGET;
	const maxItemTokens = options.maxItemTokens ?? MAX_SINGLE_ITEM_TOKENS;
	const reserve = options.summaryTokens ?? 0;
	const summaries = options.summaries ?? new Set<number>();
	const newest = (accept: (index: number) => boolean) => {
		let found = -1;
		for (let i = 0; i < input.length; i++) {
			if (!isRecord(input[i]) || (input[i] as Record<string, unknown>).role !== "user" || summaries.has(i)) continue;
			if (accept(i)) found = i;
		}
		return found;
	};
	const protectedIndexes = new Set([
		newest((i) => !options.people || options.people.has(i)),
		newest((i) => !!options.instructions?.has(i)),
	].filter((index) => index >= 0));
	// Without a new summary, the latest earlier summary is the only readable record of what the opaque items
	// replaced: it is kept next, after the protected messages, if it fits what they leave.
	let pinned = -1;
	if (!options.dropSummaries) for (const i of summaries) if (i > pinned && isRetainedItem(input[i])) pinned = i;
	// Filter to retained roles first.
	const retained: Array<{ index: number; item: unknown; tokens: number }> = [];
	for (let i = 0; i < input.length; i++) {
		const item = input[i];
		if (!isRetainedItem(item)) continue;
		// A summary the new checkpoint's summary incorporates is not retained again.
		if (options.dropSummaries && summaries.has(i)) continue;
		const tokens = estimateItemTokens(item);
		// A protected message is kept whole, whatever its size, or not at all (below).
		if (tokens > maxItemTokens && i !== pinned && !protectedIndexes.has(i)) continue;
		retained.push({ index: i, item, tokens });
	}

	// The protected messages first, whole; then a new summary; then, newest to oldest, what they leave.
	const kept = retained.filter((entry) => protectedIndexes.has(entry.index));
	const protectedTokens = kept.reduce((sum, entry) => sum + entry.tokens, 0);
	// Never a window silently without the newest instruction, nor with part of it.
	if (protectedTokens > budget) return { ok: false, reason: "protected-message-too-large" };
	let remaining = budget - protectedTokens - reserve;
	if (remaining < 0) return { ok: false, reason: "over-budget" };
	const selected: typeof retained = [...kept];
	const summary = retained.find((entry) => entry.index === pinned);
	const summaryKept = !!summary && summary.tokens <= remaining;
	if (summaryKept) {
		remaining -= summary.tokens;
		selected.push(summary);
	}

	for (let i = retained.length - 1; i >= 0; i--) {
		const entry = retained[i]!;
		if (kept.includes(entry) || entry === summary) continue;
		if (entry.tokens > remaining) break;
		remaining -= entry.tokens;
		selected.push(entry);
	}

	// Return in original chronological order.
	selected.sort((left, right) => left.index - right.index);
	return {
		ok: true, items: selected.map((entry) => structuredClone(entry.item)), sources: selected.map((entry) => entry.index),
		...(pinned >= 0 && !summaryKept ? { summaryDropped: true as const } : {}),
	};
}
