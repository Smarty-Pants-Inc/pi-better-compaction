import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { Api, Message, Model, OpenAIResponsesCompat } from "@earendil-works/pi-ai";
import { buildSessionProjection, type SessionEntry } from "@earendil-works/pi-coding-agent";
import type { ResponsesCompatibleRequestPayload } from "./runtime";
import type { NativeCompactionEntry } from "./types";
import {
	compareResponsesInputParity,
	type GrammarTools,
	grammarToolsFromPayload,
	hasStoppedReplies,
	serializeMessagesToResponsesInput,
	type ResponsesInputContentItem,
	type ResponsesInputItem,
	type ResponsesInputMessageItem,
} from "./serializer";

/**
 * Pi (since its message-anchored tool declarations) can open the input with an
 * `additional_tools` item that declares the tools of the leading system prompt. It is
 * prompt-level, like the developer/system messages around it, and is replayed unchanged.
 */
export type ResponsesAdditionalToolsItem = {
	type: "additional_tools";
	role?: "developer" | "system";
	tools: unknown[];
	[key: string]: unknown;
};

export type ResponsesPreambleItem = ResponsesInputMessageItem | ResponsesAdditionalToolsItem;

export type FreshAuthoritativePreamble = {
	instructions?: string;
	leadingInput: ResponsesPreambleItem[];
	trailingInput: ResponsesPreambleItem[];
};

export type SerializedReplaySlice = {
	entries: SessionEntry[];
	messages: AgentMessage[];
	input: ResponsesInputItem[];
};

export type NativeReplaySegments = {
	boundaryIndex: number;
	firstKeptEntryIndex: number;
	instructions?: string;
	freshPreamble: ResponsesPreambleItem[];
	trailingPreamble: ResponsesPreambleItem[];
	compactionSummary: ResponsesInputItem[];
	preCompactionKeptWindow: SerializedReplaySlice;
	compactedWindow: unknown[];
	postCompactionTail: SerializedReplaySlice;
	originalPiReplayInput: Array<ResponsesInputItem | ResponsesPreambleItem>;
	replayInput: unknown[];
};

export type NativeReplayPayloadRewrite = {
	ok: true;
	segments: NativeReplaySegments;
	rewrittenPayload: ResponsesCompatibleRequestPayload;
};

export type NativeReplayPayloadRewriteFailureReason =
	| "compaction-boundary-not-found"
	| "first-kept-entry-not-found"
	| "unsupported-instructions"
	| "invalid-compacted-window"
	| "unexpected-compaction-after-boundary"
	| "expected-pi-replay-mismatch"
	// A context_edit after the checkpoint reaches an item of its window that cannot be corrected.
	| "edited-compacted-history"
	// What would be sent cannot be built from masked clones.
	| "unmasked-history";

export type NativeReplayPayloadRewriteFailure = {
	ok: false;
	reason: NativeReplayPayloadRewriteFailureReason;
	parity?: {
		actual: string[];
		expected: string[];
		mismatches: string[];
	};
};

export type NativeReplayPayloadRewriteResult =
	| NativeReplayPayloadRewrite
	| NativeReplayPayloadRewriteFailure;

function isRecord(value: unknown): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value);
}

function isResponsesInputContentItem(value: unknown): value is ResponsesInputContentItem {
	if (!isRecord(value) || typeof value.type !== "string") {
		return false;
	}

	if (value.type === "input_text") {
		return typeof value.text === "string";
	}

	if (value.type === "input_image") {
		return value.detail === "auto" && typeof value.image_url === "string";
	}

	return false;
}

function isResponsesInputMessageRole(value: unknown): value is ResponsesInputMessageItem["role"] {
	return value === "user" || value === "developer" || value === "system";
}

function isPreambleRole(value: ResponsesInputMessageItem["role"]): value is "developer" | "system" {
	return value === "developer" || value === "system";
}

function isResponsesInputMessageItem(value: unknown): value is ResponsesInputMessageItem {
	if (!isRecord(value) || !isResponsesInputMessageRole(value.role)) {
		return false;
	}

	const { content } = value;
	return typeof content === "string" || (Array.isArray(content) && content.every(isResponsesInputContentItem));
}

function cloneResponsesInputContentItem(item: ResponsesInputContentItem): ResponsesInputContentItem {
	return item.type === "input_text"
		? {
			type: "input_text",
			text: item.text,
		}
		: {
			type: "input_image",
			detail: "auto",
			image_url: item.image_url,
		};
}

function cloneResponsesInputMessageItem(item: ResponsesInputMessageItem): ResponsesInputMessageItem {
	return {
		role: item.role,
		content: typeof item.content === "string" ? item.content : item.content.map(cloneResponsesInputContentItem),
	};
}

function cloneStructuredValue(value: unknown): unknown {
	if (
		value === undefined ||
		value === null ||
		typeof value === "string" ||
		typeof value === "number" ||
		typeof value === "boolean"
	) {
		return value;
	}

	if (Array.isArray(value)) {
		return value.map(cloneStructuredValue);
	}

	if (isRecord(value)) {
		const clone: Record<string, unknown> = {};
		for (const [key, nested] of Object.entries(value)) {
			clone[key] = cloneStructuredValue(nested);
		}
		return clone;
	}

	throw new Error(`Unsupported structured value: ${typeof value}`);
}

function cloneOpaqueCompactedWindow(compactedWindow: readonly unknown[]): unknown[] | undefined {
	const cloned: unknown[] = [];

	for (const item of compactedWindow) {
		if (!isRecord(item)) {
			return undefined;
		}

		try {
			cloned.push(cloneStructuredValue(item));
		} catch {
			return undefined;
		}
	}

	return cloned;
}

function cloneResponsesInputSlice(items: readonly unknown[]): ResponsesInputItem[] | undefined {
	const cloned: ResponsesInputItem[] = [];

	for (const item of items) {
		try {
			cloned.push(cloneStructuredValue(item) as ResponsesInputItem);
		} catch {
			return undefined;
		}
	}

	return cloned;
}

function areEquivalentValues(left: unknown, right: unknown): boolean {
	if (Object.is(left, right)) {
		return true;
	}

	if (Array.isArray(left) || Array.isArray(right)) {
		if (!Array.isArray(left) || !Array.isArray(right) || left.length !== right.length) {
			return false;
		}

		for (let index = 0; index < left.length; index++) {
			if (!areEquivalentValues(left[index], right[index])) {
				return false;
			}
		}

		return true;
	}

	if (isRecord(left) || isRecord(right)) {
		if (!isRecord(left) || !isRecord(right)) {
			return false;
		}

		const leftKeys = Object.keys(left).sort();
		const rightKeys = Object.keys(right).sort();
		if (!areEquivalentValues(leftKeys, rightKeys)) {
			return false;
		}

		for (const key of leftKeys) {
			if (!areEquivalentValues(left[key], right[key])) {
				return false;
			}
		}

		return true;
	}

	return false;
}

// Match pruned output runs by call ID; all other items must stay unchanged. -- PI/gpt-6-astra
/** @internal — exported for unit testing only */
/**
 * Pi replays function and custom tool calls with `status: "completed"` (pi#12367, OpenAI's own shape);
 * earlier Pi versions and this extension's serializer omit it. It is bookkeeping, not content, so
 * alignment ignores it; the replayed tail keeps Pi's actual items unchanged.
 */
function withoutReplayStatus(item: unknown): unknown {
	return isRecord(item) && (item.type === "function_call" || item.type === "custom_tool_call") ? { ...item, status: undefined } : item;
}

const isToolOutput = (item: unknown): item is Record<string, unknown> =>
	isRecord(item) && (item.type === "function_call_output" || item.type === "custom_tool_call_output");

export function alignPrunedInput(actual: readonly unknown[], expected: readonly unknown[]): number[] | undefined {
	const indices: number[] = [];
	let actualIndex = 0;
	for (let expectedIndex = 0; expectedIndex < expected.length;) {
		const item = expected[expectedIndex];
		if (isToolOutput(item)) {
			const outputs = new Map<string, number>();
			while (expectedIndex < expected.length) {
				const output = expected[expectedIndex];
				if (!isToolOutput(output)) break;
				if (typeof output.call_id !== "string" || outputs.has(output.call_id)) return undefined;
				outputs.set(output.call_id, expectedIndex++);
			}
			while (actualIndex < actual.length) {
				const output = actual[actualIndex];
				if (!isToolOutput(output)) break;
				const index = typeof output.call_id === "string" ? outputs.get(output.call_id) : undefined;
				if (index === undefined || !areEquivalentValues(
					{ ...output, output: undefined },
					{ ...(expected[index] as Record<string, unknown>), output: undefined },
				)) return undefined;
				outputs.delete(output.call_id as string);
				indices.push(index);
				actualIndex++;
			}
			if (outputs.size > 0) return undefined;
		} else {
			if (!areEquivalentValues(withoutReplayStatus(actual[actualIndex]), withoutReplayStatus(item))) return undefined;
			indices.push(expectedIndex++);
			actualIndex++;
		}
	}
	return actualIndex === actual.length ? indices : undefined;
}

function isAdditionalToolsItem(item: unknown): item is ResponsesAdditionalToolsItem {
	return (
		isRecord(item) &&
		item.type === "additional_tools" &&
		(item.role === undefined || item.role === "developer" || item.role === "system") &&
		Array.isArray(item.tools)
	);
}

function isPromptEnvelopeItem(item: unknown): item is ResponsesPreambleItem {
	return (isResponsesInputMessageItem(item) && isPreambleRole(item.role)) || isAdditionalToolsItem(item);
}

function clonePreambleItem(item: ResponsesPreambleItem): ResponsesPreambleItem {
	return isAdditionalToolsItem(item)
		? (cloneStructuredValue(item) as ResponsesAdditionalToolsItem)
		: cloneResponsesInputMessageItem(item);
}

export function extractFreshAuthoritativePreamble(
	payload: ResponsesCompatibleRequestPayload,
	sectionUpdates?: ReadonlyMap<number, ResponsesInputMessageItem>,
): FreshAuthoritativePreamble | undefined {
	if (payload.instructions !== undefined && typeof payload.instructions !== "string") {
		return undefined;
	}

	// Preserve prompt-level instructions on either edge, including provider suffixes.
	// An interior instruction must exactly match a persisted tail update at this
	// history offset. Callers without a verified tail (e.g. affinity recovery) refuse it.
	let leadingBoundary = 0;
	while (leadingBoundary < payload.input.length && isPromptEnvelopeItem(payload.input[leadingBoundary])) {
		leadingBoundary += 1;
	}

	let trailingBoundary = payload.input.length;
	while (trailingBoundary > leadingBoundary && isPromptEnvelopeItem(payload.input[trailingBoundary - 1])) {
		trailingBoundary -= 1;
	}

	for (let index = leadingBoundary; index < trailingBoundary; index++) {
		const item = payload.input[index];
		if (isPromptEnvelopeItem(item) && !areEquivalentValues(item, sectionUpdates?.get(index - leadingBoundary))) {
			return undefined;
		}
	}

	return {
		...(typeof payload.instructions === "string" ? { instructions: payload.instructions } : {}),
		leadingInput: payload.input.slice(0, leadingBoundary).map((item) => clonePreambleItem(item as ResponsesPreambleItem)),
		trailingInput: payload.input
			.slice(trailingBoundary)
			.map((item) => clonePreambleItem(item as ResponsesPreambleItem)),
	};
}

function projectReplayBranch(entries: readonly SessionEntry[]) {
	// getBranch() is already root-to-leaf. Link just this slice for Pi's tree traversal.
	return buildSessionProjection(entries.map((entry, index) => ({
		...entry, parentId: entries[index - 1]?.id ?? null,
	})));
}

/**
 * What a masking build sends for Pi's items `actual` (in Pi's order), aligned by `indices` with the projection
 * `expected`: the same position of `send`, a projection of masked clones of the same history. A tool output Pi
 * shows differently from the projection (pruned or spilled) is masked as shown by `maskOutput`. Only positions
 * `include` accepts are returned. Undefined when the two projections differ in shape or an output cannot be masked.
 */
export function sendableItems(
	actual: readonly unknown[],
	indices: readonly number[],
	expected: readonly unknown[],
	send: readonly unknown[],
	maskOutput: (item: Record<string, unknown>) => Record<string, unknown> | undefined,
	include: (index: number) => boolean = () => true,
): unknown[] | undefined {
	if (send.length !== expected.length || indices.length !== actual.length) return undefined;
	const out: unknown[] = [];
	for (const [at, item] of actual.entries()) {
		const index = indices[at]!;
		if (!include(index)) continue;
		if (isToolOutput(item) && !areEquivalentValues(item, expected[index])) {
			const masked = maskOutput(item);
			if (!masked) return undefined;
			out.push(masked);
		} else {
			if (send[index] === undefined) return undefined;
			out.push(structuredClone(send[index]));
		}
	}
	return out;
}

/**
 * A masking build's copy of Pi's own request for a branch (no native checkpoint replayed): Pi's prompt items kept,
 * its history verified against Pi's projection of `branchEntries` and sent from the same projection of
 * `maskedEntries`, masked clones of that branch (see `sendableItems`). Undefined when either cannot be established.
 */
export function maskedPiPayload<TApi extends Api>(args: {
	model: Model<TApi>;
	payload: ResponsesCompatibleRequestPayload;
	branchEntries: readonly SessionEntry[];
	maskedEntries: readonly SessionEntry[];
	maskOutput: (item: Record<string, unknown>) => Record<string, unknown> | undefined;
}): ResponsesCompatibleRequestPayload | undefined {
	const preamble = extractFreshAuthoritativePreamble(args.payload);
	if (!preamble || !Array.isArray(args.payload.input)) return undefined;
	const history = args.payload.input.slice(preamble.leadingInput.length, args.payload.input.length - preamble.trailingInput.length);
	const raw = projectReplayBranch(args.branchEntries).messages;
	const masked = projectReplayBranch(args.maskedEntries).messages;
	const grammarTools = grammarToolsFromPayload(args.payload);
	for (const [matchLegacyThinking, stoppedReplies] of [[false, false], [true, false], [false, true], [true, true]]) {
		const options = { matchLegacyThinking, stoppedReplies, grammarTools };
		const expected = serializeMessagesToResponsesInput(args.model, [...raw], options);
		const indices = alignPrunedInput(history, expected);
		if (!indices) continue;
		const sent = sendableItems(history, indices, expected, serializeMessagesToResponsesInput(args.model, [...masked], options), args.maskOutput);
		return sent && { ...args.payload, input: [...preamble.leadingInput, ...sent, ...preamble.trailingInput] as ResponsesInputItem[] };
	}
	return undefined;
}

/**
 * The session entry each message of `messages` was projected from, aligned by index, when `messages` is Pi's
 * projection of `entries` (the same count and roles); undefined otherwise. A window records these so that a later
 * context_edit can be applied to what it retained.
 */
export function projectionEntryIds(entries: readonly SessionEntry[], messages: readonly AgentMessage[]): (string | undefined)[] | undefined {
	try {
		const projected = projectReplayBranch(entries).entries.flatMap(({ sourceEntry, messages: own }) =>
			own.map((message) => ({ id: sourceEntry.type === "compaction" ? undefined : sourceEntry.id, role: message.role })));
		if (projected.length !== messages.length || projected.some((item, index) => item.role !== messages[index]!.role)) return undefined;
		return projected.map((item) => item.id);
	} catch {
		return undefined;
	}
}

/**
 * The stored window with every context_edit made after its checkpoint applied, as Pi applies them to the history it
 * shows: a retained message whose entry was replaced is serialized again from the replacement (masked first, when a
 * masking hook is given), and one whose entry was omitted is dropped. `index` maps a stored position to its new one
 * (undefined: dropped). Not ok when an edit reaches an item the window cannot rebuild (the opaque item's live tail,
 * or a window without recorded sources), or the masking hook does not answer: the stored window would replay text
 * the session has since corrected.
 */
export function correctCompactedWindow<TApi extends Api>(args: {
	model: Model<TApi>;
	branchEntries: readonly SessionEntry[];
	compactionEntry: NativeCompactionEntry;
	mask?: (messages: AgentMessage[]) => AgentMessage[] | undefined;
}): { ok: true; window: unknown[]; index: (position: number) => number | undefined } | { ok: false } {
	const window = args.compactionEntry.details.compactedWindow.map((item) => structuredClone(item));
	const boundary = args.branchEntries.findIndex((entry) => entry.id === args.compactionEntry.id);
	const edits = new Map<string, SessionEntry>();
	for (const entry of args.branchEntries.slice(boundary + 1)) {
		if (entry.type === "context_edit") edits.set((entry as { targetId: string }).targetId, entry);
	}
	const identity = { ok: true as const, window, index: (position: number) => position };
	if (!edits.size) return identity;
	const ids = args.compactionEntry.details.entryIds;
	if (!ids) {
		// An older window, without recorded sources. A retained copy of an edited message cannot be placed by
		// source, so the window is not replayed if any item could be one: a conservative check, never used to
		// identify an item, only to refuse.
		const stored = new Set(window.map((item) => JSON.stringify(item)));
		for (const entry of args.branchEntries.slice(0, Math.max(0, boundary))) {
			if (!edits.has(entry.id)) continue;
			const original = projectReplayBranch([entry]).messages;
			if (serializeMessagesToResponsesInput(args.model, [...original]).some((item) => stored.has(JSON.stringify(item)))) return { ok: false };
		}
		return identity;
	}
	const opaque = window.findIndex((item) => (item as { type?: unknown }).type === "compaction");
	const dropped = new Set<number>();
	for (const [at, id] of ids.entries()) {
		const edit = id ? edits.get(id) : undefined;
		if (!edit) continue;
		const role = (window[at] as { role?: unknown }).role;
		if (at > opaque || (role !== "user" && role !== "developer" && role !== "system")) return { ok: false };
		const target = args.branchEntries.find((entry) => entry.id === id);
		if (!target) return { ok: false };
		let messages = buildSessionProjection([{ ...target, parentId: null }, { ...edit, parentId: target.id }] as SessionEntry[]).messages;
		if (!messages.length) {
			dropped.add(at);
			continue;
		}
		if (args.mask) {
			const masked = args.mask([...messages]);
			if (!masked || masked.length !== messages.length) return { ok: false };
			messages = masked;
		}
		const items = serializeMessagesToResponsesInput(args.model, [...messages]);
		if (items.length !== 1) return { ok: false };
		window[at] = items[0]!;
	}
	const positions: (number | undefined)[] = [];
	let next = 0;
	for (let at = 0; at < window.length; at++) positions.push(dropped.has(at) ? undefined : next++);
	return { ok: true, window: window.filter((_, at) => !dropped.has(at)), index: (position) => positions[position] };
}

function createCompactionSummaryAgentMessage(entry: NativeCompactionEntry): AgentMessage {
	return {
		role: "compactionSummary",
		summary: entry.summary,
		tokensBefore: entry.tokensBefore,
		timestamp: new Date(entry.timestamp).getTime(),
	} as AgentMessage;
}

function createReplaySlice(
	entries: readonly SessionEntry[],
	messages: readonly AgentMessage[],
	input: readonly ResponsesInputItem[],
): SerializedReplaySlice {
	return {
		entries: [...entries],
		messages: [...messages],
		input: [...input],
	};
}

function findEntryIndexByIdBeforeBoundary(
	entries: readonly SessionEntry[],
	entryId: string,
	boundaryIndex: number,
): number | undefined {
	const index = entries.findIndex((entry, candidateIndex) => candidateIndex < boundaryIndex && entry.id === entryId);
	return index >= 0 ? index : undefined;
}

export function findCompactionBoundaryIndex(
	entries: readonly SessionEntry[],
	compactionEntryId: string,
): number | undefined {
	const boundaryIndex = entries.findIndex((entry) => entry.id === compactionEntryId);
	return boundaryIndex >= 0 ? boundaryIndex : undefined;
}

export function findEntriesStrictlyAfterCompactionBoundary(
	entries: readonly SessionEntry[],
	compactionEntryId: string,
): SessionEntry[] | undefined {
	const boundaryIndex = findCompactionBoundaryIndex(entries, compactionEntryId);
	if (boundaryIndex === undefined) {
		return undefined;
	}

	return entries.slice(boundaryIndex + 1);
}

type NativeReplayHistory = {
	boundaryIndex: number;
	firstKeptEntryIndex: number;
	preCompactionEntries: SessionEntry[];
	postCompactionEntries: SessionEntry[];
	compactionSummaryMessage: AgentMessage;
	preCompactionKeptMessages: AgentMessage[];
	postCompactionTailMessages: AgentMessage[];
	/** The entry each live-tail message was projected from. */
	postCompactionTailEntries: Map<AgentMessage, string>;
};

/**
 * The history Pi sends after a native checkpoint, projected once over the whole kept-to-leaf branch so edits
 * after the checkpoint apply to kept entries too, and split into the kept window and the live tail by source.
 * Replay compares against exactly this; preflight rebuilds the tail from it (tracker #25654).
 */
function projectNativeReplayHistory(
	branchEntries: readonly SessionEntry[],
	compactionEntry: NativeCompactionEntry,
): { ok: true; history: NativeReplayHistory } | { ok: false; reason: "compaction-boundary-not-found" | "first-kept-entry-not-found" } {
	const boundaryIndex = findCompactionBoundaryIndex(branchEntries, compactionEntry.id);
	if (boundaryIndex === undefined) return { ok: false, reason: "compaction-boundary-not-found" };
	const firstKeptEntryIndex = findEntryIndexByIdBeforeBoundary(branchEntries, compactionEntry.firstKeptEntryId, boundaryIndex);
	if (firstKeptEntryIndex === undefined) return { ok: false, reason: "first-kept-entry-not-found" };
	const preCompactionEntries = branchEntries.slice(firstKeptEntryIndex, boundaryIndex);
	const postCompactionEntries = branchEntries.slice(boundaryIndex + 1);
	// A preflight checkpoint covers the request, not the response that arrived
	// before turn_end could commit it. Keep that response on the live side.
	if (compactionEntry.details.keepResponse) postCompactionEntries.unshift(...preCompactionEntries.splice(0));
	// Project both windows together: a context_edit in the tail can target a kept
	// entry. Split by source, not message count, since an omitted entry emits nothing.
	const projected = projectReplayBranch(branchEntries.slice(firstKeptEntryIndex));
	const tailIds = new Set(postCompactionEntries.map((entry) => entry.id));
	const preCompactionKeptMessages: AgentMessage[] = [];
	const postCompactionTailMessages: AgentMessage[] = [];
	const postCompactionTailEntries = new Map<AgentMessage, string>();
	for (const { sourceEntry, messages } of projected.entries) {
		if (sourceEntry.type === "compaction") continue; // The checkpoint summary is required separately.
		const tail = tailIds.has(sourceEntry.id);
		(tail ? postCompactionTailMessages : preCompactionKeptMessages).push(...messages);
		if (tail) for (const message of messages) postCompactionTailEntries.set(message, sourceEntry.id);
	}
	return { ok: true, history: {
		boundaryIndex, firstKeptEntryIndex, preCompactionEntries, postCompactionEntries,
		compactionSummaryMessage: createCompactionSummaryAgentMessage(compactionEntry),
		preCompactionKeptMessages, postCompactionTailMessages, postCompactionTailEntries,
	} };
}

/**
 * The live tail after a native checkpoint as Pi sends it, from the same projection replay verifies: the
 * checkpoint summary and kept window are serialized only to number the tail's unsigned replies as Pi numbers
 * them over the whole history. Undefined when the checkpoint's boundary or first kept entry is gone.
 */
export function serializeNativeReplayTail<TApi extends Api>(args: {
	model: Model<TApi>;
	branchEntries: readonly SessionEntry[];
	compactionEntry: NativeCompactionEntry;
	grammarTools?: GrammarTools;
	stoppedReplies?: boolean;
	sectionUpdates?: boolean;
	messageStarts?: Map<number, Message>;
	messageSources?: Map<number, AgentMessage>;
	/** Filled with the entry each live-tail message was projected from. */
	messageEntries?: Map<AgentMessage, string>;
}): ResponsesInputItem[] | undefined {
	const projected = projectNativeReplayHistory(args.branchEntries, args.compactionEntry);
	if (!projected.ok) return undefined;
	const { compactionSummaryMessage, preCompactionKeptMessages, postCompactionTailMessages, postCompactionTailEntries } = projected.history;
	for (const [message, id] of postCompactionTailEntries) args.messageEntries?.set(message, id);
	const options = () => ({
		grammarTools: args.grammarTools, stoppedReplies: args.stoppedReplies,
		...(args.sectionUpdates ? { sectionUpdates: new Map<number, ResponsesInputMessageItem>() } : {}),
	});
	const out = { value: 0 };
	serializeMessagesToResponsesInput(args.model, [compactionSummaryMessage, ...preCompactionKeptMessages], {
		...options(), messageIndexOut: out,
	});
	return serializeMessagesToResponsesInput(args.model, postCompactionTailMessages, {
		...options(), startMessageIndex: out.value, messageStarts: args.messageStarts,
		messageSources: args.messageSources,
	});
}

/**
 * The messages Pi keeps after a pending compaction, as it projects them: from the first kept entry to the leaf.
 * A native checkpoint replaces them too, so a text summary of the compacted range covers them. Undefined when
 * the first kept entry is not in the projection.
 */
export function collectKeptMessages(entries: readonly SessionEntry[], firstKeptEntryId: string): AgentMessage[] | undefined {
	const projected = projectReplayBranch(entries).entries;
	const start = projected.findIndex((entry) => entry.sourceEntry.id === firstKeptEntryId);
	if (start < 0) return undefined;
	return projected.slice(start).filter((entry) => entry.sourceEntry.type !== "compaction").flatMap((entry) => entry.messages);
}

export function collectLiveTailMessages(entries: readonly SessionEntry[]): AgentMessage[] {
	return projectReplayBranch(entries).messages;
}

export function serializeLiveTailToResponsesInput<TApi extends Api>(args: {
	grammarTools?: GrammarTools;
	stoppedReplies?: boolean;
	model: Model<TApi>;
	entries: readonly SessionEntry[];
}): ResponsesInputItem[] {
	return serializeMessagesToResponsesInput(args.model, collectLiveTailMessages(args.entries), {
		grammarTools: args.grammarTools,
		stoppedReplies: args.stoppedReplies,
	});
}

function buildNativeReplaySegmentsInternal<TApi extends Api>(args: {
	model: Model<TApi>;
	payload: ResponsesCompatibleRequestPayload;
	branchEntries: readonly SessionEntry[];
	compactionEntry: NativeCompactionEntry;
	/** A masking build's hook, for a window item serialized again from an edit's replacement. */
	mask?: (messages: AgentMessage[]) => AgentMessage[] | undefined;
	/**
	 * A masking build: the live tail sent is serialized from these masked clones of the branch, aligned with Pi's
	 * request, never Pi's own items; a tool output Pi shows differently (pruned) is masked as shown.
	 */
	send?: { entries: readonly SessionEntry[]; maskOutput: (item: Record<string, unknown>) => Record<string, unknown> | undefined };
}): NativeReplayPayloadRewriteResult {
	const projectedHistory = projectNativeReplayHistory(args.branchEntries, args.compactionEntry);
	if (!projectedHistory.ok) return projectedHistory;
	const {
		boundaryIndex, firstKeptEntryIndex, preCompactionEntries, postCompactionEntries,
		compactionSummaryMessage, preCompactionKeptMessages, postCompactionTailMessages,
	} = projectedHistory.history;

	// Pi can also collapse all prompt changes into the head. In that case
	// preserve the existing replay path, even when the branch contains patches.
	const edgePreamble = extractFreshAuthoritativePreamble(args.payload);
	const compat = args.model.compat as OpenAIResponsesCompat | undefined;
	const canReplayDeveloperUpdates = args.model.reasoning && compat?.supportsDeveloperRole !== false &&
		compat?.supportsMidConvoSystemMessages !== false;
	if (!edgePreamble && !canReplayDeveloperUpdates) {
		return { ok: false, reason: "unsupported-instructions" };
	}

	const newerCompactionEntry = args.branchEntries
		.slice(boundaryIndex + 1)
		.some((entry) => entry.type === "compaction");
	if (newerCompactionEntry) {
		return {
			ok: false,
			reason: "unexpected-compaction-after-boundary",
		};
	}

	if (!cloneOpaqueCompactedWindow(args.compactionEntry.details.compactedWindow)) {
		return {
			ok: false,
			reason: "invalid-compacted-window",
		};
	}
	// The continuation shows what the session shows: an edit made after the checkpoint applies to the window too.
	const corrected = correctCompactedWindow(args);
	if (!corrected.ok) return { ok: false, reason: "edited-compacted-history" };
	const compactedWindow = corrected.window;

	const history = [compactionSummaryMessage, ...preCompactionKeptMessages, ...postCompactionTailMessages];
	const grammarTools = grammarToolsFromPayload(args.payload);
	const projectHistory = (matchLegacyThinking = false, stoppedReplies = false) => {
		const sectionUpdates = edgePreamble ? undefined : new Map<number, ResponsesInputMessageItem>();
		const input = serializeMessagesToResponsesInput(args.model, history, {
			sectionUpdates, matchLegacyThinking, grammarTools, stoppedReplies,
		});
		const freshPreamble = edgePreamble ?? extractFreshAuthoritativePreamble(args.payload, sectionUpdates);
		if (!freshPreamble) return undefined;
		return {
			freshPreamble,
			matchLegacyThinking,
			stoppedReplies,
			originalPiReplayInput: [...freshPreamble.leadingInput, ...input, ...freshPreamble.trailingInput],
		};
	};

	// Candidates, in order: stock; older Pi's readable foreign thinking items, which shift later ids and
	// section offsets; and, when the history holds an aborted reply, each again as the Paperclip Pi driver
	// shows stopped replies. A candidate is used only if it aligns exactly; one whose
	// preamble cannot be validated is skipped, not fatal, since a stopped reply shifts section offsets too.
	const candidates = [[false, false], [true, false], ...(hasStoppedReplies(history) ? [[false, true], [true, true]] : [])];
	let projection: ReturnType<typeof projectHistory>;
	let originalIndices: number[] | undefined;
	let firstProjection: ReturnType<typeof projectHistory>;
	for (const [legacy, stopped] of candidates) {
		const candidate = projectHistory(legacy, stopped);
		if (!candidate) continue;
		firstProjection ??= candidate;
		const indices = alignPrunedInput(args.payload.input, candidate.originalPiReplayInput);
		if (indices) {
			projection = candidate;
			originalIndices = indices;
			break;
		}
	}
	if (!firstProjection) return { ok: false, reason: "unsupported-instructions" };
	projection ??= firstProjection;
	const { freshPreamble, originalPiReplayInput, matchLegacyThinking, stoppedReplies } = projection;

	if (!originalIndices) {
		const parity = compareResponsesInputParity(args.payload.input, originalPiReplayInput);
		return {
			ok: false,
			reason: "expected-pi-replay-mismatch",
			parity: {
				actual: parity.actual,
				expected: parity.expected,
				mismatches: parity.mismatches,
			},
		};
	}

	const freshPreambleCount = freshPreamble.leadingInput.length;
	const trailingPreambleCount = freshPreamble.trailingInput.length;
	const compactionSummaryCount = serializeMessagesToResponsesInput(args.model, [compactionSummaryMessage]).length;
	const preCompactionKeptCount = serializeMessagesToResponsesInput(args.model, preCompactionKeptMessages, {
		matchLegacyThinking,
		stoppedReplies,
	}).length;
	const tailStartIndex = freshPreambleCount + compactionSummaryCount + preCompactionKeptCount;
	const tailEndIndex = originalPiReplayInput.length - trailingPreambleCount;
	// The projection is for comparison only. Preserve Pi's actual live tail verbatim.
	const aligned = originalIndices;
	const actualSlice = (start: number, end: number) => cloneResponsesInputSlice(
		args.payload.input.filter((_, index) => aligned[index] >= start && aligned[index] < end),
	);
	const actualCompactionSummary = actualSlice(freshPreambleCount, freshPreambleCount + compactionSummaryCount);
	const actualPreCompactionKeptWindow = actualSlice(freshPreambleCount + compactionSummaryCount, tailStartIndex);
	const actualPostCompactionTail = actualSlice(tailStartIndex, tailEndIndex);
	if (!actualCompactionSummary || !actualPreCompactionKeptWindow || !actualPostCompactionTail) {
		return {
			ok: false,
			reason: "expected-pi-replay-mismatch",
		};
	}
	let sentTail: ResponsesInputItem[] = actualPostCompactionTail;
	if (args.send) {
		const masked = projectNativeReplayHistory(args.send.entries, args.compactionEntry);
		if (!masked.ok) return { ok: false, reason: "unmasked-history" };
		const { compactionSummaryMessage: summary, preCompactionKeptMessages: kept, postCompactionTailMessages: tail } = masked.history;
		const sendInput = [...freshPreamble.leadingInput, ...serializeMessagesToResponsesInput(args.model, [summary, ...kept, ...tail], {
			sectionUpdates: edgePreamble ? undefined : new Map<number, ResponsesInputMessageItem>(), matchLegacyThinking, grammarTools, stoppedReplies,
		}), ...freshPreamble.trailingInput];
		const sent = sendableItems(args.payload.input, aligned, originalPiReplayInput, sendInput, args.send.maskOutput,
			(index) => index >= tailStartIndex && index < tailEndIndex);
		if (!sent) return { ok: false, reason: "unmasked-history" };
		sentTail = sent as ResponsesInputItem[];
	}

	const preCompactionKeptWindow = createReplaySlice(
		preCompactionEntries,
		preCompactionKeptMessages,
		actualPreCompactionKeptWindow,
	);
	const postCompactionTail = createReplaySlice(
		postCompactionEntries,
		postCompactionTailMessages,
		actualPostCompactionTail,
	);

	return {
		ok: true,
		segments: {
			boundaryIndex,
			firstKeptEntryIndex,
			instructions: freshPreamble.instructions,
			freshPreamble: freshPreamble.leadingInput,
			trailingPreamble: freshPreamble.trailingInput,
			compactionSummary: actualCompactionSummary,
			preCompactionKeptWindow,
			compactedWindow,
			postCompactionTail,
			originalPiReplayInput,
			replayInput: [
				...freshPreamble.leadingInput,
				...compactedWindow,
				...sentTail,
				...freshPreamble.trailingInput,
			],
		},
		rewrittenPayload: {
			...args.payload,
			...(freshPreamble.instructions !== undefined ? { instructions: freshPreamble.instructions } : {}),
			input: [
				...freshPreamble.leadingInput,
				...compactedWindow,
				...sentTail,
				...freshPreamble.trailingInput,
			],
		},
	};
}

export function buildNativeReplaySegments<TApi extends Api>(args: {
	model: Model<TApi>;
	payload: ResponsesCompatibleRequestPayload;
	branchEntries: readonly SessionEntry[];
	compactionEntry: NativeCompactionEntry;
}): NativeReplayPayloadRewriteResult {
	return buildNativeReplaySegmentsInternal(args);
}

export function rewriteResponsesPayloadWithNativeReplay<TApi extends Api>(args: Parameters<typeof buildNativeReplaySegmentsInternal<TApi>>[0]): NativeReplayPayloadRewriteResult {
	return buildNativeReplaySegmentsInternal(args);
}
