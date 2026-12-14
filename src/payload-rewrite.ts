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
	| "expected-pi-replay-mismatch";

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
	for (const { sourceEntry, messages } of projected.entries) {
		if (sourceEntry.type === "compaction") continue; // The checkpoint summary is required separately.
		const target = tailIds.has(sourceEntry.id) ? postCompactionTailMessages : preCompactionKeptMessages;
		target.push(...messages);
	}
	return { ok: true, history: {
		boundaryIndex, firstKeptEntryIndex, preCompactionEntries, postCompactionEntries,
		compactionSummaryMessage: createCompactionSummaryAgentMessage(compactionEntry),
		preCompactionKeptMessages, postCompactionTailMessages,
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
}): ResponsesInputItem[] | undefined {
	const projected = projectNativeReplayHistory(args.branchEntries, args.compactionEntry);
	if (!projected.ok) return undefined;
	const { compactionSummaryMessage, preCompactionKeptMessages, postCompactionTailMessages } = projected.history;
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

	const compactedWindow = cloneOpaqueCompactedWindow(args.compactionEntry.details.compactedWindow);
	if (!compactedWindow) {
		return {
			ok: false,
			reason: "invalid-compacted-window",
		};
	}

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
				...actualPostCompactionTail,
				...freshPreamble.trailingInput,
			],
		},
		rewrittenPayload: {
			...args.payload,
			...(freshPreamble.instructions !== undefined ? { instructions: freshPreamble.instructions } : {}),
			input: [
				...freshPreamble.leadingInput,
				...compactedWindow,
				...actualPostCompactionTail,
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

export function rewriteResponsesPayloadWithNativeReplay<TApi extends Api>(args: {
	model: Model<TApi>;
	payload: ResponsesCompatibleRequestPayload;
	branchEntries: readonly SessionEntry[];
	compactionEntry: NativeCompactionEntry;
}): NativeReplayPayloadRewriteResult {
	return buildNativeReplaySegmentsInternal(args);
}
