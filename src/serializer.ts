import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { renderSystemMessageUpdate } from "@earendil-works/pi-ai";
import { compact, convertToLlm } from "@earendil-works/pi-coding-agent";
import type {
	Api,
	AssistantMessage,
	ImageContent,
	Message,
	Model,
	SystemMessage,
	TextContent,
	ThinkingContent,
	ToolCall,
	ToolResultMessage,
	UserMessage,
} from "@earendil-works/pi-ai";
import type { ResponsesCompatibleRequestPayload } from "./runtime";

/**
 * pi stopped exporting the CompactionPreparation type name in 0.80.x, but it is still
 * structurally the first argument of the exported compact(). Derive it from there so we
 * track pi's shape without depending on a private export.
 */
type CompactionPreparation = Parameters<typeof compact>[0];

/**
 * Decision for T4: keep a narrow local serializer instead of importing Pi internals.
 *
 * Why this is sufficient for v1:
 * - we target OpenAI Responses-compatible requests, including retained text from other models
 * - we only need Pi's current supported message semantics (assistant phase,
 *   reasoning signatures, tool call/result pairing, image blocks)
 * - Pi's extension loader aliases the pi-ai root, not the converter or hash
 *   subpaths. Those are available to parity tests but not to a standalone extension.
 *
 * The helpers below intentionally mirror Pi's same-model Responses serialization
 * rules closely so later tasks can compare their output against captured
 * before_provider_request payload artifacts.
 */
export const COMPACTION_SERIALIZER_STRATEGY = "local-same-model-responses-serializer" as const;

export type CompactionSerializerStrategy = typeof COMPACTION_SERIALIZER_STRATEGY;
export type AssistantPhase = "commentary" | "final_answer";

type ResponsesTextInputItem = {
	type: "input_text";
	text: string;
};

type ResponsesImageInputItem = {
	type: "input_image";
	detail: "auto";
	image_url: string;
};

export type ResponsesInputContentItem = ResponsesTextInputItem | ResponsesImageInputItem;

export type ResponsesInputMessageItem = {
	role: "user" | "developer" | "system";
	content: ResponsesInputContentItem[] | string;
};

export type ResponsesAssistantOutputItem = {
	type: "message";
	role: "assistant";
	content: Array<{
		type: "output_text";
		text: string;
		annotations: [];
	}>;
	status: "completed";
	id: string;
	phase?: AssistantPhase;
};

export type ResponsesFunctionCallItem = {
	type: "function_call";
	id?: string;
	call_id: string;
	name: string;
	arguments: string;
};

export type ResponsesFunctionCallOutputItem = {
	type: "function_call_output";
	call_id: string;
	output: ResponsesInputContentItem[] | string;
};

/** Pi replays a grammar tool's call as a custom tool call (pi-ai openai-responses-shared). */
export type ResponsesCustomToolCallItem = {
	type: "custom_tool_call";
	id?: string;
	call_id: string;
	name: string;
	input: string;
};

export type ResponsesCustomToolCallOutputItem = {
	type: "custom_tool_call_output";
	call_id: string;
	output: ResponsesInputContentItem[] | string;
};

export type ResponsesReasoningItem = Record<string, unknown>;

export type ResponsesInputItem =
	| ResponsesInputMessageItem
	| ResponsesAssistantOutputItem
	| ResponsesFunctionCallItem
	| ResponsesFunctionCallOutputItem
	| ResponsesCustomToolCallItem
	| ResponsesCustomToolCallOutputItem
	| ResponsesReasoningItem;

export type NativeCompactionRequestBody = {
	model: string;
	input: ResponsesInputItem[];
	instructions: string;
	/**
	 * Optional passthrough fields mirroring the latest codex_rs CompactionInput.
	 * Sourced from the most recent provider request payload when available;
	 * undefined fields are omitted from the serialized JSON body.
	 */
	tools?: unknown[];
	parallel_tool_calls?: boolean;
	reasoning?: Record<string, unknown>;
	service_tier?: string;
	prompt_cache_key?: string;
	text?: Record<string, unknown>;
};

export type SerializeResponsesMessagesOptions = {
	instructions?: string;
	includeInstructionsInInput?: boolean;
	/** Native prefix planning: all items emitted by one message share one boundary. */
	messageStarts?: Map<number, Message>;
	/** Replay only: emit and index the developer items backed by persisted section patches. */
	sectionUpdates?: Map<number, ResponsesInputMessageItem>;
	/** Parity comparison only: match older Pi's readable foreign thinking items. */
	matchLegacyThinking?: boolean;
	/**
	 * Tools Pi sends as grammar (custom) tools in this request. Pi replays their calls and results as
	 * custom_tool_call / custom_tool_call_output, not function calls (smarty-dev#25624).
	 */
	grammarTools?: ReadonlySet<string>;
	/**
	 * Parity comparison only: mirror the Paperclip Pi driver's stopped-reply context hook, which shows
	 * each aborted reply as a "Stopped." assistant reply and drops its stopped-reply notes
	 * (paperclip-pi-driver src/drivers/pi/environment.ts STOPPED_REPLY_EXTENSION; smarty-dev#25624).
	 */
	stoppedReplies?: boolean;
};

export type ResponsesParityReport = {
	ok: boolean;
	actual: string[];
	expected: string[];
	mismatches: string[];
};

type ParsedTextSignature = {
	id: string;
	phase?: AssistantPhase;
};

const SYNTHETIC_TOOL_RESULT_TEXT = "No result provided";

function sanitizeSurrogates(text: string): string {
	return text.replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, "");
}

export function collectCompactionWindowMessages(preparation: CompactionPreparation): AgentMessage[] {
	return [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages];
}

export function serializeCompactionPreparationToRequest<TApi extends Api>(args: {
	model: Model<TApi>;
	preparation: CompactionPreparation;
	instructions: string;
}): NativeCompactionRequestBody {
	return serializeMessagesToCompactRequest({
		model: args.model,
		messages: collectCompactionWindowMessages(args.preparation),
		instructions: args.instructions,
	});
}

export function serializeMessagesToCompactRequest<TApi extends Api>(args: {
	model: Model<TApi>;
	messages: AgentMessage[];
	instructions: string;
	messageStarts?: Map<number, Message>;
}): NativeCompactionRequestBody {
	return {
		model: args.model.id,
		input: serializeMessagesToResponsesInput(args.model, args.messages, { messageStarts: args.messageStarts }),
		instructions: sanitizeSurrogates(args.instructions),
	};
}

function isSectionUpdate(message: SystemMessage): boolean {
	if (message.content !== "" || !message.sections) return false;
	const sections = Object.entries(message.sections);
	// Pi diffs updated sections first, then any removals (null) in the same patch.
	return typeof sections[0]?.[1] === "string" && sections.every(([name, value]) =>
		/^[a-z][a-z0-9_-]*$/.test(name) && (value === null || (typeof value === "string" && value.length > 0)),
	);
}

export function serializeMessagesToResponsesInput<TApi extends Api>(
	model: Model<TApi>,
	messages: AgentMessage[],
	options: SerializeResponsesMessagesOptions = {},
): ResponsesInputItem[] {
	const llmMessages = convertToLlm(options.stoppedReplies ? projectStoppedReplies(messages) : messages);
	const transformedMessages = transformMessagesForResponses(llmMessages, !!options.messageStarts);
	const input: ResponsesInputItem[] = [];

	if (options.includeInstructionsInInput && options.instructions) {
		input.push({
			role: model.reasoning ? "developer" : "system",
			content: sanitizeSurrogates(options.instructions),
		});
	}

	let messageIndex = 0;
	for (const message of transformedMessages) {
		// An orphan from an interrupted turn and its compatibility stub are
		// one completed group for splitting, just like a call with a result.
		options.messageStarts?.set(input.length, message);
		if (message.role === "user") {
			const item = serializeUserMessage(message, model);
			if (item) input.push(item);
			// Pi skips empty arrays, but still counts images downgraded to placeholders.
			if (typeof message.content === "string" || message.content.length > 0) messageIndex++;
			continue;
		}

		if (message.role === "assistant") {
			const items = serializeAssistantMessage(model, message, messageIndex, options.matchLegacyThinking, options.grammarTools);
			if (items.length > 0) {
				input.push(...items);
				messageIndex++;
			}
			continue;
		}

		if (message.role === "toolResult") {
			input.push(serializeToolResultMessage(message, model, options.grammarTools));
			messageIndex++;
			continue;
		}

		// Compact requests get the current prompt via instructions. For replay, mirror
		// only Pi's structured section changes, never free-form system instructions.
		if (options.sectionUpdates && message.role === "system" && isSectionUpdate(message)) {
			const item = { role: "developer", content: sanitizeSurrogates(renderSystemMessageUpdate(message)) } as const;
			options.sectionUpdates.set(input.length, item);
			input.push(item);
			messageIndex++;
		}
	}

	options.messageStarts?.delete(input.length); // A skipped final message emitted no items.
	return input;
}

const STOPPED_REPLY_NOTE = "paperclip-stopped-reply";

/** True when `messages` hold something the stopped-reply hook changes. */
export function hasStoppedReplies(messages: readonly AgentMessage[]): boolean {
	return messages.some((message) => isAbortedReply(message) || isStoppedReplyNote(message));
}

function isAbortedReply(message: AgentMessage): message is AssistantMessage {
	return message.role === "assistant" && (message as AssistantMessage).stopReason === "aborted";
}

function isStoppedReplyNote(message: AgentMessage): boolean {
	return (message as { role?: string }).role === "custom" &&
		(message as { customType?: string }).customType === STOPPED_REPLY_NOTE;
}

/** The same projection as the driver's hook, on copies: the session's own messages stay unchanged. */
function projectStoppedReplies(messages: AgentMessage[]): AgentMessage[] {
	return messages.filter((message) => !isStoppedReplyNote(message)).map((message) => {
		if (!isAbortedReply(message)) return message;
		const shown = message.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("").trim();
		const { errorMessage: _errorMessage, ...rest } = message;
		return { ...rest, content: [{ type: "text", text: shown ? `${shown}\n\nStopped.` : "Stopped." }], stopReason: "stop" } as AssistantMessage;
	});
}

export function createResponsesInputParitySignature(input: readonly unknown[]): string[] {
	return input.map(describeResponsesInputItem);
}

export function compareResponsesInputParity(actual: readonly unknown[], expected: readonly unknown[]): ResponsesParityReport {
	const actualSignature = createResponsesInputParitySignature(actual);
	const expectedSignature = createResponsesInputParitySignature(expected);
	const maxLength = Math.max(actualSignature.length, expectedSignature.length);
	const mismatches: string[] = [];

	for (let index = 0; index < maxLength; index++) {
		const actualValue = actualSignature[index];
		const expectedValue = expectedSignature[index];
		if (actualValue !== expectedValue) {
			mismatches.push(`index ${index}: expected ${expectedValue ?? "<missing>"}, got ${actualValue ?? "<missing>"}`);
		}
	}

	return {
		ok: mismatches.length === 0,
		actual: actualSignature,
		expected: expectedSignature,
		mismatches,
	};
}

export function compareCompactRequestToPayload(
	request: NativeCompactionRequestBody,
	payload: Pick<ResponsesCompatibleRequestPayload, "model" | "input" | "instructions">,
): ResponsesParityReport {
	const parity = compareResponsesInputParity(request.input, payload.input);
	const mismatches = [...parity.mismatches];

	if (payload.model !== request.model) {
		mismatches.unshift(`model: expected ${payload.model}, got ${request.model}`);
	}

	if ((payload.instructions ?? "") !== request.instructions) {
		mismatches.unshift("instructions: expected serialized instructions to match payload instructions");
	}

	return {
		ok: mismatches.length === 0,
		actual: parity.actual,
		expected: parity.expected,
		mismatches,
	};
}

function transformMessagesForResponses(messages: Message[], closeTrailingCalls: boolean): Message[] {
	const transformed: Message[] = [];
	let pendingToolCalls: ToolCall[] = [];
	let existingToolResultIds = new Set<string>();

	for (const message of messages) {
		if (message.role === "assistant") {
			if (pendingToolCalls.length > 0) {
				transformed.push(...createSyntheticToolResults(pendingToolCalls, existingToolResultIds));
				pendingToolCalls = [];
				existingToolResultIds = new Set<string>();
			}

			if (message.stopReason === "error" || message.stopReason === "aborted") {
				continue;
			}

			transformed.push(message);
			const toolCalls = message.content.filter(isToolCallBlock);
			if (toolCalls.length > 0) {
				pendingToolCalls = toolCalls;
				existingToolResultIds = new Set<string>();
			}
			continue;
		}

		if (message.role === "toolResult") {
			existingToolResultIds.add(message.toolCallId);
			transformed.push(message);
			continue;
		}

		if (pendingToolCalls.length > 0) {
			transformed.push(...createSyntheticToolResults(pendingToolCalls, existingToolResultIds));
			pendingToolCalls = [];
			existingToolResultIds = new Set<string>();
		}

		transformed.push(message);
	}

	if (closeTrailingCalls) transformed.push(...createSyntheticToolResults(pendingToolCalls, existingToolResultIds));
	return transformed;
}

function createSyntheticToolResults(
	pendingToolCalls: readonly ToolCall[],
	existingToolResultIds: ReadonlySet<string>,
): ToolResultMessage[] {
	const syntheticResults: ToolResultMessage[] = [];

	for (const toolCall of pendingToolCalls) {
		if (existingToolResultIds.has(toolCall.id)) {
			continue;
		}

		syntheticResults.push({
			role: "toolResult",
			toolCallId: toolCall.id,
			toolName: toolCall.name,
			content: [{ type: "text", text: SYNTHETIC_TOOL_RESULT_TEXT }],
			isError: true,
			timestamp: Date.now(),
		});
	}

	return syntheticResults;
}

function serializeUserMessage<TApi extends Api>(
	message: UserMessage,
	model: Model<TApi>,
): ResponsesInputMessageItem | undefined {
	const contentItems = normalizeUserContent(message.content).flatMap((item) => serializeUserContentItem(item, model));
	if (contentItems.length === 0) {
		return undefined;
	}

	return {
		role: "user",
		content: contentItems,
	};
}

function serializeUserContentItem<TApi extends Api>(
	item: TextContent | ImageContent,
	model: Model<TApi>,
): ResponsesInputContentItem[] {
	if (item.type === "text") {
		return [{ type: "input_text", text: sanitizeSurrogates(item.text) }];
	}

	if (!model.input.includes("image")) {
		return [];
	}

	return [
		{
			type: "input_image",
			detail: "auto",
			image_url: `data:${item.mimeType};base64,${item.data}`,
		},
	];
}

function serializeAssistantMessage(
	model: Model<Api>,
	message: AssistantMessage,
	messageIndex: number,
	matchLegacyThinking = false,
	grammarTools?: ReadonlySet<string>,
): ResponsesInputItem[] {
	const items: ResponsesInputItem[] = [];
	const sameModel = message.provider === model.provider && message.api === model.api && message.model === model.id;
	let textIndex = 0;

	for (const block of message.content) {
		if (block.type === "thinking") {
			if (sameModel) {
				const reasoningItem = parseReasoningItem(block);
				if (reasoningItem) items.push(reasoningItem);
				continue;
			}
			// Never include foreign thinking in compact requests. Older Pi payloads
			// contain it as text; only reproduce it for exact input comparison.
			if (!matchLegacyThinking || block.redacted || !block.thinking?.trim()) continue;
		}

		if (block.type === "text" || block.type === "thinking") {
			const text = block.type === "text" ? block.text : block.thinking;
			const signature = sameModel && block.type === "text" ? parseTextSignature(block.textSignature) : undefined;
			const id = normalizeAssistantMessageId(signature?.id, messageIndex, textIndex++);
			items.push({
				type: "message",
				role: "assistant",
				content: [{ type: "output_text", text: sanitizeSurrogates(text), annotations: [] }],
				status: "completed",
				id,
				phase: signature?.phase,
			});
			continue;
		}

		const [callId, rawItemId] = block.id.split("|");
		const grammarInput = grammarTools?.has(block.name) ? grammarToolInput(block.arguments) : undefined;
		if (grammarInput !== undefined) {
			items.push({
				type: "custom_tool_call",
				// custom_tool_call item IDs are ctc_*; Pi drops any other.
				id: sameModel && rawItemId?.startsWith("ctc_") ? rawItemId : undefined,
				call_id: callId,
				name: block.name,
				input: sanitizeSurrogates(grammarInput),
			});
			continue;
		}
		items.push({
			type: "function_call",
			// Item IDs are specific to the model and item type (ctc_* is not a function_call).
			id: sameModel && rawItemId?.startsWith("fc_") ? rawItemId : undefined,
			call_id: callId,
			name: block.name,
			arguments: JSON.stringify(block.arguments),
		});
	}

	return items;
}

/**
 * Pi stores a grammar tool's call as one string argument (its grammar input property) and replays
 * that string. Any other shape has no single input to replay, so it stays a function call.
 */
function grammarToolInput(argumentsObject: unknown): string | undefined {
	if (!argumentsObject || typeof argumentsObject !== "object" || Array.isArray(argumentsObject)) return undefined;
	const values = Object.values(argumentsObject);
	return values.length === 1 && typeof values[0] === "string" ? values[0] : undefined;
}

function serializeToolResultMessage<TApi extends Api>(
	message: ToolResultMessage,
	model: Model<TApi>,
	grammarTools?: ReadonlySet<string>,
): ResponsesFunctionCallOutputItem | ResponsesCustomToolCallOutputItem {
	const type = grammarTools?.has(message.toolName) ? "custom_tool_call_output" : "function_call_output";
	const [callId] = (message.toolCallId ?? "").split("|");
	const contentItems = normalizeToolResultContent(message.content);
	const textOutput = contentItems
		.filter((item): item is TextContent => item.type === "text")
		.map((item) => sanitizeSurrogates(item.text))
		.join("\n");
	const hasImages = contentItems.some((item) => item.type === "image");
	const hasText = textOutput.length > 0;

	if (hasImages && model.input.includes("image")) {
		const output: ResponsesInputContentItem[] = [];
		if (hasText) {
			output.push({ type: "input_text", text: textOutput });
		}
		for (const item of contentItems) {
			if (item.type !== "image") {
				continue;
			}
			output.push({
				type: "input_image",
				detail: "auto",
				image_url: `data:${item.mimeType};base64,${item.data}`,
			});
		}
		return {
			type,
			call_id: callId,
			output,
		};
	}

	return {
		type,
		call_id: callId,
		output: hasText ? textOutput : "(see attached image)",
	};
}

function normalizeUserContent(content: UserMessage["content"]): Array<TextContent | ImageContent> {
	return typeof content === "string" ? [{ type: "text", text: content }] : content;
}

/**
 * Session files are parsed without validation and older Pi versions persisted
 * tool results with string `content`, so normalize defensively instead of
 * assuming an array (mirrors normalizeUserContent above).
 */
function normalizeToolResultContent(
	content: ToolResultMessage["content"] | string | null | undefined,
): Array<TextContent | ImageContent> {
	if (typeof content === "string") {
		return content.length > 0 ? [{ type: "text", text: content }] : [];
	}
	if (!Array.isArray(content)) {
		return [];
	}
	return content.filter(
		(item): item is TextContent | ImageContent =>
			item != null && (item.type === "text" || item.type === "image"),
	);
}

function parseReasoningItem(block: ThinkingContent): ResponsesReasoningItem | undefined {
	if (!block.thinkingSignature) {
		return undefined;
	}

	try {
		const parsed = JSON.parse(block.thinkingSignature);
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
			return undefined;
		}
		return parsed as ResponsesReasoningItem;
	} catch {
		return undefined;
	}
}

function parseTextSignature(signature: string | undefined): ParsedTextSignature | undefined {
	if (!signature) {
		return undefined;
	}

	if (signature.startsWith("{")) {
		try {
			const parsed = JSON.parse(signature);
			if (parsed.v === 1 && typeof parsed.id === "string") {
				const { id, phase } = parsed;
				return { id, phase: phase === "commentary" || phase === "final_answer" ? phase : undefined };
			}
		} catch {
			// Pi treats unrecognized signatures as legacy plain-string ids.
		}
	}
	return { id: signature };
}

function normalizeAssistantMessageId(id: string | undefined, messageIndex: number, textIndex: number): string {
	if (!id) return `msg_pi_${messageIndex}${textIndex ? `_${textIndex}` : ""}`;
	if (id.length <= 64) return id;

	// Mirror pi-ai/utils/hash shortHash for overlong Responses ids.
	let h1 = 0xdeadbeef;
	let h2 = 0x41c6ce57;
	for (let i = 0; i < id.length; i++) {
		const ch = id.charCodeAt(i);
		h1 = Math.imul(h1 ^ ch, 2654435761);
		h2 = Math.imul(h2 ^ ch, 1597334677);
	}
	h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
	h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
	return `msg_${(h2 >>> 0).toString(36)}${(h1 >>> 0).toString(36)}`;
}

function isToolCallBlock(block: AssistantMessage["content"][number]): block is ToolCall {
	return block.type === "toolCall";
}

function describeResponsesInputItem(item: unknown): string {
	if (!item || typeof item !== "object" || Array.isArray(item)) {
		return typeof item;
	}

	const record = item as Record<string, unknown>;
	const type = typeof record.type === "string" ? record.type : undefined;
	if (type === "message") {
		const phase =
			record.phase === "commentary" || record.phase === "final_answer"
				? `:${record.phase}`
				: "";
		return `message:${typeof record.role === "string" ? record.role : "unknown"}${phase}`;
	}

	if (type === "function_call") {
		return `function_call:${typeof record.name === "string" ? record.name : "unknown"}`;
	}

	if (type === "function_call_output") {
		return "function_call_output";
	}

	if (type === "reasoning") {
		return "reasoning";
	}

	if (typeof record.role === "string") {
		const content = Array.isArray(record.content) ? `[${record.content.length}]` : "";
		return `input:${record.role}${content}`;
	}

	return type ? `item:${type}` : "object";
}
