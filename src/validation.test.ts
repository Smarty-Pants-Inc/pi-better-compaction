import { afterEach, expect, spyOn, test } from "bun:test";
import type { ThinkingContent } from "@earendil-works/pi-ai";
import { convertResponsesMessages } from "@earendil-works/pi-ai/api/openai-responses-shared";
import { buildSessionContext, convertToLlm, SettingsManager } from "@earendil-works/pi-coding-agent";
import { COMPACTION_AFFINITY_RETIRED_ENTRY } from "./compaction-affinity";
import { createCheckpointSummaryGenerator, SUMMARY_MASK_UNAVAILABLE, type GenerateCheckpointSummary } from "./checkpoint-summary";
import { describeUnreadableCheckpoint, registerExtensionRuntime } from "./extension-runtime";
import { maskingEmit } from "../test/credential-guard-events";
import { inputLimit, refusedBeforeOutput } from "./fitting-prefix";
import { clearRequestContextCache } from "./request-context-cache";
import { PI_COMPACTION_SUMMARY_PREFIX } from "./retained-messages";
import {
	createResponsesInputParitySignature,
	grammarToolsFromPayload,
	clearStoppedReplyProjection,
	driverShowsStoppedReplies,
	projectStoppedReplies,
	serializeMessagesToResponsesInput,
	STOPPED_REPLY_PROJECTION_EVENT,
	STOPPED_REPLY_NOTE,
	STOPPED_REPLY_TEXT,
} from "./serializer";
import {
	ANTHROPIC_COMPACTION_STRATEGY,
	DEFAULT_EXTENSION_CONFIG,
	NATIVE_COMPACTION_FALLBACK_SUMMARY,
	NATIVE_COMPACTION_STRATEGY,
	NATIVE_COMPACTION_STRATEGY_V2,
	createNativeCompactionDetails,
	type ExtensionConfig,
	type NativeCompactionStrategy,
	type NativeCompactionStrategyV2,
} from "./types";

type AssistantPhase = "commentary" | "final_answer";

type ToolCallBlock = {
	type: "toolCall";
	id: string;
	name: string;
	arguments: Record<string, unknown>;
};

type TextBlock = {
	type: "text";
	text: string;
	textSignature?: string;
};

type TestModel = {
	provider: string;
	api: string;
	id: string;
	baseUrl: string;
	input: string[];
	reasoning: boolean;
};

type TestSessionEntry = {
	type: "message" | "compaction" | "context_edit";
	targetId?: string;
	replacement?: { content: string } | null;
	id: string;
	timestamp: string;
	message?: Record<string, unknown>;
	summary?: string;
	firstKeptEntryId?: string;
	tokensBefore?: number;
	details?: ReturnType<typeof createNativeCompactionDetails>;
};

type HookHandler = (event: unknown, ctx: unknown) => Promise<unknown>;

type HookHarnessOptions = {
	compactResult?: Record<string, unknown>;
	v2CompactResult?: Record<string, unknown>;
	config?: Partial<ExtensionConfig>;
	nativeFallbackResult?: Record<string, unknown>;
	anthropicCompactResult?: Record<string, unknown>;
	/** Replaces the stub V2 compaction, e.g. with the real executeV2Compaction. */
	executeV2?: (args: Record<string, unknown>) => Promise<unknown>;
	/** Pi's text summary beside a native checkpoint; none when absent. */
	checkpointSummary?: GenerateCheckpointSummary;
	/** Replaces the stub fallback, e.g. with the real runNativeFallbackCompaction. */
	runFallback?: (args: Record<string, unknown>) => Promise<unknown>;
	/** The masking hook's answer (default: unchanged clones); `null`: no listener answers. */
	mask?: ((messages: unknown[]) => unknown[]) | null;
};

const defaultModel: TestModel = {
	provider: "openai",
	api: "openai-responses",
	id: "gpt-5-mini",
	baseUrl: "https://api.openai.com/v1",
	input: ["text"],
	reasoning: true,
};

let timestampCounter = 0;

async function serializeResponsesInput(model: TestModel, messages: Record<string, unknown>[]): Promise<unknown[]> {
	return serializeMessagesToResponsesInput(model as never, messages as never);
}

async function createInputParitySignature(input: readonly unknown[]): Promise<string[]> {
	return createResponsesInputParitySignature(input);
}

function nextTimestamp(): string {
	const timestamp = new Date(Date.UTC(2026, 2, 20, 12, 0, timestampCounter)).toISOString();
	timestampCounter += 1;
	return timestamp;
}

function createTextBlock(text: string, phase?: AssistantPhase, id = `msg_${timestampCounter}`): TextBlock {
	return {
		type: "text",
		text,
		...(phase
			? {
				textSignature: JSON.stringify({
					v: 1,
					id,
					phase,
				}),
			}
			: {}),
	};
}

function createToolCallBlock(
	callId: string,
	name: string,
	argumentsObject: Record<string, unknown>,
	itemId = `fc_${callId}`,
): ToolCallBlock {
	return {
		type: "toolCall",
		id: `${callId}|${itemId}`,
		name,
		arguments: argumentsObject,
	};
}

function createUserEntry(id: string, text: string): TestSessionEntry {
	return {
		type: "message",
		id,
		timestamp: nextTimestamp(),
		message: {
			role: "user",
			content: [{ type: "text", text }],
			timestamp: Date.now(),
		},
	};
}

function createAssistantEntry(
	id: string,
	blocks: Array<TextBlock | ToolCallBlock | ThinkingContent>,
	model: TestModel = defaultModel,
	stopReason: string = "stop",
): TestSessionEntry {
	return {
		type: "message",
		id,
		timestamp: nextTimestamp(),
		message: {
			role: "assistant",
			provider: model.provider,
			api: model.api,
			model: model.id,
			stopReason,
			content: blocks,
			timestamp: Date.now(),
		},
	};
}

function createToolResultEntry(id: string, toolCallId: string, toolName: string, text: string): TestSessionEntry {
	return {
		type: "message",
		id,
		timestamp: nextTimestamp(),
		message: {
			role: "toolResult",
			toolCallId,
			toolName,
			isError: false,
			content: [{ type: "text", text }],
			timestamp: Date.now(),
		},
	};
}

function createCompactionEntry(args: {
	id: string;
	firstKeptEntryId: string;
	tokensBefore?: number;
	model?: TestModel;
	compactedWindow: unknown[];
	compactResponseId?: string;
}): TestSessionEntry {
	const model = args.model ?? defaultModel;
	return {
		type: "compaction",
		id: args.id,
		timestamp: nextTimestamp(),
		summary: NATIVE_COMPACTION_FALLBACK_SUMMARY,
		firstKeptEntryId: args.firstKeptEntryId,
		tokensBefore: args.tokensBefore ?? 256,
		details: createNativeCompactionDetails({
			provider: model.provider,
			api: model.api,
			model: model.id,
			baseUrl: model.baseUrl,
			compactedWindow: args.compactedWindow,
			compactResponseId: args.compactResponseId,
			createdAt: nextTimestamp(),
		}),
	};
}

function createCompactionSummaryMessage(entry: TestSessionEntry): Record<string, unknown> {
	return {
		role: "compactionSummary",
		summary: entry.summary,
		tokensBefore: entry.tokensBefore,
		timestamp: new Date(entry.timestamp).getTime(),
	};
}

function toReplayMessage(entry: TestSessionEntry): Record<string, unknown> {
	if (entry.type !== "message" || !entry.message) {
		throw new Error(`Expected message entry, got ${entry.type}`);
	}
	return entry.message;
}

async function buildPiReplayPayload(args: {
	model?: TestModel;
	branchEntries: TestSessionEntry[];
	compactionEntry: TestSessionEntry;
	instructions: string;
	freshPreamble: string;
	trailingPreamble?: string[];
}): Promise<{
	model: string;
	instructions: string;
	input: unknown[];
}> {
	const model = args.model ?? defaultModel;
	const boundaryIndex = args.branchEntries.findIndex((entry) => entry.id === args.compactionEntry.id);
	if (boundaryIndex < 0) {
		throw new Error(`Missing compaction entry ${args.compactionEntry.id}`);
	}

	const firstKeptEntryIndex = args.branchEntries.findIndex(
		(entry, index) => index < boundaryIndex && entry.id === args.compactionEntry.firstKeptEntryId,
	);
	if (firstKeptEntryIndex < 0) {
		throw new Error(`Missing first-kept entry ${args.compactionEntry.firstKeptEntryId}`);
	}

	const preCompactionEntries = args.branchEntries.slice(firstKeptEntryIndex, boundaryIndex);
	const postCompactionEntries = args.branchEntries.slice(boundaryIndex + 1);
	const piReplayMessages = [
		createCompactionSummaryMessage(args.compactionEntry),
		...preCompactionEntries.map(toReplayMessage),
		...postCompactionEntries.map(toReplayMessage),
	];

	return {
		model: model.id,
		instructions: args.instructions,
		input: [
			{
				role: model.reasoning ? "developer" : "system",
				content: args.freshPreamble,
			},
			...(await serializeResponsesInput(model, piReplayMessages)),
			...((args.trailingPreamble ?? []).map((text) => ({
				role: "developer",
				content: [{ type: "input_text", text }],
			}))),
		],
	};
}

/** Pi's parent links, as getBranch() returns them root-to-leaf: set where a fixture has none. */
function linkEntries(branch: TestSessionEntry[]): TestSessionEntry[] {
	branch.forEach((entry, index) => {
		if (!("parentId" in entry)) (entry as { parentId?: string | null }).parentId = index > 0 ? branch[index - 1]!.id : null;
	});
	return branch;
}

function createContext(args: {
	branchEntries?: TestSessionEntry[];
	model?: TestModel;
	systemPrompt?: string;
	sessionContextMessages?: Record<string, unknown>[];
	registryModels?: Array<{ provider: string; id: string }>;
	authBaseUrl?: string;
} = {}) {
	const branchEntries = args.branchEntries ?? [];
	const model = args.model ?? defaultModel;
	const sessionContextMessages =
		args.sessionContextMessages ?? branchEntries.filter((entry) => entry.type === "message").map(toReplayMessage);
	return {
		cwd: "/tmp/pi-better-compaction-validation",
		hasUI: false,
		getSystemPrompt: () => args.systemPrompt ?? "Current instructions v1",
		model,
		modelRegistry: {
			find: (provider: string, modelId: string) =>
				(args.registryModels ?? []).find((entry) => entry.provider === provider && entry.id === modelId),
			getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "sk-test-native-compaction", baseUrl: args.authBaseUrl }),
		},
		sessionManager: {
			getBranch: () => branchEntries,
			buildSessionContext: () => ({
				messages: sessionContextMessages,
				thinkingLevel: "off",
				model: null,
			}),
			getSessionId: () => "session-validation",
			getSessionFile: () => "/tmp/pi-better-compaction-validation/session.json",
			getSessionDir: () => "/tmp/pi-better-compaction-validation",
		},
	};
}

async function loadHookHarness(options: HookHarnessOptions = {}): Promise<{
	offers: Map<string, (data: unknown) => void>;
	context: HookHandler;
	sessionBeforeCompact: HookHandler;
	beforeProviderRequest: HookHandler;
	compactCalls: Array<Record<string, unknown>>;
	v2CompactCalls: Array<Record<string, unknown>>;
	fallbackCalls: Array<Record<string, unknown>>;
	anthropicCalls: Array<Record<string, unknown>>;
}> {
	const anthropicCalls: Array<Record<string, unknown>> = [];
	const compactCalls: Array<Record<string, unknown>> = [];
	const v2CompactCalls: Array<Record<string, unknown>> = [];
	const fallbackCalls: Array<Record<string, unknown>> = [];

	const handlers = new Map<string, HookHandler>();
	const offers = new Map<string, (data: unknown) => void>();
	registerExtensionRuntime(
		{
			events: { on: (name: string, handle: (data: unknown) => void) => offers.set(name, handle), emit: options.mask === null ? () => {} : maskingEmit(options.mask) },
			on: (eventName: string, handler: HookHandler) => {
				handlers.set(eventName, handler);
			},
		} as never,
		{
			loadExtensionConfig: () => ({
				config: {
					...DEFAULT_EXTENSION_CONFIG,
					responsesCompactApis: [...DEFAULT_EXTENSION_CONFIG.responsesCompactApis],
					...(options.config ?? {}),
				},
				source: undefined,
				warnings: [],
			}),
			runNativeFallbackCompaction: async (args: Record<string, unknown>) => {
				fallbackCalls.push(args);
				if (options.runFallback) return (await options.runFallback(args)) as never;
				return (options.nativeFallbackResult ?? { ok: false, reason: "no-model-configured" }) as never;
			},
			executeNativeCompaction: async (args: Record<string, unknown>) => {
				compactCalls.push(args);
				return (
					options.compactResult ?? {
						ok: true,
						status: 200,
						compactedWindow: [{ type: "message", role: "assistant", status: "completed", id: "cmp_default", content: [] }],
						compactResponseId: "resp_default",
						createdAt: nextTimestamp(),
						response: {
							id: "resp_default",
							created_at: nextTimestamp(),
							output: [{ type: "message", role: "assistant", status: "completed", id: "cmp_default", content: [] }],
						},
					}
				) as never;
			},
			executeAnthropicCompaction: async (args: Record<string, unknown>) => {
				anthropicCalls.push(args);
				return (options.anthropicCompactResult ?? { ok: false, reason: "request-failed" }) as never;
			},
			executeV2Compaction: async (args: Record<string, unknown>) => {
				v2CompactCalls.push(args);
				if (options.executeV2) return (await options.executeV2(args)) as never;
				return (
					options.v2CompactResult ?? {
						ok: false,
						reason: "no-compaction-output",
					}
				) as never;
			},
			...(options.checkpointSummary ? { generateCheckpointSummary: options.checkpointSummary } : {}),
		},
	);

	const sessionBeforeCompact = handlers.get("session_before_compact");
	const beforeProviderRequest = handlers.get("before_provider_request");
	if (!sessionBeforeCompact || !beforeProviderRequest) {
		throw new Error("Expected pi-better-compaction hooks to register");
	}

	return {
		offers,
		sessionShutdown: handlers.get("session_shutdown")!,
		context: handlers.get("context")!,
		sessionBeforeCompact,
		beforeProviderRequest,
		compactCalls,
		v2CompactCalls,
		fallbackCalls,
		anthropicCalls,
	};
}

afterEach(() => {
	timestampCounter = 0;
	clearRequestContextCache();
	clearStoppedReplyProjection();
});

function piResponsesInput(messages: Record<string, unknown>[]) {
	return convertResponsesMessages(
		defaultModel as never, { messages: convertToLlm(messages as never) } as never, new Set([defaultModel.provider]),
	);
}

const reasoning = { type: "reasoning", id: "rs_current", summary: [] };

test.each(["", "Current explanation"])("same-model signed thinking replays only its reasoning item (%s)", async (thinking) => {
	const answer = createAssistantEntry("answer", [
		{ type: "thinking", thinking, thinkingSignature: JSON.stringify(reasoning) },
		createTextBlock("Answer", "final_answer", "msg_current"),
	]);
	const messages = [toReplayMessage(answer)];
	const input = await serializeResponsesInput(defaultModel, messages);
	expect(input).toEqual(piResponsesInput(messages));
	expect(input[0]).toEqual(reasoning);
	expect(input).toHaveLength(2);
});

test("unsigned same-model thinking is not output and does not advance text or message ids", async () => {
	const thinking = { type: "thinking", thinking: "Unsigned" } as const;
	const messages = [
		{ role: "system", content: "Instructions", timestamp: 0 },
		{ role: "user", content: [], timestamp: 1 },
		toReplayMessage(createAssistantEntry("empty", [thinking])),
		toReplayMessage(createAssistantEntry("answer", [thinking, createTextBlock("Answer")])),
	];
	const input = await serializeResponsesInput(defaultModel, messages);
	// Compact carries the leading system prompt separately as instructions.
	expect(input).toEqual(piResponsesInput(messages).slice(1));
	expect(input).toMatchObject([{ id: "msg_pi_0" }]);
});

test("same-model text ids count signed and unsigned blocks, including on the next native replay", async () => {
	const kept = createUserEntry("kept", "Question");
	const answer = createAssistantEntry("answer", [
		createTextBlock("First"), createTextBlock("Second", "commentary", "msg_second"), createTextBlock("Third"),
	]);
	const messages = [kept, answer].map(toReplayMessage);
	const input = await serializeResponsesInput(defaultModel, messages);
	expect(input).toEqual(piResponsesInput(messages));
	expect(input.slice(1)).toMatchObject([{ id: "msg_pi_1" }, { id: "msg_second", phase: "commentary" }, { id: "msg_pi_1_2" }]);

	const compactedWindow = [{ type: "compaction", encrypted_content: "window" }];
	const checkpoint = createCompactionEntry({ id: "checkpoint", firstKeptEntryId: kept.id, compactedWindow });
	const next = createUserEntry("next", "Next");
	const branchEntries = [kept, answer, checkpoint, next];
	const payload = { model: defaultModel.id, input: piResponsesInput([
		createCompactionSummaryMessage(checkpoint), ...messages, toReplayMessage(next),
	]) };
	const { beforeProviderRequest } = await loadHookHarness();
	const replay = await beforeProviderRequest({ payload }, createContext({ branchEntries }));
	expect(replay).toEqual({ model: defaultModel.id, input: [...compactedWindow, payload.input.at(-1)] });
});

test("same-model long and legacy text signatures use Pi's id rules", async () => {
	const answer = createAssistantEntry("answer", [
		createTextBlock("Long", "final_answer", "m".repeat(65)),
		{ ...createTextBlock("Legacy"), textSignature: "{legacy" },
	]);
	const messages = [toReplayMessage(answer)];
	expect(await serializeResponsesInput(defaultModel, messages)).toEqual(piResponsesInput(messages));
});

test("manual /compact preserves tool/result ordering + assistant phases and persists the native window", async () => {
	const compactedWindow = [
		{ type: "message", role: "assistant", status: "completed", id: "cmp_1", phase: "commentary", content: [] },
	];
	const { sessionBeforeCompact, compactCalls } = await loadHookHarness({
		config: { compactionVersion: "v1" },
		compactResult: {
			ok: true,
			status: 200,
			compactedWindow,
			compactResponseId: "resp_manual",
			createdAt: nextTimestamp(),
			response: {
				id: "resp_manual",
				created_at: nextTimestamp(),
				output: compactedWindow,
			},
		},
	});
	const model = { ...defaultModel };
	const toolCall = createToolCallBlock("call_docs", "search_docs", { query: "weekly release status" }, "fc_docs");
	const user = createUserEntry("entry_user", "Check the weekly release status.");
	const assistantCommentary = createAssistantEntry(
		"entry_assistant_commentary",
		[createTextBlock("Checking the docs first.", "commentary", "msg_commentary"), toolCall],
		model,
		"toolUse",
	);
	const toolResult = createToolResultEntry("entry_tool_result", toolCall.id, toolCall.name, "Release notes say green.");
	const assistantFinal = createAssistantEntry(
		"entry_assistant_final",
		[createTextBlock("The release is green.", "final_answer", "msg_final")],
		model,
		"stop",
	);
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 512,
			firstKeptEntryId: user.id,
			previousSummary: undefined,
			messagesToSummarize: [
				toReplayMessage(user),
				toReplayMessage(assistantCommentary),
				toReplayMessage(toolResult),
				toReplayMessage(assistantFinal),
			],
			turnPrefixMessages: [],
		},
	};
	const result = (await sessionBeforeCompact(
		event,
		createContext({
			model,
			systemPrompt: "Current instructions v1",
			sessionContextMessages: event.preparation.messagesToSummarize as Record<string, unknown>[],
		}),
	)) as {
		compaction: Record<string, unknown>;
	};

	expect(compactCalls).toHaveLength(1);
	const compactRequest = compactCalls[0]?.request as { model: string; instructions: string; input: unknown[] };
	expect(compactRequest.model).toBe(model.id);
	expect(compactRequest.instructions).toBe("Current instructions v1");
	expect(await createInputParitySignature(compactRequest.input)).toEqual([
		"input:user[1]",
		"message:assistant:commentary",
		"function_call:search_docs",
		"function_call_output",
		"message:assistant:final_answer",
	]);
	expect(result.compaction.summary).toBe(NATIVE_COMPACTION_FALLBACK_SUMMARY);
	expect(result.compaction.firstKeptEntryId).toBe(user.id);
	expect(result.compaction.tokensBefore).toBe(512);
	expect((result.compaction.details as { compactedWindow: unknown[] }).compactedWindow).toEqual(compactedWindow);
});

test("first native compaction sends the full current session context, including Pi's kept recent window", async () => {
	const { sessionBeforeCompact, compactCalls } = await loadHookHarness({
		config: { compactionVersion: "v1" },
	});
	const model = { ...defaultModel };
	const summarizedUser = createUserEntry("summarized_user", "Older context slated for summarization.");
	const keptUser = createUserEntry("kept_recent_user", "Recent kept window context that must also be compacted.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 384,
			firstKeptEntryId: keptUser.id,
			previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(summarizedUser)],
			turnPrefixMessages: [],
		},
	};

	await sessionBeforeCompact(
		event,
		createContext({
			model,
			systemPrompt: "Current instructions include the kept window too",
			sessionContextMessages: [toReplayMessage(summarizedUser), toReplayMessage(keptUser)],
		}),
	);

	const compactRequest = compactCalls[0]?.request as { model: string; instructions: string; input: unknown[] };
	expect(compactRequest.model).toBe(model.id);
	expect(compactRequest.instructions).toBe("Current instructions include the kept window too");
	expect(await createInputParitySignature(compactRequest.input)).toEqual(["input:user[1]", "input:user[1]"]);
	expect(JSON.stringify(compactRequest.input)).toContain("Recent kept window context that must also be compacted.");
});

test("repeated native compaction reuses the latest stored compacted window instead of Pi's shim summary", async () => {
	const { sessionBeforeCompact, compactCalls } = await loadHookHarness({
		config: { compactionVersion: "v1" },
	});
	const model = { ...defaultModel };
	const oldKeptUser = createUserEntry("old_kept_user", "Original context before native compaction.");
	const compactedWindow = [
		{
			type: "message",
			role: "assistant",
			status: "completed",
			id: "cmp_repeat",
			phase: "commentary",
			content: [{ type: "output_text", text: "Opaque compacted window", annotations: [] }],
		},
	];
	const priorCompaction = createCompactionEntry({
		id: "compaction_repeat",
		firstKeptEntryId: oldKeptUser.id,
		model,
		compactedWindow,
		compactResponseId: "resp_repeat",
	});
	const tailUser = createUserEntry("repeat_tail_user", "New follow-up after the earlier native compaction.");
	const tailAssistant = createAssistantEntry(
		"repeat_tail_assistant",
		[createTextBlock("Follow-up answer after the earlier native compaction.", "final_answer", "msg_repeat_tail")],
		model,
		"stop",
	);
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 640,
			firstKeptEntryId: tailUser.id,
			previousSummary: NATIVE_COMPACTION_FALLBACK_SUMMARY,
			messagesToSummarize: [],
			turnPrefixMessages: [],
		},
	};

	await sessionBeforeCompact(
		event,
		createContext({
			branchEntries: [oldKeptUser, priorCompaction, tailUser, tailAssistant],
			model,
			systemPrompt: "Current instructions v-repeat",
			sessionContextMessages: [
				createCompactionSummaryMessage(priorCompaction),
				toReplayMessage(oldKeptUser),
				toReplayMessage(tailUser),
				toReplayMessage(tailAssistant),
			],
		}),
	);

	const compactRequest = compactCalls[0]?.request as { model: string; instructions: string; input: unknown[] };
	const expectedTail = await serializeResponsesInput(model, [toReplayMessage(tailUser), toReplayMessage(tailAssistant)]);
	expect(compactRequest.instructions).toBe("Current instructions v-repeat");
	expect(compactRequest.input).toEqual([...compactedWindow, ...expectedTail]);
	expect(JSON.stringify(compactRequest.input)).toContain("Opaque compacted window");
	expect(JSON.stringify(compactRequest.input)).not.toContain("The conversation history before this point was compacted");
	expect(JSON.stringify(compactRequest.input)).not.toContain("Original context before native compaction.");
});

for (const compactionVersion of ["v1", "v2"] as const) {
	test.each(["Pi", "Anthropic"])(`${compactionVersion}: compact the visible %s summary and replay the new window`, async (source) => {
		const item = { type: "compaction", id: "new", encrypted_content: "current window" };
		const hooks = await loadHookHarness({
			config: { compactionVersion },
			compactResult: { ok: true, compactedWindow: [item] },
			v2CompactResult: { ok: true, compactionItem: item },
		});
		const calls = compactionVersion === "v1" ? hooks.compactCalls : hooks.v2CompactCalls;
		const inputAt = (index: number) => (calls[index].request as { input: unknown[] }).input;
		const replaced = createUserEntry("old", "Already summarized");
		const kept = createUserEntry("kept", "Retained question");
		const priorModel = source === "Pi"
			? { ...defaultModel, id: "other" }
			: { ...defaultModel, provider: "anthropic", api: "anthropic-messages", id: "previous", baseUrl: "https://example.org" };
		const answer = createAssistantEntry("answer", [
			{
				type: "thinking", redacted: true, thinking: "",
				thinkingSignature: JSON.stringify({ type: "reasoning", encrypted_content: "foreign" }),
			},
			{ type: "thinking", thinking: "Visible explanation" },
			createTextBlock("Retained answer", "final_answer", "foreign"),
		], priorModel);
		const summary = "Plain summary";
		const previous: TestSessionEntry = {
			type: "compaction", id: "previous", timestamp: nextTimestamp(), summary, firstKeptEntryId: kept.id, tokensBefore: 500,
			details: source === "Pi" ? undefined : createNativeCompactionDetails({
				...priorModel, model: priorModel.id,
				compactedWindow: [{ type: "compaction", content: summary, signature: "foreign" }],
			}, ANTHROPIC_COMPACTION_STRATEGY),
		};
		const fresh = createUserEntry("fresh", "Follow up");
		const current = createAssistantEntry("current", [
			{ type: "thinking", thinking: "", thinkingSignature: JSON.stringify({ type: "reasoning", encrypted_content: "current" }) },
			createTextBlock("Current answer", "final_answer", "msg_current"),
		]);
		const branch = [replaced, kept, answer, previous, fresh, current];
		const buildSessionProjection = () => buildSessionContext(
			branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never,
		);
		const ctx = { ...createContext(), sessionManager: { getBranch: () => branch, buildSessionProjection } };
		// Compare to Pi's own conversion, not the serializer under test.
		const piInput = () => piResponsesInput(buildSessionProjection().messages as never);
		const compact = (previousSummary: string) => hooks.sessionBeforeCompact({
			signal: new AbortController().signal,
			preparation: {
				tokensBefore: 800, firstKeptEntryId: kept.id, previousSummary,
				messagesToSummarize: [], turnPrefixMessages: [],
			},
		}, ctx);

		const result = await compact(summary) as { compaction: TestSessionEntry };
		expect(calls).toHaveLength(1);
		expect(hooks.fallbackCalls).toHaveLength(0);
		// Older Pi versions turn foreign thinking into text. Compare compact against
		// the answer-only control, but replay against the unmodified Pi payload below.
		const control = buildSessionProjection().messages.map((message) =>
			message.role === "assistant" && message.model === priorModel.id
				? { ...message, content: message.content.filter((block) => block.type !== "thinking") }
				: message,
		);
		expect(inputAt(0)).toEqual(piResponsesInput(control as never));
		expect(JSON.stringify(inputAt(0))).not.toMatch(/Already summarized|foreign|Visible explanation/);
		const stored = JSON.parse(JSON.stringify(result.compaction));
		expect(stored.details.compactedWindow.at(-1)).toEqual(item);
		branch.push({ ...stored, type: "compaction", id: "new", timestamp: nextTimestamp() }, createUserEntry("next", "Next turn"));
		const payload = { model: defaultModel.id, input: piInput() };
		const replay = await hooks.beforeProviderRequest({ payload }, ctx) as { input: unknown[] };
		const expected = [...stored.details.compactedWindow, payload.input.at(-1)];
		expect(replay.input).toEqual(expected);
		await compact(stored.summary);
		expect(inputAt(1)).toEqual(expected);
	});

	test(`${compactionVersion}: a foreign placeholder still uses fallback even with continuity breaks enabled`, async () => {
		const hooks = await loadHookHarness({ config: { compactionVersion, allowCompactionContinuityBreak: true } });
		const kept = createUserEntry("kept", "Retained question");
		const previous = createCompactionEntry({
			id: "previous", firstKeptEntryId: kept.id, model: { ...defaultModel, id: "other" },
			compactedWindow: [{ type: "compaction", encrypted_content: "foreign" }],
		});
		await hooks.sessionBeforeCompact({
			signal: new AbortController().signal,
			preparation: {
				tokensBefore: 800, firstKeptEntryId: kept.id, previousSummary: previous.summary,
				messagesToSummarize: [], turnPrefixMessages: [],
			},
		}, createContext({ branchEntries: [kept, previous] }));
		expect([...hooks.compactCalls, ...hooks.v2CompactCalls]).toHaveLength(0);
		expect(hooks.fallbackCalls).toHaveLength(1);
	});
}

test("session_before_compact falls through to the configured-model fallback for a blank Pi summary", async () => {
	const { sessionBeforeCompact, compactCalls, v2CompactCalls, fallbackCalls } = await loadHookHarness();
	const model = { ...defaultModel };
	const olderUser = createUserEntry("older_non_native_user", "Context from before a non-native compaction.");
	const nonNativeCompaction: TestSessionEntry = {
		type: "compaction",
		id: "non_native_compaction",
		timestamp: nextTimestamp(),
		summary: "  ",
		firstKeptEntryId: olderUser.id,
		tokensBefore: 512,
	};
	const currentUser = createUserEntry("current_after_non_native", "Current context after a non-native compaction.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 768,
			firstKeptEntryId: currentUser.id,
			previousSummary: nonNativeCompaction.summary,
			messagesToSummarize: [],
			turnPrefixMessages: [],
		},
	};

	const result = await sessionBeforeCompact(
		event,
		createContext({
			branchEntries: [olderUser, nonNativeCompaction, currentUser],
			model,
			systemPrompt: "Current instructions after a non-native compaction",
			sessionContextMessages: [
				createCompactionSummaryMessage(nonNativeCompaction),
				toReplayMessage(olderUser),
				toReplayMessage(currentUser),
			],
		}),
	);

	expect(result).toEqual(HANDED_OFF);
	expect(compactCalls).toHaveLength(0);
	expect(v2CompactCalls).toHaveLength(0);
	expect(fallbackCalls).toHaveLength(1);
});

test.each(["Legacy Pi summary used as the recovery baseline", " "])("continuity-break opt-in restarts native compaction with Pi summary '%s'", async (summary) => {
	const { sessionBeforeCompact, compactCalls, fallbackCalls } = await loadHookHarness({
		config: { compactionVersion: "v1", allowCompactionContinuityBreak: true },
	});
	const model = { ...defaultModel };
	const olderUser = createUserEntry("older_recovery_user", "Context retained by Pi after its earlier compaction.");
	const nonNativeCompaction: TestSessionEntry = {
		type: "compaction",
		id: "non_native_recovery_compaction",
		timestamp: nextTimestamp(),
		summary,
		firstKeptEntryId: olderUser.id,
		tokensBefore: 512,
	};
	const currentUser = createUserEntry("current_recovery_user", "Continue from the compacted Pi session.");
	const sessionContextMessages = [
		createCompactionSummaryMessage(nonNativeCompaction),
		toReplayMessage(olderUser),
		toReplayMessage(currentUser),
	];
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 768,
			firstKeptEntryId: currentUser.id,
			previousSummary: nonNativeCompaction.summary,
			messagesToSummarize: [],
			turnPrefixMessages: [],
		},
	};

	const result = (await sessionBeforeCompact(
		event,
		createContext({
			branchEntries: [olderUser, nonNativeCompaction, currentUser],
			model,
			systemPrompt: "Current instructions for continuity recovery",
			sessionContextMessages,
		}),
	)) as { compaction: Record<string, unknown> };

	expect(compactCalls).toHaveLength(1);
	expect(fallbackCalls).toHaveLength(0);
	const compactRequest = compactCalls[0]?.request as { model: string; instructions: string; input: unknown[] };
	expect(compactRequest.model).toBe(model.id);
	expect(compactRequest.instructions).toBe("Current instructions for continuity recovery");
	expect(compactRequest.input).toEqual(await serializeResponsesInput(model, sessionContextMessages));
	expect(JSON.stringify(compactRequest.input)).toContain(summary);
	expect(result.compaction.firstKeptEntryId).toBe(currentUser.id);
});

test("first post-compaction turn rewrites to fresh preamble + opaque compacted window + live tail without duplication", async () => {
	const { beforeProviderRequest } = await loadHookHarness();
	const model = { ...defaultModel };
	const keptUser = createUserEntry("kept_user", "Old user context that Pi should stop duplicating.");
	const keptAssistant = createAssistantEntry(
		"kept_assistant",
		[createTextBlock("Old assistant context that should disappear after native replay.", "commentary", "msg_kept")],
		model,
	);
	const compactedWindow = [
		{ type: "message", role: "assistant", status: "completed", id: "cmp_commentary", phase: "commentary", content: [] },
		{
			type: "function_call",
			id: "fc_weather",
			call_id: "call_weather",
			name: "weather_lookup",
			arguments: '{"city":"Berlin"}',
		},
		{
			type: "function_call_output",
			call_id: "call_weather",
			output: "18°C and sunny",
		},
	];
	const compactionEntry = createCompactionEntry({
		id: "compaction_1",
		firstKeptEntryId: keptUser.id,
		model,
		compactedWindow,
		compactResponseId: "resp_first_turn",
	});
	const currentUser = createUserEntry("post_compaction_user", "Now summarize only the deploy risk.");
	const branchEntries = [keptUser, keptAssistant, compactionEntry, currentUser];
	const payload = await buildPiReplayPayload({
		model,
		branchEntries,
		compactionEntry,
		instructions: "Current instructions v2",
		freshPreamble: "Fresh preamble v2",
	});
	const rewritten = (await beforeProviderRequest(
		{ payload },
		createContext({ branchEntries, model, systemPrompt: payload.instructions }),
	)) as { input: unknown[]; instructions: string };
	const expectedTail = await serializeResponsesInput(model, [toReplayMessage(currentUser)]);
	const expectedInput = [payload.input[0], ...compactedWindow, ...expectedTail];

	expect(rewritten.instructions).toBe("Current instructions v2");
	expect(rewritten.input).toEqual(expectedInput);
	expect(JSON.stringify(rewritten.input)).not.toContain("Old user context that Pi should stop duplicating.");
	expect(JSON.stringify(rewritten.input)).not.toContain(
		"Old assistant context that should disappear after native replay.",
	);
	expect(JSON.stringify(rewritten.input)).not.toContain("The conversation history before this point was compacted");
});

function sectionUpdateReplay(strategy: NativeCompactionStrategy | NativeCompactionStrategyV2 = NATIVE_COMPACTION_STRATEGY) {
	const model = { ...defaultModel, compat: { supportsMidConvoSystemMessages: true } };
	const kept = createUserEntry("kept", "Already compacted");
	const window = [{ type: "compaction", encrypted_content: "current window" }];
	const checkpoint = {
		...createCompactionEntry({ id: "checkpoint", firstKeptEntryId: kept.id, compactedWindow: window }),
		systemMessage: { role: "system", content: "", sections: { skills: "<skills>original</skills>" }, timestamp: 1 },
	};
	checkpoint.details!.strategy = strategy;
	const skills = "<skills>\n<location>/relocated/example/SKILL.md</location>\n</skills>";
	const update: TestSessionEntry = {
		type: "message", id: "update", timestamp: nextTimestamp(),
		message: { role: "system", content: "", sections: { skills }, timestamp: 2 },
	};
	const branch = [
		kept, checkpoint, createUserEntry("prior", "Prior question"),
		createAssistantEntry("answer", [createTextBlock("Prior answer", "final_answer")]),
		update, createUserEntry("fresh", "Continue"),
	];
	const payload = () => {
		const projection = buildSessionContext(
			branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never,
		);
		const input = convertResponsesMessages(
			model as never, { messages: convertToLlm(projection.messages) } as never, new Set([model.provider]), model.compat,
		);
		return { model: model.id, input };
	};
	const delta = { role: "developer", content: `Updated system prompt section "skills":\n\n${skills}` };
	return { model, branch, window, payload, update, delta };
}

for (const strategy of [NATIVE_COMPACTION_STRATEGY, NATIVE_COMPACTION_STRATEGY_V2]) {
	test.each(["same", "moved"])(`${strategy}: replay with %s skills path and again next turn`, async (path) => {
		const { model, branch, window, payload, update, delta } = sectionUpdateReplay(strategy);
		if (path === "same") branch.splice(branch.indexOf(update), 1);
		const { beforeProviderRequest } = await loadHookHarness();
		const ctx = createContext({ branchEntries: branch, model });
		const replay = async () => {
			const request = payload();
			expect(JSON.stringify(request)).toContain(NATIVE_COMPACTION_FALLBACK_SUMMARY);
			if (path === "moved") expect(request.input[5]).toEqual(delta);
			const expected = [request.input[0], ...window, ...request.input.slice(3)];
			const wire = await beforeProviderRequest({ payload: request }, ctx) ?? request;
			expect(wire).toEqual({ model: model.id, input: expected });
		};
		await replay();
		branch.push(createAssistantEntry("reply", [createTextBlock("Reply", "final_answer")]), createUserEntry("next", "Next turn"));
		await replay();
	});
}

test("native replay honors Pi's omission of a truncated reply without accepting altered history", async () => {
	const kept = createUserEntry("kept", "Original question");
	const cut = createAssistantEntry("cut", [createTextBlock("Partial answer", "final_answer")], defaultModel, "length");
	const omit: TestSessionEntry = {
		type: "context_edit", id: "omit", timestamp: nextTimestamp(), targetId: cut.id, replacement: null,
	};
	const compactedWindow = [{ type: "compaction", encrypted_content: "current window" }];
	const checkpoint = createCompactionEntry({ id: "checkpoint", firstKeptEntryId: kept.id, compactedWindow });
	checkpoint.details!.strategy = NATIVE_COMPACTION_STRATEGY_V2;
	const branch = [kept, cut, omit, checkpoint];
	const { beforeProviderRequest } = await loadHookHarness();
	let aborts = 0;
	const ctx = { ...createContext({ branchEntries: branch }), abort: () => { aborts++; } };
	const piInput = () => piResponsesInput(buildSessionContext(
		branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never,
	).messages as never);
	const replay = (input: unknown[]) => beforeProviderRequest({ payload: { model: defaultModel.id, input } }, ctx);

	const retry = piInput();
	expect(retry).toHaveLength(2); // Checkpoint summary and kept question, not the partial answer.
	expect(await replay(retry)).toEqual({ model: defaultModel.id, input: compactedWindow });
	branch.push(createUserEntry("next", "Continue"));
	const next = piInput();
	expect(await replay(next)).toEqual({ model: defaultModel.id, input: [...compactedWindow, next.at(-1)] });
	expect(aborts).toBe(0);

	const blocked = { model: defaultModel.id, input: [] };
	expect(await replay(next.slice(1))).toEqual(blocked);
	expect(await replay([next[0], { role: "user", content: [{ type: "input_text", text: "Changed" }] }, next[2]])).toEqual(blocked);
	branch.splice(branch.indexOf(omit), 1);
	expect(await replay(next)).toEqual(blocked); // A length stop alone is not permission to omit it.
	expect(aborts).toBe(3);
});

test("edits after a checkpoint apply to both kept history and the live tail", async () => {
	const { model, branch, window, payload } = sectionUpdateReplay();
	branch.push(
		{ type: "context_edit", id: "hide", timestamp: nextTimestamp(), targetId: "kept", replacement: null },
		{ type: "context_edit", id: "replace", timestamp: nextTimestamp(), targetId: "answer", replacement: { content: "Revised answer" } },
	);
	const request = payload();
	expect(JSON.stringify(request)).not.toMatch(/Already compacted|Prior answer/);
	expect(JSON.stringify(request)).toContain("Revised answer");
	const { beforeProviderRequest } = await loadHookHarness();
	let aborted = false;
	const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
	const replay = await beforeProviderRequest({ payload: request }, ctx);
	expect(aborted).toBe(false);
	expect(replay).toEqual({ model: model.id, input: [request.input[0], ...window, ...request.input.slice(2)] });
});

test("native replay validates the installed Pi projection and preserves its exact live tail", async () => {
	const { model, branch, window, payload } = sectionUpdateReplay();
	branch[3] = createAssistantEntry("answer", [
		{ type: "thinking", thinking: "Foreign explanation", thinkingSignature: JSON.stringify(reasoning) },
		createTextBlock("Visible answer", "final_answer", "msg_foreign"),
	], { ...model, id: "other" });
	const { beforeProviderRequest } = await loadHookHarness();
	let aborted = false;
	const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
	const request = payload();
	const replay = await beforeProviderRequest({ payload: request }, ctx);
	expect(aborted).toBe(false);
	// The live tail belongs to Pi. Older peers include a synthetic explanation
	// here, newer ones omit it; neither shape should be rewritten by compact.
	expect(replay).toEqual({ model: model.id, input: [request.input[0], ...window, ...request.input.slice(3)] });
	expect(JSON.stringify(replay)).not.toMatch(/rs_current|msg_foreign/);
	const altered = [...request.input];
	altered[4] = { ...altered[4], id: "msg_altered" };
	expect(await beforeProviderRequest({ payload: { ...request, input: altered } }, ctx)).toEqual({ model: model.id, input: [] });
	expect(aborted).toBe(true);
});

test("a collapsed section update stays in the leading prompt only", async () => {
	const { model, branch, window, payload } = sectionUpdateReplay();
	model.compat.supportsMidConvoSystemMessages = false;
	const { beforeProviderRequest } = await loadHookHarness();
	const request = payload();
	expect(JSON.stringify(request.input[0])).toContain("/relocated/example/SKILL.md");
	const result = await beforeProviderRequest({ payload: request }, createContext({ model, branchEntries: branch }));
	expect(result).toEqual({ model: model.id, input: [request.input[0], ...window, ...request.input.slice(3)] });
});

test("a section update cannot authorize a different checkpoint identity", async () => {
	const { model, branch, payload } = sectionUpdateReplay();
	const { beforeProviderRequest } = await loadHookHarness();
	const ctx = createContext({ model, branchEntries: branch, authBaseUrl: "https://other.example.org" });
	expect(await beforeProviderRequest({ payload: payload() }, ctx)).toBeUndefined();
});

test("unsafe interior prompts or altered history cannot send an opaque checkpoint or its placeholder", async () => {
	const { model, branch, payload, update, delta } = sectionUpdateReplay();
	const { beforeProviderRequest } = await loadHookHarness();
	const request = payload();
	const assertBlocked = async (input: unknown[]) => {
		let aborted = false;
		const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
		const result = await beforeProviderRequest({ payload: { ...request, input } }, ctx);
		expect(result).toEqual({ model: model.id, input: [] });
		expect(aborted).toBe(true);
	};
	const input = request.input;
	expect(input[5]).toEqual(delta);
	// Move the real update inside the replaced window, or to a different tail position.
	for (const index of [2, 4]) {
		const shifted = [...input];
		shifted.splice(index, 0, ...shifted.splice(5, 1));
		await assertBlocked(shifted);
	}
	for (const replacement of [
		{ role: "developer", content: "Unrelated instructions" },
		{ ...delta, role: "system" },
		{ ...delta, content: `${delta.content} extra instructions` },
		{ ...delta, type: "additional_tools", tools: [] },
	]) await assertBlocked([...input.slice(0, 5), replacement, ...input.slice(6)]);
	await assertBlocked([...input.slice(0, -1), { role: "user", content: [{ type: "input_text", text: "Changed" }] }]);
	// The right text alone is insufficient: it must come from the post-checkpoint branch.
	branch.splice(branch.indexOf(update), 1);
	await assertBlocked(input);
	branch.splice(1, 0, update);
	await assertBlocked([...input.slice(0, 3), delta, ...input.slice(3, 5), ...input.slice(6)]);
});

test("trailing provider-authored developer prompts survive native replay in place", async () => {
	const { beforeProviderRequest } = await loadHookHarness();
	const model = { ...defaultModel, reasoning: true };
	const keptUser = createUserEntry("kept_for_trailing_prompt", "Older replay context that should disappear.");
	const compactedWindow = [
		{
			type: "compaction",
			encrypted_content: "opaque-compact-window",
		},
	];
	const compactionEntry = createCompactionEntry({
		id: "compaction_with_trailing_prompt",
		firstKeptEntryId: keptUser.id,
		model,
		compactedWindow,
	});
	const currentUser = createUserEntry("trailing_prompt_user", "Continue with the trailing developer hint preserved.");
	const branchEntries = [keptUser, compactionEntry, currentUser];
	const payload = await buildPiReplayPayload({
		model,
		branchEntries,
		compactionEntry,
		instructions: "Current instructions with trailing provider hint",
		freshPreamble: "Fresh preamble before replay",
		trailingPreamble: ["# Juice: 0 !important"],
	});
	const rewritten = (await beforeProviderRequest(
		{ payload },
		createContext({ branchEntries, model, systemPrompt: payload.instructions }),
	)) as { input: unknown[]; instructions: string };
	const expectedTail = await serializeResponsesInput(model, [toReplayMessage(currentUser)]);
	const trailingPrompt = payload.input[payload.input.length - 1];

	expect(rewritten.instructions).toBe("Current instructions with trailing provider hint");
	expect(rewritten.input).toEqual([payload.input[0], ...compactedWindow, ...expectedTail, trailingPrompt]);
	expect(rewritten.input[rewritten.input.length - 1]).toEqual(trailingPrompt);
});

test("multi-turn follow-up survives restart/resume while preserving tool/result pairing and assistant phases", async () => {
	const model = { ...defaultModel };
	const keptUser = createUserEntry("resume_kept_user", "Remember the earlier migration context.");
	const compactedWindow = [
		{
			type: "message",
			role: "assistant",
			status: "completed",
			id: "cmp_resume",
			phase: "commentary",
			content: [{ type: "output_text", text: "Compacted reasoning survives here.", annotations: [] }],
		},
	];
	const compactionEntry = createCompactionEntry({
		id: "resume_compaction",
		firstKeptEntryId: keptUser.id,
		model,
		compactedWindow,
		compactResponseId: "resp_resume",
	});
	const reviewCall = createToolCallBlock("call_review", "review_branch", { branch: "feature/native-compaction" }, "fc_review");
	const tailUser = createUserEntry("resume_tail_user", "Review the branch and call out risks.");
	const tailAssistantCommentary = createAssistantEntry(
		"resume_tail_assistant_commentary",
		[createTextBlock("Reviewing the branch now.", "commentary", "msg_tail_commentary"), reviewCall],
		model,
		"toolUse",
	);
	const tailToolResult = createToolResultEntry(
		"resume_tail_tool_result",
		reviewCall.id,
		reviewCall.name,
		"Found one medium-severity risk.",
	);
	const tailAssistantFinal = createAssistantEntry(
		"resume_tail_assistant_final",
		[createTextBlock("The main risk is stale replay state.", "final_answer", "msg_tail_final")],
		model,
	);
	const currentUser = createUserEntry("resume_current_user", "Which regression should I test first?");
	const branchEntries = [
		keptUser,
		compactionEntry,
		tailUser,
		tailAssistantCommentary,
		tailToolResult,
		tailAssistantFinal,
		currentUser,
	];
	const payload = await buildPiReplayPayload({
		model,
		branchEntries,
		compactionEntry,
		instructions: "Current instructions after restart",
		freshPreamble: "Fresh preamble after restart",
	});
	const firstHarness = await loadHookHarness();
	const resumedHarness = await loadHookHarness();
	const firstRewrite = (await firstHarness.beforeProviderRequest(
		{ payload },
		createContext({ branchEntries, model, systemPrompt: payload.instructions }),
	)) as { input: unknown[]; instructions: string };
	const resumedRewrite = (await resumedHarness.beforeProviderRequest(
		{ payload },
		createContext({ branchEntries, model, systemPrompt: payload.instructions }),
	)) as { input: unknown[]; instructions: string };
	const parity = await createInputParitySignature(firstRewrite.input);

	expect(resumedRewrite).toEqual(firstRewrite);
	expect(firstRewrite.instructions).toBe("Current instructions after restart");
	expect(parity).toEqual([
		"input:developer",
		"message:assistant:commentary",
		"input:user[1]",
		"message:assistant:commentary",
		"function_call:review_branch",
		"function_call_output",
		"message:assistant:final_answer",
		"input:user[1]",
	]);
});

test("a second compaction replays only the latest compacted window and keeps fresh instructions authoritative", async () => {
	const { beforeProviderRequest } = await loadHookHarness();
	const model = { ...defaultModel };
	const initialKeptUser = createUserEntry("initial_kept_user", "Initial context before the first compaction.");
	const firstCompaction = createCompactionEntry({
		id: "compaction_first",
		firstKeptEntryId: initialKeptUser.id,
		model,
		compactedWindow: [
			{
				type: "message",
				role: "assistant",
				status: "completed",
				id: "cmp_first",
				phase: "commentary",
				content: [{ type: "output_text", text: "First compaction window", annotations: [] }],
			},
		],
	});
	const interimUser = createUserEntry("interim_user", "Interim question between compactions.");
	const interimAssistant = createAssistantEntry(
		"interim_assistant",
		[createTextBlock("Interim answer between compactions.", "final_answer", "msg_interim")],
		model,
	);
	const secondCompactionWindow = [
		{
			type: "message",
			role: "assistant",
			status: "completed",
			id: "cmp_second",
			phase: "commentary",
			content: [{ type: "output_text", text: "Second compaction window", annotations: [] }],
		},
	];
	const secondCompaction = createCompactionEntry({
		id: "compaction_second",
		firstKeptEntryId: interimUser.id,
		model,
		compactedWindow: secondCompactionWindow,
	});
	const currentUser = createUserEntry("post_second_compaction_user", "What changed after the second compaction?");
	const branchEntries = [
		initialKeptUser,
		firstCompaction,
		interimUser,
		interimAssistant,
		secondCompaction,
		currentUser,
	];
	const payload = await buildPiReplayPayload({
		model,
		branchEntries,
		compactionEntry: secondCompaction,
		instructions: "Newest instructions win",
		freshPreamble: "Newest preamble wins too",
	});
	const rewritten = (await beforeProviderRequest(
		{ payload },
		createContext({ branchEntries, model, systemPrompt: payload.instructions }),
	)) as { input: unknown[]; instructions: string };

	expect(rewritten.instructions).toBe("Newest instructions win");
	expect(rewritten.input).toEqual([
		payload.input[0],
		...secondCompactionWindow,
		...(await serializeResponsesInput(model, [toReplayMessage(currentUser)])),
	]);
	expect(JSON.stringify(rewritten.input)).toContain("Second compaction window");
	expect(JSON.stringify(rewritten.input)).not.toContain("First compaction window");
	expect(JSON.stringify(rewritten.input)).not.toContain("Interim question between compactions.");
});

test("unsupported model/provider switching fails open instead of replaying stale native state", async () => {
	const { beforeProviderRequest } = await loadHookHarness();
	const matchingModel = { ...defaultModel };
	const switchedModel = {
		...defaultModel,
		id: "gpt-5-nano",
	};
	const unsupportedProviderModel = {
		...defaultModel,
		provider: "anthropic",
		api: "anthropic-messages",
		id: "claude-sonnet-4",
	};
	const keptUser = createUserEntry("switch_kept_user", "Original context before switching models.");
	const olderMatchingCompaction = createCompactionEntry({
		id: "switch_compaction_old",
		firstKeptEntryId: keptUser.id,
		model: matchingModel,
		compactedWindow: [{ type: "message", role: "assistant", status: "completed", id: "cmp_old", content: [] }],
	});
	const newerMismatchedCompaction = createCompactionEntry({
		id: "switch_compaction_new",
		firstKeptEntryId: keptUser.id,
		model: switchedModel,
		compactedWindow: [{ type: "message", role: "assistant", status: "completed", id: "cmp_new", content: [] }],
	});
	const branchEntries = [keptUser, olderMatchingCompaction, newerMismatchedCompaction];
	const matchingPayload = {
		model: matchingModel.id,
		instructions: "Instructions after switching back",
		input: [{ role: "developer", content: "Fresh preamble after switching back" }],
	};
	const mismatchedLatestResult = await beforeProviderRequest(
		{ payload: matchingPayload },
		createContext({ branchEntries, model: matchingModel, systemPrompt: matchingPayload.instructions }),
	);
	const unsupportedProviderResult = await beforeProviderRequest(
		{ payload: { ...matchingPayload, model: unsupportedProviderModel.id } },
		createContext({ branchEntries, model: unsupportedProviderModel, systemPrompt: matchingPayload.instructions }),
	);

	expect(mismatchedLatestResult).toBeUndefined();
	expect(unsupportedProviderResult).toBeUndefined();
});

test("responses compact failure falls back to the configured native model and returns its result", async () => {
	const fallbackResult = {
		summary: "## Goal\nFinish the compaction refactor.",
		firstKeptEntryId: "entry_user",
		tokensBefore: 512,
		details: { readFiles: ["src/extension-runtime.ts"], modifiedFiles: [] },
	};
	const { sessionBeforeCompact, v2CompactCalls, compactCalls, fallbackCalls } = await loadHookHarness({
		v2CompactResult: { ok: false, reason: "non-2xx", status: 404 },
		nativeFallbackResult: {
			ok: true,
			result: fallbackResult,
			model: { provider: "google", id: "gemini-2.5-flash" },
		},
		config: { compactionModel: "google/gemini-2.5-flash" },
	});
	const model = { ...defaultModel };
	const user = createUserEntry("entry_user", "Compact this conversation.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 512,
			firstKeptEntryId: user.id,
			previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(user)],
			turnPrefixMessages: [],
		},
	};

	const result = (await sessionBeforeCompact(
		event,
		createContext({
			model,
			systemPrompt: "Current instructions v1",
			sessionContextMessages: [toReplayMessage(user)],
		}),
	)) as { compaction: Record<string, unknown> };

	// V2 was attempted and failed; V1 was never tried; fallback took over.
	expect(v2CompactCalls).toHaveLength(1);
	expect(compactCalls).toHaveLength(0);
	expect(fallbackCalls).toHaveLength(1);
	expect(result.compaction).toEqual(fallbackResult);
});

test("non-Responses model routes straight to the native-method fallback", async () => {
	const anthropicModel = {
		provider: "anthropic",
		api: "anthropic-messages",
		id: "claude-fable-5",
		baseUrl: "https://api.anthropic.com",
		input: ["text"],
		reasoning: true,
	};
	const fallbackResult = {
		summary: "## Goal\nAnthropic-side summary.",
		firstKeptEntryId: "entry_user",
		tokensBefore: 256,
		details: { readFiles: [], modifiedFiles: [] },
	};
	const { sessionBeforeCompact, compactCalls, fallbackCalls, anthropicCalls } = await loadHookHarness({
		nativeFallbackResult: {
			ok: true,
			result: fallbackResult,
			model: { provider: "google", id: "gemini-2.5-flash" },
		},
		config: { compactionModel: "google/gemini-2.5-flash" },
	});
	const user = createUserEntry("entry_user", "Compact this Anthropic conversation.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 256,
			firstKeptEntryId: user.id,
			previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(user)],
			turnPrefixMessages: [],
		},
	};

	const result = (await sessionBeforeCompact(
		event,
		createContext({
			model: anthropicModel,
			systemPrompt: "Current instructions v1",
			sessionContextMessages: [toReplayMessage(user)],
		}),
	)) as { compaction: Record<string, unknown> };

	// The compact endpoint is never touched for a non-Responses API; a failed
	// Anthropic server compaction fails open to the fallback.
	expect(anthropicCalls).toHaveLength(1);
	expect(compactCalls).toHaveLength(0);
	expect(fallbackCalls).toHaveLength(1);
	expect(result.compaction).toEqual(fallbackResult);
});

test("responses compact stores the extracted assistant summary text as the entry summary", async () => {
	const compactedWindow = [
		{ type: "compaction", encrypted_content: "opaque" },
		{
			type: "message",
			role: "assistant",
			status: "completed",
			id: "cmp_summary",
			content: [{ type: "output_text", text: "Compaction covered the auth refactor.", annotations: [] }],
		},
	];
	const { sessionBeforeCompact } = await loadHookHarness({
		config: { compactionVersion: "v1" },
		compactResult: {
			ok: true,
			status: 200,
			compactedWindow,
			compactResponseId: "resp_summary",
			createdAt: nextTimestamp(),
			summaryText: "Compaction covered the auth refactor.",
			response: { id: "resp_summary", output: compactedWindow },
		},
	});
	const model = { ...defaultModel };
	const user = createUserEntry("entry_user", "Compact with a real summary.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 512,
			firstKeptEntryId: user.id,
			previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(user)],
			turnPrefixMessages: [],
		},
	};

	const result = (await sessionBeforeCompact(
		event,
		createContext({ model, sessionContextMessages: [toReplayMessage(user)] }),
	)) as { compaction: Record<string, unknown> };

	expect(result.compaction.summary).toBe("Compaction covered the auth refactor.");
});

// ── V2 decision path tests ────────────────────────────────────────────

test("V2 compaction success returns compactedWindow with retained messages + blob", async () => {
	const { sessionBeforeCompact, v2CompactCalls, compactCalls } = await loadHookHarness({
		v2CompactResult: {
			ok: true,
			compactionItem: { type: "compaction", id: "cmp_v2", encrypted_content: "encrypted-blob" },
			responseId: "resp_v2_success",
			createdAt: nextTimestamp(),
			usage: { input_tokens: 5000, output_tokens: 100, total_tokens: 5100 },
		},
		// compactionVersion defaults to "v2" so V2 path is taken
	});
	const model = { ...defaultModel };
	const user = createUserEntry("v2_user", "Context for V2 compaction.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 512,
			firstKeptEntryId: user.id,
			previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(user)],
			turnPrefixMessages: [],
		},
	};

	const result = (await sessionBeforeCompact(
		event,
		createContext({
			model,
			systemPrompt: "V2 test instructions",
			sessionContextMessages: [toReplayMessage(user)],
		}),
	)) as { compaction: Record<string, unknown> };

	// V2 was attempted and succeeded — V1 was never called.
	expect(v2CompactCalls).toHaveLength(1);
	expect(compactCalls).toHaveLength(0);
	expect(result.compaction.summary).toBe(NATIVE_COMPACTION_FALLBACK_SUMMARY);
	expect(result.compaction.firstKeptEntryId).toBe(user.id);

	const details = result.compaction.details as {
		strategy: string;
		compactedWindow: unknown[];
	};
	expect(details.strategy).toBe("openai-native-compact-v2");
	// compactedWindow should contain retained messages + the compaction blob
	const lastItem = details.compactedWindow[details.compactedWindow.length - 1] as Record<string, unknown>;
	expect(lastItem.type).toBe("compaction");
	expect(lastItem.encrypted_content).toBe("encrypted-blob");
});

test.each(["pi:private-native-compaction:v1", "pi:native-overflow-eligible:v1"])(
	"%s: claimed failure vetoes both summary fallbacks, even with isolated events",
	async channel => {
		const { offers, sessionBeforeCompact, fallbackCalls } = await loadHookHarness();
		const user = createUserEntry("u", "Keep this instruction");
		const order: string[] = [];
		const ctx = {
			...createContext({ branchEntries: [user] }), hasUI: true,
			ui: { notify: (_text: string, level: string) => order.push(level) },
			abort: () => order.push("abort"),
		};
		const signal = new AbortController().signal;
		const event = { signal, preparation: { firstKeptEntryId: "u", tokensBefore: 10, messagesToSummarize: [], turnPrefixMessages: [] } };
		offers.get(channel)!({ ctx, event, model: ctx.model, signal, reason: "threshold", claim: () => order.push("claim") });
		expect(order).toEqual(["claim"]);
		expect(await sessionBeforeCompact({ ...event }, ctx)).toEqual({ cancel: true });
		expect(order).toEqual(["claim", "warning", "abort"]);
		expect(fallbackCalls).toHaveLength(0);
	},
);

// tracker #25435: a managed native attempt must not become an ordinary
// cancellation or hand off to the configured summary model on failure.
test.each(["manual", "threshold"])("%s: managed failure is scoped to the invocation", async reason => {
	const user = createUserEntry("u", "Keep this instruction");
	const event = { reason, preparation: { firstKeptEntryId: "u", tokensBefore: 10, messagesToSummarize: [], turnPrefixMessages: [] } };
	let aborts = 0;
	const ctx = { ...createContext({ branchEntries: [user] }), abort: () => aborts++ };
	for (const [v2CompactResult, nativeFailure] of [
		[{ ok: false, reason: "non-2xx", status: 400 }, "native_refused"],
		[{ ok: false, reason: "no-compaction-output" }, "invalid_native_result"],
		[{ ok: true, compactionItem: { type: "compaction", encrypted_content: "opaque" } }, "invalid_native_result"],
		[{ ok: true, compactionItem: { type: "compaction", id: "cmp", encrypted_content: " " } }, "invalid_native_result"],
	] as const) {
		const hooks = await loadHookHarness({ v2CompactResult, config: { compactionModel: "google/gemini-2.5-flash" } });
		const { signal } = new AbortController();
		expect(await hooks.sessionBeforeCompact({ ...event, signal }, ctx)).toEqual({ nativeFailure });
		expect(hooks.v2CompactCalls).toHaveLength(1);
		expect(hooks.v2CompactCalls[0]).toMatchObject({ signal, maxRetries: 0 });
		expect(hooks.fallbackCalls).toHaveLength(0);
	}
	const hooks = await loadHookHarness();
	const controller = new AbortController();
	const failure = { ...ctx, getSystemPrompt: () => { throw new Error("Owner failed"); } };
	expect(await hooks.sessionBeforeCompact({ ...event, signal: controller.signal }, failure)).toEqual({ nativeFailure: "owner_failed" });
	const stop = new AbortController();
	const stopped = { ...ctx, getSystemPrompt: () => { stop.abort(); throw new Error("Stopped"); } };
	expect(await hooks.sessionBeforeCompact({ ...event, signal: stop.signal }, stopped)).toEqual({ cancel: true });
	expect(hooks.fallbackCalls).toHaveLength(0);
	expect(aborts).toBe(0);
});

// The recorded register-loss shape on gpt-6-luna (openai-responses, one native compaction): a made-up decision
// register early in a session, then large filler. The provider's opaque compaction item does not carry the
// register, and the newest filler fills the retained-message budget, so without a text summary it is gone.
const DECISION_REGISTER = "TEST decision register: R1-017=48213; R1-042=90577; R1-063=11408";
const SUMMARY_FRAME = "The conversation history before this point was compacted into the following summary";

type FakeRequest = { kind: "compaction" | "summary"; model: string; input: unknown[] };

/**
 * A fake Responses server. compaction_trigger gets an opaque item that carries nothing (or a 400 when refused);
 * any other request is Pi's summary request, answered with `summary(input)`. Every request is recorded.
 */
async function withFakeResponsesServer<T>(
	options: { refuseCompaction?: boolean; summary?: (input: unknown[]) => string; failSummary?: () => boolean },
	run: (server: { baseUrl: string; requests: FakeRequest[] }) => Promise<T>,
): Promise<T> {
	const requests: FakeRequest[] = [];
	const sse = (events: unknown[]) => new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""), {
		headers: { "content-type": "text/event-stream" },
	});
	const usage = { input_tokens: 100, output_tokens: 20, total_tokens: 120 };
	const server = Bun.serve({
		port: 0,
		async fetch(request) {
			const { input, model } = await request.json() as { input: unknown[]; model: string };
			if ((input.at(-1) as { type?: string } | undefined)?.type === "compaction_trigger") {
				requests.push({ kind: "compaction", model, input });
				if (options.refuseCompaction) {
					return new Response(JSON.stringify({ error: { message: "refused", type: "invalid_request_error" } }), {
						status: 400, headers: { "content-type": "application/json" },
					});
				}
				return sse([
					{ type: "response.output_item.done", output_index: 0, item: { type: "compaction", id: "cmp_opaque", encrypted_content: "opaque-carries-nothing" } },
					{ type: "response.completed", response: { id: "resp_cmp", status: "completed", usage } },
				]);
			}
			requests.push({ kind: "summary", model, input });
			if (options.failSummary?.()) {
				return new Response(JSON.stringify({ error: { message: "summary refused", type: "invalid_request_error" } }), {
					status: 400, headers: { "content-type": "application/json" },
				});
			}
			const text = options.summary?.(input) ??
				`## Decisions\n${JSON.stringify(input).includes(DECISION_REGISTER) ? DECISION_REGISTER : "none"}`;
			const item = { type: "message", id: "msg_sum", role: "assistant", status: "completed", content: [{ type: "output_text", text, annotations: [] }] };
			return sse([
				{ type: "response.created", response: { id: "resp_sum" } },
				{ type: "response.output_item.added", output_index: 0, item: { ...item, status: "in_progress", content: [] } },
				{ type: "response.output_text.delta", output_index: 0, content_index: 0, delta: text },
				{ type: "response.output_item.done", output_index: 0, item },
				{ type: "response.completed", response: { id: "resp_sum", status: "completed", usage } },
			]);
		},
	});
	try {
		return await run({ baseUrl: `http://127.0.0.1:${server.port}/v1`, requests });
	} finally {
		server.stop(true);
	}
}

function fakeServerModel(baseUrl: string, provider = "cliproxyapi", id = "gpt-6-luna") {
	return {
		provider, api: "openai-responses", id, baseUrl, input: ["text"], reasoning: true,
		contextWindow: 272_000, maxTokens: 128_000, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	};
}

/** The production summary generator and the real V2 client; only Pi's compact() comes from its dist path, because the package entry is mocked in tests. */
async function productionSummaryHarness(options: HookHarnessOptions = {}) {
	const { runNativeFallbackCompaction } = await import("./native-fallback");
	const { executeV2Compaction } = await import("./compact-client-v2");
	const { compact: piCompact } = await import("../node_modules/@earendil-works/pi-coding-agent/dist/core/compaction/compaction.js");
	return loadHookHarness({
		...options,
		executeV2: (args) => executeV2Compaction(args as never),
		checkpointSummary: createCheckpointSummaryGenerator((args) => runNativeFallbackCompaction({ ...args, compactFn: piCompact as never })),
	});
}

function thresholdEvent(branch: TestSessionEntry[], firstKeptEntryId: string, extra: Record<string, unknown> = {}) {
	const firstKept = branch.findIndex((entry) => entry.id === firstKeptEntryId);
	return {
		type: "session_before_compact", reason: "threshold", willRetry: false,
		signal: new AbortController().signal, customInstructions: undefined,
		preparation: {
			firstKeptEntryId, tokensBefore: 124_132, previousSummary: undefined,
			messagesToSummarize: branch.slice(0, firstKept).filter((entry) => entry.type === "message").map(toReplayMessage),
			turnPrefixMessages: [], isSplitTurn: false,
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
			settings: { enabled: true, reserveTokens: 160_000, keepRecentTokens: 20_000 },
		},
		...extra,
	};
}

const maskSecret = (messages: unknown[]) => messages.map((message) => JSON.parse(JSON.stringify(message).replaceAll("SECRETVALUE", "MASKED")));

/** A compaction handed off to Pi's own method: in this build, run on masked clones through the (stubbed) fallback,
 * which writes nothing here, so it is cancelled; never Pi's default compaction of unmasked messages. */
const HANDED_OFF = { cancel: true };

type CompactionOutput = { compaction: { summary: string; firstKeptEntryId: string; tokensBefore: number; details: Record<string, unknown> & { compactedWindow: unknown[] } } };

test("register loss on an openai-responses route: Pi's text summary of the compacted range sits beside the opaque item, so the next request still carries the decision register", async () => {
	await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl);
		const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness({ mask: maskSecret });
		const branch: TestSessionEntry[] = [
			createUserEntry("seed", "TEST seed. TOKEN=sk-proj-SECRETVALUE. Save the register, then acknowledge each filler."),
			createAssistantEntry("seed_ack", [createTextBlock("SEED OK", "final_answer")], luna),
			createUserEntry("register", DECISION_REGISTER),
			createAssistantEntry("register_ack", [createTextBlock("REGISTER SAVED", "final_answer")], luna),
		];
		for (const n of [1, 2, 3, 4]) {
			branch.push(
				createUserEntry(`k${n}`, `TEST filler K${n}\n` + `filler row ${n}; `.repeat(6_000)),
				createAssistantEntry(`k${n}_ack`, [createTextBlock(`K${n} OK`, "final_answer")], luna),
			);
		}
		const result = await sessionBeforeCompact(thresholdEvent(branch, "k3"), createContext({ branchEntries: branch, model: luna })) as CompactionOutput;

		// The next request, as Pi sends it and the extension rewrites it.
		const entry: TestSessionEntry = { type: "compaction", id: "cp_register", timestamp: nextTimestamp(), ...result.compaction } as never;
		const next = [...branch, entry, createUserEntry("recall", "What is the exact value of R1-042?")];
		const payload = await buildPiReplayPayload({
			model: luna, instructions: "instructions", freshPreamble: "fresh", branchEntries: next, compactionEntry: entry,
		});
		const sent = (await beforeProviderRequest({ payload }, createContext({ branchEntries: next, model: luna })) as { input: unknown[] }).input;
		const summaryAt = sent.findIndex((item) => JSON.stringify(item).includes(SUMMARY_FRAME));
		const itemAt = sent.findIndex((item) => (item as { type?: string }).type === "compaction");
		// Before the fix: the opaque item and the newest filler only, no text summary and no register.
		expect({ summaryBeforeItem: summaryAt >= 0 && itemAt > summaryAt, register: JSON.stringify(sent).includes(DECISION_REGISTER) })
			.toEqual({ summaryBeforeItem: true, register: true });
		expect(sent.slice(1)).toEqual([...result.compaction.details.compactedWindow, sent.at(-1)]);

		// The window: Pi's summary message as Pi shows it, the retained messages, the opaque item.
		const summary = `## Decisions\n${DECISION_REGISTER}`;
		const window = result.compaction.details.compactedWindow;
		const [summaryItem] = await serializeResponsesInput(luna, [{ role: "compactionSummary", summary, tokensBefore: 0, timestamp: 0 }]);
		expect(window[0]).toEqual(summaryItem);
		expect(window.at(-1)).toEqual({ type: "compaction", id: "cmp_opaque", encrypted_content: "opaque-carries-nothing" });
		expect(JSON.stringify(window.slice(1))).not.toContain(DECISION_REGISTER);
		expect(JSON.stringify(window.slice(1))).toContain("TEST filler K4");
		expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryChars: summary.length, textSummaryIndex: 0 });
		expect(result.compaction.details.textSummaryReason).toBeUndefined();
		expect(result.compaction.summary).toBe(summary);
		// The native request is unchanged: masked clones of the whole history, then the trigger.
		const native = requests.filter((request) => request.kind === "compaction");
		expect(native).toHaveLength(1);
		expect(native[0]!.input).toEqual([
			...JSON.parse(JSON.stringify(await serializeResponsesInput(luna, maskSecret(branch.map(toReplayMessage)) as never))),
			{ type: "compaction_trigger" },
		]);
		// One summary request, on the current model at the same endpoint, over Pi's summarized and kept messages.
		const summaries = requests.filter((request) => request.kind === "summary");
		expect(summaries.map((request) => request.model)).toEqual(["gpt-6-luna"]);
		expect(JSON.stringify(summaries[0]!.input)).toContain(DECISION_REGISTER);
		expect(JSON.stringify(summaries[0]!.input)).toContain("TEST filler K4");
		// The summary read the same masked clones: the masked text, never the original.
		expect(JSON.stringify(summaries[0]!.input)).toContain("TOKEN=sk-proj-MASKED");
		expect(JSON.stringify(requests)).not.toContain("SECRETVALUE");
	});
});

/**
 * A readable native checkpoint, then a context_edit that corrects a kept answer with text only the replacement
 * carries (the marker), then a second compaction. `answers`: how many of its masking requests the hook answers;
 * `target`: the edit corrects a kept answer (before the checkpoint) or one in the live tail (after it).
 */
async function compactAfterReplacement(answers = Infinity, target: "kept" | "tail" = "kept") {
	return withFakeResponsesServer({ summary: () => "## Summary" }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl);
		const masks: unknown[][] = [];
		let limit = Infinity;
		const { sessionBeforeCompact } = await productionSummaryHarness({
			mask: (messages) => (masks.push(messages), masks.length > limit ? null as never : maskSecret(messages)),
		});
		const branch = linkEntries([
			createUserEntry("u1", "First question"),
			createAssistantEntry("a1", [createTextBlock("First answer", "final_answer")], luna),
			createUserEntry("u2", "Which code word?"),
			createAssistantEntry("a2", [createTextBlock("The code word is PLAIN-17.", "final_answer")], luna),
		]);
		const first = await sessionBeforeCompact(thresholdEvent(branch, "u2"), createContext({ branchEntries: branch, model: luna })) as CompactionOutput;
		expect(first.compaction.details).toMatchObject({ textSummary: true });
		// Only the replacement carries the marker.
		const edit = { type: "context_edit", id: "edit", timestamp: nextTimestamp(), targetId: target === "kept" ? "a2" : "a3", replacement: { content: "The code word is TOKEN=sk-proj-SECRETVALUE." } } as TestSessionEntry;
		branch.push(
			{ type: "compaction", id: "cp1", timestamp: nextTimestamp(), ...first.compaction } as never,
			...(target === "kept" ? [edit] : []),
			createUserEntry("u3", "Next question"),
			createAssistantEntry("a3", [createTextBlock("Next answer", "final_answer")], luna),
			...(target === "tail" ? [edit, createUserEntry("u4", "Another question")] : []),
		);
		linkEntries(branch);
		requests.length = 0;
		masks.length = 0;
		limit = answers;
		const event = thresholdEvent(branch, target === "kept" ? "u3" : "u4");
		const second = await sessionBeforeCompact({
			...event, preparation: { ...event.preparation, previousSummary: first.compaction.summary },
		}, createContext({ branchEntries: branch, model: luna })) as CompactionOutput;
		const bodies = (kind: string) => requests.filter((request) => request.kind === kind).map((request) => JSON.stringify(request.input));
		return { second, summaries: bodies("summary"), compactions: bodies("compaction"), masks };
	});
}

const markerCount = (bodies: string[]) => bodies.reduce((count, body) => count + body.split("SECRETVALUE").length - 1, 0);

test("a second compaction summarizes the masked effective messages: a replacement that alone carries the marker reaches the summary model only masked", async () => {
	const { second, summaries, compactions, masks } = await compactAfterReplacement();
	// Before: the branch was masked entry by entry, then projected, so the replacement went out unmasked.
	expect(summaries).toHaveLength(1);
	expect(markerCount(summaries)).toBe(0);
	expect(summaries[0]).toContain("The code word is TOKEN=sk-proj-MASKED.");
	expect(summaries[0]).not.toContain("PLAIN-17");
	expect(markerCount(compactions)).toBe(0);
	// The hook was asked for the projected replacement, not only for the entry it replaced.
	expect(masks.some((messages) => JSON.stringify(messages).includes("sk-proj-SECRETVALUE"))).toBe(true);
	expect(second.compaction.details).toMatchObject({ textSummary: true });
});

test("a second compaction masks a replacement in the live tail in the native request too", async () => {
	const { second, summaries, compactions } = await compactAfterReplacement(Infinity, "tail");
	// Before: the tail entries were masked, then projected, so the native request carried the replacement unmasked.
	expect(compactions).toHaveLength(1);
	expect(markerCount(compactions)).toBe(0);
	expect(compactions[0]).toContain("The code word is TOKEN=sk-proj-MASKED.");
	expect(summaries).toHaveLength(1);
	expect(markerCount(summaries)).toBe(0);
	expect(summaries[0]).toContain("The code word is TOKEN=sk-proj-MASKED.");
	expect(second.compaction.details).toMatchObject({ textSummary: true });
});

test("a second compaction is declined when the effective messages cannot be masked for its summary, and sends nothing to the summary model", async () => {
	// The hook answers the native request, not the summary's.
	const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
	let result: Awaited<ReturnType<typeof compactAfterReplacement>>;
	let warned = "";
	try {
		result = await compactAfterReplacement(1);
		warned = stderr.mock.calls.map((call) => String(call[0])).join("");
	} finally {
		stderr.mockRestore();
	}
	const { second, summaries, compactions } = result;
	expect(compactions).toHaveLength(1);
	expect(summaries).toHaveLength(0);
	expect(markerCount(compactions)).toBe(0);
	// Before: a native-only checkpoint (credential-guard-unavailable) was committed.
	expect(second).toEqual(HANDED_OFF);
	expect(warned).toContain("native compaction declined (text summary: credential-guard-unavailable)");
});

test("with no masking hook answering, the native path declines as before: nothing is sent, no summary either", async () => {
	await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl);
		const { sessionBeforeCompact } = await productionSummaryHarness({ mask: null });
		const branch = [
			createUserEntry("u1", "TOKEN=sk-proj-SECRETVALUE"),
			createAssistantEntry("a1", [createTextBlock("Done", "final_answer")], luna),
			createUserEntry("u2", "Newest instruction"),
			createAssistantEntry("a2", [createTextBlock("Done", "final_answer")], luna),
		];
		// No masking answer: nothing is sent, and nothing is compacted (Pi's default compaction would send the raw history).
		expect(await sessionBeforeCompact(thresholdEvent(branch, "u2"), createContext({ branchEntries: branch, model: luna }))).toEqual({ cancel: true });
		expect(requests).toEqual([]);
	});
});

test("a claimed native attempt sends nothing but the native request: no summary, even to a configured compaction model, when native is refused", async () => {
	await withFakeResponsesServer({ refuseCompaction: true }, async ({ baseUrl, requests }) => {
		const owned = fakeServerModel(baseUrl, "openai", "gpt-6-luna");
		const summarizer = fakeServerModel(baseUrl, "other", "summarizer");
		const { sessionBeforeCompact, fallbackCalls } = await productionSummaryHarness({ config: { compactionModel: "other/summarizer" } });
		const branch = [
			createUserEntry("u1", "Older instruction"),
			createAssistantEntry("a1", [createTextBlock("Done", "final_answer")], owned),
			createUserEntry("u2", "Newest instruction"),
			createAssistantEntry("a2", [createTextBlock("Done", "final_answer")], owned),
		];
		const lookups: string[] = [];
		const ctx = createContext({ branchEntries: branch, model: owned, registryModels: [summarizer] });
		const find = ctx.modelRegistry.find;
		ctx.modelRegistry.find = (provider: string, id: string) => (lookups.push(`${provider}/${id}`), find(provider, id));

		expect(await sessionBeforeCompact(thresholdEvent(branch, "u2"), ctx)).toEqual({ nativeFailure: "native_refused" });
		// Outbound: the native request only. The configured model was never even looked up.
		expect(requests.map((request) => `${request.kind}:${request.model}`)).toEqual(["compaction:gpt-6-luna"]);
		expect(lookups).toEqual([]);
		expect(fallbackCalls).toHaveLength(0);
	});
});

test("a claimed native attempt that succeeds gets its summary afterwards, on the current model only", async () => {
	await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
		const owned = fakeServerModel(baseUrl, "openai", "gpt-6-luna");
		const summarizer = fakeServerModel(baseUrl, "other", "summarizer");
		const { sessionBeforeCompact } = await productionSummaryHarness({ config: { compactionModel: "other/summarizer" } });
		const branch = [
			createUserEntry("u1", "Older instruction"),
			createAssistantEntry("a1", [createTextBlock("Done", "final_answer")], owned),
			createUserEntry("u2", "Newest instruction"),
			createAssistantEntry("a2", [createTextBlock("Done", "final_answer")], owned),
		];
		const lookups: string[] = [];
		const ctx = createContext({ branchEntries: branch, model: owned, registryModels: [summarizer] });
		const find = ctx.modelRegistry.find;
		ctx.modelRegistry.find = (provider: string, id: string) => (lookups.push(`${provider}/${id}`), find(provider, id));

		const claimed = await sessionBeforeCompact(thresholdEvent(branch, "u2"), ctx) as CompactionOutput;
		expect(claimed.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
		// The summary left only after the native item arrived, and went to the current model, not the configured one.
		expect(requests.map((request) => `${request.kind}:${request.model}`)).toEqual(["compaction:gpt-6-luna", "summary:gpt-6-luna"]);
		expect(lookups).toEqual([]);

		// Unclaimed, the configured compaction model writes it, as the fallback on that path would.
		requests.length = 0;
		const luna = fakeServerModel(baseUrl);
		const unclaimed = await sessionBeforeCompact(thresholdEvent(branch, "u2"),
			createContext({ branchEntries: branch, model: luna, registryModels: [summarizer] })) as CompactionOutput;
		expect(unclaimed.compaction.details).toMatchObject({ textSummary: true });
		expect(requests.map((request) => request.model).sort()).toEqual(["gpt-6-luna", "summarizer"]);
	});
});

test("a text summary never costs the protected newest user message: when both cannot fit, the checkpoint is declined and nothing is committed", async () => {
	// ~40,000 estimated tokens of summary beside a ~30,000-token newest instruction: each fits the 65,536 budget alone.
	const longSummary = "## Decisions\n" + "S".repeat(160_000);
	await withFakeResponsesServer({ summary: () => longSummary }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl);
		const { sessionBeforeCompact } = await productionSummaryHarness();
		const newest = createUserEntry("u_new", "NEWEST INSTRUCTION " + "n".repeat(120_000));
		const branch = [
			createUserEntry("u_old", "Older instruction"),
			createAssistantEntry("a_old", [createTextBlock("Done", "final_answer")], luna),
			newest,
			createAssistantEntry("a_new", [createTextBlock("Working", "final_answer")], luna),
		];
		const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
		let result: unknown;
		let warned = "";
		try {
			result = await sessionBeforeCompact(thresholdEvent(branch, "u_new"), createContext({ branchEntries: branch, model: luna }));
			warned = stderr.mock.calls.map((call) => String(call[0])).join("");
		} finally {
			stderr.mockRestore();
		}
		expect(requests.map((request) => request.kind).sort()).toEqual(["compaction", "summary"]);
		// Before: a native-only checkpoint (over-budget) with the instruction and the opaque item, no readable summary.
		expect(result).toEqual(HANDED_OFF);
		expect(warned).toContain("native compaction declined (text summary: over-budget)");
	});
});

test("the summary generator masks the final projected messages, edits and the earlier summary included, and declines when masking cannot be established", async () => {
	const runs: Array<{ previousSummary?: string; messagesToSummarize: unknown[] }> = [];
	const generate = createCheckpointSummaryGenerator(async (args) => {
		runs.push(args.event.preparation as never);
		return { ok: true, result: { summary: `## Summary ${runs.length}` } } as never;
	});
	const answer = createAssistantEntry("answer", [createTextBlock("Original answer", "final_answer")]);
	const readable = { type: "compaction", id: "readable", timestamp: nextTimestamp(), summary: "Earlier summary SECRETVALUE", firstKeptEntryId: "u0", tokensBefore: 1 } as TestSessionEntry;
	const opaque = { type: "compaction", id: "opaque", timestamp: nextTimestamp(), summary: NATIVE_COMPACTION_FALLBACK_SUMMARY, firstKeptEntryId: "u1", tokensBefore: 1 } as TestSessionEntry;
	const history = linkEntries([
		createUserEntry("u0", "First question"), readable, answer, createUserEntry("u1", "Second question"), opaque,
		{ type: "context_edit", id: "edit", timestamp: nextTimestamp(), targetId: "answer", replacement: { content: "Corrected SECRETVALUE" } },
		createUserEntry("u2", "Third question"),
	]);
	const args = (mask: ((messages: unknown[]) => unknown[] | undefined) | undefined) => ({
		ctx: createContext({ branchEntries: history }) as never, config: {} as never, branchEntries: history as never, signal: new AbortController().signal,
		event: { preparation: { firstKeptEntryId: "u2", tokensBefore: 1, messagesToSummarize: [], turnPrefixMessages: [], settings: { enabled: true, reserveTokens: 1, keepRecentTokens: 1 } } } as never,
		history: history as never, ...(mask ? { mask: mask as never } : {}),
	});
	const masks: unknown[][] = [];
	const result = await generate(args((messages) => (masks.push(messages), JSON.parse(JSON.stringify(messages).replaceAll("SECRETVALUE", "MASKED")))));
	expect(result).toMatchObject({ ok: true, summary: "## Summary 2" });
	// One request to the hook, over the effective messages: the replacement, never the original answer.
	expect(masks).toHaveLength(1);
	expect(JSON.stringify(masks[0])).toContain("Corrected SECRETVALUE");
	expect(JSON.stringify(masks[0])).not.toContain("Original answer");
	expect(runs[0]!.previousSummary).toBe("Earlier summary MASKED");
	expect(JSON.stringify(runs)).toContain("Corrected MASKED");
	expect(JSON.stringify(runs)).not.toContain("SECRETVALUE");
	// No answer, or an answer of another shape: nothing is sent.
	runs.length = 0;
	for (const mask of [() => undefined, (messages: unknown[]) => messages.slice(1)]) {
		expect(await generate(args(mask))).toEqual({ ok: false, reason: SUMMARY_MASK_UNAVAILABLE });
	}
	expect(runs).toHaveLength(0);
});

test("a native compaction whose text summary fails is declined: nothing committed, Pi's own compaction runs, and every occurrence is announced", async () => {
	const item = { type: "compaction", id: "cmp_only", encrypted_content: "opaque" };
	const runs: Array<Record<string, unknown>> = [];
	const { sessionBeforeCompact, fallbackCalls, v2CompactCalls } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: item },
		checkpointSummary: createCheckpointSummaryGenerator(async (args) => {
			runs.push(args as never);
			return { ok: false, reason: "compact-failed", errorMessage: "PROVIDER TEXT" };
		}),
	});
	const user = createUserEntry("u", "Keep this instruction");
	const event = () => ({
		signal: new AbortController().signal,
		preparation: {
			firstKeptEntryId: "u", tokensBefore: 10, messagesToSummarize: [toReplayMessage(user)], turnPrefixMessages: [],
			previousSummary: NATIVE_COMPACTION_FALLBACK_SUMMARY,
			settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 },
		},
	});
	const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
	const results: unknown[] = [];
	let warned: string[] = [];
	try {
		for (let i = 0; i < 2; i++) results.push(await sessionBeforeCompact(event(), createContext({ branchEntries: [user] })));
		warned = stderr.mock.calls.map((call) => String(call[0]));
	} finally {
		stderr.mockRestore();
	}
	// The native placeholder is never handed to Pi as a summary to update.
	expect((runs[0]!.event as { preparation: { previousSummary?: string } }).preparation.previousSummary).toBeUndefined();
	expect(v2CompactCalls).toHaveLength(2);
	// Before: a native-only checkpoint (placeholder summary, the opaque item) was committed, with one warning per
	// reason. Now: no entry; Pi's own compaction writes its readable summary instead.
	expect(results).toEqual([HANDED_OFF, HANDED_OFF]);
	// Pi's own method, on masked clones, through the fallback (never Pi's default compaction of the raw history).
	expect(fallbackCalls).toHaveLength(2);
	expect(fallbackCalls.every((call) => !!call.currentModel && typeof call.maskPreparation === "function")).toBe(true);
	// Every occurrence is announced, on stderr without a UI, and carries no provider text.
	expect(warned.filter((line) => line.includes("native compaction declined (text summary: compact-failed)"))).toHaveLength(4);
	expect(warned.filter((line) => line.includes("using pi's own compaction"))).toHaveLength(2);
	expect(warned.join("")).not.toContain("PROVIDER TEXT");
});

test("the text summary takes the retained budget after the newest user message; older messages get what is left", async () => {
	const item = { type: "compaction", id: "cmp_budget", encrypted_content: "opaque" };
	const summary = "S".repeat(200_000); // ~50,000 of the 65,536 estimated tokens
	const { sessionBeforeCompact } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: item },
		checkpointSummary: async () => ({ ok: true, summary }),
	});
	// Four ~10,000-token messages: all four fit the budget alone, only the newest beside the summary.
	const branch = [1, 2, 3, 4].map((n) => createUserEntry(`k${n}`, `K${n} ` + "f".repeat(40_000)));
	const result = await sessionBeforeCompact({
		signal: new AbortController().signal,
		preparation: {
			firstKeptEntryId: "k4", tokensBefore: 10, messagesToSummarize: branch.slice(0, 3).map(toReplayMessage), turnPrefixMessages: [],
			settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 },
		},
	}, createContext({ branchEntries: branch })) as CompactionOutput;
	const [summaryItem] = await serializeResponsesInput(defaultModel, [{ role: "compactionSummary", summary, tokensBefore: 0, timestamp: 0 }]);
	const [k4Item] = await serializeResponsesInput(defaultModel, [toReplayMessage(branch[3]!)]);
	expect(result.compaction.details.compactedWindow).toEqual([summaryItem, k4Item, item]);
	expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0, textSummaryChars: 200_000 });
});

test("a later native compaction updates the previous text summary and does not keep the old one as a retained message", async () => {
	const item = { type: "compaction", id: "cmp_next", encrypted_content: "opaque-next" };
	const runs: Array<Record<string, unknown>> = [];
	const { sessionBeforeCompact, v2CompactCalls } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: item },
		checkpointSummary: createCheckpointSummaryGenerator(async (args) => {
			runs.push(args as never);
			return {
				ok: true, model: { provider: defaultModel.provider, id: defaultModel.id },
				result: { summary: "NEW SUMMARY R1-001=5 R1-002=6", firstKeptEntryId: "u2", tokensBefore: 10, details: {} },
			} as never;
		}),
	});
	const u1 = createUserEntry("u1", "First instruction");
	const [u1Item] = await serializeResponsesInput(defaultModel, [toReplayMessage(u1)]);
	const [oldSummary] = await serializeResponsesInput(defaultModel, [{ role: "compactionSummary", summary: "OLD SUMMARY R1-001=5", tokensBefore: 0, timestamp: 0 }]);
	const previous = createCompactionEntry({
		id: "cp1", firstKeptEntryId: u1.id, compactedWindow: [oldSummary, u1Item, { type: "compaction", id: "cmp_prev", encrypted_content: "opaque-prev" }],
	});
	previous.summary = "OLD SUMMARY R1-001=5";
	Object.assign(previous.details!, { textSummary: true, textSummaryChars: 20, textSummaryIndex: 0 });
	const u2 = createUserEntry("u2", "Second instruction");
	const a2 = createAssistantEntry("a2", [createTextBlock("Done", "final_answer")]);
	const result = await sessionBeforeCompact({
		signal: new AbortController().signal,
		preparation: {
			// Pi hands over the previous entry's summary, which is now the text summary.
			firstKeptEntryId: "u2", tokensBefore: 10, previousSummary: "OLD SUMMARY R1-001=5",
			messagesToSummarize: [toReplayMessage(u1)], turnPrefixMessages: [],
			settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 },
		},
	}, createContext({ branchEntries: [u1, previous, u2, a2] })) as CompactionOutput;

	// The native request is the previous window and the new history, as before.
	expect((v2CompactCalls[0]!.request as { input: unknown[] }).input.slice(0, 3)).toEqual(previous.details!.compactedWindow);
	// Pi updates the previous text summary over the new range: summarized and kept messages.
	const preparation = (runs[0]!.event as { preparation: { previousSummary?: string; messagesToSummarize: unknown[] } }).preparation;
	expect(preparation.previousSummary).toBe("OLD SUMMARY R1-001=5");
	expect(preparation.messagesToSummarize).toEqual([toReplayMessage(u1), toReplayMessage(u2), toReplayMessage(a2)]);
	const window = result.compaction.details.compactedWindow;
	const [newSummary] = await serializeResponsesInput(defaultModel, [{ role: "compactionSummary", summary: "NEW SUMMARY R1-001=5 R1-002=6", tokensBefore: 0, timestamp: 0 }]);
	const [u2Item] = await serializeResponsesInput(defaultModel, [toReplayMessage(u2)]);
	expect(window).toEqual([newSummary, u1Item, u2Item, item]);
	expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
	expect(result.compaction.summary).toBe("NEW SUMMARY R1-001=5 R1-002=6");
});

// Success, then a failed summary, then success: the decisions recorded before the first cut are only in the first
// checkpoint's text summary, which the native-only second checkpoint carried as a retained message.
const DECISIONS = ["DECISION-ALPHA", "DECISION-BRAVO", "DECISION-CHARLIE"];
const echoDecisions = (input: unknown[]) => {
	const text = JSON.stringify(input);
	return `## Decisions\n${DECISIONS.filter((decision) => text.includes(decision)).join("\n") || "none"}`;
};

const OBSOLETE_CODE = "OBSOLETE-CODE-17";
const CORRECTED_CODE = "CORRECTED-CODE-42";

async function successFailureSuccess(options: { breakCoverage?: boolean; edit?: "replace" | "omit" } = {}) {
	let failSummary = false;
	return withFakeResponsesServer({ summary: echoDecisions, failSummary: () => failSummary }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl);
		const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness({ mask: maskSecret });
		// Native-only checkpoints are now declined; sessions written by earlier versions still hold them. This harness
		// writes one as they did (no text summary is requested), so the rebuild over it is still exercised.
		const { executeV2Compaction } = await import("./compact-client-v2");
		const legacy = await loadHookHarness({ executeV2: (args) => executeV2Compaction(args as never), mask: maskSecret });
		const ctx = (branch: TestSessionEntry[]) => createContext({ branchEntries: linkEntries(branch), model: luna });
		const settings = { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 };
		const fileOps = () => ({ read: new Set(), written: new Set(), edited: new Set() });
		const commit = (id: string, result: CompactionOutput) => ({ type: "compaction", id, timestamp: nextTimestamp(), ...result.compaction }) as never as TestSessionEntry;
		// Pi's own preparation: the previous entry's summary, and what lies between its kept boundary and the cut.
		const prepare = (branch: TestSessionEntry[], previous: TestSessionEntry | undefined, firstKeptEntryId: string) => {
			const from = previous ? branch.findIndex((entry) => entry.id === previous.firstKeptEntryId) : 0;
			const to = branch.findIndex((entry) => entry.id === firstKeptEntryId);
			return {
				type: "session_before_compact", reason: "threshold", willRetry: false, signal: new AbortController().signal,
				preparation: {
					firstKeptEntryId, tokensBefore: 120_000, previousSummary: previous?.summary,
					messagesToSummarize: branch.slice(from, to).filter((entry) => entry.type === "message").map(toReplayMessage),
					turnPrefixMessages: [], isSplitTurn: false, fileOps: fileOps(), settings,
				},
			};
		};

		// Each decision is followed by two ~25,000-token fillers, so the retained-message budget never reaches it.
		const filler = (id: string) => [
			createUserEntry(id, `TEST filler ${id}\n` + `filler row ${id}; `.repeat(6_000)),
			createAssistantEntry(`${id}_ack`, [createTextBlock(`${id} OK`, "final_answer")], luna),
		];
		const decision = (id: string, text: string) => [
			createUserEntry(id, text), createAssistantEntry(`${id}_ack`, [createTextBlock("Recorded", "final_answer")], luna),
		];

		// A: the decision is recorded before the first cut; the summary carries it.
		const branch: TestSessionEntry[] = [...decision("d1", `Record ${DECISIONS[0]} for later.`), ...filler("f1"), ...filler("g1")];
		const a = await sessionBeforeCompact(prepare(branch, undefined, "g1"), ctx(branch)) as CompactionOutput;
		expect(a.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
		const cpA = commit("cp_a", a);
		branch.push(cpA, ...decision("d2", `Record ${DECISIONS[1]} too. TOKEN=sk-proj-SECRETVALUE`));
		// An answer before B's kept boundary, which an edit after that boundary corrects or removes.
		if (options.edit) branch.push(createUserEntry("q_code", "Which code word?"), createAssistantEntry("a_code", [createTextBlock(`The code word is ${OBSOLETE_CODE}.`, "final_answer")], luna));
		branch.push(...filler("f2"), ...filler("g2"));

		// B: the summary fails. Nothing is committed: Pi's own compaction would run instead.
		failSummary = true;
		const declinedB = await sessionBeforeCompact(prepare(branch, cpA, "g2"), ctx(branch));
		failSummary = false;
		expect(declinedB).toEqual(HANDED_OFF);
		// The legacy native-only checkpoint an earlier version committed here: A's summary carried at a recorded position.
		const b = await legacy.sessionBeforeCompact(prepare(branch, cpA, "g2"), ctx(branch)) as CompactionOutput;
		Object.assign(b.compaction.details, { textSummary: false, textSummaryReason: "compact-failed" });
		expect(b.compaction.summary).toBe(NATIVE_COMPACTION_FALLBACK_SUMMARY);
		const cpB = commit("cp_b", b);
		// The range B covered starts at A's kept boundary; without it the range cannot be read back.
		if (options.breakCoverage) cpA.firstKeptEntryId = "pruned";
		branch.push(cpB);
		if (options.edit) {
			branch.push({
				type: "context_edit", id: "edit_code", timestamp: nextTimestamp(), targetId: "a_code",
				replacement: options.edit === "replace" ? { content: `The code word is ${CORRECTED_CODE}.` } : null,
			});
		}
		branch.push(...decision("d3", `Record ${DECISIONS[2]} as well.`), ...filler("f3"), ...filler("g3"),
			createUserEntry("u_new", "Newest instruction: list every decision."),
			createAssistantEntry("u_new_ack", [createTextBlock("Working", "final_answer")], luna));

		// C: the summary succeeds again (or, without established coverage, the checkpoint is declined).
		requests.length = 0;
		const handled = await sessionBeforeCompact(prepare(branch, cpB, "u_new"), ctx(branch)) as CompactionOutput | undefined;
		if (!handled?.compaction) return { b, c: handled, sent: undefined, requests, luna };
		const c = handled;
		const cpC = commit("cp_c", c);
		const next = [...branch, cpC, createUserEntry("recall", "Which decisions were recorded?")];
		const payload = await buildPiReplayPayload({ model: luna, instructions: "instructions", freshPreamble: "fresh", branchEntries: next, compactionEntry: cpC });
		const sent = (await beforeProviderRequest({ payload }, ctx(next)) as { input: unknown[] }).input;
		return { b, c, sent, requests, luna };
	});
}

test("success, failure, success: the next summary updates the last readable one over the range only the opaque item covered, and the model sees every decision", async () => {
	const { b, c: committed, sent, requests } = await successFailureSuccess();
	const c = committed!;
	// Before: the new summary saw neither A's summary nor B's range ({ALPHA: false, BRAVO: false}).
	const visible = JSON.stringify(sent);
	expect(Object.fromEntries(DECISIONS.map((decision) => [decision, visible.includes(decision)])))
		.toEqual(Object.fromEntries(DECISIONS.map((decision) => [decision, true])));
	// B, native-only, carried A's summary at a recorded position; that position, not its text, identified it.
	expect(b.compaction.details).toMatchObject({ textSummary: false, textSummaryIndex: 0 });
	expect(JSON.stringify(b.compaction.details.compactedWindow[0])).toContain(DECISIONS[0]);
	expect(c.compaction.summary).toBe(`## Decisions\n${DECISIONS.join("\n")}`);
	expect(c.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
	// One summary in the model-visible window, the new one, first after the preamble; A's is not repeated.
	const frames = sent.filter((item) => JSON.stringify(item).includes(SUMMARY_FRAME));
	expect(frames).toHaveLength(1);
	expect(sent[1]).toEqual(frames[0]);
	// Two summary updates: B's range onto A's summary, then everything since B's kept boundary.
	const summaries = requests.filter((request) => request.kind === "summary");
	expect(summaries).toHaveLength(2);
	expect(JSON.stringify(summaries[0]!.input)).toContain(DECISIONS[0]);
	expect(JSON.stringify(summaries[0]!.input)).toContain(DECISIONS[1]);
	expect(JSON.stringify(summaries[0]!.input)).not.toContain(DECISIONS[2]);
	expect(JSON.stringify(summaries[1]!.input)).toContain(DECISIONS[2]);
	// The rebuilt range was read from masked clones of the branch, never the original.
	expect(JSON.stringify(summaries[0]!.input)).toContain("TOKEN=sk-proj-MASKED");
	expect(JSON.stringify(requests)).not.toContain("SECRETVALUE");
});

test("success, failure, success without established coverage: the checkpoint is declined, nothing replaces the earlier summary, and nothing is committed", async () => {
	const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
	let result: Awaited<ReturnType<typeof successFailureSuccess>>;
	let warned = "";
	try {
		result = await successFailureSuccess({ breakCoverage: true });
		warned = stderr.mock.calls.map((call) => String(call[0])).join("");
	} finally {
		stderr.mockRestore();
	}
	const { c, requests } = result;
	expect(requests.filter((request) => request.kind === "summary")).toHaveLength(0);
	// Before: a native-only checkpoint (coverage-unknown) was committed.
	expect(c).toEqual(HANDED_OFF);
	expect(warned).toContain("native compaction declined (text summary: coverage-unknown)");
	expect(warned).toContain("using pi's own compaction");
});

for (const edit of ["replace", "omit"] as const) {
	test(`success, failure, success: a context_edit after the native-only checkpoint's kept boundary ${edit === "replace" ? "replaces" : "omits"} its target before that boundary in the rebuilt summary`, async () => {
		const { c: committed, requests } = await successFailureSuccess({ edit });
		const c = committed!;
		// Before: the first range was projected without the edit and sent the obsolete answer; the second had the
		// edit but not its target.
		const summaries = requests.filter((request) => request.kind === "summary").map((request) => JSON.stringify(request.input));
		expect(summaries).toHaveLength(2);
		expect(summaries.filter((body) => body.includes(OBSOLETE_CODE))).toHaveLength(0);
		expect(summaries[0]).toContain("Which code word?");
		expect(summaries.map((body) => body.includes(CORRECTED_CODE))).toEqual(edit === "replace" ? [true, false] : [false, false]);
		expect(c.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
	});
}

/**
 * A native-only checkpoint (its summary failed) kept at `kept`, then a new turn, recompacted with the branch as
 * Pi's getBranch() returns it once `drop` is gone: it stops at the missing parent and returns the suffix.
 */
async function recompactAfterNativeOnly(prefix: (luna: TestModel) => TestSessionEntry[], drop: readonly string[]) {
	let failSummary = true;
	return withFakeResponsesServer({ summary: () => "## Rebuilt", failSummary: () => failSummary }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { sessionBeforeCompact } = await productionSummaryHarness();
		// The native-only checkpoint, as an earlier version committed one (now such a checkpoint is declined).
		const { executeV2Compaction } = await import("./compact-client-v2");
		const legacy = await loadHookHarness({ executeV2: (args) => executeV2Compaction(args as never) });
		const full = linkEntries([
			...prefix(luna),
			createUserEntry("kept", "Retained boundary survives"),
			createAssistantEntry("kept_ack", [createTextBlock("Kept answer", "final_answer")], luna),
		]);
		const first = await legacy.sessionBeforeCompact(thresholdEvent(full, "kept"), createContext({ branchEntries: full, model: luna })) as CompactionOutput;
		expect(first.compaction.summary).toBe(NATIVE_COMPACTION_FALLBACK_SUMMARY);
		full.push(
			{ type: "compaction", id: "opaque", timestamp: nextTimestamp(), ...first.compaction } as never,
			createUserEntry("tail", "Next question"),
			createAssistantEntry("tail_ack", [createTextBlock("Tail answer", "final_answer")], luna),
		);
		linkEntries(full);
		const branch = full.filter((entry) => !drop.includes(entry.id));
		failSummary = false;
		requests.length = 0;
		const event = thresholdEvent(branch, "tail_ack");
		const from = branch.findIndex((entry) => entry.id === "kept");
		const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
		let again: CompactionOutput | undefined;
		let warned = "";
		try {
			again = await sessionBeforeCompact({
				...event,
				preparation: {
					...event.preparation, previousSummary: NATIVE_COMPACTION_FALLBACK_SUMMARY,
					messagesToSummarize: branch.slice(from, -1).filter((entry) => entry.type === "message").map(toReplayMessage),
				},
			}, createContext({ branchEntries: branch, model: luna })) as CompactionOutput | undefined;
			warned = stderr.mock.calls.map((call) => String(call[0])).join("");
		} finally {
			stderr.mockRestore();
		}
		return { again, warned, summaries: requests.filter((request) => request.kind === "summary").map((request) => JSON.stringify(request.input)) };
	});
}

const EARLIER_SUMMARY = "A surviving nonempty earlier summary.";
const plainCheckpoint = (id: string, firstKeptEntryId: string) =>
	({ type: "compaction", id, timestamp: nextTimestamp(), summary: EARLIER_SUMMARY, firstKeptEntryId, tokensBefore: 500 }) as TestSessionEntry;

test("re-compaction after a native-only checkpoint on a truncated branch: a missing parent before the surviving boundary leaves coverage unknown, so nothing is summarized", async () => {
	const lost = (luna: TestModel) => [createUserEntry("original", "Original question"), createAssistantEntry("original_answer", [createTextBlock("Original answer", "final_answer")], luna)];
	// Control: the whole branch is rebuilt from the root, in two ranges.
	const whole = await recompactAfterNativeOnly(lost, []);
	expect(whole.summaries).toHaveLength(2);
	expect(whole.summaries[0]).toContain("Original answer");
	expect(whole.again!.compaction.details).toMatchObject({ textSummary: true });
	// Truncated at the surviving boundary: `kept` reads as a root, but its parent is missing. Declined: nothing summarized
	// or committed (before: a native-only checkpoint, coverage-unknown).
	const truncated = await recompactAfterNativeOnly(lost, ["original", "original_answer"]);
	expect(truncated.summaries).toHaveLength(0);
	expect(truncated.again).toEqual(HANDED_OFF);
	expect(truncated.warned).toContain("native compaction declined (text summary: coverage-unknown)");
});

test("re-compaction after a native-only checkpoint: a surviving earlier summary covers only what precedes its own kept boundary", async () => {
	const prefix = (luna: TestModel) => [
		createUserEntry("original", "Original question"), createAssistantEntry("original_answer", [createTextBlock("Original answer", "final_answer")], luna),
		createUserEntry("earlier_kept", "Earlier kept question"), plainCheckpoint("plain", "earlier_kept"),
		createUserEntry("missing", "A lost turn"), createAssistantEntry("partial", [createTextBlock("One surviving answer is not the whole window", "final_answer")], luna),
	];
	// What precedes the summary's kept boundary may be gone: the summary covers it.
	const covered = await recompactAfterNativeOnly(prefix, ["original", "original_answer"]);
	expect(covered.summaries).toHaveLength(2);
	expect(covered.summaries[0]).toContain(EARLIER_SUMMARY);
	expect(covered.summaries[0]).toContain("A lost turn");
	expect(covered.again!.compaction.details).toMatchObject({ textSummary: true });
	// A turn after it is missing: nothing covers it, and the checkpoint is declined.
	const gap = await recompactAfterNativeOnly(prefix, ["original", "original_answer", "missing"]);
	expect(gap.summaries).toHaveLength(0);
	expect(gap.again).toEqual(HANDED_OFF);
	expect(gap.warned).toContain("native compaction declined (text summary: coverage-unknown)");
});

test("re-compaction after a native-only checkpoint: summaries and the surviving boundary alone are never transcript evidence", async () => {
	const lost = () => createUserEntry("lost", "A lost turn");
	for (const prefix of [
		() => [lost(), plainCheckpoint("plain", "missing-original")],
		() => [lost(), { type: "branch_summary", id: "summary", timestamp: nextTimestamp(), fromId: "abandoned", summary: "A surviving branch summary." } as never as TestSessionEntry],
		() => [lost()],
	]) {
		const { again, summaries, warned } = await recompactAfterNativeOnly(prefix, ["lost"]);
		expect(summaries).toHaveLength(0);
		expect(again).toEqual(HANDED_OFF);
		expect(warned).toContain("native compaction declined (text summary: coverage-unknown)");
	}
	// A readable summary that kept nothing (Pi's sentinel: its own ID) covers everything before it.
	const sentinel = await recompactAfterNativeOnly(() => [lost(), plainCheckpoint("plain", "plain")], ["lost"]);
	expect(sentinel.summaries).toHaveLength(1);
	expect(sentinel.summaries[0]).toContain(EARLIER_SUMMARY);
	expect(sentinel.again!.compaction.details).toMatchObject({ textSummary: true });
});

test("a pasted Pi summary frame is the person's message: it stays the newest user message and is kept beside the summary", async () => {
	await withFakeResponsesServer({}, async ({ baseUrl }) => {
		const luna = fakeServerModel(baseUrl);
		const { sessionBeforeCompact } = await productionSummaryHarness();
		const pasted = `${PI_COMPACTION_SUMMARY_PREFIX}an old summary I copied</summary>\n\nNow do PASTED-TASK-7.`;
		const branch = [
			createUserEntry("u_old", "Older instruction"),
			createAssistantEntry("a_old", [createTextBlock("Done", "final_answer")], luna),
			createUserEntry("u_pasted", pasted),
			createAssistantEntry("a_pasted", [createTextBlock("Working", "final_answer")], luna),
		];
		const [pastedItem] = await serializeResponsesInput(luna, [toReplayMessage(branch[2]!)]);
		const result = await sessionBeforeCompact(thresholdEvent(branch, "u_pasted"), createContext({ branchEntries: branch, model: luna })) as CompactionOutput;
		const window = result.compaction.details.compactedWindow;
		expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
		// Before: the pasted message was dropped and "Older instruction" was the newest one replayed.
		expect(window).toContainEqual(pastedItem);
		const users = window.filter((item) => (item as { role?: string }).role === "user");
		expect(users.at(-1)).toEqual(pastedItem);
	});
});

test("an oversized newest instruction with images is kept whole within the retained budget, or the compaction is refused before anything is sent", async () => {
	const image = (n: number) => ({ type: "image", data: Buffer.alloc(2_200, n).toString("base64"), mimeType: "image/png" });
	const mixed = (id: string, images: number) => ({
		type: "message", id, timestamp: nextTimestamp(),
		message: { role: "user", content: [{ type: "text", text: "MIXED-START " + "t".repeat(130_000) + " MIXED-END" }, ...Array.from({ length: images }, (_, n) => image(n))], timestamp: Date.now() },
	}) as TestSessionEntry;
	await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
		const model = { ...fakeServerModel(baseUrl), input: ["text", "image"] };
		const { sessionBeforeCompact } = await productionSummaryHarness();
		const run = async (images: number) => {
			const branch = [
				createUserEntry("u_old", "Older instruction"),
				createAssistantEntry("a_old", [createTextBlock("Done", "final_answer")], model),
				mixed("u_mixed", images),
				createAssistantEntry("a_mixed", [createTextBlock("Working", "final_answer")], model),
			];
			requests.length = 0;
			const [item] = await serializeResponsesInput(model, [toReplayMessage(branch[2]!)]);
			return { item, result: await sessionBeforeCompact(thresholdEvent(branch, "u_mixed"), createContext({ branchEntries: branch, model })) as CompactionOutput | undefined };
		};
		// ~32,500 tokens of text and 20 thumbnails: over the per-item cap, within the budget. Kept whole (before: cut).
		const kept = await run(20);
		expect(kept.result!.compaction.details.compactedWindow).toContainEqual(kept.item);
		expect(JSON.stringify(kept.result!.compaction.details.compactedWindow)).not.toContain("characters cut here");
		// 90 thumbnails exceed the retained budget: nothing is sent and nothing is committed.
		const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
		let refused: unknown;
		try {
			refused = (await run(90)).result;
			expect(stderr.mock.calls.map((call) => String(call[0])).join("")).toContain("native compaction declined (protected-message-too-large)");
		} finally {
			stderr.mockRestore();
		}
		expect(refused).toEqual(HANDED_OFF);
		expect(requests).toHaveLength(0);
	});
});

test("#25435: an unmanaged Responses provider keeps its ordinary fallback", async () => {
	const hooks = await loadHookHarness({ v2CompactResult: { ok: false, reason: "non-2xx", status: 400 } });
	const ctx = createContext({ model: { ...defaultModel, provider: "unmanaged" }, branchEntries: [createUserEntry("u", "Keep this instruction")] });
	for (const reason of ["threshold", "manual"]) {
		const event = { reason, signal: new AbortController().signal,
			preparation: { firstKeptEntryId: "u", tokensBefore: 10, messagesToSummarize: [], turnPrefixMessages: [] } };
		expect(await hooks.sessionBeforeCompact(event, ctx)).toEqual(HANDED_OFF);
	}
	expect(hooks.fallbackCalls).toHaveLength(2);
	expect(hooks.v2CompactCalls).toHaveLength(2);
});

test("V2 compacts through the last user, then replays every sibling and its output once", async () => {
	const { sessionBeforeCompact, beforeProviderRequest, v2CompactCalls } = await loadHookHarness({
		config: { retainedMessageMaxItemTokens: 100 },
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_prefix", encrypted_content: "opaque" } },
	});
	const model = { ...defaultModel, contextWindow: 3000, maxTokens: 1000 };
	const a = createToolCallBlock("call_a", "inspect", { n: 1 });
	const b = createToolCallBlock("call_b", "inspect", { n: 2 });
	const branch = [
		createUserEntry("first", "history".repeat(1000)),
		createUserEntry("last", "Please inspect both."),
		createAssistantEntry("assistant", [a, createTextBlock("Both"), b], model, "toolUse"),
		createToolResultEntry("a", a.id, a.name, "first".repeat(500)),
		createToolResultEntry("b", b.id, b.name, "second".repeat(400)),
	];
	const event = { signal: new AbortController().signal, preparation: {
		firstKeptEntryId: "assistant", tokensBefore: 3500, messagesToSummarize: [], turnPrefixMessages: [],
	} };
	const result = await sessionBeforeCompact(event, createContext({ model, branchEntries: branch })) as {
		compaction: { details: TestSessionEntry["details"]; summary: string; firstKeptEntryId: string };
	};
	expect(v2CompactCalls).toHaveLength(1);
	const sent = (v2CompactCalls[0]!.request as { input: unknown[] }).input;
	const serialized = JSON.parse(JSON.stringify(await serializeResponsesInput(model, branch.map(toReplayMessage))));
	expect(sent).toEqual(serialized.slice(0, 2));
	const window = result.compaction.details!.compactedWindow;
	expect(window.slice(-5)).toEqual(serialized.slice(2));
	expect(window.at(-6)).toMatchObject({ type: "compaction", id: "cmp_prefix" });
	const entry: TestSessionEntry = { type: "compaction", id: "cp", timestamp: nextTimestamp(), ...result.compaction };
	const payload = await buildPiReplayPayload({ model, instructions: "instructions", freshPreamble: "fresh", branchEntries: [...branch, entry], compactionEntry: entry });
	const replay = await beforeProviderRequest(
		{ payload: { ...payload, max_output_tokens: 16 } }, createContext({ model, branchEntries: [...branch, entry] }),
	) as { input: unknown[]; max_output_tokens: number };
	expect(replay.input.slice(1)).toEqual(window);
	expect(replay.max_output_tokens).toBe(16); // No route override: preserve Pi's allowance.
});

test("route limits default to Pi's window and never undercut the compaction threshold", () => {
	expect(inputLimit(272000, undefined, 27200)).toBe(272000);
	expect(inputLimit(272000, 144000, 27200)).toBe(244800);
	expect(inputLimit(1050000, 922000, 220201)).toBe(922000);
	expect(inputLimit(272000, 922000, 27200)).toBe(272000);
});

test("only a pre-output context refusal permits a smaller recovery", () => {
	const refused = (fields: Record<string, unknown>) => refusedBeforeOutput({
		role: "assistant", provider: "openai", stopReason: "error", content: [], ...fields,
	} as never);
	for (const errorMessage of [
		"OpenAI API error (400): context length exceeded",
		"openai API error: context length exceeded",
		"Your input exceeds the context window of this model. Please adjust your input and try again.",
		"Error Code context_too_large: too long",
	]) expect(refused({ errorMessage })).toBe(true);
	expect(refused({ provider: "proxy", errorMessage: "proxy API error: context length exceeded" })).toBe(true);
	const recovery = { recovery: "context_length_exceeded" };
	expect(refused({ recovery })).toBe(true);
	expect(refused({ recovery, content: [{ type: "text", text: "partial" }] })).toBe(false);
	expect(refused({ recovery, usage: { input: 10 } })).toBe(false);
	expect(refused({ recovery: { recovery: "retryable" }, errorMessage: "OpenAI API error: context length exceeded" })).toBe(false);
	expect(refused({ errorMessage: "OpenAI API error (400)" })).toBe(false);
});

test("no per-model input limit leaves Pi in control of the output budget", async () => {
	const { beforeProviderRequest } = await loadHookHarness();
	const model = { ...defaultModel, contextWindow: 4000, maxTokens: 1000 };
	const user = createUserEntry("u", "a".repeat(11000));
	const payload = { model: model.id, input: await serializeResponsesInput(model, [user.message!]), max_output_tokens: 16 };
	const ctx = createContext({ model, branchEntries: [user] });
	expect(await beforeProviderRequest({ payload }, ctx)).toBeUndefined();
	expect(await beforeProviderRequest({ payload: { ...payload, input: [] } }, ctx)).toBeUndefined();
	expect(payload.max_output_tokens).toBe(16);
});

test.each([
	["max_output_tokens", { max_output_tokens: 256 }, 256],
	["max_tokens", { max_tokens: 256 }, undefined],
	["max_completion_tokens", { max_completion_tokens: 256 }, undefined],
	["no ceiling", {}, 1000],
] as const)("separate input limit: measurement, inline and replay with %s", async (_, ceiling, expected) => {
	const model = { ...defaultModel, contextWindow: 4000, maxTokens: 1000 };
	const override = { inputLimit: 3000, reserveTokens: 1000 };
	const settings = SettingsManager.inMemory({ compaction: { modelOverrides: { [`${model.provider}/${model.id}`]: override } } });
	const create = spyOn(SettingsManager, "create").mockReturnValue(settings);
	try {
		const compactionItem = { type: "compaction", encrypted_content: "opaque" };
		const { beforeProviderRequest, v2CompactCalls } = await loadHookHarness({ v2CompactResult: { ok: true, compactionItem } });
		const user = createUserEntry("u", "x".repeat(11000)); // Estimates straddle the input limit.
		const payload = { model: model.id, input: await serializeResponsesInput(model, [user.message!]), ...ceiling };
		expect(await beforeProviderRequest({ payload }, createContext({ model, branchEntries: [user] }))).toBeUndefined();
		expect(payload).toMatchObject(ceiling);

		const reply = createAssistantEntry("a", [createTextBlock("OK")], model);
		reply.message!.usage = { input: 2899, output: 100, totalTokens: 2999 };
		const branch = [createUserEntry("seed", "seed"), reply, createUserEntry("next", "continue")];
		const input = await serializeResponsesInput(model, branch.map(toReplayMessage));
		const inline = await beforeProviderRequest(
			{ payload: { model: model.id, input, ...ceiling } }, createContext({ model, branchEntries: branch }),
		) as { input: unknown[]; max_output_tokens?: number };
		expect(v2CompactCalls).toHaveLength(1);
		expect(inline.input).toContainEqual(compactionItem);
		expect(inline).toMatchObject(ceiling);
		expect(inline.max_output_tokens).toBe(expected);

		const entry = createCompactionEntry({ id: "cp", firstKeptEntryId: "seed", model, compactedWindow: inline.input });
		const branchEntries = [...branch, entry];
		const replay = await buildPiReplayPayload({
			model, branchEntries, compactionEntry: entry, instructions: "", freshPreamble: "fresh",
		});
		const rewritten = await beforeProviderRequest({ payload: { ...replay, ...ceiling } }, createContext({ model, branchEntries }));
		expect(rewritten).toMatchObject({ input: [replay.input[0], ...inline.input], ...ceiling });
		expect((rewritten as { max_output_tokens?: number }).max_output_tokens).toBe(expected);
	} finally {
		create.mockRestore();
	}
});

test("an interrupted call and its serializer stub stay together in a fitting prefix", async () => {
	const hooks = await loadHookHarness({
		config: { retainedMessageMaxItemTokens: 100 },
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_interrupted", encrypted_content: "opaque" } },
	});
	const model = { ...defaultModel, contextWindow: 3000, maxTokens: 1000 };
	const branch = [
		createUserEntry("u", "history".repeat(1000)),
		createAssistantEntry("orphan", [createToolCallBlock("old", "read", {})], model, "toolUse"),
		createUserEntry("next", "Continue"),
		createAssistantEntry("a", [createToolCallBlock("new", "read", {})], model, "toolUse"),
		createToolResultEntry("r", "new|fc_new", "read", "tail".repeat(1200)),
	];
	const event = { reason: "manual", signal: new AbortController().signal, preparation: {
		firstKeptEntryId: "a", tokensBefore: 3500, messagesToSummarize: [], turnPrefixMessages: [],
	} };
	const result = await hooks.sessionBeforeCompact(event, createContext({ model, branchEntries: branch }));
	expect(result).toHaveProperty("compaction");
	const sent = (hooks.v2CompactCalls[0]!.request as { input: unknown[] }).input;
	expect(sent[1]).toMatchObject({ type: "function_call", call_id: "old" });
	expect(sent[2]).toMatchObject({ type: "function_call_output", call_id: "old", output: "No result provided" });
	expect(sent).toHaveLength(4);
});

// Review of eac36828: a spilled grammar-tool output keeps its custom type and must
// be restored at Pi's context admission exactly like a function output.
test.each(["function_call_output", "custom_tool_call_output"])("pre-admission projects only the checkpoint's spilled tool result, leaving the source intact (%s)", async (outputType) => {
	const { context } = await loadHookHarness();
	const tool = createToolResultEntry("tool", "call_a|fc_a", "inspect", "original");
	const output = "Full output saved to: result.jsonl";
	const entry = createCompactionEntry({
		id: "cp", firstKeptEntryId: "tool",
		compactedWindow: [{ type: outputType, call_id: "call_a", output }],
	});
	entry.details!.strategy = NATIVE_COMPACTION_STRATEGY_V2;
	entry.details!.spills = [{ toolCallId: "call_a|fc_a", timestamp: tool.message!.timestamp as number, index: 0 }];
	const other = { ...tool.message, timestamp: 1 };
	const messages = [createCompactionSummaryMessage(entry), tool.message, other];
	const result = await context({ messages }, createContext({ branchEntries: [tool, entry] })) as { messages: unknown[] };
	expect(result.messages[1]).toEqual({ ...tool.message, content: [{ type: "text", text: output }] });
	expect(result.messages[2]).toEqual(other);
	expect(tool.message!.content).toEqual([{ type: "text", text: "original" }]);
	// Never-OK guard: a spill record pointing at any other item, or at another call, projects nothing.
	for (const wrong of [{ type: "message", call_id: "call_a", output }, { type: outputType, call_id: "call_b", output }]) {
		const stale = { ...entry, details: { ...entry.details!, compactedWindow: [wrong] } };
		const kept = await context({ messages }, createContext({ branchEntries: [tool, stale] })) as { messages: unknown[] };
		expect(kept.messages[1]).toEqual(tool.message);
	}
});

test("V2 failure falls through to configured-model fallback", async () => {
	const fallbackResult = {
		summary: "## Fallback summary after V2 failure.",
		firstKeptEntryId: "v2_fallback_user",
		tokensBefore: 512,
		details: { readFiles: [], modifiedFiles: [] },
	};
	const { sessionBeforeCompact, v2CompactCalls, compactCalls, fallbackCalls } = await loadHookHarness({
		v2CompactResult: {
			ok: false,
			reason: "no-compaction-output",
		},
		nativeFallbackResult: {
			ok: true,
			result: fallbackResult,
			model: { provider: "google", id: "gemini-2.5-flash" },
		},
		config: { compactionModel: "google/gemini-2.5-flash" },
	});
	const model = { ...defaultModel };
	const user = createUserEntry("v2_fallback_user", "Context for V2 fallback.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 512,
			firstKeptEntryId: user.id,
			previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(user)],
			turnPrefixMessages: [],
		},
	};

	const result = (await sessionBeforeCompact(
		event,
		createContext({
			model,
			systemPrompt: "V2 fallback test",
			sessionContextMessages: [toReplayMessage(user)],
		}),
	)) as { compaction: Record<string, unknown> };

	// V2 was attempted and failed — V1 was never tried — fallback took over.
	expect(v2CompactCalls).toHaveLength(1);
	expect(compactCalls).toHaveLength(0);
	expect(fallbackCalls).toHaveLength(1);
	expect(result.compaction).toEqual(fallbackResult);
});

test("compactionVersion=v1 skips V2 entirely", async () => {
	const { sessionBeforeCompact, v2CompactCalls, compactCalls } = await loadHookHarness({
		config: { compactionVersion: "v1" },
	});
	const model = { ...defaultModel };
	const user = createUserEntry("v1_only_user", "Context for V1-only mode.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 512,
			firstKeptEntryId: user.id,
			previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(user)],
			turnPrefixMessages: [],
		},
	};

	const result = (await sessionBeforeCompact(
		event,
		createContext({
			model,
			systemPrompt: "V1 only test",
			sessionContextMessages: [toReplayMessage(user)],
		}),
	)) as { compaction: Record<string, unknown> };

	// V2 was never attempted; V1 ran directly.
	expect(v2CompactCalls).toHaveLength(0);
	expect(compactCalls).toHaveLength(1);
	const details = result.compaction.details as { strategy: string };
	expect(details.strategy).toBe("openai-native-compact-v1");
});

test("V2 abort cancels without fallback", async () => {
	const { sessionBeforeCompact, v2CompactCalls, compactCalls, fallbackCalls } = await loadHookHarness({
		v2CompactResult: {
			ok: false,
			reason: "aborted",
		},
	});
	const model = { ...defaultModel };
	const user = createUserEntry("v2_abort_user", "Context for V2 abort.");
	const event = {
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 512,
			firstKeptEntryId: user.id,
			previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(user)],
			turnPrefixMessages: [],
		},
	};

	const result = await sessionBeforeCompact(
		event,
		createContext({
			model,
			systemPrompt: "V2 abort test",
			sessionContextMessages: [toReplayMessage(user)],
		}),
	) as { cancel?: boolean };

	// V2 was attempted, returned aborted — should cancel, not fall through.
	expect(v2CompactCalls).toHaveLength(1);
	expect(compactCalls).toHaveLength(0);
	expect(fallbackCalls).toHaveLength(0);
	expect(result.cancel).toBe(true);
});

test("Copilot persists resolved OAuth identity and replays compatible signed history after reload", async () => {
	const model = { ...defaultModel, provider: "github-copilot", id: "gpt-6-astra", baseUrl: "https://api.individual.githubcopilot.com" };
	const authBaseUrl = "https://api.enterprise.githubcopilot.com";
	const user = createUserEntry("copilot-user", "Record the code from the assistant.");
	// Same-model signed history is supported by the upstream local serializer.
	const assistant = createAssistantEntry("copilot-fact", [createTextBlock("code=assistant-only-fact", "final_answer", "msg_copilot_fact")], model);
	const branchEntries = [user, assistant];
	const { sessionBeforeCompact, v2CompactCalls } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", encrypted_content: "test-opaque-state" } },
	});
	const result = await sessionBeforeCompact({
		preparation: { messagesToSummarize: [user.message], turnPrefixMessages: [], firstKeptEntryId: user.id, tokensBefore: 400 },
		signal: new AbortController().signal,
	}, createContext({ branchEntries, model, authBaseUrl })) as any;
	expect(result.compaction.details.baseUrl).toBe(authBaseUrl);
	expect((v2CompactCalls[0].runtime as any).responsesUrl).toBe(`${authBaseUrl}/responses`);
	// Model a persisted checkpoint / reload without writing any session file.
	const checkpoint = JSON.parse(JSON.stringify({ type: "compaction", id: "copilot-checkpoint", timestamp: nextTimestamp(), ...result.compaction }));
	const tail = createUserEntry("copilot-tail", "What was the code? Also retain this new tail.");
	branchEntries.push(checkpoint, tail);
	const payload = await buildPiReplayPayload({ model, branchEntries, compactionEntry: checkpoint, instructions: "fresh", freshPreamble: "fresh" });
	const reloaded = await loadHookHarness();
	const rewritten = await reloaded.beforeProviderRequest({ payload }, createContext({ branchEntries, model, authBaseUrl })) as any;
	expect(rewritten.input).toContainEqual({ type: "compaction", encrypted_content: "test-opaque-state" });
	expect(JSON.stringify(rewritten)).not.toContain("assistant-only-fact");
	const blobIndex = rewritten.input.findIndex((item: any) => item.type === "compaction");
	expect(JSON.stringify(rewritten.input.slice(blobIndex + 1))).toContain("Also retain this new tail");
	const staleContext = createContext({ branchEntries, model, authBaseUrl: "https://api.business.githubcopilot.com" });
	const originalPayload = JSON.stringify(payload);
	// Preserve upstream fail-open behavior without replaying a blob at the wrong endpoint.
	expect(await reloaded.beforeProviderRequest({ payload }, staleContext)).toBeUndefined();
	expect(JSON.stringify(payload)).toBe(originalPayload);
	// A subsequent compaction uses the stored blob and only the post-checkpoint tail.
	await reloaded.sessionBeforeCompact({
		preparation: { messagesToSummarize: [], turnPrefixMessages: [], firstKeptEntryId: user.id, tokensBefore: 400 },
		signal: new AbortController().signal,
	}, createContext({ branchEntries, model, authBaseUrl }));
	const nextRequest = reloaded.v2CompactCalls[0].request as any;
	expect(nextRequest.input[0]).toEqual({ role: "user", content: [{ type: "input_text", text: "Record the code from the assistant." }] });
	expect(JSON.stringify(nextRequest.input)).not.toContain("assistant-only-fact");
	expect(nextRequest.input).toContainEqual({ type: "compaction", encrypted_content: "test-opaque-state" });
	expect(JSON.stringify(nextRequest.input.at(-1))).toContain("Also retain this new tail");
});

// tracker #25624: a Responses model with grammar tools (Pi's codemode) sends those calls as
// custom_tool_call / custom_tool_call_output. A native checkpoint whose kept window holds such a
// call must still replay; a mismatch aborts every later request of the session.
// Pi 1.10 (the pinned 50c8fb1c) also replays every call with status "completed"; 0.87 omits it.
test.each([false, true])("native replay keeps a kept grammar-tool call (custom_tool_call) and does not abort (replay status %p)", async (status) => {
	const model = { ...defaultModel, compat: { supportsMidConvoSystemMessages: true } };
	const window = [{ type: "compaction", encrypted_content: "current window" }];
	const page = createUserEntry("page3", "PAGE 3 text. Reply PAGE 3 RECEIVED.");
	const call = createAssistantEntry("call", [
		{ type: "thinking", thinking: "", thinkingSignature: JSON.stringify(reasoning) },
		createToolCallBlock("call_cm", "codemode", { code: "return paperclip.complete();" }, "ctc_cm"),
	], model, "toolUse");
	const result = createToolResultEntry("result", "call_cm|ctc_cm", "codemode", "Completion report accepted.");
	const checkpoint = {
		...createCompactionEntry({ id: "checkpoint", firstKeptEntryId: page.id, compactedWindow: window }),
		systemMessage: { role: "system", content: "", sections: { skills: "<skills>original</skills>" }, timestamp: 1 },
	};
	checkpoint.details!.strategy = NATIVE_COMPACTION_STRATEGY_V2;
	const branch = [
		createUserEntry("page2", "PAGE 2 text."), createAssistantEntry("answer2", [createTextBlock("PAGE 2 RECEIVED", "final_answer")]),
		page, call, result, checkpoint,
	];
	const codemode = { type: "custom", name: "codemode", description: "Run code", format: { type: "grammar", syntax: "lark", definition: "start: /.+/" } };
	const request = () => {
		const projection = buildSessionContext(
			branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never,
		);
		// Pi's own Responses serializer with codemode as a grammar tool, as on gpt-6-luna.
		const input = convertResponsesMessages(model as never, { messages: convertToLlm(projection.messages) } as never,
			new Set([model.provider]), { ...model.compat, grammarToolInputProperties: new Map([["codemode", "code"]]) } as never);
		return { model: model.id, tools: [codemode],
			input: status ? input.map((item: any) => item.type === "custom_tool_call" ? { ...item, status: "completed" } : item) : input };
	};
	const { beforeProviderRequest } = await loadHookHarness();
	let aborted = false;
	const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
	const payload = request();
	expect(payload.input.map((item: any) => item.type)).toContain("custom_tool_call");
	const wire = await beforeProviderRequest({ payload }, ctx) as any;
	expect(aborted).toBe(false);
	// The checkpoint covers the kept call; nothing of Pi's placeholder goes out.
	expect(wire).toEqual({ ...payload, input: [payload.input[0], ...window] });
	// The next turn on the same session replays too (the live case aborted every later request).
	branch.push(createUserEntry("next", "Reply with exactly: FOLLOWUP OK"));
	const next = request();
	expect(await beforeProviderRequest({ payload: next }, ctx)).toEqual({ ...next, input: [next.input[0], ...window, ...next.input.slice(-1)] });
	expect(aborted).toBe(false);
});

// tracker #25624 review (on 4d5ed46f): under input pressure the V2 inline preflight rebuilds
// the live history for compaction. A live grammar-tool call must stay a custom call there too.
test("input pressure: inline V2 compaction keeps a live grammar-tool call and does not abort", async () => {
	const model = { ...defaultModel, contextWindow: 4000, maxTokens: 1000, compat: { supportsMidConvoSystemMessages: true } };
	const override = { inputLimit: 3000, reserveTokens: 1000 };
	const settings = SettingsManager.inMemory({ compaction: { modelOverrides: { [`${model.provider}/${model.id}`]: override } } });
	const create = spyOn(SettingsManager, "create").mockReturnValue(settings);
	try {
		const compactionItem = { type: "compaction", encrypted_content: "opaque" };
		const { beforeProviderRequest, v2CompactCalls } = await loadHookHarness({ v2CompactResult: { ok: true, compactionItem } });
		const call = createAssistantEntry("call", [
			createToolCallBlock("call_cm", "codemode", { code: "return paperclip.complete();" }, "ctc_cm"),
		], model, "toolUse");
		call.message!.usage = { input: 2899, output: 100, totalTokens: 2999 };
		const branch = [
			createUserEntry("seed", "seed"), call,
			createToolResultEntry("result", "call_cm|ctc_cm", "codemode", "Completion report accepted. " + "x".repeat(2000)),
		];
		const codemode = { type: "custom", name: "codemode", description: "Run code", format: { type: "grammar", syntax: "lark", definition: "start: /.+/" } };
		const input = convertResponsesMessages(model as never, { messages: convertToLlm(branch.map(toReplayMessage) as never) } as never,
			new Set([model.provider]), { ...model.compat, grammarToolInputProperties: new Map([["codemode", "code"]]) } as never);
		expect(input.map((item: any) => item.type)).toContain("custom_tool_call");
		let aborted = false;
		const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
		const inline = await beforeProviderRequest({ payload: { model: model.id, input, tools: [codemode] } }, ctx) as { input: unknown[] };
		expect(aborted).toBe(false);
		expect(v2CompactCalls).toHaveLength(1);
		expect(inline.input).toContainEqual(compactionItem);
	} finally {
		create.mockRestore();
	}
});

test("a compaction request rebuilt from the session writes the session's grammar-tool calls as Pi sends them", async () => {
	const hooks = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_custom", encrypted_content: "opaque" } },
	});
	const model = { ...defaultModel, contextWindow: 30000, maxTokens: 1000 };
	const branch = [
		createUserEntry("u", "Run the report."),
		createAssistantEntry("a", [createToolCallBlock("cm", "codemode", { code: "return report();" }, "ctc_cm")], model, "toolUse"),
		createToolResultEntry("r", "cm|ctc_cm", "codemode", "Report done."),
	];
	const codemode = { type: "custom", name: "codemode", description: "Run code", format: { type: "grammar", syntax: "lark", definition: "start: /.+/" } };
	const ctx = createContext({ model, branchEntries: branch });
	// A live request shows how Pi represents codemode in this session.
	await hooks.beforeProviderRequest({ payload: { model: model.id, input: [], tools: [codemode] } }, ctx);
	const event = { reason: "manual", signal: new AbortController().signal, preparation: {
		firstKeptEntryId: "r", tokensBefore: 500, messagesToSummarize: [], turnPrefixMessages: [],
	} };
	expect(await hooks.sessionBeforeCompact(event, ctx)).toHaveProperty("compaction");
	const sent = (hooks.v2CompactCalls[0]!.request as { input: unknown[] }).input;
	expect(sent).toContainEqual({ type: "custom_tool_call", id: "ctc_cm", call_id: "cm", name: "codemode", input: "return report();" });
	expect(sent).toContainEqual({ type: "custom_tool_call_output", call_id: "cm", output: "Report done." });
	expect(JSON.stringify(sent)).not.toContain("function_call");
});

test("grammar-tool and namespaced calls serialize exactly as Pi's own Responses serializer", async () => {
	const model = { ...defaultModel, compat: { supportsMidConvoSystemMessages: true } };
	const call = createAssistantEntry("call", [
		{ ...createToolCallBlock("cm", "codemode", { code: "return 1;", note: "extra" }, "ctc_cm"), namespace: "paperclip" },
		{ ...createToolCallBlock("rd", "read", { path: "a.txt" }, "fc_rd"), namespace: "fs" },
	], model, "toolUse");
	const messages = [toReplayMessage(createUserEntry("u", "Go.")), toReplayMessage(call),
		toReplayMessage(createToolResultEntry("r1", "cm|ctc_cm", "codemode", "1")),
		toReplayMessage(createToolResultEntry("r2", "rd|fc_rd", "read", "text"))];
	const pi = convertResponsesMessages(model as never, { messages: convertToLlm(messages as never) } as never,
		new Set([model.provider]), { ...model.compat, grammarToolInputProperties: new Map([["codemode", "code"]]) } as never);
	// The call's grammar property ("code") is not readable by an extension; Pi's replayed input identifies it.
	const grammarTools = grammarToolsFromPayload({ input: pi });
	const ours = serializeMessagesToResponsesInput(model as never, messages as never, { grammarTools });
	const strip = (items: unknown[]) => items.map((item: any) => item.type?.endsWith("call") ? { ...item, status: undefined } : item);
	expect(strip(ours)).toEqual(strip(pi));
});

// tracker #25654: Paperclip's Pi driver installs a context hook (paperclip-pi-driver
// src/drivers/pi/environment.ts STOPPED_REPLY_EXTENSION) that shows every aborted reply to the
// model as a "Stopped." assistant reply and drops its stopped-reply notes. A session poisoned by
// the grammar-tool mismatch (or a Stop after a checkpoint) keeps such aborted replies; replay
// must still align with what Pi actually sends.
const stoppedReplyProjection = (messages: Array<Record<string, any>>) => messages
	.filter((m) => !(m.role === "custom" && m.customType === "paperclip-stopped-reply"))
	.map((m) => {
		if (m.role !== "assistant" || m.stopReason !== "aborted") return m;
		const shown = (m.content ?? []).filter((b: any) => b.type === "text").map((b: any) => b.text).join("").trim();
		const { errorMessage: _dropped, ...rest } = m;
		return { ...rest, content: [{ type: "text", text: shown ? `${shown}\n\nStopped.` : "Stopped." }], stopReason: "stop" };
	});

test.each([false, true])("a session with aborted replies after a grammar-tool checkpoint replays as Paperclip shows it (partial %p)", async (partial) => {
	const model = { ...defaultModel, compat: { supportsMidConvoSystemMessages: true } };
	const window = [{ type: "compaction", encrypted_content: "current window" }];
	const page = createUserEntry("page3", "PAGE 3 text.");
	const call = createAssistantEntry("call", [
		createToolCallBlock("call_cm", "codemode", { code: "return paperclip.complete();" }, "ctc_cm"),
	], model, "toolUse");
	const result = createToolResultEntry("result", "call_cm|ctc_cm", "codemode", "Completion report accepted.");
	const checkpoint = {
		...createCompactionEntry({ id: "checkpoint", firstKeptEntryId: page.id, compactedWindow: window }),
		systemMessage: { role: "system", content: "", sections: { skills: "<skills>original</skills>" }, timestamp: 1 },
	};
	checkpoint.details!.strategy = NATIVE_COMPACTION_STRATEGY_V2;
	// What the live fault left (TES-4 #31, #33, #34): empty aborted replies, then a new question.
	const aborted = (id: string) => createAssistantEntry(id, partial ? [createTextBlock("Half an answer")] : [], model, "aborted");
	const branch = [
		createUserEntry("page2", "PAGE 2 text."), createAssistantEntry("answer2", [createTextBlock("PAGE 2 RECEIVED", "final_answer")]),
		page, call, result, checkpoint, aborted("aborted1"),
		createUserEntry("followup", "Reply with exactly: FOLLOWUP OK"), aborted("aborted2"),
		createUserEntry("again", "Reply with exactly: FOLLOWUP OK"),
	];
	const codemode = { type: "custom", name: "codemode", description: "Run code", format: { type: "grammar", syntax: "lark", definition: "start: /.+/" } };
	const request = (project: boolean) => {
		const projection = buildSessionContext(
			branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never,
		);
		const messages = project ? stoppedReplyProjection(projection.messages as never) : projection.messages;
		const input = convertResponsesMessages(model as never, { messages: convertToLlm(messages as never) } as never,
			new Set([model.provider]), { ...model.compat, grammarToolInputProperties: new Map([["codemode", "code"]]) } as never);
		return { model: model.id, tools: [codemode], input };
	};
	const { beforeProviderRequest } = await loadHookHarness();
	let aborted_ = false;
	const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted_ = true; } };
	const payload = request(true);
	expect(JSON.stringify(payload.input)).toContain("Stopped.");
	const wire = await beforeProviderRequest({ payload }, ctx) as any;
	expect(aborted_).toBe(false);
	const tail = payload.input.slice(payload.input.findIndex((item: any) => JSON.stringify(item).includes("Stopped.")));
	expect(wire).toEqual({ ...payload, input: [payload.input[0], ...window, ...tail] });
	// Never-OK guard: a "Stopped." reply the session does not hold is altered history, not a projection.
	const forged = request(true);
	forged.input.splice(forged.input.length - 1, 0, { type: "message", role: "assistant", status: "completed", id: "msg_forged",
		content: [{ type: "output_text", text: "Stopped.", annotations: [] }] } as never);
	expect(await beforeProviderRequest({ payload: forged }, ctx)).toEqual({ ...forged, input: [] });
	expect(aborted_).toBe(true);
});

// tracker #25654 review (on 5b2e8c66): a Stop just before a persisted system-section update shifts
// the update's offset; the stopped projection must still be tried when the stock preamble cannot be validated.
test("a Stop right before a moved skills section update still replays", async () => {
	const { model, branch, window, update } = sectionUpdateReplay(NATIVE_COMPACTION_STRATEGY_V2);
	branch.splice(branch.indexOf(update), 0, createAssistantEntry("stopped", [createTextBlock("Half")], model, "aborted"));
	const piPayload = () => {
		const projection = buildSessionContext(branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never);
		const input = convertResponsesMessages(model as never,
			{ messages: convertToLlm(stoppedReplyProjection(projection.messages as never) as never) } as never,
			new Set([model.provider]), model.compat as never);
		return { model: model.id, input };
	};
	const { beforeProviderRequest } = await loadHookHarness();
	let aborted = false;
	const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
	const request = piPayload();
	expect(JSON.stringify(request.input)).toContain("Half\\n\\nStopped.");
	const wire = await beforeProviderRequest({ payload: request }, ctx) as any;
	expect(aborted).toBe(false);
	expect(wire.input).toContainEqual(window[0]);
	expect(JSON.stringify(wire.input)).not.toContain(NATIVE_COMPACTION_FALLBACK_SUMMARY);
	expect(JSON.stringify(wire.input)).toContain("Half\\n\\nStopped.");
});

// Recompaction after a Stop: the request rebuilt from the session shows the stopped reply as Pi did.
test("a compaction request rebuilt after a Stop carries the stopped reply as the session showed it", async () => {
	const hooks = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_stop", encrypted_content: "opaque" } },
	});
	const model = { ...defaultModel, contextWindow: 30000, maxTokens: 1000 };
	const branch = [
		createUserEntry("u", "Write a long report."),
		createAssistantEntry("stopped", [createTextBlock("Partial report")], model, "aborted"),
		createUserEntry("next", "Shorter, please."),
	];
	const ctx = createContext({ model, branchEntries: branch });
	const live = convertResponsesMessages(model as never,
		{ messages: convertToLlm(stoppedReplyProjection(branch.map(toReplayMessage) as never) as never) } as never, new Set([model.provider]));
	await hooks.beforeProviderRequest({ payload: { model: model.id, input: live } }, ctx);
	const event = { reason: "manual", signal: new AbortController().signal, preparation: {
		firstKeptEntryId: "next", tokensBefore: 500, messagesToSummarize: [], turnPrefixMessages: [],
	} };
	expect(await hooks.sessionBeforeCompact(event, ctx)).toHaveProperty("compaction");
	const sent = JSON.stringify((hooks.v2CompactCalls[0]!.request as { input: unknown[] }).input);
	expect(sent).toContain("Partial report\\n\\nStopped.");
});

// Input pressure after a Stop: the inline compaction must align with the stopped reply Pi sends.
test("input pressure with a stopped reply: inline V2 compaction aligns and does not abort", async () => {
	const model = { ...defaultModel, contextWindow: 4000, maxTokens: 1000 };
	const override = { inputLimit: 3000, reserveTokens: 1000 };
	const settings = SettingsManager.inMemory({ compaction: { modelOverrides: { [`${model.provider}/${model.id}`]: override } } });
	const create = spyOn(SettingsManager, "create").mockReturnValue(settings);
	try {
		const compactionItem = { type: "compaction", encrypted_content: "opaque" };
		const { beforeProviderRequest, v2CompactCalls } = await loadHookHarness({ v2CompactResult: { ok: true, compactionItem } });
		const reply = createAssistantEntry("a", [createTextBlock("OK")], model);
		reply.message!.usage = { input: 2899, output: 100, totalTokens: 2999 };
		const branch = [
			createUserEntry("seed", "seed"), reply, createUserEntry("long", "Write a long report."),
			createAssistantEntry("stopped", [createTextBlock("Partial")], model, "aborted"),
			createUserEntry("next", "continue " + "x".repeat(2000)),
		];
		const input = convertResponsesMessages(model as never,
			{ messages: convertToLlm(stoppedReplyProjection(branch.map(toReplayMessage) as never) as never) } as never, new Set([model.provider]));
		let aborted = false;
		const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
		const inline = await beforeProviderRequest({ payload: { model: model.id, input } }, ctx) as { input: unknown[] };
		expect(aborted).toBe(false);
		expect(v2CompactCalls).toHaveLength(1);
		expect(inline.input).toContainEqual(compactionItem);
	} finally {
		create.mockRestore();
	}
});

// The pbc side of the stopped-reply coupling: projectStoppedReplies (used at every rebuild site) must equal the
// driver's hook, copied above as stoppedReplyProjection. The driver's own test checks its hook against the
// projectStoppedReplies of the pbc its pack pins (paperclip-integration packages/paperclip-pi-driver/test).
test("pbc's stopped-reply projection equals the Paperclip driver's hook", () => {
	const reply = (content: unknown, extra: Record<string, unknown> = {}) =>
		({ role: "assistant", provider: "openai", api: "openai-responses", model: "m", stopReason: "aborted", errorMessage: "aborted", content, timestamp: 1, ...extra });
	const messages = [
		{ role: "user", content: [{ type: "text", text: "Go" }], timestamp: 1 },
		reply([]), reply([{ type: "text", text: "  Half  " }, { type: "toolCall", id: "c|fc", name: "read", arguments: {} }]),
		reply(undefined), reply([{ type: "thinking", thinking: "x" }]),
		{ role: "custom", customType: STOPPED_REPLY_NOTE, content: "note", display: false, timestamp: 1 },
		{ role: "assistant", provider: "openai", api: "openai-responses", model: "m", stopReason: "stop", content: [{ type: "text", text: "Done" }], timestamp: 1 },
	];
	const copy = () => structuredClone(messages);
	expect(projectStoppedReplies(copy() as never)).toEqual(stoppedReplyProjection(copy() as never) as never);
	expect(STOPPED_REPLY_TEXT).toBe("Stopped.");
});

// Review follow-up (on eac36828): with only a tool declaration (no replayed input to identify the grammar
// property) a call with several properties stays a function call, and its result must be a function output too.
test("a grammar-tool call that cannot be written as a custom call is never paired with a custom output", () => {
	const model = { ...defaultModel };
	const call = createAssistantEntry("call", [createToolCallBlock("cm", "codemode", { code: "return 1;", note: "x" }, "fc_cm")], model, "toolUse");
	const messages = [toReplayMessage(call), toReplayMessage(createToolResultEntry("r", "cm|fc_cm", "codemode", "1"))];
	const grammarTools = grammarToolsFromPayload({ tools: [{ type: "custom", name: "codemode" }] });
	const ours = serializeMessagesToResponsesInput(model as never, messages as never, { grammarTools }) as Array<Record<string, unknown>>;
	expect(ours.map((item) => item.type)).toEqual(["function_call", "function_call_output"]);
	const single = serializeMessagesToResponsesInput(model as never, [
		toReplayMessage(createAssistantEntry("c2", [createToolCallBlock("c2", "codemode", { code: "return 2;" }, "ctc_c2")], model, "toolUse")),
		toReplayMessage(createToolResultEntry("r2", "c2|ctc_c2", "codemode", "2")),
	] as never, { grammarTools }) as Array<Record<string, unknown>>;
	expect(single.map((item) => item.type)).toEqual(["custom_tool_call", "custom_tool_call_output"]);
});

// Review of 2cfaad06, blocker 1: Pi numbers an unsigned reply (a stopped reply) by its
// position in the WHOLE projected history (msg_pi_N). Under input pressure after a checkpoint, the inline rebuild
// of the live tail must use the same offsets, keeping exact id alignment.
test("input pressure after a checkpoint with a stopped reply: the inline rebuild keeps Pi's message ids", async () => {
	const model = { ...defaultModel, contextWindow: 4000, maxTokens: 1000, compat: { supportsMidConvoSystemMessages: true } };
	const override = { inputLimit: 3000, reserveTokens: 1000 };
	const settings = SettingsManager.inMemory({ compaction: { modelOverrides: { [`${model.provider}/${model.id}`]: override } } });
	const create = spyOn(SettingsManager, "create").mockReturnValue(settings);
	try {
		const compactionItem = { type: "compaction", encrypted_content: "opaque-2" };
		const { beforeProviderRequest, v2CompactCalls } = await loadHookHarness({ v2CompactResult: { ok: true, compactionItem } });
		const window = [{ type: "compaction", encrypted_content: "current window" }];
		const page = createUserEntry("page3", "PAGE 3 text.");
		const call = createAssistantEntry("call", [createToolCallBlock("call_cm", "codemode", { code: "return 1;" }, "ctc_cm")], model, "toolUse");
		const result = createToolResultEntry("result", "call_cm|ctc_cm", "codemode", "Completion report accepted.");
		const checkpoint = {
			...createCompactionEntry({ id: "checkpoint", firstKeptEntryId: page.id, compactedWindow: window }),
			systemMessage: { role: "system", content: "", sections: { skills: "<skills>original</skills>" }, timestamp: 1 },
		};
		checkpoint.details!.strategy = NATIVE_COMPACTION_STRATEGY_V2;
		const live = createAssistantEntry("live", [createToolCallBlock("call_live", "codemode", { code: "return 2;" }, "ctc_live")], model, "toolUse");
		live.message!.usage = { input: 2899, output: 100, totalTokens: 2999 };
		const branch = [
			createUserEntry("page2", "PAGE 2 text."), createAssistantEntry("answer2", [createTextBlock("PAGE 2 RECEIVED", "final_answer")]),
			page, call, result, checkpoint,
			createAssistantEntry("stopped", [], model, "aborted"), createUserEntry("followup", "Reply with exactly: FOLLOWUP OK"),
			live, createToolResultEntry("live_result", "call_live|ctc_live", "codemode", "Long result " + "x".repeat(2000)),
		];
		const codemode = { type: "custom", name: "codemode", description: "Run code", format: { type: "grammar", syntax: "lark", definition: "start: /.+/" } };
		const projection = buildSessionContext(branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never);
		const input = convertResponsesMessages(model as never,
			{ messages: convertToLlm(stoppedReplyProjection(projection.messages as never) as never) } as never,
			new Set([model.provider]), { ...model.compat, grammarToolInputProperties: new Map([["codemode", "code"]]) } as never);
		expect(JSON.stringify(input)).toContain("msg_pi_4");
		let aborted = false;
		const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
		const wire = await beforeProviderRequest({ payload: { model: model.id, input, tools: [codemode] } }, ctx) as { input: unknown[] };
		expect(aborted).toBe(false);
		expect(v2CompactCalls).toHaveLength(1);
		expect(wire.input).toContainEqual(compactionItem);
	} finally {
		create.mockRestore();
	}
});

// Review of 676401fc, blocker: under input pressure the inline rebuild must number the live tail from the
// same whole-history projection replay verifies (edits after the checkpoint applied to kept entries, an
// earlier checkpoint inside the kept range skipped), and keep Pi's section-update mode. Each shape has a stopped
// reply in the tail, which Pi numbers by its position in the whole history (msg_pi_N).
async function inlineCompactionAfterCheckpoint(model: TestModel, branch: TestSessionEntry[], idPattern?: RegExp) {
	const override = { inputLimit: 3000, reserveTokens: 1000 };
	const settings = SettingsManager.inMemory({ compaction: { modelOverrides: { [`${model.provider}/${model.id}`]: override } } });
	const create = spyOn(SettingsManager, "create").mockReturnValue(settings);
	try {
		const compactionItem = { type: "compaction", encrypted_content: "opaque-inline" };
		const { beforeProviderRequest, v2CompactCalls } = await loadHookHarness({ v2CompactResult: { ok: true, compactionItem } });
		const projection = buildSessionContext(branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never);
		const input = convertResponsesMessages(model as never,
			{ messages: convertToLlm(stoppedReplyProjection(projection.messages as never) as never) } as never,
			new Set([model.provider]), model.compat as never);
		if (idPattern) expect(JSON.stringify(input)).toMatch(idPattern);
		let aborted = false;
		const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
		const wire = await beforeProviderRequest({ payload: { model: model.id, input } }, ctx) as { input: unknown[] };
		expect(aborted).toBe(false);
		expect(v2CompactCalls).toHaveLength(1);
		expect(wire.input).toContainEqual(compactionItem);
	} finally {
		create.mockRestore();
	}
}
const pressuredTail = (model: TestModel) => {
	const live = createAssistantEntry("live", [createToolCallBlock("call_live", "read", { path: "a.txt" })], model, "toolUse");
	live.message!.usage = { input: 2899, output: 100, totalTokens: 2999 };
	return [
		createAssistantEntry("stopped", [], model, "aborted"), createUserEntry("followup", "Reply with exactly: FOLLOWUP OK"),
		live, createToolResultEntry("live_result", "call_live|fc_call_live", "read", "Long result " + "x".repeat(2000)),
	];
};
const pressureModel = (compat: Record<string, unknown> = {}) => ({ ...defaultModel, contextWindow: 4000, maxTokens: 1000, compat });
const v2Checkpoint = (id: string, firstKeptEntryId: string) => {
	const entry = createCompactionEntry({ id, firstKeptEntryId, compactedWindow: [{ type: "compaction", encrypted_content: `window ${id}` }] });
	entry.details!.strategy = NATIVE_COMPACTION_STRATEGY_V2;
	return entry;
};

test("input pressure after a checkpoint whose kept entry a later edit omits: the inline rebuild keeps Pi's message ids", async () => {
	const model = pressureModel();
	const kept = createUserEntry("kept", "Kept question");
	const omit: TestSessionEntry = { type: "context_edit", id: "omit", timestamp: nextTimestamp(), targetId: kept.id, replacement: null };
	const branch = [kept, createAssistantEntry("answer", [createTextBlock("Kept answer")]), v2Checkpoint("checkpoint", kept.id),
		omit, ...pressuredTail(model)];
	await inlineCompactionAfterCheckpoint(model, branch, /msg_pi_/);
});

test("input pressure after successive checkpoints keeping the same first entry: the inline rebuild keeps Pi's message ids", async () => {
	const model = pressureModel();
	const kept = createUserEntry("kept", "Kept question");
	const branch = [kept, createAssistantEntry("answer", [createTextBlock("Kept answer")]), v2Checkpoint("first", kept.id),
		createUserEntry("between", "Between"), createAssistantEntry("between_answer", [createTextBlock("Between answer")]),
		v2Checkpoint("second", kept.id), ...pressuredTail(model)];
	await inlineCompactionAfterCheckpoint(model, branch, /msg_pi_/);
});

test("input pressure after a section update on a model without mid-conversation system messages compacts", async () => {
	const model = pressureModel({ supportsMidConvoSystemMessages: false });
	const kept = createUserEntry("kept", "Kept question");
	const update: TestSessionEntry = { type: "message", id: "update", timestamp: nextTimestamp(),
		message: { role: "system", content: "", sections: { skills: "<skills>moved</skills>" }, timestamp: 2 } };
	const checkpoint = { ...v2Checkpoint("checkpoint", kept.id),
		systemMessage: { role: "system", content: "", sections: { skills: "<skills>original</skills>" }, timestamp: 1 } };
	const branch = [kept, checkpoint, createUserEntry("prior", "Prior question"),
		createAssistantEntry("prior_answer", [createTextBlock("Prior answer", "final_answer")]), update, ...pressuredTail(model)];
	await inlineCompactionAfterCheckpoint(model, branch);
});

// Review follow-up (on 2cfaad06): after a replay verified an interior section update (moved skills), input
// pressure must keep that verification; a Stop before the update is the harder shape.
test("input pressure after a replay with a moved skills update and a Stop compacts instead of aborting", async () => {
	const base = sectionUpdateReplay(NATIVE_COMPACTION_STRATEGY_V2);
	const model = { ...base.model, contextWindow: 4000, maxTokens: 1000 };
	const { branch, update } = base;
	const answer = branch.find((entry) => entry.id === "answer")!;
	answer.message = { ...answer.message!, usage: { input: 2899, output: 100, totalTokens: 2999 } };
	branch.splice(branch.indexOf(update), 0, createAssistantEntry("stopped", [], model, "aborted"));
	branch[branch.length - 1] = createUserEntry("fresh", "Continue " + "x".repeat(2000));
	const override = { inputLimit: 3000, reserveTokens: 1000 };
	const settings = SettingsManager.inMemory({ compaction: { modelOverrides: { [`${model.provider}/${model.id}`]: override } } });
	const create = spyOn(SettingsManager, "create").mockReturnValue(settings);
	try {
		const compactionItem = { type: "compaction", encrypted_content: "opaque-3" };
		const { beforeProviderRequest, v2CompactCalls } = await loadHookHarness({ v2CompactResult: { ok: true, compactionItem } });
		const projection = buildSessionContext(branch.map((entry, i) => ({ ...entry, parentId: branch[i - 1]?.id ?? null })) as never);
		const input = convertResponsesMessages(model as never,
			{ messages: convertToLlm(stoppedReplyProjection(projection.messages as never) as never) } as never,
			new Set([model.provider]), model.compat as never);
		let aborted = false;
		const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
		const wire = await beforeProviderRequest({ payload: { model: model.id, input } }, ctx) as { input: unknown[] };
		expect(aborted).toBe(false);
		expect(v2CompactCalls).toHaveLength(1);
		expect(wire.input).toContainEqual(compactionItem);
	} finally {
		create.mockRestore();
	}
});

// Review follow-up (on 2cfaad06): Pi sends a stopped reply as an assistant item, so input sizing must count it
// as a reply, or a large input before a Stop drops out of the measured delta and pressure goes unseen.
test("input sizing counts a stopped reply, so a large input before a Stop still triggers compaction", async () => {
	const model = { ...defaultModel, contextWindow: 4000, maxTokens: 1000 };
	const override = { inputLimit: 3000, reserveTokens: 1000 };
	const settings = SettingsManager.inMemory({ compaction: { modelOverrides: { [`${model.provider}/${model.id}`]: override } } });
	const create = spyOn(SettingsManager, "create").mockReturnValue(settings);
	try {
		const compactionItem = { type: "compaction", encrypted_content: "opaque-4" };
		const { beforeProviderRequest, v2CompactCalls } = await loadHookHarness({ v2CompactResult: { ok: true, compactionItem } });
		const reply = createAssistantEntry("a", [createTextBlock("OK")], model);
		reply.message!.usage = { input: 2400, output: 100, totalTokens: 2500 };
		const branch = [
			createUserEntry("seed", "seed"), reply, createUserEntry("big", "Read this: " + "y".repeat(5000)),
			createAssistantEntry("stopped", [], model, "aborted"), createUserEntry("short", "Shorter, please."),
		];
		const input = convertResponsesMessages(model as never,
			{ messages: convertToLlm(stoppedReplyProjection(branch.map(toReplayMessage) as never) as never) } as never, new Set([model.provider]));
		let aborted = false;
		const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => { aborted = true; } };
		const wire = await beforeProviderRequest({ payload: { model: model.id, input } }, ctx) as { input: unknown[] } | undefined;
		expect(aborted).toBe(false);
		expect(v2CompactCalls).toHaveLength(1);
		expect(wire?.input).toContainEqual(compactionItem);
	} finally {
		create.mockRestore();
	}
});

// Review of 676401fc, item 4: an announcement holds for the session it was made in; the driver announces
// again at every session start, so a later session never inherits an earlier session's projection.
test("the driver's stopped-reply announcement ends with its session", async () => {
	const hooks = await loadHookHarness();
	hooks.offers.get(STOPPED_REPLY_PROJECTION_EVENT)!({ project: stoppedReplyProjection });
	expect(driverShowsStoppedReplies()).toBe(true);
	await hooks.sessionShutdown({ type: "session_shutdown" }, createContext({}));
	expect(driverShowsStoppedReplies()).toBe(false);
	hooks.offers.get(STOPPED_REPLY_PROJECTION_EVENT)!({ project: stoppedReplyProjection });
	expect(driverShowsStoppedReplies()).toBe(true);
});

// Review of 2cfaad06, blocker 2: the driver announces its projection, so an immediate or
// cold /compact after a Stop (no live request has shown a stopped reply yet) keeps the aborted reply, in both
// compaction versions, and pbc applies the driver's own function (no wording copied between the repositories).
test.each(["v1", "v2"] as const)("a cold compaction right after a Stop keeps the stopped reply as the driver shows it (%s)", async (version) => {
	const reply = { type: "message", role: "assistant", status: "completed", id: "cmp_cold", content: [] };
	const hooks = await loadHookHarness({
		config: { compactionVersion: version },
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_cold", encrypted_content: "opaque" } },
		compactResult: { ok: true, status: 200, compactedWindow: [reply], compactResponseId: "resp_cold", createdAt: nextTimestamp(),
			response: { id: "resp_cold", created_at: nextTimestamp(), output: [reply] } },
	});
	// What Paperclip's driver extension emits at load and session start; "Halted." proves pbc uses this exact function.
	hooks.offers.get(STOPPED_REPLY_PROJECTION_EVENT)!({ project: (messages: Array<Record<string, any>>) =>
		stoppedReplyProjection(messages).map((m: any) => m.content?.[0]?.text?.endsWith("Stopped.")
			? { ...m, content: [{ type: "text", text: m.content[0].text.replace(/Stopped\.$/, "Halted.") }] } : m) });
	const model = { ...defaultModel, contextWindow: 30000, maxTokens: 1000 };
	const branch = [
		createUserEntry("u", "Write a long report."),
		createAssistantEntry("stopped", [createTextBlock("Partial report")], model, "aborted"),
	];
	const event = { reason: "manual", signal: new AbortController().signal, preparation: {
		firstKeptEntryId: "stopped", tokensBefore: 500, messagesToSummarize: [], turnPrefixMessages: [],
	} };
	expect(await hooks.sessionBeforeCompact(event, createContext({ model, branchEntries: branch }))).toHaveProperty("compaction");
	const calls = version === "v2" ? hooks.v2CompactCalls : hooks.compactCalls;
	const sent = JSON.stringify(calls[0]!.request);
	expect(sent).toContain("Partial report\\n\\nHalted.");
});

// Round 4: generated summaries by role wherever Pi projects them, and the person's instruction by source.
const DECISION_ONLY_IN_SUMMARY = "DECISION-ONLY-IN-SUMMARY: the codename is OSPREY-3";
const SUMMARY_SECRET = "TOKEN=sk-proj-SECRETVALUE";
const SYSTEM_SNAPSHOT = { role: "system", content: "System snapshot at the checkpoint", timestamp: 1 };

test("after a 409 retires a single readable checkpoint that recorded a system snapshot, the next compaction updates its summary: a decision only in that summary reaches the new summary and the replayed window", async () => {
	const summarize = (input: unknown[]) => `## Decisions\n${JSON.stringify(input).includes(DECISION_ONLY_IN_SUMMARY) ? DECISION_ONLY_IN_SUMMARY : "none"}`;
	await withFakeResponsesServer({ summary: summarize }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl);
		const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness({ mask: maskSecret });
		const kept = createUserEntry("u1", "Kept instruction");
		const [keptItem] = await serializeResponsesInput(luna, [toReplayMessage(kept)]);
		const oldSummary = `## Decisions\n${DECISION_ONLY_IN_SUMMARY}\n${SUMMARY_SECRET}`;
		const [oldSummaryItem] = await serializeResponsesInput(luna, [{ role: "compactionSummary", summary: oldSummary, tokensBefore: 0, timestamp: 0 }]);
		const checkpoint = createCompactionEntry({
			id: "c1", firstKeptEntryId: "u1", model: luna,
			compactedWindow: [oldSummaryItem, keptItem, { type: "compaction", id: "cmp_old", encrypted_content: "signed-elsewhere" }],
		});
		checkpoint.summary = oldSummary;
		Object.assign(checkpoint, { systemMessage: SYSTEM_SNAPSHOT });
		Object.assign(checkpoint.details!, { strategy: NATIVE_COMPACTION_STRATEGY_V2, textSummary: true, textSummaryChars: oldSummary.length, textSummaryIndex: 0 });
		const branch = linkEntries([
			createUserEntry("u0", "First instruction"),
			createAssistantEntry("a0", [createTextBlock("Done", "final_answer")], luna),
			kept,
			checkpoint,
			{ type: "custom", id: "retired", timestamp: nextTimestamp(), customType: COMPACTION_AFFINITY_RETIRED_ENTRY, data: { compactionEntryId: "c1" } } as never,
			createUserEntry("u2", "Next question"),
			createAssistantEntry("a2", [createTextBlock("Answer", "final_answer")], luna),
		]);
		// Pi's own projection of the retired single checkpoint: [system, compactionSummary, ...kept].
		const projected = buildSessionContext(branch as never).messages;
		expect(projected.slice(0, 2).map((message) => message.role)).toEqual(["system", "compactionSummary"]);

		const result = await sessionBeforeCompact(thresholdEvent(branch, "a2"), createContext({ branchEntries: branch, model: luna })) as CompactionOutput;
		// The summary request updated the earlier summary (Pi's update prompt carries it) instead of losing it.
		const summaries = requests.filter((request) => request.kind === "summary");
		expect(summaries).toHaveLength(1);
		expect(JSON.stringify(summaries[0]!.input)).toContain(DECISION_ONLY_IN_SUMMARY);
		// Masked: the earlier summary reached the summary model, and every request, only masked.
		expect(JSON.stringify(summaries[0]!.input)).toContain("TOKEN=sk-proj-MASKED");
		expect(JSON.stringify(requests)).not.toContain("SECRETVALUE");
		expect(result.compaction.summary).toBe(`## Decisions\n${DECISION_ONLY_IN_SUMMARY}`);
		const window = result.compaction.details.compactedWindow;
		expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
		// The old frame is the summary it replaces, not an ordinary user item retained again.
		expect(window.filter((item) => JSON.stringify(item).includes(SUMMARY_FRAME))).toHaveLength(1);

		// The next request replays the new window: the decision reaches the model.
		const entry: TestSessionEntry = { type: "compaction", id: "c2", timestamp: nextTimestamp(), ...result.compaction } as never;
		const next = linkEntries([...branch, entry, createUserEntry("u3", "What is the codename?")]);
		const payload = await buildPiReplayPayload({ model: luna, instructions: "instructions", freshPreamble: "fresh", branchEntries: next, compactionEntry: entry });
		const sent = (await beforeProviderRequest({ payload }, createContext({ branchEntries: next, model: luna })) as { input: unknown[] }).input;
		expect(sent.slice(1)).toEqual([...window, sent.at(-1)]);
		expect(JSON.stringify(sent[1])).toContain(DECISION_ONLY_IN_SUMMARY);
	});
});

test("a non-native summary after a system snapshot is known by role: the native request does not keep it as the person's newest message", async () => {
	const item = { type: "compaction", id: "cmp_role", encrypted_content: "opaque" };
	const runs: Array<{ previousSummary?: string }> = [];
	const { sessionBeforeCompact } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: item },
		checkpointSummary: createCheckpointSummaryGenerator(async (args) => {
			runs.push({ previousSummary: args.event.preparation.previousSummary });
			return { ok: true, result: { summary: "NEW SUMMARY" } } as never;
		}),
	});
	const plain = { type: "compaction", id: "plain", timestamp: nextTimestamp(), summary: "PLAIN SUMMARY", firstKeptEntryId: "u1", tokensBefore: 1, systemMessage: SYSTEM_SNAPSHOT } as never;
	const branch = linkEntries([
		createUserEntry("u0", "First instruction"), createUserEntry("u1", "Kept instruction"), plain,
		createAssistantEntry("a1", [createTextBlock("Done", "final_answer")]),
	]);
	const messages = buildSessionContext(branch as never).messages as unknown as Record<string, unknown>[];
	expect(messages.slice(0, 2).map((message) => message.role)).toEqual(["system", "compactionSummary"]);
	const result = await sessionBeforeCompact({
		signal: new AbortController().signal,
		preparation: {
			firstKeptEntryId: "u1", tokensBefore: 10, previousSummary: "PLAIN SUMMARY", messagesToSummarize: [], turnPrefixMessages: [],
			settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 },
		},
	}, createContext({ branchEntries: branch, sessionContextMessages: messages })) as CompactionOutput;
	expect(runs[0]!.previousSummary).toBe("PLAIN SUMMARY");
	const window = result.compaction.details.compactedWindow;
	// The new summary opens the window; the plain one it updates is not retained beside it.
	expect(JSON.stringify(window)).not.toContain("PLAIN SUMMARY");
	expect(JSON.stringify(window[0])).toContain("NEW SUMMARY");
});

// ~31,000 estimated tokens each: each fits the 65,536 budget beside the other, not beside a 5,000-token summary too.
const PERSON_INSTRUCTION = "PERSON-INSTRUCTION: ship the release notes";
/** The request Pi itself sends for a branch: its projection (summary, kept messages, tail), converted as Pi converts it. */
async function piProjectedPayload(model: TestModel, branch: TestSessionEntry[]) {
	const messages = buildSessionContext(branch as never).messages as unknown as Record<string, unknown>[];
	return { model: model.id, instructions: "instructions", input: [{ role: "developer", content: "fresh" }, ...await serializeResponsesInput(model, messages)] };
}
const customEntry = (id: string, text: string) => ({
	type: "custom_message", id, timestamp: nextTimestamp(), customType: "ext-context", content: text, display: false,
}) as never as TestSessionEntry;

test("the protected newest message is the person's, not an extension message Pi shows as a user item: the summary never displaces it, in the window and on replay", async () => {
	await withFakeResponsesServer({ summary: () => "## Decisions\n" + "S".repeat(20_000) }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl);
		const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness({ mask: maskSecret });
		const person = createUserEntry("u_person", `${PERSON_INSTRUCTION} TOKEN=sk-proj-SECRETVALUE ` + "p".repeat(123_870));
		const branch = linkEntries([
			createUserEntry("u_old", "Older instruction"),
			createAssistantEntry("a_old", [createTextBlock("Done", "final_answer")], luna),
			person,
			customEntry("x_custom", "EXTENSION-CONTEXT TOKEN=sk-proj-SECRETVALUE " + "c".repeat(123_870)),
			createAssistantEntry("a_new", [createTextBlock("Working", "final_answer")], luna),
		]);
		const messages = buildSessionContext(branch as never).messages as unknown as Record<string, unknown>[];
		expect(messages.map((message) => message.role)).toEqual(["user", "assistant", "user", "custom", "assistant"]);
		// The window holds the masked clone the native request was built from.
		const [personItem] = await serializeResponsesInput(luna, maskSecret([toReplayMessage(person)]) as never);
		const result = await sessionBeforeCompact(thresholdEvent(branch, "u_person"),
			createContext({ branchEntries: branch, model: luna, sessionContextMessages: messages })) as CompactionOutput;
		const window = result.compaction.details.compactedWindow;
		// Before: the custom item was protected and the person's instruction dropped, while the summary was reported written.
		expect({ person: window.some((item) => JSON.stringify(item).includes(PERSON_INSTRUCTION)), textSummary: result.compaction.details.textSummary })
			.toEqual({ person: true, textSummary: true });
		expect(window).toContainEqual(personItem);
		expect(JSON.stringify(window)).not.toContain("EXTENSION-CONTEXT");
		// Selection keeps a contiguous newest run: the custom item does not fit, so nothing older is retained.
		expect(window.map((item) => (item as { type?: string }).type ?? "")).toEqual(["", "", "compaction"]);
		expect(window[1]).toEqual(personItem);
		expect(result.compaction.details.personIndexes).toEqual([1]);

		// The replayed window carries it.
		const entry: TestSessionEntry = { type: "compaction", id: "cp_person", timestamp: nextTimestamp(), ...result.compaction } as never;
		const next = linkEntries([...branch, entry, createAssistantEntry("a_more", [createTextBlock("Still working", "final_answer")], luna)]);
		const payload = await piProjectedPayload(luna, next);
		const sent = (await beforeProviderRequest({ payload }, createContext({ branchEntries: next, model: luna })) as { input: unknown[] }).input;
		expect(sent).toContainEqual(personItem);
		expect(JSON.stringify(requests)).not.toContain("SECRETVALUE");
	});
});

test("a later checkpoint knows the person's message in the previous window by its recorded position, not by role", async () => {
	let call = 0;
	// First a small summary (everything fits), then a ~30,000-token one: only one ~20,000-token item fits beside it.
	const summaries = ["## Decisions\nsmall", "## Decisions\n" + "S".repeat(120_000)];
	await withFakeResponsesServer({ summary: () => summaries[Math.min(call++, 1)]! }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl);
		const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness();
		const person = createUserEntry("u_person", `${PERSON_INSTRUCTION} ` + "p".repeat(80_000));
		const branch = linkEntries([
			createUserEntry("u_old", "Older instruction"),
			createAssistantEntry("a_old", [createTextBlock("Done", "final_answer")], luna),
			person,
			customEntry("x_custom", "EXTENSION-CONTEXT " + "c".repeat(80_000)),
			createAssistantEntry("a_new", [createTextBlock("Working", "final_answer")], luna),
		]);
		const messages = buildSessionContext(branch as never).messages as unknown as Record<string, unknown>[];
		const [personItem] = await serializeResponsesInput(luna, [toReplayMessage(person)]);
		const first = await sessionBeforeCompact(thresholdEvent(branch, "u_person"),
			createContext({ branchEntries: branch, model: luna, sessionContextMessages: messages })) as CompactionOutput;
		const window = first.compaction.details.compactedWindow;
		// Both fit beside the small summary; the custom item, shown as a user item, is the newest one.
		expect(JSON.stringify(window.at(-2))).toContain("EXTENSION-CONTEXT");
		const [oldItem] = await serializeResponsesInput(luna, [toReplayMessage(branch[0]!)]);
		const at = (target: unknown) => window.findIndex((item) => JSON.stringify(item) === JSON.stringify(target));
		expect(first.compaction.details.personIndexes).toEqual([at(oldItem), at(personItem)]);

		// A second compaction from that window, with no new person message: the large summary leaves room for one item.
		const entry: TestSessionEntry = { type: "compaction", id: "cp_first", timestamp: nextTimestamp(), ...first.compaction } as never;
		const more = createAssistantEntry("a_more", [createTextBlock("Still working", "final_answer")], luna);
		const next = linkEntries([...branch, entry, more]);
		requests.length = 0;
		const again = await sessionBeforeCompact({
			...thresholdEvent(next, "a_more"),
			preparation: { ...thresholdEvent(next, "a_more").preparation, previousSummary: first.compaction.summary, messagesToSummarize: [] },
		}, createContext({ branchEntries: next, model: luna })) as CompactionOutput;
		expect(requests.map((request) => request.kind).sort()).toEqual(["compaction", "summary"]);
		const second = again.compaction.details.compactedWindow;
		// Before: the custom item, the newest user item of the previous window, was protected; the instruction was dropped.
		expect(again.compaction.details.textSummary).toBe(true);
		expect(second).toContainEqual(personItem);
		expect(JSON.stringify(second)).not.toContain("EXTENSION-CONTEXT");

		// And the request after it replays the instruction.
		const entry2: TestSessionEntry = { type: "compaction", id: "cp_second", timestamp: nextTimestamp(), ...again.compaction } as never;
		const after = linkEntries([...next, entry2, createAssistantEntry("a_after", [createTextBlock("Continuing", "final_answer")], luna)]);
		const payload = await piProjectedPayload(luna, after);
		const sent = (await beforeProviderRequest({ payload }, createContext({ branchEntries: after, model: luna })) as { input: unknown[] }).input;
		expect(sent).toContainEqual(personItem);
	});
});

test("the serializer records each item's source before Pi's conversion: only the person's messages have source role user", () => {
	const messages = [
		{ role: "compactionSummary", summary: "Earlier summary", tokensBefore: 1, timestamp: 1 },
		SYSTEM_SNAPSHOT,
		{ role: "user", content: [{ type: "text", text: "Person instruction" }], timestamp: 2 },
		{ role: "custom", customType: "ext-context", content: "Extension context", display: false, timestamp: 3 },
		{ role: "assistant", provider: "openai", api: "openai-responses", model: "gpt-5-mini", stopReason: "toolUse", timestamp: 4,
			content: [{ type: "toolCall", id: "call_1|fc_1", name: "read", arguments: { path: "a" } }] },
		{ role: "bashExecution", command: "ls", output: "a", exitCode: 0, cancelled: false, truncated: false, timestamp: 5 },
		{ role: "branchSummary", summary: "Branch summary", fromId: "x", timestamp: 6 },
	];
	const starts = new Map();
	const sources = new Map<number, { role: string }>();
	const input = serializeMessagesToResponsesInput(defaultModel as never, messages as never, { messageStarts: starts, messageSources: sources as never });
	// Every user item, whatever it came from, is role user on the wire.
	expect(input.map((item) => (item as { role?: string; type?: string }).role ?? (item as { type?: string }).type))
		.toEqual(["user", "user", "user", "function_call", "function_call_output", "user", "user"]);
	// The interrupted call's stub has no source; the system snapshot emits no item.
	expect([...sources].map(([at, source]) => [at, source.role])).toEqual([
		[0, "compactionSummary"], [1, "user"], [2, "custom"], [3, "assistant"], [5, "bashExecution"], [6, "branchSummary"],
	]);
});

// The invariant: the person's latest instruction and the readable summary chain survive, or the compaction says so.
async function compactWithoutNewSummary(oldSummaryChars: number, summary: "failed" | "none" = "none") {
	const item = { type: "compaction", id: "cmp_chain", encrypted_content: "opaque-chain" };
	const { sessionBeforeCompact, v2CompactCalls, fallbackCalls } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: item },
		// "none": no summary requested (a build without the generator), so only the earlier summary can be readable.
		...(summary === "failed" ? { checkpointSummary: async () => ({ ok: false, reason: "compact-failed" }) } : {}),
	});
	const oldSummary = "OLD SUMMARY DECISION-KEEP " + "s".repeat(oldSummaryChars);
	const u1 = createUserEntry("u1", "First instruction");
	const [u1Item] = await serializeResponsesInput(defaultModel, [toReplayMessage(u1)]);
	const [oldSummaryItem] = await serializeResponsesInput(defaultModel, [{ role: "compactionSummary", summary: oldSummary, tokensBefore: 0, timestamp: 0 }]);
	const previous = createCompactionEntry({ id: "cp1", firstKeptEntryId: "u1", compactedWindow: [oldSummaryItem, u1Item, { type: "compaction", id: "cmp_prev", encrypted_content: "opaque-prev" }] });
	previous.summary = oldSummary;
	Object.assign(previous.details!, { textSummary: true, textSummaryChars: oldSummary.length, textSummaryIndex: 0 });
	// ~30,000 estimated tokens: the summary that fits beside it must be under ~35,000.
	const u2 = createUserEntry("u2", "PERSON-LATEST " + "p".repeat(120_000));
	const [u2Item] = await serializeResponsesInput(defaultModel, [toReplayMessage(u2)]);
	const a2 = createAssistantEntry("a2", [createTextBlock("Done", "final_answer")]);
	const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
	try {
		const result = await sessionBeforeCompact({
			signal: new AbortController().signal,
			preparation: {
				firstKeptEntryId: "u2", tokensBefore: 10, previousSummary: oldSummary, messagesToSummarize: [toReplayMessage(u1)], turnPrefixMessages: [],
				settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 },
			},
		}, createContext({ branchEntries: linkEntries([u1, previous, u2, a2]) })) as CompactionOutput | undefined;
		const warnings = stderr.mock.calls.map((call) => String(call[0]));
		return { result, warnings, oldSummaryItem, u2Item, nativeCalls: v2CompactCalls.length, fallbackCalls: fallbackCalls.length };
	} finally {
		stderr.mockRestore();
	}
}

test("without a new summary, a window that cannot carry the earlier summary beside the latest instruction is declined loudly, never committed", async () => {
	// ~40,000 estimated tokens of earlier summary beside the ~30,000-token instruction: over the retained budget.
	const declined = await compactWithoutNewSummary(160_000);
	expect(declined.nativeCalls).toBe(1);
	// Before: a native-only checkpoint whose window held the instruction and the opaque item, and no readable summary.
	expect(declined.result).toEqual(HANDED_OFF);
	expect(declined.warnings.join("")).toContain("native compaction declined (summary-not-kept)");
	// Pi's own method runs instead, on masked clones through the fallback.
	expect(declined.fallbackCalls).toBe(1);
	// An earlier summary that fits is carried at its recorded position.
	const kept = await compactWithoutNewSummary(4_000);
	const window = kept.result!.compaction.details.compactedWindow;
	expect(window).toContainEqual(kept.oldSummaryItem);
	expect(window).toContainEqual(kept.u2Item);
	expect(kept.result!.compaction.details).toMatchObject({ textSummaryIndex: 0 });
	// A requested summary that fails declines even when the earlier one would fit (case 12 of the page).
	const failed = await compactWithoutNewSummary(4_000, "failed");
	expect(failed.result).toEqual(HANDED_OFF);
	expect(failed.warnings.join("")).toContain("native compaction declined (text summary: compact-failed)");
});

test("an oversized latest instruction is kept whole within the budget, never cut; beyond it the compaction is declined loudly before anything is sent", async () => {
	const item = { type: "compaction", id: "cmp_cut", encrypted_content: "opaque" };
	const { sessionBeforeCompact, v2CompactCalls } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: item },
		checkpointSummary: async () => ({ ok: true, summary: "Short summary" }),
	});
	const run = async (chars: number) => {
		const huge = createUserEntry("u_huge", "HUGE-START " + "h".repeat(chars) + " HUGE-END");
		const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
		try {
			const result = await sessionBeforeCompact({
				signal: new AbortController().signal,
				preparation: {
					firstKeptEntryId: "u_huge", tokensBefore: 10, messagesToSummarize: [], turnPrefixMessages: [],
					settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 },
				},
			}, createContext({ branchEntries: linkEntries([huge]) })) as CompactionOutput | undefined;
			return { result, huge, warnings: stderr.mock.calls.map((call) => String(call[0])).join("") };
		} finally {
			stderr.mockRestore();
		}
	};
	// ~50,000 tokens: over the 32,768 per-item cap, within the 65,536 budget. Before: cut, its middle marked.
	const whole = await run(200_000);
	const [hugeItem] = await serializeResponsesInput(defaultModel, [toReplayMessage(whole.huge)]);
	expect(whole.result!.compaction.details.compactedWindow).toContainEqual(hugeItem);
	// ~75,000 tokens: it cannot be kept whole, so nothing is sent and nothing committed.
	const calls = v2CompactCalls.length;
	const over = await run(300_000);
	expect(over.result).toEqual(HANDED_OFF);
	expect(v2CompactCalls.length).toBe(calls);
	expect(over.warnings).toContain("native compaction declined (protected-message-too-large)");
});

// WINDOW-INVARIANTS section 4, hook-level: the production summary generator against a fake server, Pi's own
// projection of the branch, and the request after the checkpoint as the extension rewrites it.
const fabricEntry = (id: string, text: string) => ({
	type: "custom_message", id, timestamp: nextTimestamp(), customType: "pi-fabric-agent-message", content: text, display: true,
}) as never as TestSessionEntry;
const bashEntry = (id: string, output: string) => ({
	type: "message", id, timestamp: nextTimestamp(),
	message: { role: "bashExecution", command: "cat notes.txt", output, exitCode: 0, cancelled: false, truncated: false, timestamp: Date.now() },
}) as TestSessionEntry;

async function compactProjected(luna: TestModel, branch: TestSessionEntry[], firstKept: string, sessionBeforeCompact: HookHandler, extra: Record<string, unknown> = {}) {
	const messages = buildSessionContext(branch as never).messages as unknown as Record<string, unknown>[];
	const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
	try {
		const result = await sessionBeforeCompact(thresholdEvent(branch, firstKept, extra),
			createContext({ branchEntries: branch, model: luna, sessionContextMessages: messages })) as CompactionOutput | undefined;
		return { result, warned: stderr.mock.calls.map((call) => String(call[0])).join("") };
	} finally {
		stderr.mockRestore();
	}
}

test("case 2/5 (D2): the person's newest message and the newest Fabric instruction are both kept whole; extension, bash and older items give way; the replayed window carries both", async () => {
	await withFakeResponsesServer({ summary: () => "## Decisions\n" + "S".repeat(20_000) }, async ({ baseUrl }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness();
		const person = createUserEntry("u_person", "PERSON-TASK " + "p".repeat(123_000));
		const branch = linkEntries([
			createUserEntry("u_old", "Older instruction"),
			createAssistantEntry("a_old", [createTextBlock("Done", "final_answer")], luna),
			person,
			fabricEntry("f_task", "FABRIC-TASK " + "f".repeat(80_000)),
			customEntry("x_note", "EXTENSION-NOTE " + "x".repeat(80_000)),
			bashEntry("b_out", "BASH-OUTPUT " + "b".repeat(2_000)),
			createAssistantEntry("a_new", [createTextBlock("Working", "final_answer")], luna),
		]);
		const { result } = await compactProjected(luna, branch, "u_person", sessionBeforeCompact);
		const window = result!.compaction.details.compactedWindow;
		const text = JSON.stringify(window);
		expect({ person: text.includes("PERSON-TASK"), fabric: text.includes("FABRIC-TASK"), extension: text.includes("EXTENSION-NOTE") })
			.toEqual({ person: true, fabric: true, extension: false });
		const at = (marker: string) => window.findIndex((item) => JSON.stringify(item).includes(marker));
		expect(result!.compaction.details.personIndexes).toContain(at("PERSON-TASK"));
		expect(result!.compaction.details.instructionIndexes).toEqual([at("FABRIC-TASK")]);
		const next = linkEntries([...branch, { type: "compaction", id: "c1", timestamp: nextTimestamp(), ...result!.compaction } as never,
			createAssistantEntry("a_more", [createTextBlock("Still working", "final_answer")], luna)]);
		const sent = JSON.stringify((await beforeProviderRequest({ payload: await piProjectedPayload(luna, next) }, createContext({ branchEntries: next, model: luna })) as { input: unknown[] }).input);
		expect({ person: sent.includes("PERSON-TASK"), fabric: sent.includes("FABRIC-TASK") }).toEqual({ person: true, fabric: true });
	});
});

test("case 2 (D2): when the person's message and the Fabric instruction cannot both fit beside the summary, the checkpoint is declined, never one of them dropped", async () => {
	await withFakeResponsesServer({ summary: () => "## Decisions\n" + "S".repeat(60_000) }, async ({ baseUrl }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { sessionBeforeCompact } = await productionSummaryHarness();
		const branch = linkEntries([
			createUserEntry("u_person", "PERSON-TASK " + "p".repeat(123_000)),
			fabricEntry("f_task", "FABRIC-TASK " + "f".repeat(80_000)),
			createAssistantEntry("a_new", [createTextBlock("Working", "final_answer")], luna),
		]);
		const { result, warned } = await compactProjected(luna, branch, "u_person", sessionBeforeCompact);
		expect(result).toEqual(HANDED_OFF);
		expect(warned).toContain("native compaction declined (text summary: over-budget)");
	});
});

test("case 9 (D6): Pi's own text summary behind a system snapshot is the previous summary of the first native checkpoint; its decision survives once, in the new summary and the replayed window", async () => {
	const D0 = "D0-DECISION: the port is 7431";
	const summarize = (input: unknown[]) => `## Decisions\n${JSON.stringify(input).includes(D0) ? D0 : "none"}`;
	await withFakeResponsesServer({ summary: summarize }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness();
		const plain = { type: "compaction", id: "pi_own", timestamp: nextTimestamp(), summary: `## Decisions\n${D0}`, firstKeptEntryId: "u1", tokensBefore: 50_000, systemMessage: SYSTEM_SNAPSHOT } as never as TestSessionEntry;
		const branch = linkEntries([
			createUserEntry("u0", "First"), createAssistantEntry("a0", [createTextBlock("Ok", "final_answer")], luna),
			createUserEntry("u1", "Kept instruction"), plain,
			createAssistantEntry("a1", [createTextBlock("Answer", "final_answer")], luna),
			createUserEntry("u2", "Next instruction"), createAssistantEntry("a2", [createTextBlock("Working", "final_answer")], luna),
		]);
		const { result } = await compactProjected(luna, branch, "u2", sessionBeforeCompact, {
			preparation: { ...thresholdEvent(branch, "u2").preparation, previousSummary: `## Decisions\n${D0}` },
		});
		expect(JSON.stringify(requests.find((request) => request.kind === "summary")!.input)).toContain(D0);
		expect(result!.compaction.summary).toBe(`## Decisions\n${D0}`);
		const window = result!.compaction.details.compactedWindow;
		expect(window.filter((item) => JSON.stringify(item).includes(SUMMARY_FRAME))).toHaveLength(1);
		const next = linkEntries([...branch, { type: "compaction", id: "c1", timestamp: nextTimestamp(), ...result!.compaction } as never, createUserEntry("u3", "Which port?")]);
		const sent = (await beforeProviderRequest({ payload: await piProjectedPayload(luna, next) }, createContext({ branchEntries: next, model: luna })) as { input: unknown[] }).input;
		expect(sent.filter((item) => JSON.stringify(item).includes(D0))).toHaveLength(1);
		expect(sent.some((item) => (item as { type?: string }).type === "compaction")).toBe(true);
	});
});

for (const edit of ["replace", "omit"] as const) {
	test(`case 15 (D8): a context_edit after the checkpoint ${edit === "replace" ? "replaces" : "omits"} a retained message in the continuation and the next native request, not only in Pi's projection`, async () => {
		await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
			const luna = fakeServerModel(baseUrl) as TestModel;
			const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness();
			const branch = linkEntries([
				createUserEntry("u_old", "Older instruction"),
				createAssistantEntry("a_old", [createTextBlock("Done", "final_answer")], luna),
				createUserEntry("u_code", "Use CODE=OLD-1 from now on."),
				createAssistantEntry("a_code", [createTextBlock("Noted", "final_answer")], luna),
				createUserEntry("u_new", "Newest instruction"),
				createAssistantEntry("a_new", [createTextBlock("Working", "final_answer")], luna),
			]);
			const { result } = await compactProjected(luna, branch, "u_code", sessionBeforeCompact);
			expect(JSON.stringify(result!.compaction.details.compactedWindow)).toContain("CODE=OLD-1");
			const next = linkEntries([...branch, { type: "compaction", id: "c1", timestamp: nextTimestamp(), ...result!.compaction } as never,
				{ type: "context_edit", id: "edit", timestamp: nextTimestamp(), targetId: "u_code", replacement: edit === "replace" ? { content: [{ type: "text", text: "Use CODE=NEW-2 from now on." }] } : null } as never,
				createUserEntry("u_ask", "Which code?")]);
			const payload = await piProjectedPayload(luna, next);
			// Pi's own request already shows the edit.
			expect(JSON.stringify(payload.input)).not.toContain("CODE=OLD-1");
			const sent = JSON.stringify((await beforeProviderRequest({ payload }, createContext({ branchEntries: next, model: luna })) as { input: unknown[] }).input);
			// Before: the stored window replayed CODE=OLD-1.
			expect({ old: sent.includes("CODE=OLD-1"), corrected: sent.includes("CODE=NEW-2"), opaque: sent.includes("opaque-carries-nothing") })
				.toEqual({ old: false, corrected: edit === "replace", opaque: true });
			// The next native compaction is built from the corrected window too.
			requests.length = 0;
			await compactProjected(luna, [...next, createAssistantEntry("a_ask", [createTextBlock("Answer", "final_answer")], luna)], "u_ask", sessionBeforeCompact, {
				preparation: { ...thresholdEvent(next, "u_ask").preparation, previousSummary: result!.compaction.summary, messagesToSummarize: [] },
			});
			const native = JSON.stringify(requests.find((request) => request.kind === "compaction")!.input);
			expect({ old: native.includes("CODE=OLD-1"), corrected: native.includes("CODE=NEW-2") }).toEqual({ old: false, corrected: edit === "replace" });
		});
	});
}

test("D5: a refused request is announced on stderr without a UI, on every occurrence", async () => {
	const { beforeProviderRequest } = await loadHookHarness();
	const kept = createUserEntry("kept", "Kept");
	const checkpoint = createCompactionEntry({ id: "c1", firstKeptEntryId: "kept", compactedWindow: [{ type: "compaction", encrypted_content: "opaque" }] });
	checkpoint.details!.strategy = NATIVE_COMPACTION_STRATEGY_V2;
	const branch = linkEntries([kept, checkpoint, createUserEntry("u2", "Next")]);
	const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
	let warned: string[] = [];
	try {
		for (let i = 0; i < 2; i++) {
			const ctx = { ...createContext({ branchEntries: branch }), abort: () => {} };
			// A request that is not Pi's projection of this branch: the placeholder checkpoint cannot be replayed.
			expect(await beforeProviderRequest({ payload: { model: defaultModel.id, input: [{ role: "user", content: "unrelated" }] } }, ctx)).toMatchObject({ input: [] });
		}
		warned = stderr.mock.calls.map((call) => String(call[0])).filter((line) => line.includes("Request blocked"));
	} finally {
		stderr.mockRestore();
	}
	// Before: nothing at all without a UI.
	expect(warned).toHaveLength(2);
});

// D9: every outbound body is built from masked clones. A marker is planted in each path's input; no request to the
// fake server, and nothing the extension hands Pi to send, carries it raw.
const MARKER = "TOKEN=sk-proj-SECRETVALUE";
const noRawMarker = (value: unknown) => expect(JSON.stringify(value)).not.toContain("SECRETVALUE");

test("D9 replay: the live tail of the continuation is sent from masked clones, even when Pi's own request carries the raw text", async () => {
	await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { sessionBeforeCompact, beforeProviderRequest } = await productionSummaryHarness({ mask: maskSecret });
		const branch = linkEntries([
			createUserEntry("u0", `Remember ${MARKER} for the deploy.`),
			createAssistantEntry("a0", [createTextBlock("Noted", "final_answer")], luna),
			createUserEntry("u1", "Newest instruction"),
			createAssistantEntry("a1", [createTextBlock("Working", "final_answer")], luna),
		]);
		const { result } = await compactProjected(luna, branch, "u1", sessionBeforeCompact);
		noRawMarker(result!.compaction.details.compactedWindow);
		const next = linkEntries([...branch, { type: "compaction", id: "c1", timestamp: nextTimestamp(), ...result!.compaction } as never,
			createUserEntry("u2", `Now use ${MARKER} again.`)]);
		const payload = await piProjectedPayload(luna, next);
		expect(JSON.stringify(payload)).toContain("SECRETVALUE");
		const sent = await beforeProviderRequest({ payload }, createContext({ branchEntries: next, model: luna })) as { input: unknown[] };
		// Before: Pi's own tail items went out verbatim, raw marker included.
		noRawMarker(sent);
		expect(JSON.stringify(sent)).toContain("Now use TOKEN=sk-proj-MASKED again.");
		noRawMarker(requests);
	});
});

test("D9 409 resend: Pi's own request after a single readable checkpoint is retired goes out as masked clones", async () => {
	await withFakeResponsesServer({}, async ({ baseUrl }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { beforeProviderRequest } = await productionSummaryHarness({ mask: maskSecret });
		const kept = createUserEntry("u1", `Kept ${MARKER}`);
		const checkpoint = createCompactionEntry({ id: "c1", firstKeptEntryId: "u1", model: luna,
			compactedWindow: [{ type: "compaction", id: "cmp_old", encrypted_content: "signed-elsewhere" }] });
		checkpoint.summary = "Readable summary";
		checkpoint.details!.strategy = NATIVE_COMPACTION_STRATEGY_V2;
		const branch = linkEntries([
			createUserEntry("u0", "First"), createAssistantEntry("a0", [createTextBlock("Ok", "final_answer")], luna), kept, checkpoint,
			{ type: "custom", id: "retired", timestamp: nextTimestamp(), customType: COMPACTION_AFFINITY_RETIRED_ENTRY, data: { compactionEntryId: "c1" } } as never,
			createUserEntry("u2", `Next ${MARKER}`),
		]);
		const payload = await piProjectedPayload(luna, branch);
		expect(JSON.stringify(payload)).toContain("SECRETVALUE");
		const sent = await beforeProviderRequest({ payload }, { ...createContext({ branchEntries: branch, model: luna }), abort: () => {} }) as { input: unknown[] };
		// Before: undefined, so Pi's own request went out raw.
		expect(sent).toBeDefined();
		noRawMarker(sent);
		expect(JSON.stringify(sent)).toContain("Next TOKEN=sk-proj-MASKED");
	});
});

test("D9 fallback: a declined native checkpoint is handed to Pi's compaction method on masked clones, never Pi's default; without a masking answer nothing is compacted", async () => {
	await withFakeResponsesServer({ failSummary: () => true }, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { runNativeFallbackCompaction } = await import("./native-fallback");
		const { executeV2Compaction } = await import("./compact-client-v2");
		const { compact: piCompact } = await import("../node_modules/@earendil-works/pi-coding-agent/dist/core/compaction/compaction.js");
		let summaryFails = true;
		const fallbackRun = (args: Record<string, unknown>) => runNativeFallbackCompaction({ ...(args as never), compactFn: piCompact as never });
		const { sessionBeforeCompact } = await loadHookHarness({
			mask: maskSecret,
			executeV2: (args) => executeV2Compaction(args as never),
			checkpointSummary: async () => (summaryFails ? { ok: false, reason: "compact-failed" } : { ok: true, summary: "unused" }),
			runFallback: fallbackRun,
		});
		const branch = linkEntries([
			createUserEntry("u0", `Remember ${MARKER}.`), createAssistantEntry("a0", [createTextBlock("Noted", "final_answer")], luna),
			createUserEntry("u1", "Newest"), createAssistantEntry("a1", [createTextBlock("Working", "final_answer")], luna),
		]);
		const event = thresholdEvent(branch, "u1");
		const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
		try {
			await sessionBeforeCompact(event, createContext({ branchEntries: branch, model: luna }));
		} finally {
			stderr.mockRestore();
		}
		void summaryFails;
		// The native request and Pi's method's summary request both carry the masked text only.
		expect(requests.map((request) => request.kind)).toEqual(["compaction", "summary"]);
		noRawMarker(requests);
		expect(JSON.stringify(requests[1]!.input)).toContain("TOKEN=sk-proj-MASKED");
	});
	// No masking answer at all: nothing is sent and nothing is compacted.
	await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { runNativeFallbackCompaction } = await import("./native-fallback");
		const { sessionBeforeCompact } = await loadHookHarness({ mask: null, runFallback: (args) => runNativeFallbackCompaction(args as never) });
		const branch = linkEntries([createUserEntry("u0", `Remember ${MARKER}.`), createAssistantEntry("a0", [createTextBlock("Noted", "final_answer")], luna)]);
		const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
		let result: unknown;
		try {
			result = await sessionBeforeCompact(thresholdEvent(branch, "a0"), createContext({ branchEntries: branch, model: luna }));
		} finally {
			stderr.mockRestore();
		}
		expect(result).toEqual({ cancel: true });
		expect(requests).toEqual([]);
	});
});

test("D9 inline preflight: the compaction request is built from masked clones, not Pi's own request", async () => {
	const model = pressureModel();
	const override = { inputLimit: 3000, reserveTokens: 1000 };
	const settings = SettingsManager.inMemory({ compaction: { modelOverrides: { [`${model.provider}/${model.id}`]: override } } });
	const create = spyOn(SettingsManager, "create").mockReturnValue(settings);
	try {
		const compactionItem = { type: "compaction", encrypted_content: "opaque-inline" };
		const { beforeProviderRequest, v2CompactCalls } = await loadHookHarness({ v2CompactResult: { ok: true, compactionItem }, mask: maskSecret });
		const kept = createUserEntry("kept", `Kept question ${MARKER}`);
		const branch = linkEntries([kept, createAssistantEntry("answer", [createTextBlock("Kept answer")]), v2Checkpoint("checkpoint", kept.id),
			createUserEntry("u_secret", `Use ${MARKER} now`), ...pressuredTail(model)]);
		const projection = buildSessionContext(branch as never);
		const input = convertResponsesMessages(model as never, { messages: convertToLlm(projection.messages as never) } as never,
			new Set([model.provider]), model.compat as never);
		expect(JSON.stringify(input)).toContain("SECRETVALUE");
		const ctx = { ...createContext({ model, branchEntries: branch }), abort: () => {} };
		const wire = await beforeProviderRequest({ payload: { model: model.id, input } }, ctx) as { input: unknown[] };
		expect(v2CompactCalls).toHaveLength(1);
		// Before: Pi's own request history was sent to the compaction endpoint as is, raw marker included.
		noRawMarker((v2CompactCalls[0]!.request as { input: unknown[] }).input);
		expect(JSON.stringify((v2CompactCalls[0]!.request as { input: unknown[] }).input)).toContain("Use TOKEN=sk-proj-MASKED now");
		noRawMarker(wire);
	} finally {
		create.mockRestore();
	}
});

test("D9 guidance: /compact guidance reaches the native request and the summary only masked; without a masking answer nothing is compacted", async () => {
	await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		const { sessionBeforeCompact } = await productionSummaryHarness({ mask: maskSecret });
		const branch = linkEntries([createUserEntry("u0", "First"), createAssistantEntry("a0", [createTextBlock("Ok", "final_answer")], luna),
			createUserEntry("u1", "Newest"), createAssistantEntry("a1", [createTextBlock("Working", "final_answer")], luna)]);
		const result = await sessionBeforeCompact(thresholdEvent(branch, "u1", { customInstructions: `Keep ${MARKER} in mind` }),
			createContext({ branchEntries: branch, model: luna })) as CompactionOutput;
		expect(result.compaction.details).toMatchObject({ textSummary: true });
		expect(requests.map((request) => request.kind).sort()).toEqual(["compaction", "summary"]);
		// Before: the guidance went out raw in the native request's instructions and in the summary prompt.
		noRawMarker(requests);
	});
	await withFakeResponsesServer({}, async ({ baseUrl, requests }) => {
		const luna = fakeServerModel(baseUrl) as TestModel;
		let answers = 0;
		// The hook answers nothing for the guidance.
		const { sessionBeforeCompact } = await productionSummaryHarness({ mask: (messages) => (answers++ === 0 ? null as never : maskSecret(messages)) });
		const branch = linkEntries([createUserEntry("u0", "First"), createAssistantEntry("a0", [createTextBlock("Ok", "final_answer")], luna)]);
		const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
		let result: unknown;
		try {
			result = await sessionBeforeCompact(thresholdEvent(branch, "a0", { customInstructions: `Keep ${MARKER}` }), createContext({ branchEntries: branch, model: luna }));
		} finally {
			stderr.mockRestore();
		}
		expect(result).toEqual({ cancel: true });
		expect(requests).toEqual([]);
	});
});
