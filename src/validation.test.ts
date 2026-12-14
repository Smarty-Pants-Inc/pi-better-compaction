import { afterEach, expect, spyOn, test } from "bun:test";
import type { ThinkingContent } from "@earendil-works/pi-ai";
import { convertResponsesMessages } from "@earendil-works/pi-ai/api/openai-responses-shared";
import { buildSessionContext, convertToLlm, SettingsManager } from "@earendil-works/pi-coding-agent";
import { createCheckpointSummaryGenerator, type GenerateCheckpointSummary } from "./checkpoint-summary";
import { registerExtensionRuntime } from "./extension-runtime";
import { inputLimit, refusedBeforeOutput } from "./fitting-prefix";
import { clearRequestContextCache } from "./request-context-cache";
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
	/** Replaces the stub fallback, e.g. with the real runNativeFallbackCompaction. */
	nativeFallback?: (args: Record<string, unknown>) => Promise<unknown>;
	/** Replaces the stub V2 compaction, e.g. with the real executeV2Compaction. */
	executeV2?: (args: Record<string, unknown>) => Promise<unknown>;
	/** Pi's text summary beside a native checkpoint; none when absent. */
	checkpointSummary?: GenerateCheckpointSummary;
	/** A managed launch: the launcher's binding (registration argument) and this launch's route mask. */
	managed?: { binding: unknown; routeMask: unknown };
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
	/** Every registered Pi hook, by event name. */
	hooks: Map<string, HookHandler>;
	/** Custom entries the extension appended through Pi's appendEntry. */
	appended: Array<{ customType: string; data: unknown }>;
}> {
	const anthropicCalls: Array<Record<string, unknown>> = [];
	const appended: Array<{ customType: string; data: unknown }> = [];
	const compactCalls: Array<Record<string, unknown>> = [];
	const v2CompactCalls: Array<Record<string, unknown>> = [];
	const fallbackCalls: Array<Record<string, unknown>> = [];

	const handlers = new Map<string, HookHandler>();
	const offers = new Map<string, (data: unknown) => void>();
	registerExtensionRuntime(
		{
			events: { on: (name: string, handle: (data: unknown) => void) => offers.set(name, handle) },
			on: (eventName: string, handler: HookHandler) => {
				handlers.set(eventName, handler);
			},
			appendEntry: (customType: string, data: unknown) => appended.push({ customType, data }),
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
				if (options.nativeFallback) return (await options.nativeFallback(args)) as never;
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
			...(options.managed ? { readRouteMask: () => options.managed!.routeMask as never } : {}),
			...(options.checkpointSummary ? { generateCheckpointSummary: options.checkpointSummary } : {}),
		},
		options.managed?.binding,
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
		hooks: handlers,
		appended,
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

	expect(result).toBeUndefined();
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
	// The fallback after a failed native attempt is marked as one.
	expect(result.compaction).toEqual({ ...fallbackResult, details: { ...fallbackResult.details, fallback: true, fallbackReason: "non-2xx" } });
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
	// The fallback after a failed native attempt is marked as one.
	expect(result.compaction).toEqual({ ...fallbackResult, details: { ...fallbackResult.details, fallback: true, fallbackReason: "request-failed" } });
});

// ── Claude route: a rejected stored block, and a refused compaction (live run 2026-12-14) ──

/** The Claude route of that run: Sonnet 5.5 through an Anthropic-compatible gateway. */
const claudeRoute: TestModel = {
	provider: "cliproxyapi-anthropic",
	api: "anthropic-messages",
	id: "claude-sonnet-5-5",
	baseUrl: "http://127.0.0.1:47391",
	input: ["text"],
	reasoning: true,
};

const CLAUDE_BLOCK = { type: "compaction", content: "## Progress summary\nKEPT-TOOL-D-42 was returned.", signature: "c2lnLXRhbXBlcmVk" };

/**
 * The error turn each Pi writes when Anthropic answers a request that carries
 * the block with 400 "messages.0.content.0: invalid `signature` in `compaction`
 * block". Pi 91bce9c2 withholds the provider text and fires no
 * after_provider_response for it; Pi 50c8fb1c keeps the SDK message.
 * Both captured from the real pi-ai of each build against that 400.
 */
const REJECTED_BLOCK_TURNS = {
	"Pi 91bce9c2": "Anthropic API error (400)",
	"Pi 50c8fb1c":
		'400 {"type":"error","error":{"type":"invalid_request_error","message":"messages.0.content.0: invalid `signature` in `compaction` block"},"request_id":"req_probe"}',
} as const;

function claudeErrorTurn(errorMessage: string): Record<string, unknown> {
	// The assistant message Pi 91bce9c2 persisted in the run (session D-r4, entry 971bfbd7).
	return {
		role: "assistant", content: [], api: claudeRoute.api, provider: claudeRoute.provider, model: claudeRoute.id,
		usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "error", timestamp: Date.now(), errorMessage, durationMs: 293, recovery: { retryable: false }, thinkingLevel: "high",
	};
}

/** Pi's own Anthropic request for a branch: its converter's messages, text parts only. */
function claudePayload(branchEntries: TestSessionEntry[]): Record<string, unknown> {
	const messages = buildSessionContext(
		branchEntries.map((entry, i) => ({ ...entry, parentId: branchEntries[i - 1]?.id ?? null })) as never,
	).messages;
	return {
		model: claudeRoute.id,
		max_tokens: 128000,
		stream: true,
		system: [{ type: "text", text: "Current instructions v1" }],
		messages: convertToLlm(messages as never).map((message) => ({
			role: message.role === "assistant" ? "assistant" : "user",
			content: (message.content as Array<{ type: string; text?: string }>).filter((part) => part.type === "text")
				.map((part) => ({ type: "text", text: part.text })),
		})),
	};
}

test.each(Object.keys(REJECTED_BLOCK_TURNS) as Array<keyof typeof REJECTED_BLOCK_TURNS>)(
	"recorded failure, live Claude run 2026-12-14 row 4: after the provider rejects a stored block (%s), the next request omits it, the decline is recorded, and nothing loops",
	async (pi) => {
		const { beforeProviderRequest, hooks, appended } = await loadHookHarness();
		const kept = createUserEntry("kept", "Step D-G. Reply with the tool string.");
		const compaction: TestSessionEntry = {
			type: "compaction",
			id: "cmp_claude",
			timestamp: nextTimestamp(),
			summary: CLAUDE_BLOCK.content,
			firstKeptEntryId: kept.id,
			tokensBefore: 40503,
			details: createNativeCompactionDetails({
				provider: claudeRoute.provider, api: claudeRoute.api, model: claudeRoute.id, baseUrl: claudeRoute.baseUrl,
				compactedWindow: [CLAUDE_BLOCK], compactResponseId: "msg_011Ci1SAhbiQFYFMcFMV2dVY",
			}, ANTHROPIC_COMPACTION_STRATEGY),
		};
		const prompt = createUserEntry("u_r4a", "Step D-R4a (reopened session). Without calling any tool, reply with exactly: OK-R4a-D");
		const branch: TestSessionEntry[] = [kept, compaction, prompt];
		const ctx = () => createContext({ branchEntries: branch, model: claudeRoute });
		const carriesBlock = (payload: unknown) =>
			JSON.stringify((payload as { messages?: unknown[] } | undefined)?.messages?.[0] ?? null).includes(CLAUDE_BLOCK.signature);

		// The request carries the stored block, as in the run.
		const first = await beforeProviderRequest({ payload: claudePayload(branch) }, ctx());
		expect(carriesBlock(first)).toBe(true);

		// Anthropic answers 400; on Pi 91bce9c2 no after_provider_response fires, so only turn_end sees it.
		const failed = { type: "message", id: "a_r4a", timestamp: nextTimestamp(), message: claudeErrorTurn(REJECTED_BLOCK_TURNS[pi]) } as TestSessionEntry;
		branch.push(failed);
		const boundary = await hooks.get("turn_end")!({
			type: "turn_end", turnIndex: 0, message: failed.message, toolResults: [], messageEntryId: failed.id,
			toolResultEntryIds: [], outcome: "error", entries: [], continue: false,
		}, ctx()) as { entries?: Array<Record<string, unknown>> } | undefined;
		for (const [index, entry] of (boundary?.entries ?? []).entries()) {
			branch.push({ ...entry, id: `boundary_${index}`, timestamp: nextTimestamp() } as never);
		}

		// One resend, without the block (Pi's plain summary goes first instead), and the decline is
		// recorded with its reason, in an unmanaged launch too. Observed together, in Pi's order.
		const settle = await hooks.get("agent_before_settle")!({}, ctx());
		const resendPayload = claudePayload(branch);
		const resend = await beforeProviderRequest({ payload: resendPayload }, ctx());
		const decisions = [...(boundary?.entries ?? []).map((entry) => entry.data), ...appended.map((entry) => entry.data)]
			.filter((data) => (data as { reason?: string } | undefined)?.reason === "rejected-by-provider");
		expect({ resendCarriesBlock: carriesBlock(resend ?? resendPayload), settle, decisions }).toEqual({
			resendCarriesBlock: false,
			settle: { continue: true },
			decisions: [expect.objectContaining({
				path: "request", decision: "declined", reason: "rejected-by-provider", compactionEntryId: compaction.id,
			})],
		});
		expect(JSON.stringify((resendPayload.messages as unknown[])[0])).toContain("KEPT-TOOL-D-42");

		// If the plain request fails with a 400 too, nothing retries again.
		expect(await hooks.get("turn_end")!({
			type: "turn_end", turnIndex: 0, message: claudeErrorTurn(REJECTED_BLOCK_TURNS[pi]), toolResults: [],
			messageEntryId: "a_r4a_resend", toolResultEntryIds: [], outcome: "error", entries: [], continue: false,
		}, ctx())).toBeUndefined();
		expect(await hooks.get("agent_before_settle")!({}, ctx())).toBeUndefined();
		// The next user turn stays on the plain summary.
		branch.push(createUserEntry("u_r4b", "Step D-R4b (reopened session). Without calling any tool, reply with exactly: OK-R4b-D"));
		expect(carriesBlock(await beforeProviderRequest({ payload: claudePayload(branch) }, ctx()))).toBe(false);
	},
);

test("recorded failure, live Claude run 2026-12-14 row 3: a refused Claude compaction is recorded, warned without a UI, and its local summary is marked as a fallback", async () => {
	const { runNativeFallbackCompaction } = await import("./native-fallback");
	const summarizedWith: unknown[] = [];
	const { sessionBeforeCompact, appended } = await loadHookHarness({
		// The gateway refused the summary request: the 400 pi-ai reports on Pi 91bce9c2.
		anthropicCompactResult: { ok: false, reason: "request-failed", status: 400, errorMessage: "Anthropic API error (400)" },
		// The run's config sets no compaction model; Pi's own compact() writes the summary.
		nativeFallback: (args) => runNativeFallbackCompaction({
			...(args as unknown as Parameters<typeof runNativeFallbackCompaction>[0]),
			compactFn: (async (preparation: { firstKeptEntryId: string; tokensBefore: number }, model: unknown) => {
				summarizedWith.push(model);
				return {
					summary: "## Goal\nLocal summary of the refused compaction.",
					firstKeptEntryId: preparation.firstKeptEntryId,
					tokensBefore: preparation.tokensBefore,
					details: { readFiles: [], modifiedFiles: [] },
				};
			}) as never,
		}),
	});
	const user = createUserEntry("u_r3", "Step D-R3load. Read the file.");
	const event = {
		type: "session_before_compact",
		reason: "manual",
		willRetry: false,
		signal: new AbortController().signal,
		customInstructions: undefined,
		preparation: {
			tokensBefore: 51754, firstKeptEntryId: user.id, previousSummary: undefined,
			messagesToSummarize: [toReplayMessage(user)], turnPrefixMessages: [],
		},
	};
	const stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
	let result: { compaction?: { summary: string; details: Record<string, unknown> } } | undefined;
	let warned = "";
	try {
		// No UI (print or RPC without a UI): the warning must still be emitted.
		result = await sessionBeforeCompact(event, createContext({ branchEntries: [user], model: claudeRoute })) as typeof result;
		warned = stderr.mock.calls.map((call) => String(call[0])).join("");
	} finally {
		stderr.mockRestore();
	}

	// The compaction Pi records is not passed off as native: it is marked as a fallback.
	expect(result?.compaction?.details).toMatchObject({ fallback: true, fallbackReason: "request-failed" });
	expect(result?.compaction?.summary).toContain("Local summary");
	expect(summarizedWith).toEqual([claudeRoute]);
	// A content-free session entry reports it, in every mode.
	expect(appended).toEqual([{
		customType: "pi-better-compaction.compaction-fallback",
		data: {
			v: 1, reason: "request-failed", provider: claudeRoute.provider, api: claudeRoute.api, model: claudeRoute.id,
			status: 400, via: "current-model",
		},
	}]);
	expect(warned).toContain("native compaction refused (HTTP 400); used a local summary by cliproxyapi-anthropic/claude-sonnet-5-5");
});

/** The launcher's binding for claudeRoute, and the route mask it writes for that launch. */
const CLAUDE_BINDING = {
	v: 1, provider: claudeRoute.provider, api: "anthropic-messages", model: claudeRoute.id, broker: claudeRoute.baseUrl,
	tag: `pbc-route/v1/${"a".repeat(64)}`,
} as const;
const CLAUDE_MANAGED = { binding: CLAUDE_BINDING, routeMask: { kind: "present", expected: { kind: "valid", binding: CLAUDE_BINDING } } };

test.each([
	["manual", "rpc"],
	["manual", "tui"],
	["threshold", "rpc"],
] as const)("caught failure: a managed Claude %s compaction whose native summary is refused (%s mode) cancels before any local summary, unless it is automatic", async (reason, mode) => {
	const { runNativeFallbackCompaction } = await import("./native-fallback");
	// Every summary request the local fallback would send through the current model.
	const summaryRequests: unknown[] = [];
	const ui: string[] = [];
	const { sessionBeforeCompact, anthropicCalls, fallbackCalls, appended, hooks } = await loadHookHarness({
		managed: CLAUDE_MANAGED,
		anthropicCompactResult: { ok: false, reason: "request-failed", status: 400, errorMessage: `400 ${PLANTED_PROVIDER_TEXT}` },
		nativeFallback: (args) => runNativeFallbackCompaction({
			...(args as unknown as Parameters<typeof runNativeFallbackCompaction>[0]),
			compactFn: (async (preparation: { firstKeptEntryId: string; tokensBefore: number }, model: unknown) => {
				summaryRequests.push(model);
				return { summary: "## Goal\nLocal summary.", firstKeptEntryId: preparation.firstKeptEntryId, tokensBefore: preparation.tokensBefore, details: {} };
			}) as never,
		}),
	});
	const user = createUserEntry("u_managed", "Step D-R3load. Read the file.");
	const base = createContext({ branchEntries: [user], model: claudeRoute });
	const ctx = {
		...base,
		// Pi's RPC mode has a UI whose notifications a driver may drop.
		hasUI: true, mode, ui: { notify: (text: string) => ui.push(text) },
		sessionManager: { ...base.sessionManager, getSessionId: () => `session-managed-${reason}-${mode}` },
	};
	const event = { ...refusedCompactEvent(user), reason };
	try {
		const { result, stderr } = await withStderr(() => sessionBeforeCompact(event, ctx));
		// The bound route was used: the native summary request went out once and was refused.
		expect(anthropicCalls).toHaveLength(1);
		expect(`${ui.join("\n")}\n${stderr}\n${JSON.stringify(appended)}`).not.toContain(PLANTED_PROVIDER_TEXT);
		const record = { v: 1, reason: "request-failed", provider: claudeRoute.provider, api: claudeRoute.api, model: claudeRoute.id, status: 400 };
		const fallbackEntries = appended.filter((entry) => entry.customType === "pi-better-compaction.compaction-fallback");
		if (reason === "manual") {
			// The driver's signed-only guard would discard a local summary: cancel before writing one.
			expect(result).toEqual({ cancel: true });
			expect(fallbackCalls).toHaveLength(0);
			expect(summaryRequests).toHaveLength(0);
			expect(fallbackEntries).toEqual([{ customType: "pi-better-compaction.compaction-fallback", data: { ...record, via: "cancelled" } }]);
			expect(ui.join("\n")).toContain("native compaction refused (HTTP 400); compaction cancelled, no local summary written");
		} else {
			// Automatic compaction keeps the marked local summary.
			expect((result as { compaction?: { details?: unknown } }).compaction?.details).toMatchObject({ fallback: true, fallbackReason: "request-failed" });
			expect(summaryRequests).toEqual([claudeRoute]);
			expect(fallbackEntries).toEqual([{ customType: "pi-better-compaction.compaction-fallback", data: { ...record, via: "current-model" } }]);
		}
		// RPC mode: the warning also goes to stderr, content-free; a terminal UI shows it alone.
		if (mode === "rpc") expect(stderr).toContain("pi-better-compaction: warning: native compaction refused (HTTP 400); ");
		else expect(stderr).toBe("");
	} finally {
		await hooks.get("session_shutdown")?.({}, ctx);
	}
});

/** Provider error text the warnings must never carry (a Responses error body can hold anything). */
const PLANTED_PROVIDER_TEXT = "PLANTED-PROVIDER-TEXT-9c41";
const copilotRoute: TestModel = { ...defaultModel, provider: "github-copilot", id: "gpt-6-astra", baseUrl: "https://api.individual.githubcopilot.com" };

function refusedCompactEvent(user: TestSessionEntry) {
	return {
		type: "session_before_compact", reason: "threshold", willRetry: false, signal: new AbortController().signal, customInstructions: undefined,
		preparation: { tokensBefore: 51754, firstKeptEntryId: user.id, previousSummary: undefined, messagesToSummarize: [toReplayMessage(user)], turnPrefixMessages: [] },
	};
}

/** Runs a hook with stderr captured; returns its result and every warning line written there. */
async function withStderr<T>(run: () => Promise<T>): Promise<{ result: T; stderr: string }> {
	const spy = spyOn(process.stderr, "write").mockImplementation(() => true);
	try {
		const result = await run();
		return { result, stderr: spy.mock.calls.map((call) => String(call[0])).join("") };
	} finally {
		spy.mockRestore();
	}
}

test.each([
	["Anthropic", claudeRoute, { anthropicCompactResult: { ok: false, reason: "request-failed", status: 400, errorMessage: `400 {"type":"error","error":{"message":"${PLANTED_PROVIDER_TEXT}"}}` } }],
	["Responses", copilotRoute, { v2CompactResult: { ok: false, reason: "non-2xx", status: 400, errorMessage: `{"error":{"message":"${PLANTED_PROVIDER_TEXT}","param":"input"}}` } }],
] as const)("a refused %s compaction warns with a fixed reason and status, never the provider's error text, in the UI and on stderr", async (_route, model, refusal) => {
	const { runNativeFallbackCompaction } = await import("./native-fallback");
	const user = createUserEntry("u_bounded", "Step D-R3load. Read the file.");
	for (const fallbackFails of [false, true]) {
		for (const withUI of [true, false]) {
			const ui: string[] = [];
			const { sessionBeforeCompact, appended } = await loadHookHarness({
				...refusal,
				nativeFallback: (args) => runNativeFallbackCompaction({
					...(args as unknown as Parameters<typeof runNativeFallbackCompaction>[0]),
					compactFn: (async (preparation: { firstKeptEntryId: string; tokensBefore: number }) => {
						// The current model's own request can fail with provider text too.
						if (fallbackFails) throw new Error(`400 ${PLANTED_PROVIDER_TEXT}`);
						return { summary: "## Goal\nLocal summary.", firstKeptEntryId: preparation.firstKeptEntryId, tokensBefore: preparation.tokensBefore, details: {} };
					}) as never,
				}),
			});
			const base = createContext({ branchEntries: [user], model });
			const ctx = withUI ? { ...base, hasUI: true, ui: { notify: (text: string) => ui.push(text) } } : base;
			const { result, stderr } = await withStderr(() => sessionBeforeCompact(refusedCompactEvent(user), ctx));
			const warned = withUI ? ui.join("\n") : stderr;
			const where = `${fallbackFails ? "failed" : "current-model"} fallback, ${withUI ? "UI" : "stderr"}`;

			expect({ where, leaked: `${ui.join("\n")}\n${stderr}\n${JSON.stringify(appended)}`.includes(PLANTED_PROVIDER_TEXT) })
				.toEqual({ where, leaked: false });
			if (fallbackFails) {
				// Pi's own compaction runs after the hook and may fail too: a handoff is reported, never a summary.
				expect(warned).toContain("native compaction refused (HTTP 400); handing off to Pi's default compaction; any summary it writes is local, not a native checkpoint");
				expect(warned).not.toContain("used a local summary");
				// The secondary warning names only the reason code.
				if (withUI) expect(warned).toContain(`compaction model "${model.provider}/${model.id}" unusable (compact-failed); handing off to pi's default compaction`);
				expect(result).toBeUndefined();
				expect(appended.map((entry) => (entry.data as { via?: string }).via)).toEqual(["pi-default"]);
			} else {
				expect(warned).toContain("native compaction refused (HTTP 400); used a local summary by ");
				expect((result as { compaction?: { details?: unknown } }).compaction?.details).toMatchObject({ fallback: true });
			}
		}
	}
});

test.each(["refuses", "throws"] as const)("a Responses route whose credential lookup %s is a failed native compaction: the fallback is marked, recorded and warned", async (mode) => {
	const { runNativeFallbackCompaction } = await import("./native-fallback");
	const fallbackModel = { provider: "openai", id: "gpt-5-mini-fallback", api: "openai-responses", baseUrl: "https://api.openai.com/v1" };
	const user = createUserEntry("u_auth", "Summarize the work so far.");
	const run = async (model: TestModel) => {
		const summarizedWith: unknown[] = [];
		const harness = await loadHookHarness({
			config: { compactionModel: `${fallbackModel.provider}/${fallbackModel.id}` },
			nativeFallback: (args) => runNativeFallbackCompaction({
				...(args as unknown as Parameters<typeof runNativeFallbackCompaction>[0]),
				compactFn: (async (preparation: { firstKeptEntryId: string; tokensBefore: number }, used: unknown) => {
					summarizedWith.push(used);
					return { summary: "## Goal\nConfigured-model summary.", firstKeptEntryId: preparation.firstKeptEntryId, tokensBefore: preparation.tokensBefore, details: {} };
				}) as never,
			}),
		});
		const base = createContext({ branchEntries: [user], model, registryModels: [fallbackModel] });
		const ctx = {
			...base,
			modelRegistry: {
				...base.modelRegistry,
				// The session model's credential is unusable (an expired OAuth token); the configured model's is fine.
				getApiKeyAndHeaders: async (target: { provider: string }) => {
					if (target.provider !== model.provider) return { ok: true, apiKey: "sk-fallback" };
					if (mode === "throws") throw new Error(`token refresh failed: ${PLANTED_PROVIDER_TEXT}`);
					return { ok: false, error: `token refresh failed: ${PLANTED_PROVIDER_TEXT}` };
				},
			},
		};
		const { result, stderr } = await withStderr(() => harness.sessionBeforeCompact(refusedCompactEvent(user), ctx));
		return { result: result as { compaction?: { details?: Record<string, unknown> } } | undefined, stderr, appended: harness.appended, summarizedWith, v2: harness.v2CompactCalls };
	};

	const failed = await run(copilotRoute);
	expect(failed.v2).toHaveLength(0);
	expect(failed.summarizedWith).toEqual([fallbackModel]);
	expect(failed.result?.compaction?.details).toMatchObject({ fallback: true, fallbackReason: "auth-failed" });
	expect(failed.appended).toEqual([{
		customType: "pi-better-compaction.compaction-fallback",
		data: { v: 1, reason: "auth-failed", provider: copilotRoute.provider, api: copilotRoute.api, model: copilotRoute.id, status: null, via: "configured-model" },
	}]);
	expect(failed.stderr).toContain("native compaction could not authenticate; used a local summary by openai/gpt-5-mini-fallback");
	expect(failed.stderr).not.toContain(PLANTED_PROVIDER_TEXT);

	// An API without native compaction is an intentional skip, not a failure: nothing is recorded or marked.
	const skipped = await run({ ...copilotRoute, api: "openai-completions" });
	expect(skipped.result?.compaction?.details).not.toHaveProperty("fallback");
	expect(skipped.appended).toEqual([]);
	expect(skipped.stderr).toBe("");
});

test.each(["current model", "configured model"] as const)("after a refused Copilot compaction, the %s fallback summarizes at the endpoint the credential resolves to", async (writer) => {
	const { runNativeFallbackCompaction } = await import("./native-fallback");
	const authBaseUrl = "https://api.enterprise.githubcopilot.com";
	const configured = { ...copilotRoute, id: "gpt-6-mini" };
	const user = createUserEntry("u_endpoint", "Record the code from the assistant.");
	const calls: Array<{ baseUrl?: string; id?: string; apiKey?: string; headers?: unknown }> = [];
	const { sessionBeforeCompact, v2CompactCalls, appended } = await loadHookHarness({
		v2CompactResult: { ok: false, reason: "non-2xx", status: 400 },
		config: writer === "configured model" ? { compactionModel: `${configured.provider}/${configured.id}` } : {},
		nativeFallback: (args) => runNativeFallbackCompaction({
			...(args as unknown as Parameters<typeof runNativeFallbackCompaction>[0]),
			compactFn: (async (preparation: { firstKeptEntryId: string; tokensBefore: number }, used: { baseUrl?: string; id?: string }, apiKey?: string, headers?: unknown) => {
				calls.push({ baseUrl: used.baseUrl, id: used.id, apiKey, headers });
				return { summary: "## Goal\nLocal summary.", firstKeptEntryId: preparation.firstKeptEntryId, tokensBefore: preparation.tokensBefore, details: {} };
			}) as never,
		}),
	});
	const base = createContext({ branchEntries: [user], model: copilotRoute, registryModels: [configured] });
	const ctx = {
		...base,
		modelRegistry: {
			...base.modelRegistry,
			// The Individual model's OAuth credential resolves to the Enterprise deployment.
			getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "copilot-token", headers: { "Copilot-Integration-Id": "vscode-chat", "x-drop": null }, baseUrl: authBaseUrl }),
		},
	};
	const { result } = await withStderr(() => sessionBeforeCompact(refusedCompactEvent(user), ctx));

	// The native attempt and its fallback go to the same deployment.
	expect((v2CompactCalls[0].runtime as { responsesUrl: string }).responsesUrl).toBe(`${authBaseUrl}/responses`);
	expect(calls).toEqual([{
		baseUrl: authBaseUrl,
		id: writer === "configured model" ? configured.id : copilotRoute.id,
		apiKey: "copilot-token",
		headers: { "Copilot-Integration-Id": "vscode-chat" },
	}]);
	expect((result as { compaction?: { details?: unknown } }).compaction?.details).toMatchObject({ fallback: true, fallbackReason: "non-2xx" });
	expect(appended.map((entry) => (entry.data as { via?: string }).via)).toEqual([writer === "configured model" ? "configured-model" : "current-model"]);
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

// The recorded register-loss shape on gpt-6-luna (openai-responses, one native compaction): a made-up decision register
// early in the session, then large filler. The provider's opaque compaction item does not carry the register, and
// the newest filler fills the retained-message budget, so without a text summary the register is gone.
const DECISION_REGISTER = "TEST decision register: R1-017=48213; R1-042=90577; R1-063=11408";
const SUMMARY_FRAME = "The conversation history before this point was compacted into the following summary";

test("recorded failure, register loss on an openai-responses route: Pi's text summary of the compacted range sits beside the opaque item, so the next request still carries the decision register", async () => {
	const { runNativeFallbackCompaction } = await import("./native-fallback");
	const { executeV2Compaction } = await import("./compact-client-v2");
	const { compact: piCompact } = await import("../node_modules/@earendil-works/pi-coding-agent/dist/core/compaction/compaction.js");
	const requests: Array<{ kind: "compaction" | "summary"; input: unknown[] }> = [];
	const sse = (events: unknown[]) => new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""), {
		headers: { "content-type": "text/event-stream" },
	});
	const usage = { input_tokens: 100, output_tokens: 20, total_tokens: 120 };
	// A fake Responses server: compaction_trigger gets an opaque item without the register; any other request is
	// Pi's summary request, and the fake model keeps the register it was shown.
	const server = Bun.serve({
		port: 0,
		async fetch(request) {
			const { input } = await request.json() as { input: unknown[] };
			if ((input.at(-1) as { type?: string } | undefined)?.type === "compaction_trigger") {
				requests.push({ kind: "compaction", input });
				return sse([
					{ type: "response.output_item.done", output_index: 0, item: { type: "compaction", id: "cmp_register", encrypted_content: "opaque-no-register" } },
					{ type: "response.completed", response: { id: "resp_cmp", status: "completed", usage } },
				]);
			}
			requests.push({ kind: "summary", input });
			const text = `## Goal\nTEST run.\n\n## Decisions\n${JSON.stringify(input).includes(DECISION_REGISTER) ? DECISION_REGISTER : "none"}`;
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
		const luna = {
			provider: "cliproxyapi", api: "openai-responses", id: "gpt-6-luna", baseUrl: `http://127.0.0.1:${server.port}/v1`,
			input: ["text"], reasoning: true, contextWindow: 272_000, maxTokens: 128_000,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		};
		const { sessionBeforeCompact, beforeProviderRequest } = await loadHookHarness({
			executeV2: (args) => executeV2Compaction(args as never),
			// Pi's real compact() (the package entry is mocked in tests), writing through the fake server.
			checkpointSummary: createCheckpointSummaryGenerator((args) => runNativeFallbackCompaction({ ...args, compactFn: piCompact as never })),
		});
		const branch: TestSessionEntry[] = [
			createUserEntry("seed", "TEST seed. Save the register, then acknowledge each filler."),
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
		const firstKept = branch.findIndex((entry) => entry.id === "k3");
		const event = {
			type: "session_before_compact", reason: "threshold", willRetry: false,
			signal: new AbortController().signal, customInstructions: undefined,
			preparation: {
				firstKeptEntryId: "k3", tokensBefore: 124_145, previousSummary: undefined,
				messagesToSummarize: branch.slice(0, firstKept).map(toReplayMessage), turnPrefixMessages: [], isSplitTurn: false,
				fileOps: { read: new Set(), written: new Set(), edited: new Set() },
				settings: { enabled: true, reserveTokens: 160_000, keepRecentTokens: 20_000 },
			},
		};
		const result = await sessionBeforeCompact(event, createContext({ branchEntries: branch, model: luna })) as {
			compaction: { summary: string; firstKeptEntryId: string; tokensBefore: number; details: Record<string, unknown> & { compactedWindow: unknown[] } };
		};

		// The next request, as Pi sends it and the extension rewrites it.
		const entry: TestSessionEntry = { type: "compaction", id: "cp_register", timestamp: nextTimestamp(), ...result.compaction } as never;
		const next = [...branch, entry, createUserEntry("recall", "What is the exact value of R1-042?")];
		const payload = await buildPiReplayPayload({
			model: luna as never, instructions: "instructions", freshPreamble: "fresh", branchEntries: next, compactionEntry: entry,
		});
		const sent = (await beforeProviderRequest({ payload }, createContext({ branchEntries: next, model: luna })) as { input: unknown[] }).input;
		const summaryAt = sent.findIndex((item) => JSON.stringify(item).includes(SUMMARY_FRAME));
		const itemAt = sent.findIndex((item) => (item as { type?: string }).type === "compaction");
		// RED before the fix: the next request carried the opaque item and the newest filler, no text summary, no register.
		expect({ summaryThenItem: summaryAt >= 0 && itemAt > summaryAt, register: JSON.stringify(sent).includes(DECISION_REGISTER) })
			.toEqual({ summaryThenItem: true, register: true });
		expect(sent.slice(1)).toEqual(result.compaction.details.compactedWindow.concat(sent.slice(-1)));

		// Pi's own summary message, as Pi shows it, opens the window before the retained messages and the opaque
		// item; the details record it by size and position. The newest filler fills what the summary leaves.
		const summary = `## Goal\nTEST run.\n\n## Decisions\n${DECISION_REGISTER}`;
		const window = result.compaction.details.compactedWindow;
		const [summaryItem] = await serializeResponsesInput(luna as never, [{ role: "compactionSummary", summary, tokensBefore: 0, timestamp: 0 }]);
		expect(window[0]).toEqual(summaryItem);
		expect(window.at(-1)).toEqual({ type: "compaction", id: "cmp_register", encrypted_content: "opaque-no-register" });
		expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryChars: summary.length, textSummaryIndex: 0 });
		expect(result.compaction.details.textSummaryReason).toBeUndefined();
		expect(JSON.stringify(window.slice(1))).not.toContain(DECISION_REGISTER);
		expect(JSON.stringify(window.slice(1))).toContain("TEST filler K4");
		// The entry's summary is the same text, so Pi's next compaction updates it and another model can read it.
		expect(result.compaction.summary).toBe(summary);
		// The native request is unchanged: the whole history, no summary.
		const native = requests.filter((request) => request.kind === "compaction");
		expect(native).toHaveLength(1);
		expect(native[0]!.input).toEqual([
			...JSON.parse(JSON.stringify(await serializeResponsesInput(luna as never, branch.map(toReplayMessage)))),
			{ type: "compaction_trigger" },
		]);
		// One summary request, at the same endpoint, over the whole compacted range: Pi's summarized and kept messages.
		const summaries = requests.filter((request) => request.kind === "summary");
		expect(summaries).toHaveLength(1);
		expect(JSON.stringify(summaries[0]!.input)).toContain(DECISION_REGISTER);
		expect(JSON.stringify(summaries[0]!.input)).toContain("TEST filler K4");
	} finally {
		server.stop(true);
	}
});

test("a native compaction whose text summary fails stays native-only, records why, and warns once per reason", async () => {
	const item = { type: "compaction", id: "cmp_only", encrypted_content: "opaque" };
	const runs: Array<Record<string, unknown>> = [];
	const { sessionBeforeCompact, fallbackCalls } = await loadHookHarness({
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
	const results: Array<{ compaction: { summary: string; details: Record<string, unknown> & { compactedWindow: unknown[] } } }> = [];
	let warned: string[] = [];
	try {
		for (let i = 0; i < 2; i++) results.push(await sessionBeforeCompact(event(), createContext({ branchEntries: [user] })) as never);
		warned = stderr.mock.calls.map((call) => String(call[0]));
	} finally {
		stderr.mockRestore();
	}
	// The native placeholder is never handed to Pi as a summary to update.
	expect((runs[0]!.event as { preparation: { previousSummary?: string } }).preparation.previousSummary).toBeUndefined();
	for (const result of results) {
		expect(result.compaction.details).toMatchObject({ textSummary: false, textSummaryReason: "compact-failed" });
		expect(result.compaction.details.textSummaryChars).toBeUndefined();
		expect(result.compaction.details.compactedWindow).toEqual([...await serializeResponsesInput(defaultModel, [toReplayMessage(user)]), item]);
		expect(result.compaction.summary).toBe(NATIVE_COMPACTION_FALLBACK_SUMMARY);
	}
	// The provider's checkpoint is committed, not discarded for a second summary attempt.
	expect(fallbackCalls).toHaveLength(0);
	const textWarnings = warned.filter((line) => line.includes("without a text summary"));
	expect(textWarnings).toEqual(["pi-better-compaction: warning: native compaction kept without a text summary (compact-failed); earlier details rely on the provider's checkpoint\n"]);
	expect(warned.join("")).not.toContain("PROVIDER TEXT");
});

test("the text summary takes the retained budget first; the newest messages get what is left", async () => {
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
	}, createContext({ branchEntries: branch })) as { compaction: { details: Record<string, unknown> & { compactedWindow: unknown[] } } };
	const [summaryItem] = await serializeResponsesInput(defaultModel, [{ role: "compactionSummary", summary, tokensBefore: 0, timestamp: 0 }]);
	const [k4Item] = await serializeResponsesInput(defaultModel, [toReplayMessage(branch[3]!)]);
	expect(result.compaction.details.compactedWindow).toEqual([summaryItem, k4Item, item]);
	expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0, newestUserIndex: 1, textSummaryChars: 200_000 });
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
	Object.assign(previous.details!, { newestUserIndex: 1, textSummary: true, textSummaryChars: 20, textSummaryIndex: 0 });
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
	}, createContext({ branchEntries: [u1, previous, u2, a2] })) as { compaction: { summary: string; details: Record<string, unknown> & { compactedWindow: unknown[] } } };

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
	expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0, newestUserIndex: 2 });
	expect(result.compaction.summary).toBe("NEW SUMMARY R1-001=5 R1-002=6");
});

// A Responses SSE body, for the fake servers below.
const sseBody = (events: unknown[]) => new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""), {
	headers: { "content-type": "text/event-stream" },
});
const sseUsage = { input_tokens: 100, output_tokens: 20, total_tokens: 120 };
function sseText(id: string, text: string) {
	const item = { type: "message", id: `msg_${id}`, role: "assistant", status: "completed", content: [{ type: "output_text", text, annotations: [] }] };
	return sseBody([
		{ type: "response.created", response: { id } },
		{ type: "response.output_item.added", output_index: 0, item: { ...item, status: "in_progress", content: [] } },
		{ type: "response.output_text.delta", output_index: 0, content_index: 0, delta: text },
		{ type: "response.output_item.done", output_index: 0, item },
		{ type: "response.completed", response: { id, status: "completed", usage: sseUsage } },
	]);
}

test("a claimed native attempt never sends the history to a configured compaction model: not on a delayed refusal, and its text summary is written by the current model once the item arrives", async () => {
	const { runNativeFallbackCompaction } = await import("./native-fallback");
	const { executeV2Compaction } = await import("./compact-client-v2");
	const { compact: piCompact } = await import("../node_modules/@earendil-works/pi-coding-agent/dist/core/compaction/compaction.js");
	// Every request each server receives, in arrival order.
	const nativeRoute: string[] = [];
	const fallbackRoute: string[] = [];
	let refuse = true;
	// Set when the configured compaction model's credential is looked up, i.e. a request to it is being prepared;
	// resolved when that request reaches its server. A refusal is delayed until such a request has arrived.
	let fallbackPrepared = false;
	let fallbackArrived!: () => void;
	const arrived = new Promise<void>((resolve) => { fallbackArrived = resolve; });
	const fallbackServer = Bun.serve({
		port: 0,
		async fetch(request) {
			await request.json();
			fallbackRoute.push("summary");
			fallbackArrived();
			return sseText("resp_fallback", "## Goal\nFALLBACK MODEL SUMMARY");
		},
	});
	const nativeServer = Bun.serve({
		port: 0,
		async fetch(request) {
			const { input } = await request.json() as { input: unknown[] };
			if ((input.at(-1) as { type?: string } | undefined)?.type !== "compaction_trigger") {
				nativeRoute.push("summary");
				return sseText("resp_current", "## Goal\nCURRENT MODEL SUMMARY");
			}
			nativeRoute.push("compaction");
			if (!refuse) {
				return sseBody([
					{ type: "response.output_item.done", output_index: 0, item: { type: "compaction", id: "cmp_claimed", encrypted_content: "opaque" } },
					{ type: "response.completed", response: { id: "resp_cmp", status: "completed", usage: sseUsage } },
				]);
			}
			if (fallbackPrepared) await arrived;
			return new Response(JSON.stringify({ error: { message: "refused", type: "invalid_request_error" } }), {
				status: 400, headers: { "content-type": "application/json" },
			});
		},
	});
	try {
		const model = {
			...defaultModel, baseUrl: `http://127.0.0.1:${nativeServer.port}/v1`, contextWindow: 272_000, maxTokens: 128_000,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		};
		const summarizer = { ...model, provider: "acme", id: "summarizer", baseUrl: `http://127.0.0.1:${fallbackServer.port}/v1` };
		const { sessionBeforeCompact, fallbackCalls } = await loadHookHarness({
			config: { compactionModel: "acme/summarizer" },
			executeV2: (args) => executeV2Compaction(args as never),
			// The production generator over the production fallback runner, with Pi's real compact() (the package
			// entry is mocked in tests) writing through the fake servers.
			checkpointSummary: createCheckpointSummaryGenerator((args) => runNativeFallbackCompaction({ ...args, compactFn: piCompact as never })),
		});
		const branch = [
			createUserEntry("u1", "TEST first instruction"),
			createAssistantEntry("a1", [createTextBlock("DONE", "final_answer")], model),
			createUserEntry("u2", "TEST second instruction"),
		];
		const base = createContext({ branchEntries: branch, model, registryModels: [summarizer] });
		const ctx = {
			...base,
			modelRegistry: {
				...base.modelRegistry,
				getApiKeyAndHeaders: async (target: { provider: string }) => {
					if (target.provider === "acme") fallbackPrepared = true;
					return { ok: true, apiKey: "sk-test-native-compaction" };
				},
			},
		};
		const event = () => ({
			reason: "threshold", willRetry: false, signal: new AbortController().signal, customInstructions: undefined,
			preparation: {
				firstKeptEntryId: "u2", tokensBefore: 100_000, previousSummary: undefined,
				messagesToSummarize: branch.slice(0, 2).map(toReplayMessage), turnPrefixMessages: [], isSplitTurn: false,
				fileOps: { read: new Set(), written: new Set(), edited: new Set() },
				settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 },
			},
		});

		// The native route refuses, late. No other model received the history, and no summary was written.
		expect(await sessionBeforeCompact(event(), ctx)).toEqual({ nativeFailure: "native_refused" });
		// RED before the fix: the summary request went to the configured model while the native one was pending.
		expect({ fallbackPrepared, fallbackRoute, nativeRoute }).toEqual({ fallbackPrepared: false, fallbackRoute: [], nativeRoute: ["compaction"] });
		expect(fallbackCalls).toHaveLength(0);

		// The native route answers: the text summary follows the item, on the current model at the native endpoint.
		refuse = false;
		const result = await sessionBeforeCompact(event(), ctx) as { compaction: { summary: string; details: Record<string, unknown> & { compactedWindow: unknown[] } } };
		expect({ fallbackPrepared, fallbackRoute, nativeRoute }).toEqual({
			fallbackPrepared: false, fallbackRoute: [], nativeRoute: ["compaction", "compaction", "summary"],
		});
		expect(result.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
		expect(result.compaction.summary).toBe("## Goal\nCURRENT MODEL SUMMARY");
		expect(fallbackCalls).toHaveLength(0);
	} finally {
		nativeServer.stop(true);
		fallbackServer.stop(true);
	}
});

test("a tool turn that fits once an older optional message is dropped is compacted, not refused", async () => {
	// A 128,000-token route. The older message (75k chars) and the newest page (175k chars) both fit the 65,536
	// retained budget (~62,500 tokens), but beside the complete tool group (~210k chars) the split replay is
	// ~131k tokens by the request estimate. Without the older message it is ~110k and fits.
	const { sessionBeforeCompact, beforeProviderRequest, v2CompactCalls } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_fit", encrypted_content: "opaque" } },
	});
	const model = { ...defaultModel, contextWindow: 128_000, maxTokens: 32_000 };
	const page = "TEST latest page\n" + "row 7; ".repeat(25_000);
	const calls = [1, 2, 3].map((n) => createToolCallBlock(`call_fit${n}`, "read", { path: `part${n}.txt` }));
	const branch: TestSessionEntry[] = [
		createUserEntry("older", "TEST older notes\n" + "o".repeat(75_000)),
		createAssistantEntry("older_reply", [createTextBlock("NOTED", "final_answer")], model),
		createUserEntry("page", page),
		createAssistantEntry("calls", calls, model, "toolUse"),
		...calls.map((call, n) => createToolResultEntry(`result${n + 1}`, call.id, call.name, `TEST part ${n + 1}\n` + "p".repeat(70_000))),
	];
	let refused = false;
	const result = await sessionBeforeCompact({
		reason: "threshold", signal: new AbortController().signal,
		preparation: { firstKeptEntryId: "page", tokensBefore: 131_000, messagesToSummarize: [], turnPrefixMessages: [] },
	}, { ...createContext({ model, branchEntries: branch }), abort: () => { refused = true; } }) as {
		compaction?: { details: TestSessionEntry["details"]; summary: string; firstKeptEntryId: string };
	};
	// RED before the fix: the hook refused the turn (owner_failed) before sending the prefix.
	expect({ refused, compacted: !!result.compaction }).toEqual({ refused: false, compacted: true });
	expect(v2CompactCalls).toHaveLength(1);
	const serialized = JSON.parse(JSON.stringify(await serializeResponsesInput(model, branch.map(toReplayMessage))));
	// The native request is the prefix up to the tool group; the tool group follows the item verbatim.
	expect((v2CompactCalls[0]!.request as { input: unknown[] }).input).toEqual(serialized.slice(0, 3));
	const window = result.compaction!.details!.compactedWindow;
	expect(window).toEqual([serialized[2], { type: "compaction", id: "cmp_fit", encrypted_content: "opaque" }, ...serialized.slice(3)]);
	// The offsets are those of the final selection: the page is the first item.
	expect(result.compaction!.details!.newestUserIndex).toBe(0);
	const entry: TestSessionEntry = { type: "compaction", id: "cp_fit", timestamp: nextTimestamp(), ...result.compaction! };
	const branchEntries = [...branch, entry];
	const payload = await buildPiReplayPayload({ model, instructions: "instructions", freshPreamble: "fresh", branchEntries, compactionEntry: entry });
	const replay = await beforeProviderRequest({ payload }, createContext({ model, branchEntries })) as { input: unknown[] };
	expect(replay.input.slice(1)).toEqual(window);
	expect(replay.input.filter((item) => (item as { role?: string }).role === "user").at(-1))
		.toEqual({ role: "user", content: [{ type: "input_text", text: page }] });
});

test("a text summary that would cut or drop the newest message the person wrote is declined; the next replay and re-compaction keep it", async () => {
	// A short instruction with 14 inline images: ~16,800 estimated tokens in images alone, which no text cut can
	// reduce. A ~50,000-token summary leaves ~15,500 of the 65,536 retained tokens, so beside it the instruction
	// cannot be kept, and an older prompt would be read as the newest one.
	const summaries = ["S".repeat(200_000), "SHORT SUMMARY"];
	const { sessionBeforeCompact, beforeProviderRequest } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_user", encrypted_content: "opaque" } },
		checkpointSummary: async () => ({ ok: true, summary: summaries.shift()! }),
	});
	const model = { ...defaultModel, input: ["text", "image"], contextWindow: 272_000, maxTokens: 128_000 };
	const images = Array.from({ length: 14 }, (_, n) => ({ type: "image", mimeType: "image/png", data: `iVBORw0KGgo${n}` }));
	const shots: TestSessionEntry = {
		type: "message", id: "shots", timestamp: nextTimestamp(),
		message: { role: "user", content: [{ type: "text", text: "TEST compare these screenshots" }, ...images], timestamp: Date.now() },
	};
	const call = createToolCallBlock("call_shots", "inspect", { n: 1 });
	const branch: TestSessionEntry[] = [
		createUserEntry("older", "TEST older prompt"),
		createAssistantEntry("older_reply", [createTextBlock("OLDER OK", "final_answer")], model),
		shots,
		createAssistantEntry("shots_call", [call], model, "toolUse"),
		createToolResultEntry("shots_result", call.id, call.name, "TEST inspected"),
	];
	const [shotsItem] = await serializeResponsesInput(model, [toReplayMessage(shots)]);
	const event = (firstKeptEntryId: string) => ({
		reason: "threshold", signal: new AbortController().signal,
		preparation: {
			firstKeptEntryId, tokensBefore: 100_000, messagesToSummarize: [], turnPrefixMessages: [],
			settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 },
		},
	});
	const first = await sessionBeforeCompact(event("shots"), createContext({ model, branchEntries: branch })) as {
		compaction: { details: TestSessionEntry["details"] & Record<string, unknown>; summary: string; firstKeptEntryId: string };
	};
	const window = first.compaction.details!.compactedWindow;
	// RED before the fix: the summary was accepted, the screenshots message dropped and no newest-user index kept.
	expect({ kept: window.some((item) => JSON.stringify(item) === JSON.stringify(shotsItem)), index: first.compaction.details!.newestUserIndex })
		.toEqual({ kept: true, index: window.findIndex((item) => JSON.stringify(item) === JSON.stringify(shotsItem)) });
	expect(first.compaction.details).toMatchObject({ textSummary: false, textSummaryReason: "over-budget" });
	expect(first.compaction.summary).toBe(NATIVE_COMPACTION_FALLBACK_SUMMARY);
	const users = (input: unknown[]) => input.filter((item) => (item as { role?: string }).role === "user");

	// The next request continues the screenshots turn.
	const entry: TestSessionEntry = { type: "compaction", id: "cp_user", timestamp: nextTimestamp(), ...first.compaction };
	const replayed = [...branch, entry];
	const payload = await buildPiReplayPayload({ model, instructions: "instructions", freshPreamble: "fresh", branchEntries: replayed, compactionEntry: entry });
	const replay = await beforeProviderRequest({ payload }, createContext({ model, branchEntries: replayed })) as { input: unknown[] };
	expect(users(replay.input).at(-1)).toEqual(shotsItem);

	// A re-compaction in the same tool turn, with a summary that fits beside it, keeps it after the summary.
	const next = createToolCallBlock("call_shots2", "inspect", { n: 2 });
	const before = [...replayed, createAssistantEntry("shots_call2", [next], model, "toolUse"),
		createToolResultEntry("shots_result2", next.id, next.name, "TEST inspected again")];
	const again = await sessionBeforeCompact(event("shots_call2"), createContext({ model, branchEntries: before })) as typeof first;
	const againWindow = again.compaction.details!.compactedWindow;
	expect(again.compaction.details).toMatchObject({ textSummary: true, textSummaryIndex: 0 });
	expect(againWindow[again.compaction.details!.newestUserIndex!]).toEqual(shotsItem);
	const last: TestSessionEntry = { type: "compaction", id: "cp_user2", timestamp: nextTimestamp(), ...again.compaction };
	const lastBranch = [...before, last];
	const lastPayload = await buildPiReplayPayload({ model, instructions: "instructions", freshPreamble: "fresh", branchEntries: lastBranch, compactionEntry: last });
	const lastReplay = await beforeProviderRequest({ payload: lastPayload }, createContext({ model, branchEntries: lastBranch })) as { input: unknown[] };
	expect(users(lastReplay.input).at(-1)).toEqual(shotsItem);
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

test("#25435: an unmanaged Responses provider keeps its ordinary fallback", async () => {
	const hooks = await loadHookHarness({ v2CompactResult: { ok: false, reason: "non-2xx", status: 400 } });
	const ctx = createContext({ model: { ...defaultModel, provider: "unmanaged" }, branchEntries: [createUserEntry("u", "Keep this instruction")] });
	for (const reason of ["threshold", "manual"]) {
		const event = { reason, signal: new AbortController().signal,
			preparation: { firstKeptEntryId: "u", tokensBefore: 10, messagesToSummarize: [], turnPrefixMessages: [] } };
		expect(await hooks.sessionBeforeCompact(event, ctx)).toBeUndefined();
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

// The recorded shape of test sessions 01a27387 and 01a27392: a seed, then three pages of ~165k characters each,
// each over the default 32,768-token (131,072-character) per-item cap, each read by one tool call.
const recordedPage = (n: number, size: number) => `TEST inventory page ${n}\n` + `row ${n};`.repeat(size / 6);
function recordedPagesBranch(model: TestModel): TestSessionEntry[] {
	const seed = createUserEntry("seed", "TEST batch seed. Save the batch, then answer each page. " + "s".repeat(18_668));
	const branch: TestSessionEntry[] = [seed, createAssistantEntry("seed_reply", [createTextBlock("BATCH SAVED.")], model)];
	for (const [n, size] of [[1, 165_000], [2, 164_000], [3, 163_950]] as const) {
		const call = createToolCallBlock(`call_p${n}`, "read", { path: `page${n}.txt` });
		branch.push(
			createUserEntry(`page${n}`, recordedPage(n, size)),
			createAssistantEntry(`page${n}_call`, [call], model, "toolUse"),
			createToolResultEntry(`page${n}_result`, call.id, call.name, `TEST page ${n} rows checked`),
		);
		if (n < 3) branch.push(createAssistantEntry(`page${n}_reply`, [createTextBlock(`PAGE${n} OK`)], model));
	}
	return branch;
}

test("recorded failure, test sessions 01a27387 and 01a27392: a newest pasted page is not dropped by a compaction inside a tool turn, so the model never answers an older message", async () => {
	// Regression for a recorded failure in test sessions 01a27387 and 01a27392: a compaction inside a tool
	// turn dropped the newest pasted page, which was over the per-item cap, so after the checkpoint the model
	// answered an older message as if it were the latest one. This test replays that recorded shape, then
	// compacts twice more in the same tool turn.
	// The recorded shape: a seed, then three pages of ~165k characters each, each over the default
	// 32,768-token (131,072-character) per-item cap. Pi compacts after page 3's tool result and keeps
	// from page 3; the native window replaces that kept range, so it must still carry page 3.
	const { sessionBeforeCompact, beforeProviderRequest, v2CompactCalls } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_pages", encrypted_content: "opaque" } },
	});
	const model = { ...defaultModel, contextWindow: 272000, maxTokens: 128000 };
	const page = recordedPage;
	const branch = recordedPagesBranch(model);
	const event = { reason: "threshold", signal: new AbortController().signal, preparation: {
		firstKeptEntryId: "page3", tokensBefore: 180_771, messagesToSummarize: [], turnPrefixMessages: [],
	} };
	const result = await sessionBeforeCompact(event, createContext({ model, branchEntries: branch })) as {
		compaction: { details: TestSessionEntry["details"]; summary: string; firstKeptEntryId: string };
	};
	expect(v2CompactCalls).toHaveLength(1);
	const entry: TestSessionEntry = { type: "compaction", id: "cp", timestamp: nextTimestamp(), ...result.compaction };
	const branchEntries = [...branch, entry];
	const payload = await buildPiReplayPayload({ model, instructions: "instructions", freshPreamble: "fresh", branchEntries, compactionEntry: entry });
	const replay = await beforeProviderRequest({ payload }, createContext({ model, branchEntries })) as { input: unknown[] };
	const users = replay.input.filter((item) => (item as { role?: string }).role === "user");
	const label = (item: unknown) => JSON.stringify(item).slice(0, 80);
	// The turn the model is continuing is page 3: the newest user item, before the compaction item, and whole,
	// since it fits the retained budget (Pi re-sends a kept user message unchanged).
	expect(label(users.at(-1))).toContain("TEST inventory page 3");
	expect(users.at(-1)).toEqual({ role: "user", content: [{ type: "input_text", text: page(3, 163_950) }] });
	const page3 = replay.input.indexOf(users.at(-1));
	expect(page3).toBeLessThan(replay.input.findIndex((item) => (item as { type?: string }).type === "compaction"));

	// Pi compacts again in the same tool turn, after further tool rounds and before any reply: no message a
	// person wrote follows the previous checkpoint, so the turn being continued is still page 3, and every
	// later checkpoint must carry it whole as well, never the seed in its place.
	let replayed = branchEntries;
	for (const n of [2, 3]) {
		const rounds: TestSessionEntry[] = [];
		for (const r of [1, 2]) {
			const call = createToolCallBlock(`call_c${n}_${r}`, "read", { path: `rows${n}_${r}.txt` });
			rounds.push(
				createAssistantEntry(`c${n}_${r}_call`, [call], model, "toolUse"),
				createToolResultEntry(`c${n}_${r}_result`, call.id, call.name, `TEST rows ${n}.${r} ` + "r".repeat(60_000)),
			);
		}
		const before = [...replayed, ...rounds];
		const again = await sessionBeforeCompact({ ...event, preparation: {
			...event.preparation, firstKeptEntryId: rounds[0]!.id, tokensBefore: 100_000,
		} }, createContext({ model, branchEntries: before })) as typeof result;
		expect(v2CompactCalls).toHaveLength(n);
		const next: TestSessionEntry = { type: "compaction", id: `cp${n}`, timestamp: nextTimestamp(), ...again.compaction };
		replayed = [...before, next];
		const nextPayload = await buildPiReplayPayload({ model, instructions: "instructions", freshPreamble: "fresh", branchEntries: replayed, compactionEntry: next });
		const nextReplay = await beforeProviderRequest({ payload: nextPayload }, createContext({ model, branchEntries: replayed })) as { input: unknown[] };
		const nextUsers = nextReplay.input.filter((item) => (item as { role?: string }).role === "user");
		expect(label(nextUsers.at(-1))).toContain("TEST inventory page 3");
		expect(nextUsers.at(-1)).toEqual({ role: "user", content: [{ type: "input_text", text: page(3, 163_950) }] });
		expect(nextReplay.input.indexOf(nextUsers.at(-1))).toBeLessThan(
			nextReplay.input.findIndex((item) => (item as { type?: string }).type === "compaction"));
	}
});

test("recorded failure, test sessions 01a27387 and 01a27392: a new message the person sends after the checkpoint takes the kept page's place, so a forced smaller compaction still fits", async () => {
	// After page 3 and its checkpoint (which keeps page 3 whole), the person sends a new, larger page. The
	// route refuses it before any output and Pi compacts to retry, so the new page is left in the live tail.
	// The route fits the new page or page 3, never both: the new page is now the turn being continued, so
	// page 3 takes the ordinary per-item cap instead of being kept beside it.
	const { sessionBeforeCompact, beforeProviderRequest, v2CompactCalls } = await loadHookHarness({
		v2CompactResult: { ok: true, compactionItem: { type: "compaction", id: "cmp_pages", encrypted_content: "opaque" } },
	});
	const model = { ...defaultModel, contextWindow: 272000, maxTokens: 128000 };
	const branch = recordedPagesBranch(model);
	const signal = new AbortController().signal;
	const first = await sessionBeforeCompact({ reason: "threshold", signal, preparation: {
		firstKeptEntryId: "page3", tokensBefore: 180_771, messagesToSummarize: [], turnPrefixMessages: [],
	} }, createContext({ model, branchEntries: branch })) as { compaction: { details: TestSessionEntry["details"]; summary: string; firstKeptEntryId: string } };
	const entry: TestSessionEntry = { type: "compaction", id: "cp", timestamp: nextTimestamp(), ...first.compaction };
	expect(JSON.stringify(first.compaction.details!.compactedWindow)).toContain("TEST inventory page 3");

	// ~229k tokens by the request estimate: under the 272k route alone, over it beside page 3 (~47k).
	const page4 = recordedPage(4, 800_000);
	const refused = {
		type: "message", id: "page4_refused", timestamp: nextTimestamp(), message: {
			role: "assistant", provider: model.provider, api: model.api, model: model.id, stopReason: "error",
			errorMessage: "context_length_exceeded", content: [], timestamp: Date.now(),
			usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 },
		},
	} as unknown as TestSessionEntry;
	const before = [...branch, entry, createAssistantEntry("page3_reply", [createTextBlock("PAGE3 OK")], model),
		createUserEntry("page4", page4), refused];
	let refusedInput = false; // A request the compaction cannot fit is refused (InputBoundary).
	const again = await sessionBeforeCompact({ reason: "overflow", willRetry: true, signal, preparation: {
		firstKeptEntryId: "page4", tokensBefore: 280_000, messagesToSummarize: [], turnPrefixMessages: [],
	} }, { ...createContext({ model, branchEntries: before }), abort: () => { refusedInput = true; } }) as typeof first & { cancel?: boolean };
	expect(refusedInput).toBe(false);
	expect(again.cancel).toBeUndefined();
	expect(v2CompactCalls).toHaveLength(2);
	// The smaller compaction stops before the new page; the new page follows the compaction item verbatim.
	expect(JSON.stringify(v2CompactCalls[1]!.request)).not.toContain("TEST inventory page 4");
	const window = again.compaction.details!.compactedWindow as unknown[];
	const compactionAt = window.findIndex((item) => (item as { type?: string }).type === "compaction");
	const users = window.filter((item) => (item as { role?: string }).role === "user");
	expect(users.at(-1)).toEqual({ role: "user", content: [{ type: "input_text", text: page4 }] });
	expect(window.indexOf(users.at(-1))).toBeGreaterThan(compactionAt);
	expect(again.compaction.details!.newestUserIndex).toBe(window.indexOf(users.at(-1)));
	// Page 3 is an older message over the per-item cap now, not kept beside the new page.
	expect(JSON.stringify(window)).not.toContain("TEST inventory page 3");
	const next: TestSessionEntry = { type: "compaction", id: "cp2", timestamp: nextTimestamp(), ...again.compaction };
	const replayed = [...before, next];
	const payload = await buildPiReplayPayload({ model, instructions: "instructions", freshPreamble: "fresh", branchEntries: replayed, compactionEntry: next });
	const replay = await beforeProviderRequest({ payload }, createContext({ model, branchEntries: replayed })) as { input: unknown[] };
	const replayUsers = replay.input.filter((item) => (item as { role?: string }).role === "user");
	expect(replayUsers.at(-1)).toEqual({ role: "user", content: [{ type: "input_text", text: page4 }] });
	expect(JSON.stringify(replay.input)).not.toContain("TEST inventory page 3");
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
	// The fallback after a failed native attempt is marked as one.
	expect(result.compaction).toEqual({ ...fallbackResult, details: { ...fallbackResult.details, fallback: true, fallbackReason: "no-compaction-output" } });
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
