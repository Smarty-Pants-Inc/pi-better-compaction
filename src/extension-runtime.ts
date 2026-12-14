import type {
	BeforeProviderRequestEvent,
	CompactionResult,
	ExtensionAPI,
	ExtensionContext,
	SessionBeforeCompactEvent,
	SessionEntry,
	TurnEndEvent,
	TurnEndEventResult,
} from "@earendil-works/pi-coding-agent";
import type { AgentMessage, ThinkingLevel } from "@earendil-works/pi-agent-core";
import {
	ANTHROPIC_BLOCK_REJECTED_ENTRY,
	ANTHROPIC_MESSAGES_API,
	executeAnthropicCompaction,
	getAnthropicTools,
	isAnthropicMessagesPayload,
	isContextManagementConflict,
	rememberAnthropicTools,
	replaceSummaryWithBlock,
	resolveAnthropicReplay,
} from "./anthropic-compaction";
import { executeNativeCompaction } from "./compact-client";
import { MASK_MESSAGES_EVENT, requestMaskedMessages, type MessageMasker } from "./credential-guard";
import { executeV2Compaction } from "./compact-client-v2";
import { loadExtensionConfig } from "./config";
import {
	buildAffinityRetiredSessionMessages,
	buildAffinitySafePayload,
	COMPACTION_AFFINITY_RETIRED_ENTRY,
	canUseAffinityPlainSummary,
	isAffinityRebuildComplete,
	isAffinityRetired,
	isCompactionAffinityMissing,
	resolveReplayableNativeCompaction,
} from "./compaction-affinity";
import { writeDebugArtifact } from "./debug";
import { findLatestCompactionEntry, resolveLatestNativeCompactionEntry } from "./details-store";
import { runNativeFallbackCompaction } from "./native-fallback";
import { collectLiveTailMessages, rewriteResponsesPayloadWithNativeReplay } from "./payload-rewrite";
import { getCompactionRequestExtras, rememberRequestContext } from "./request-context-cache";
import { buildRetainedMessages } from "./retained-messages";
import {
	isResponsesCompatiblePayload,
	normalizeBaseUrl,
	resolveNativeCompactionEnvironment,
	type NativeCompactionRuntime,
} from "./runtime";
import {
	serializeMessagesToCompactRequest,
	serializeMessagesToResponsesInput,
	type NativeCompactionRequestBody,
	type ResponsesInputItem,
} from "./serializer";
import {
	ANTHROPIC_COMPACTION_STRATEGY,
	createNativeCompactionDetails,
	createNativeCompactionResult,
	EXTENSION_ID,
	isNativeCompactionDetails,
	isNativeCompactionEntry,
	NATIVE_COMPACTION_FALLBACK_SUMMARY,
	NATIVE_COMPACTION_STRATEGY,
	NATIVE_COMPACTION_STRATEGY_V2,
	type ExtensionConfig,
	type NativeCompactionDetails,
	type NativeCompactionEntry,
	type NativeCompactionIdentity,
	type NativeCompactionRequestMeta,
} from "./types";

type ResponsesCompactOutcome =
	| { outcome: "success"; compaction: CompactionResult<NativeCompactionDetails> }
	| { outcome: "aborted" }
	| { outcome: "blocked" }
	/** No masking hook answered: nothing was sent, and Pi runs its own compaction. */
	| { outcome: "unguarded" }
	| { outcome: "failed" };

export type ExtensionRuntimeDependencies = {
	loadExtensionConfig: typeof loadExtensionConfig;
	executeNativeCompaction: typeof executeNativeCompaction;
	executeV2Compaction: typeof executeV2Compaction;
	runNativeFallbackCompaction: typeof runNativeFallbackCompaction;
	executeAnthropicCompaction: typeof executeAnthropicCompaction;
};

/** Per-registration state shared by the provider request and response hooks. */
type RuntimeState = {
	/** Asks the masking hook for masked clones; undefined when none answered. */
	maskMessages?: (ctx: ExtensionContext, messages: readonly AgentMessage[]) => AgentMessage[] | undefined;
	getThinkingLevel?: () => ThinkingLevel | undefined;
	/** Compaction entry whose block the in-flight provider request carries. */
	pendingAnthropicReplay?: string;
	/** Set when a rejected block retired this run; the next settle resends once. */
	resendAfterBlockRejection?: boolean;
	/** `${compactionEntryId}|${provider}/${model}` pairs already warned about on model_select. */
	warnedCheckpointSwitches?: Set<string>;
	/** Compaction entry whose signed Responses item the in-flight request carries. */
	pendingResponsesReplay?: string;
	/** Set when a gateway 409 retired the compaction; the next settle resends once. */
	resendAfterAffinityRecovery?: boolean;
	/** At most one affinity recovery per user prompt. */
	affinityRecoveryUsed?: boolean;
};

/**
 * The error text Pi records when Anthropic rejects a replayed block, for example
 * 400 {"type":"error","error":{"type":"invalid_request_error","message":"messages.0.content.0: invalid `signature` in `compaction` block"}}.
 * Only a 400 that names the compaction block matches, or the 400 Anthropic
 * returns when a gateway (CLIProxyAPI with thinking on) adds `context_management`
 * to an ordinary request that replays the block.
 */
const ANTHROPIC_BLOCK_REJECTION = /^400\b[\s\S]*\bcompaction`?\s+block\b/;

function isAnthropicBlockRejection(message: AgentMessage): boolean {
	if (message.role !== "assistant" || message.stopReason !== "error") return false;
	const errorMessage = message.errorMessage ?? "";
	const status = Number(/^(\d{3})\b/.exec(errorMessage)?.[1]);
	return ANTHROPIC_BLOCK_REJECTION.test(errorMessage) || isContextManagementConflict(status, errorMessage);
}

/**
 * Warning for a model that cannot read the latest compaction.
 *
 * An OpenAI native checkpoint is an opaque window that only replays for the
 * provider, API and model that produced it; Pi's own summary for it is only a
 * placeholder. Any other model would continue with the placeholder plus the
 * kept messages. Returns undefined when the latest compaction is readable.
 */
export function describeUnreadableCheckpoint(
	branchEntries: readonly SessionEntry[],
	model: { provider: string; api: string; id: string } | undefined,
): { key: string; message: string } | undefined {
	const latest = findLatestCompactionEntry(branchEntries);
	if (
		!model || !isNativeCompactionEntry(latest) ||
		latest.details.strategy === ANTHROPIC_COMPACTION_STRATEGY ||
		latest.summary !== NATIVE_COMPACTION_FALLBACK_SUMMARY
	) {
		return undefined;
	}
	const { provider, api, model: checkpointModel } = latest.details;
	// Do not compare configured base URLs: OAuth may resolve a different endpoint.
	if (provider === model.provider && api === model.api && checkpointModel === model.id) {
		return undefined;
	}
	return {
		key: `${latest.id}|${model.provider}/${model.id}`,
		message:
			`the latest compaction is an OpenAI native checkpoint replayed only for ${provider}/${checkpointModel} (${api}). ` +
			`${model.provider}/${model.id} will see only the retained messages, not the checkpoint's earlier history. ` +
			"To recover earlier context, use /tree to branch from before the first incompatible compaction.",
	};
}

const DEFAULT_DEPENDENCIES: ExtensionRuntimeDependencies = {
	loadExtensionConfig,
	executeNativeCompaction,
	executeV2Compaction,
	runNativeFallbackCompaction,
	executeAnthropicCompaction,
};

function buildCompactionRequestMeta(event: SessionBeforeCompactEvent): NativeCompactionRequestMeta {
	return {
		tokensBefore: event.preparation.tokensBefore,
		previousSummaryPresent: Boolean(event.preparation.previousSummary),
	};
}

function getCurrentModelDebugInfo(ctx: ExtensionContext) {
	return ctx.model
		? {
			provider: ctx.model.provider,
			id: ctx.model.id,
		}
		: undefined;
}

function getCompactionIdentityDebugInfo(entry: { details?: unknown } | undefined) {
	return isNativeCompactionDetails(entry?.details)
		? {
			provider: entry.details.provider,
			api: entry.details.api,
			model: entry.details.model,
			baseUrl: entry.details.baseUrl,
		}
		: undefined;
}

function getSessionId(ctx: ExtensionContext): string | undefined {
	try {
		return ctx.sessionManager.getSessionId();
	} catch {
		return undefined;
	}
}

// Pi hands extensions a ReadonlySessionManager (a detached view) without buildSessionContext();
// its documented buildSessionProjection() carries the same resolved messages. Use the live
// method only when an older Pi passes the live manager.
export function buildSessionMessages(ctx: Pick<ExtensionContext, "sessionManager">): AgentMessage[] {
	const manager = ctx.sessionManager as unknown as {
		buildSessionContext?: () => { messages: AgentMessage[] };
		buildSessionProjection?: () => { messages: readonly AgentMessage[] };
	};
	if (typeof manager.buildSessionContext === "function") return manager.buildSessionContext().messages;
	if (typeof manager.buildSessionProjection === "function") return [...manager.buildSessionProjection().messages];
	throw new Error("session manager exposes neither buildSessionContext nor buildSessionProjection");
}

function notifyWarning(ctx: ExtensionContext, message: string): void {
	if (ctx.hasUI) {
		ctx.ui.notify(`${EXTENSION_ID}: ${message}`, "warning");
	}
}

function cloneOpaqueWindow(window: readonly unknown[]): unknown[] {
	return window.map((item) => structuredClone(item));
}

/**
 * The messages Pi prepared for this compaction: the previous summary, when asked for, then
 * the range Pi summarizes. Earlier session_before_compact handlers may have replaced elements
 * of these lists (a guard that masks secrets does), so every compaction request is built from
 * them, never from the session again.
 */
function buildPreparedCompactionMessages(
	event: SessionBeforeCompactEvent,
	branchEntries: readonly SessionEntry[],
	includePreviousSummary: boolean,
): AgentMessage[] {
	const previous = includePreviousSummary ? findLatestCompactionEntry(branchEntries) : undefined;
	return [
		...(previous
			? [{
				role: "compactionSummary",
				summary: previous.summary,
				tokensBefore: previous.tokensBefore,
				timestamp: new Date(previous.timestamp).getTime(),
			} as AgentMessage]
			: []),
		...event.preparation.messagesToSummarize,
		...event.preparation.turnPrefixMessages,
	];
}

/**
 * The prepared messages that follow a native window. A window marked keptMessagesOutsideWindow
 * ends where Pi's preparation starts. An older window also holds the messages Pi kept after it,
 * which Pi prepares again: drop those. Undefined when Pi would
 * keep a message the older window already holds, since replay would then send it twice.
 */
function selectPreparedMessagesAfterWindow(
	event: SessionBeforeCompactEvent,
	branchEntries: readonly SessionEntry[],
	windowIndex: number,
	entry: NativeCompactionEntry,
): AgentMessage[] | undefined {
	const prepared = buildPreparedCompactionMessages(event, branchEntries, false);
	if (entry.details.keptMessagesOutsideWindow) return prepared;
	const firstKeptIndex = branchEntries.findIndex((candidate) => candidate.id === event.preparation.firstKeptEntryId);
	if (firstKeptIndex <= windowIndex) return undefined;
	// Pi prepares the older window's kept messages first, in order. A masked clone keeps its
	// role, timestamp and tool call id, so match that leading run on those, not on content.
	const key = (message: AgentMessage) => {
		const fields = message as { timestamp?: unknown; toolCallId?: unknown };
		return `${message.role}:${String(fields.timestamp)}:${String(fields.toolCallId)}`;
	};
	const windowKeptStart = branchEntries.findIndex((candidate) => candidate.id === entry.firstKeptEntryId);
	const inWindow = collectLiveTailMessages(branchEntries.slice(Math.max(windowKeptStart, 0), windowIndex)).map(key);
	let held = 0;
	while (held < prepared.length && held < inWindow.length && key(prepared[held]!) === inWindow[held]) held++;
	return prepared.slice(held);
}

const CREDENTIAL_GUARD_UNAVAILABLE = "credential-guard-unavailable";

function maskerFor(state: RuntimeState, ctx: ExtensionContext): MessageMasker {
	return (messages) => state.maskMessages?.(ctx, messages);
}

/** Nothing was sent: the masking hook did not answer, so Pi runs its own compaction. */
function logCredentialGuardUnavailable(
	ctx: ExtensionContext,
	config: ExtensionConfig,
	identity?: { provider?: string; api?: string; model?: string },
): void {
	writeDebugArtifact(
		"compaction-event",
		{
			event: "session_before_compact.credential-guard-unavailable",
			provider: identity?.provider,
			api: identity?.api,
			model: identity?.model,
		},
		config,
		ctx,
	);
	notifyWarning(ctx, `no masking hook answered ${MASK_MESSAGES_EVENT}; nothing was sent, using pi's own compaction`);
}

type ResponsesCompactRequestPlan =
	| {
		ok: true;
		request: NativeCompactionRequestBody;
		requestSource: "session-context" | "non-native-session-context" | "latest-native-replay";
		keptMessagesOutsideWindow: boolean;
	}
	| { ok: false; reason: string; latestCompactionIndex?: number; latestCompaction?: { details?: unknown } };

/**
 * The /responses/compact (v1) and compaction_trigger (v2) request input. Like the Anthropic
 * path, it carries the prepared range only; Pi's kept messages stay outside the window and
 * reach the provider through Pi's own request. Only the retired-affinity rebuild still reads
 * the stored transcript, because Pi prepares nothing for the range the retired window held.
 */
function planResponsesCompactRequest(
	event: SessionBeforeCompactEvent,
	config: ExtensionConfig,
	runtime: NativeCompactionRuntime,
	branchEntries: readonly SessionEntry[],
	latestNativeCompaction: ReturnType<typeof resolveReplayableNativeCompaction>,
	instructions: string,
	mask: MessageMasker,
): ResponsesCompactRequestPlan {
	if (latestNativeCompaction.ok) {
		const prepared = selectPreparedMessagesAfterWindow(
			event,
			branchEntries,
			latestNativeCompaction.index,
			latestNativeCompaction.entry,
		);
		if (!prepared) return { ok: false, reason: "kept-range-inside-legacy-window" };
		const masked = mask(prepared);
		if (!masked) return { ok: false, reason: CREDENTIAL_GUARD_UNAVAILABLE };
		return {
			ok: true,
			requestSource: "latest-native-replay",
			keptMessagesOutsideWindow: true,
			request: {
				model: runtime.currentModel.id,
				input: [
					...(cloneOpaqueWindow(latestNativeCompaction.entry.details.compactedWindow) as ResponsesInputItem[]),
					...serializeMessagesToResponsesInput(runtime.currentModel, masked),
				],
				instructions,
			},
		};
	}
	if (
		latestNativeCompaction.reason === "no-compaction" ||
		// The gateway cannot use the retired signed item; recompact from the branch transcript it summarized.
		latestNativeCompaction.reason === "affinity-retired" ||
		(latestNativeCompaction.reason === "latest-compaction-not-native" &&
			config.allowCompactionContinuityBreak)
	) {
		const retired = latestNativeCompaction.reason === "affinity-retired";
		const masked = mask(
			retired
				? buildAffinityRetiredSessionMessages(branchEntries, runtime.currentModel)
				: buildPreparedCompactionMessages(event, branchEntries, true),
		);
		if (!masked) return { ok: false, reason: CREDENTIAL_GUARD_UNAVAILABLE };
		return {
			ok: true,
			requestSource:
				latestNativeCompaction.reason === "no-compaction" ? "session-context" : "non-native-session-context",
			keptMessagesOutsideWindow: !retired,
			request: serializeMessagesToCompactRequest({
				model: runtime.currentModel,
				messages: masked,
				instructions,
			}),
		};
	}
	return {
		ok: false,
		reason: latestNativeCompaction.reason,
		latestCompactionIndex: latestNativeCompaction.latestCompactionIndex,
		latestCompaction: latestNativeCompaction.latestCompaction,
	};
}

function buildCompactionInstructions(systemPrompt: string, customInstructions?: string): string {
	const guidance = customInstructions?.trim();
	if (!guidance) {
		return systemPrompt;
	}

	return `${systemPrompt}\n\nAdditional compaction guidance:\n${guidance}`;
}

async function runResponsesV1Compact(
	event: SessionBeforeCompactEvent,
	ctx: ExtensionContext,
	config: ExtensionConfig,
	runtime: NativeCompactionRuntime,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
	branchEntries: readonly SessionEntry[] = ctx.sessionManager.getBranch(),
): Promise<ResponsesCompactOutcome> {
	const instructions = buildCompactionInstructions(ctx.getSystemPrompt(), event.customInstructions);
	const latestNativeCompaction = resolveReplayableNativeCompaction(branchEntries, {
		provider: runtime.provider,
		api: runtime.api,
		model: runtime.model,
		baseUrl: runtime.baseUrl,
	});

	if (!latestNativeCompaction.ok && latestNativeCompaction.reason === "affinity-retired" && !isAffinityRebuildComplete(branchEntries, runtime.currentModel)) {
		// An opaque window, even a retired one, has no recoverable transcript.
		return { outcome: "blocked" };
	}

	const plan = planResponsesCompactRequest(
		event,
		config,
		runtime,
		branchEntries,
		latestNativeCompaction,
		instructions,
		maskerFor(state, ctx),
	);
	if (!plan.ok && plan.reason === CREDENTIAL_GUARD_UNAVAILABLE) {
		logCredentialGuardUnavailable(ctx, config, runtime);
		return { outcome: "unguarded" };
	}
	if (!plan.ok) {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.v1-compact-skip",
				reason: plan.reason,
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
				latestCompactionIndex: plan.latestCompactionIndex,
				latestCompactionIdentity: getCompactionIdentityDebugInfo(plan.latestCompaction),
			},
			config,
			ctx,
		);
		return { outcome: "failed" };
	}
	const { requestSource, keptMessagesOutsideWindow } = plan;
	let request = plan.request;

	// Mirror the latest codex_rs CompactionInput fields captured from the most
	// recent live provider request for this model (tools, reasoning, etc.).
	const extras = getCompactionRequestExtras(runtime.model, getSessionId(ctx));
	if (extras) {
		request = { ...request, ...extras };
	}

	const compactResult = await dependencies.executeNativeCompaction({
		runtime,
		request,
		signal: event.signal,
		settings: config,
		context: ctx,
	});

	if (compactResult.ok === false) {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.v1-compact-failure",
				reason: compactResult.reason,
				status: compactResult.status,
				errorMessage: compactResult.errorMessage,
			},
			config,
			ctx,
		);
		return compactResult.reason === "aborted" ? { outcome: "aborted" } : { outcome: "failed" };
	}

	let details: NativeCompactionDetails;
	try {
		details = createNativeCompactionDetails({
			provider: runtime.provider,
			api: runtime.api,
			model: runtime.model,
			baseUrl: runtime.baseUrl,
			compactedWindow: compactResult.compactedWindow,
			compactResponseId: compactResult.compactResponseId,
			createdAt: compactResult.createdAt,
			requestMeta: buildCompactionRequestMeta(event),
			keptMessagesOutsideWindow,
		});
	} catch (error) {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.v1-invalid-native-details",
				reason: error instanceof Error ? error.message : String(error),
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
			},
			config,
			ctx,
		);
		return { outcome: "failed" };
	}

	const compaction = createNativeCompactionResult({
		firstKeptEntryId: event.preparation.firstKeptEntryId,
		tokensBefore: event.preparation.tokensBefore,
		details,
		summary: compactResult.summaryText,
	});

	writeDebugArtifact(
		"compaction-event",
		{
			event: "session_before_compact.v1-compact-success",
			provider: runtime.provider,
			api: runtime.api,
			model: runtime.model,
			requestSource,
			requestInputItems: request.input.length,
			requestExtras: extras ? Object.keys(extras) : [],
			compactResponseId: compactResult.compactResponseId,
			compactedItems: compactResult.compactedWindow.length,
			summaryExtracted: Boolean(compactResult.summaryText),
			firstKeptEntryId: event.preparation.firstKeptEntryId,
		},
		config,
		ctx,
	);

	return { outcome: "success", compaction };
}

/**
 * V2 compaction: stream a Responses request with compaction_trigger appended.
 * On success, returns retained messages + encrypted compaction blob.
 */
async function runResponsesV2Compact(
	event: SessionBeforeCompactEvent,
	ctx: ExtensionContext,
	config: ExtensionConfig,
	runtime: NativeCompactionRuntime,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
	branchEntries: readonly SessionEntry[] = ctx.sessionManager.getBranch(),
): Promise<ResponsesCompactOutcome> {
	const instructions = buildCompactionInstructions(ctx.getSystemPrompt(), event.customInstructions);
	const latestNativeCompaction = resolveReplayableNativeCompaction(branchEntries, {
		provider: runtime.provider,
		api: runtime.api,
		model: runtime.model,
		baseUrl: runtime.baseUrl,
	});

	if (!latestNativeCompaction.ok && latestNativeCompaction.reason === "affinity-retired" && !isAffinityRebuildComplete(branchEntries, runtime.currentModel)) {
		// An opaque window, even a retired one, has no recoverable transcript.
		return { outcome: "blocked" };
	}

	const plan = planResponsesCompactRequest(
		event,
		config,
		runtime,
		branchEntries,
		latestNativeCompaction,
		instructions,
		maskerFor(state, ctx),
	);
	if (!plan.ok && plan.reason === CREDENTIAL_GUARD_UNAVAILABLE) {
		logCredentialGuardUnavailable(ctx, config, runtime);
		return { outcome: "unguarded" };
	}
	if (!plan.ok) {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.v2-compact-skip",
				reason: plan.reason,
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
				latestCompactionIndex: plan.latestCompactionIndex,
				latestCompactionIdentity: getCompactionIdentityDebugInfo(plan.latestCompaction),
			},
			config,
			ctx,
		);
		return { outcome: "failed" };
	}
	const { requestSource, keptMessagesOutsideWindow } = plan;
	let request = plan.request;

	const extras = getCompactionRequestExtras(runtime.model, getSessionId(ctx));
	if (extras) {
		request = { ...request, ...extras };
	}

	const v2Result = await dependencies.executeV2Compaction({
		runtime,
		request,
		signal: event.signal,
		settings: config,
		context: ctx,
	});

	if (!v2Result.ok) {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.v2-compact-failure",
				reason: v2Result.reason,
				status: v2Result.status,
				errorMessage: v2Result.errorMessage,
			},
			config,
			ctx,
		);
		return v2Result.reason === "aborted" ? { outcome: "aborted" } : { outcome: "failed" };
	}

	// Build compacted window: retained messages + compaction blob.
	const retainedMessages = buildRetainedMessages(request.input);
	const compactedWindow = [...retainedMessages, v2Result.compactionItem];

	let details: NativeCompactionDetails;
	try {
		details = createNativeCompactionDetails(
			{
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
				compactedWindow,
				compactResponseId: v2Result.responseId,
				createdAt: v2Result.createdAt,
				requestMeta: buildCompactionRequestMeta(event),
				keptMessagesOutsideWindow,
			},
			NATIVE_COMPACTION_STRATEGY_V2,
		);
	} catch (error) {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.v2-invalid-native-details",
				reason: error instanceof Error ? error.message : String(error),
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
			},
			config,
			ctx,
		);
		return { outcome: "failed" };
	}

	// V2 blob is encrypted; no summary text can be extracted.
	const compaction = createNativeCompactionResult({
		firstKeptEntryId: event.preparation.firstKeptEntryId,
		tokensBefore: event.preparation.tokensBefore,
		details,
	});

	writeDebugArtifact(
		"compaction-event",
		{
			event: "session_before_compact.v2-compact-success",
			provider: runtime.provider,
			api: runtime.api,
			model: runtime.model,
			requestSource,
			requestInputItems: request.input.length,
			requestExtras: extras ? Object.keys(extras) : [],
			compactResponseId: v2Result.responseId,
			retainedMessageCount: retainedMessages.length,
			compactedItems: compactedWindow.length,
			usage: v2Result.usage,
			firstKeptEntryId: event.preparation.firstKeptEntryId,
		},
		config,
		ctx,
	);

	return { outcome: "success", compaction };
}

function getAnthropicIdentity(ctx: ExtensionContext): NativeCompactionIdentity | undefined {
	const model = ctx.model;
	const baseUrl = normalizeBaseUrl(model?.baseUrl);
	if (!model || model.api !== ANTHROPIC_MESSAGES_API || !baseUrl) {
		return undefined;
	}
	return { provider: model.provider, api: model.api, model: model.id, baseUrl };
}

/**
 * Anthropic on-demand compaction: summarize what Pi would discard, server-side,
 * and keep the signed block for replay. Pi's kept messages stay verbatim.
 */
async function runAnthropicCompact(
	event: SessionBeforeCompactEvent,
	ctx: ExtensionContext,
	config: ExtensionConfig,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
	omitPriorReplay = false,
): Promise<ResponsesCompactOutcome> {
	const identity = getAnthropicIdentity(ctx);
	if (!identity || !ctx.model) {
		return { outcome: "failed" };
	}

	let auth: { ok: true; apiKey?: string; headers?: Record<string, string | null> } | { ok: false; error: string };
	try {
		auth = await ctx.modelRegistry.getApiKeyAndHeaders(ctx.model);
	} catch (error) {
		auth = { ok: false, error: error instanceof Error ? error.message : String(error) };
	}
	if (!auth.ok) {
		writeDebugArtifact(
			"compaction-event",
			{ event: "session_before_compact.anthropic-auth-failed", errorMessage: auth.error, ...identity },
			config,
			ctx,
		);
		return { outcome: "failed" };
	}

	const branchEntries = ctx.sessionManager.getBranch();
	const priorReplay = omitPriorReplay ? undefined : resolveAnthropicReplay(branchEntries, identity);
	const messages = maskerFor(state, ctx)(buildPreparedCompactionMessages(event, branchEntries, true));
	if (!messages) {
		logCredentialGuardUnavailable(ctx, config, identity);
		return { outcome: "unguarded" };
	}
	const headers = Object.fromEntries(
		Object.entries(auth.headers ?? {}).filter((header): header is [string, string] => header[1] !== null),
	);

	const result = await dependencies.executeAnthropicCompaction({
		model: ctx.model,
		apiKey: auth.apiKey,
		headers,
		systemPrompt: ctx.getSystemPrompt(),
		messages,
		priorReplay,
		tools: getAnthropicTools(identity.model, getSessionId(ctx)),
		instructions: event.customInstructions,
		reasoning: state.getThinkingLevel?.(),
		sessionId: getSessionId(ctx),
		signal: event.signal,
	});
	if (!result.ok) {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.anthropic-compact-failure",
				reason: result.reason,
				status: result.status,
				errorMessage: result.errorMessage,
				...identity,
			},
			config,
			ctx,
		);
		if (result.reason !== "aborted") {
			notifyWarning(ctx, `Anthropic server compaction failed (${result.errorMessage ?? result.reason}); using fallback compaction`);
		}
		return result.reason === "aborted" ? { outcome: "aborted" } : { outcome: "failed" };
	}

	const details = createNativeCompactionDetails(
		{
			...identity,
			compactedWindow: [result.block],
			compactResponseId: result.messageId,
			requestMeta: buildCompactionRequestMeta(event),
		},
		ANTHROPIC_COMPACTION_STRATEGY,
	);
	writeDebugArtifact(
		"compaction-event",
		{
			event: "session_before_compact.anthropic-compact-success",
			...identity,
			compactResponseId: result.messageId,
			priorBlockReplayed: Boolean(priorReplay),
			retriedWithoutThinking: Boolean(result.retriedWithoutThinking),
			summarizedMessages: messages.length,
			firstKeptEntryId: event.preparation.firstKeptEntryId,
		},
		config,
		ctx,
	);
	return {
		outcome: "success",
		compaction: createNativeCompactionResult({
			firstKeptEntryId: event.preparation.firstKeptEntryId,
			tokensBefore: event.preparation.tokensBefore,
			details,
			// The block's plain-text summary doubles as Pi's summary after a model switch.
			summary: result.block.content,
		}),
	};
}

/** Masked clone of the range the compaction model would summarize; undefined without a masking hook. */
function maskPreparation(
	mask: MessageMasker,
	preparation: SessionBeforeCompactEvent["preparation"],
): SessionBeforeCompactEvent["preparation"] | undefined {
	const { messagesToSummarize, turnPrefixMessages } = preparation;
	const masked = mask([...messagesToSummarize, ...turnPrefixMessages]);
	if (!masked) return undefined;
	return {
		...preparation,
		messagesToSummarize: masked.slice(0, messagesToSummarize.length),
		turnPrefixMessages: masked.slice(messagesToSummarize.length),
	};
}

async function handleSessionBeforeCompact(
	event: SessionBeforeCompactEvent,
	ctx: ExtensionContext,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState = {},
) {
	const { config } = dependencies.loadExtensionConfig();
	if (!config.enabled) {
		return undefined;
	}

	writeDebugArtifact(
		"compaction-event",
		{
			event: "session_before_compact",
			customInstructions: event.customInstructions,
			preparation: {
				tokensBefore: event.preparation.tokensBefore,
				firstKeptEntryId: event.preparation.firstKeptEntryId,
				previousSummaryPresent: Boolean(event.preparation.previousSummary),
				messagesToSummarizeCount: event.preparation.messagesToSummarize.length,
				turnPrefixMessagesCount: event.preparation.turnPrefixMessages.length,
			},
		},
		config,
		ctx,
	);

	if (event.signal.aborted) {
		return { cancel: true };
	}

	// Branch 1a: Anthropic Messages uses on-demand server-side compaction.
	if (ctx.model?.api === ANTHROPIC_MESSAGES_API) {
		const anthropicOutcome = await runAnthropicCompact(event, ctx, config, dependencies, state);
		if (anthropicOutcome.outcome === "success") {
			return { compaction: anthropicOutcome.compaction };
		}
		if (anthropicOutcome.outcome === "aborted") {
			return { cancel: true };
		}
		if (anthropicOutcome.outcome === "unguarded") {
			return undefined;
		}
		// failed: fall through; the Responses branch declines and the fallback runs.
	}

	// Branch 1b: Responses-family APIs use the native /responses/compact endpoint.
	const resolution = await resolveNativeCompactionEnvironment(ctx, {
		enabled: config.enabled,
		responsesCompactApis: config.responsesCompactApis,
	});
	if (resolution.ok) {
		let responsesOutcome: ResponsesCompactOutcome;

		if (config.compactionVersion === "v2") {
			responsesOutcome = await runResponsesV2Compact(event, ctx, config, resolution.runtime, dependencies, state);
		} else {
			responsesOutcome = await runResponsesV1Compact(event, ctx, config, resolution.runtime, dependencies, state);
		}

		if (responsesOutcome.outcome === "success") {
			return { compaction: responsesOutcome.compaction };
		}
		if (responsesOutcome.outcome === "aborted") {
			return { cancel: true };
		}
		if (responsesOutcome.outcome === "unguarded") {
			return undefined;
		}
		if (responsesOutcome.outcome === "blocked") {
			logAffinityRecovery(ctx, config, AFFINITY_COMPACT_BLOCKED, "error");
			return { cancel: true };
		}
		// failed: fall through to the configured-model fallback below.
	} else {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.responses-compact-unavailable",
				reason: resolution.reason,
				provider: resolution.provider,
				api: resolution.api,
				model: resolution.model,
				baseUrl: resolution.baseUrl,
			},
			config,
			ctx,
		);
	}

	// Branch 2: run pi's native compaction method with the configured model.
	const fallback = await dependencies.runNativeFallbackCompaction({
		ctx,
		event,
		config,
		sessionId: getSessionId(ctx),
		maskPreparation: (preparation) => maskPreparation(maskerFor(state, ctx), preparation),
	});
	if (!fallback.ok && fallback.reason === "credential-guard-unavailable") {
		logCredentialGuardUnavailable(ctx, config);
		return undefined;
	}
	if (fallback.ok) {
		if (ctx.hasUI) {
			ctx.ui.notify(
				`${EXTENSION_ID}: compacted with ${fallback.model.provider}/${fallback.model.id} (native method)`,
				"info",
			);
		}
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.fallback-success",
				model: fallback.model,
				usage: fallback.usage,
			},
			config,
			ctx,
		);
		return { compaction: fallback.result };
	}

	if (fallback.reason === "aborted") {
		return { cancel: true };
	}

	writeDebugArtifact(
		"compaction-event",
		{
			event: "session_before_compact.fallback-skip",
			reason: fallback.reason,
			modelSpec: fallback.modelSpec,
			errorMessage: fallback.errorMessage,
		},
		config,
		ctx,
	);

	// Intentional pi-default paths: no configured model, or it matches the current one.
	if (fallback.reason !== "no-model-configured" && fallback.reason !== "same-as-current-model") {
		notifyWarning(
			ctx,
			`compaction model "${fallback.modelSpec}" unusable (${fallback.reason}${fallback.errorMessage ? `: ${fallback.errorMessage}` : ""}); using pi's default compaction`,
		);
	}

	// Branch 3: pi's default native compaction with the current model.
	return undefined;
}

function rewriteAnthropicRequest(
	event: BeforeProviderRequestEvent,
	ctx: ExtensionContext,
	config: ExtensionConfig,
	state: RuntimeState,
) {
	const payload = event.payload;
	if (!isAnthropicMessagesPayload(payload)) {
		return undefined;
	}
	rememberAnthropicTools(payload, getSessionId(ctx));

	const identity = getAnthropicIdentity(ctx);
	const branchEntries = ctx.sessionManager.getBranch();
	const replay = identity && payload.model === identity.model
		? resolveAnthropicReplay(branchEntries, identity)
		: undefined;
	if (!replay) {
		return undefined;
	}

	const rewritten = replaceSummaryWithBlock(payload, replay.entry.summary, replay.block);
	writeDebugArtifact(
		"provider-request",
		{
			event: rewritten ? "before_provider_request.anthropic-replay" : "before_provider_request.anthropic-replay-skip",
			...identity,
			compactionEntryId: replay.entry.id,
			payload: rewritten ?? payload,
		},
		config,
		ctx,
	);
	if (rewritten) {
		state.pendingAnthropicReplay = replay.entry.id;
	}
	return rewritten;
}

async function handleBeforeProviderRequest(
	event: BeforeProviderRequestEvent,
	ctx: ExtensionContext,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState = {},
) {
	const { config } = dependencies.loadExtensionConfig();
	if (!config.enabled) {
		return undefined;
	}

	state.pendingAnthropicReplay = undefined;
	state.pendingResponsesReplay = undefined;
	if (ctx.model?.api === ANTHROPIC_MESSAGES_API) {
		return rewriteAnthropicRequest(event, ctx, config, state);
	}

	// Capture compact-relevant request fields (tools, reasoning, ...) for the next
	// /responses/compact call, regardless of whether this request gets rewritten.
	if (isResponsesCompatiblePayload(event.payload)) {
		rememberRequestContext(event.payload, getSessionId(ctx));
	}

	const resolution = await resolveNativeCompactionEnvironment(
		ctx,
		{
			enabled: config.enabled,
			responsesCompactApis: config.responsesCompactApis,
		},
		event.payload,
	);
	if (resolution.ok === false) {
		writeDebugArtifact(
			"provider-request",
			{
				event: "before_provider_request.skip",
				reason: resolution.reason,
				provider: resolution.provider,
				api: resolution.api,
				model: resolution.model,
				baseUrl: resolution.baseUrl,
				currentModel: getCurrentModelDebugInfo(ctx),
				payload: event.payload,
			},
			config,
			ctx,
		);
		return undefined;
	}

	const runtime = resolution.runtime;
	const payload = runtime.payload;
	if (!payload) {
		return undefined;
	}
	const branchEntries = ctx.sessionManager.getBranch();
	const latestNativeCompaction = resolveLatestNativeCompactionEntry(branchEntries, {
		provider: runtime.provider,
		api: runtime.api,
		model: runtime.model,
		baseUrl: runtime.baseUrl,
	});
	if (!latestNativeCompaction.ok) {
		writeDebugArtifact(
			"provider-request",
			{
				event: "before_provider_request.no-native-compaction",
				reason: latestNativeCompaction.reason,
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
				branchEntries: branchEntries.length,
				latestCompactionIndex: latestNativeCompaction.latestCompactionIndex,
				latestCompactionIdentity: getCompactionIdentityDebugInfo(latestNativeCompaction.latestCompaction),
				payload: runtime.payload,
			},
			config,
			ctx,
		);
		return undefined;
	}

	const latestNativeCompactionEntry = latestNativeCompaction.entry;
	// The gateway rejected this compaction's signed item: never inject it again.
	if (isAffinityRetired(branchEntries, latestNativeCompactionEntry.id)) {
		const safe = buildAffinitySafePayload(runtime.currentModel, payload, branchEntries, latestNativeCompactionEntry);
		// Fail closed: Pi's payload carries only placeholder summaries, so abort before
		// the SDK sends anything; the empty input holds no truncated history either.
		const safePayload = safe.ok ? safe.payload : { ...payload, input: [] };
		writeDebugArtifact(
			"provider-request",
			{
				event: safe.ok ? "before_provider_request.affinity-safe-replay" : "before_provider_request.affinity-blocked",
				compactionEntryId: latestNativeCompactionEntry.id,
				rebuiltFromTranscript: Boolean(safe.ok && safe.payload),
				payload: safePayload ?? payload,
			},
			config,
			ctx,
		);
		if (!safe.ok) {
			ctx.abort();
			logAffinityRecovery(ctx, config, isAffinityRebuildComplete(branchEntries, runtime.currentModel) ? AFFINITY_BLOCKED_NO_PREAMBLE : AFFINITY_BLOCKED, "error");
		}
		return safePayload;
	}

	const rewrite = rewriteResponsesPayloadWithNativeReplay({
		model: runtime.currentModel,
		payload,
		branchEntries,
		compactionEntry: latestNativeCompactionEntry,
	});
	if (!rewrite.ok) {
		writeDebugArtifact(
			"provider-request",
			{
				event: "before_provider_request.rewrite-failed",
				reason: rewrite.reason,
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
				compactionEntryId: latestNativeCompactionEntry.id,
				parity: rewrite.parity,
				payload: runtime.payload,
			},
			config,
			ctx,
		);
		return undefined;
	}

	state.pendingResponsesReplay = latestNativeCompactionEntry.id;

	writeDebugArtifact(
		"provider-request",
		{
			event: "before_provider_request.native-rewrite",
			provider: runtime.provider,
			api: runtime.api,
			model: runtime.model,
			baseUrl: runtime.baseUrl,
			compactionEntryId: latestNativeCompactionEntry.id,
			boundaryIndex: rewrite.segments.boundaryIndex,
			firstKeptEntryIndex: rewrite.segments.firstKeptEntryIndex,
			originalInputItems: payload.input.length,
			rewrittenInputItems: rewrite.rewrittenPayload.input.length,
			freshPreambleItems: rewrite.segments.freshPreamble.length,
			trailingPreambleItems: rewrite.segments.trailingPreamble.length,
			compactionSummaryItems: rewrite.segments.compactionSummary.length,
			preCompactionKeptItems: rewrite.segments.preCompactionKeptWindow.input.length,
			compactedItems: rewrite.segments.compactedWindow.length,
			postCompactionTailItems: rewrite.segments.postCompactionTail.input.length,
			payload: rewrite.rewrittenPayload,
			originalPayload: runtime.payload,
		},
		config,
		ctx,
	);

	return rewrite.rewrittenPayload;
}

// An opaque window has no recoverable transcript: /compact would make its loss permanent.
const AFFINITY_KEEP_HISTORY =
	"to keep all history, start a new session with /new, or use /tree to return to a point before the earlier compaction";
const AFFINITY_BLOCKED = `blocked (the context rebuilt without the retired compaction would drop compacted history; nothing was sent; ${AFFINITY_KEEP_HISTORY})`;
const AFFINITY_COMPACT_BLOCKED = `compaction cancelled (an opaque compaction has no recoverable branch transcript; compacting now would lose its history for good; ${AFFINITY_KEEP_HISTORY})`;
const AFFINITY_BLOCKED_NO_PREAMBLE =
	"blocked (the context rebuilt without the retired compaction would drop compacted history; nothing was sent; run /compact or retry)";

function logAffinityRecovery(
	ctx: ExtensionContext,
	config: ExtensionConfig,
	outcome: string,
	level: "warning" | "error" = "warning",
): void {
	writeDebugArtifact("compaction-event", { event: "compaction-affinity-recovery", outcome }, config, ctx);
	if (ctx.hasUI) {
		ctx.ui.notify(`${EXTENSION_ID}: compaction-affinity-recovery: ${outcome}`, level);
	}
}

/**
 * Recompact once on the current account after expanding every native Responses
 * window from the branch transcript, through the extension's own compaction path.
 */
async function recompactAfterAffinityMiss(
	ctx: ExtensionContext,
	config: ExtensionConfig,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
	branchEntries: readonly SessionEntry[],
	firstKeptEntryId: string,
	tokensBefore: number,
): Promise<CompactionResult | undefined> {
	const resolution = await resolveNativeCompactionEnvironment(ctx, {
		enabled: config.enabled,
		responsesCompactApis: config.responsesCompactApis,
	});
	if (!resolution.ok) return undefined;
	const event = {
		type: "session_before_compact",
		preparation: { firstKeptEntryId, tokensBefore, messagesToSummarize: [], turnPrefixMessages: [] },
		branchEntries,
		signal: ctx.signal ?? new AbortController().signal,
	} as unknown as SessionBeforeCompactEvent;
	const run = config.compactionVersion === "v2" ? runResponsesV2Compact : runResponsesV1Compact;
	const outcome = await run(event, ctx, config, resolution.runtime, dependencies, state, branchEntries);
	return outcome.outcome === "success" ? outcome.compaction : undefined;
}

/**
 * The gateway answered 409 compaction_affinity_missing to a request that replayed a
 * signed compaction item: retire that compaction for good. A single plain-text
 * summary already carries the history, so Pi's own payload is resent. Otherwise
 * expand every native Responses window and recompact the transcript on the current
 * account and resend once with that compaction; if that fails, resend nothing. The
 * error turn ran no tools, so a resend re-executes none. One recovery per user
 * prompt, so this cannot loop.
 */
async function recoverCompactionAffinity(
	pi: ExtensionAPI,
	event: TurnEndEvent,
	ctx: ExtensionContext,
	compactionEntryId: string,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
): Promise<TurnEndEventResult | undefined> {
	const { config } = dependencies.loadExtensionConfig();
	if (state.affinityRecoveryUsed) {
		logAffinityRecovery(ctx, config, "already-recovered (one recovery per turn; not retrying again)", "error");
		return undefined;
	}
	state.affinityRecoveryUsed = true;

	const retire = { type: "custom" as const, customType: COMPACTION_AFFINITY_RETIRED_ENTRY, data: { compactionEntryId } };
	const failedEntryId = event.messageEntryId;
	if (!failedEntryId) {
		// Pi before 0.87 has no turn_end boundary results: retire now, resend nothing.
		pi.appendEntry(retire.customType, retire.data);
		logAffinityRecovery(
			ctx,
			config,
			"retired (nothing was resent; run /compact to recompact on this account, or retry: the next prompt sends the uncompacted transcript)",
			"error",
		);
		return undefined;
	}
	const dropFailed = { type: "context_edit" as const, targetId: failedEntryId, replacement: null };
	const branch = ctx.sessionManager.getBranch();
	const entry = branch.find((candidate) => candidate.id === compactionEntryId);
	const timestamp = new Date().toISOString();
	const pending = [
		...branch,
		{ ...retire, id: `${EXTENSION_ID}.pending-retire`, parentId: null, timestamp },
		{ ...dropFailed, id: `${EXTENSION_ID}.pending-edit`, parentId: null, timestamp },
	] as SessionEntry[];
	if (!isNativeCompactionEntry(entry) || !isAffinityRebuildComplete(pending, ctx.model)) {
		// Validate all windows, including retired ones, before making any request.
		logAffinityRecovery(ctx, config, AFFINITY_BLOCKED, "error");
		return { entries: [retire] };
	}
	if (canUseAffinityPlainSummary(pending, entry)) {
		state.resendAfterAffinityRecovery = true;
		logAffinityRecovery(ctx, config, "retrying (compaction retired; resending once with its plain-text summary)");
		return { entries: [retire, dropFailed] };
	}

	const compaction = await recompactAfterAffinityMiss(
		ctx,
		config,
		dependencies,
		state,
		pending,
		failedEntryId,
		entry.tokensBefore,
	);
	if (!compaction) {
		logAffinityRecovery(
			ctx,
			config,
			"blocked (recompaction on this account failed; nothing was resent, because a resend without the compaction would drop the summarized history; run /compact or retry)",
			"error",
		);
		return { entries: [retire] };
	}
	state.resendAfterAffinityRecovery = true;
	logAffinityRecovery(ctx, config, "retrying (compaction retired and recompacted on this account; resending once)");
	return {
		entries: [
			retire,
			dropFailed,
			{ type: "compaction", summary: compaction.summary, firstKeptEntryId: failedEntryId, details: compaction.details },
		],
	};
}

/**
 * Anthropic checkpoints contain a plain summary alongside the signature. Re-sign
 * that same summary on the current account, preserving the kept/live tail verbatim.
 * Never replay the unknown signer into the recompaction request, or fall back to
 * another compaction strategy when the current account cannot recompact it.
 */
async function recoverAnthropicCompactionAffinity(
	pi: ExtensionAPI,
	event: TurnEndEvent,
	ctx: ExtensionContext,
	compactionEntryId: string,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
): Promise<TurnEndEventResult | undefined> {
	const { config } = dependencies.loadExtensionConfig();
	if (state.affinityRecoveryUsed) {
		logAffinityRecovery(ctx, config, "already-recovered (one recovery per turn; not retrying again)", "error");
		return undefined;
	}
	state.affinityRecoveryUsed = true;
	const entry = findLatestCompactionEntry(ctx.sessionManager.getBranch());
	if (!isNativeCompactionEntry(entry) || entry.id !== compactionEntryId ||
		entry.details.strategy !== ANTHROPIC_COMPACTION_STRATEGY || !entry.summary.trim()) {
		logAffinityRecovery(ctx, config, "blocked (the replayed Anthropic checkpoint has no current plain summary; nothing was resent)", "error");
		return undefined;
	}
	const retire = { type: "custom" as const, customType: ANTHROPIC_BLOCK_REJECTED_ENTRY, data: { compactionEntryId } };
	if (!event.messageEntryId) {
		pi.appendEntry(retire.customType, retire.data);
		logAffinityRecovery(ctx, config, "retired (this runtime cannot resend automatically; the next prompt uses the plain summary)", "error");
		return undefined;
	}
	const compactEvent = {
		type: "session_before_compact",
		preparation: { firstKeptEntryId: entry.firstKeptEntryId, tokensBefore: entry.tokensBefore, messagesToSummarize: [], turnPrefixMessages: [] },
		signal: ctx.signal ?? new AbortController().signal,
	} as unknown as SessionBeforeCompactEvent;
	// Only the previous plain summary is recompressed; kept turns and the current
	// prompt remain outside the new checkpoint, exactly as before the failed turn.
	const outcome = await runAnthropicCompact(compactEvent, ctx, config, dependencies, state, true);
	if (outcome.outcome !== "success") {
		logAffinityRecovery(ctx, config, "blocked (Anthropic recompaction on this account failed; nothing was resent; run /compact or retry)", "error");
		return { entries: [retire] };
	}
	state.resendAfterAffinityRecovery = true;
	logAffinityRecovery(ctx, config, "retrying (Anthropic compaction retired and recompacted on this account; resending once)");
	return {
		entries: [
			retire,
			{ type: "context_edit", targetId: event.messageEntryId, replacement: null },
			{ type: "compaction", summary: outcome.compaction.summary, firstKeptEntryId: entry.firstKeptEntryId, details: outcome.compaction.details },
		],
	};
}

export function registerExtensionRuntime(
	pi: ExtensionAPI,
	dependencies: ExtensionRuntimeDependencies = DEFAULT_DEPENDENCIES,
): void {
	const state: RuntimeState = {
		getThinkingLevel: () => pi.getThinkingLevel?.(),
		maskMessages: (ctx, messages) => requestMaskedMessages(pi, getSessionId(ctx), messages),
	};

	pi.on("session_start", (_event, ctx) => {
		const { config, source, warnings } = dependencies.loadExtensionConfig();
		if (!config.enabled) return;

		if (warnings.length > 0 && ctx.hasUI && config.debug) {
			ctx.ui.notify(`${EXTENSION_ID}: ${warnings[0]}`, "warning");
		}

		const artifactPath = writeDebugArtifact(
			"lifecycle",
			{
				event: "session_start",
				config,
				configSource: source,
				warnings,
			},
			config,
			ctx,
		);

		if (ctx.hasUI && (config.notifyOnLoad || config.debug)) {
			ctx.ui.notify(
				artifactPath
					? `${EXTENSION_ID} loaded • debug artifacts → ${artifactPath}`
					: `${EXTENSION_ID} loaded`,
				"info",
			);
		}
	});

	pi.on("session_before_compact", (event, ctx) =>
		handleSessionBeforeCompact(event, ctx, dependencies, state),
	);
	pi.on("before_provider_request", (event, ctx) => {
		// Any new request, including a queued follow-up, already serves as the resend.
		state.resendAfterBlockRejection = false;
		state.resendAfterAffinityRecovery = false;
		return handleBeforeProviderRequest(event, ctx, dependencies, state);
	});
	pi.on("after_provider_response", (event) => {
		// A status alone cannot tell a rejected block from another 400, so a 400 waits
		// for turn_end and its error text. Pi 0.87 fires this hook only for 2xx
		// Anthropic responses, because the SDK throws on an error status first.
		if (event.status !== 400) state.pendingAnthropicReplay = undefined;
		// Likewise, only the error text tells the gateway's affinity 409 from another one.
		if (event.status !== 409) state.pendingResponsesReplay = undefined;
	});
	pi.on("before_agent_start", () => {
		state.affinityRecoveryUsed = false;
		return undefined;
	});
	pi.on("turn_end", (event, ctx) => {
		const responsesReplay = state.pendingResponsesReplay;
		state.pendingResponsesReplay = undefined;
		const compactionEntryId = state.pendingAnthropicReplay;
		state.pendingAnthropicReplay = undefined;
		if (responsesReplay && isCompactionAffinityMissing(event.message)) {
			return recoverCompactionAffinity(pi, event, ctx, responsesReplay, dependencies, state);
		}
		if (compactionEntryId && isCompactionAffinityMissing(event.message)) {
			return recoverAnthropicCompactionAffinity(pi, event, ctx, compactionEntryId, dependencies, state);
		}
		if (!compactionEntryId || !isAnthropicBlockRejection(event.message)) return undefined;
		if (!event.messageEntryId) {
			// ponytail: Pi before 0.87 has no turn_end boundary results, so record the
			// retirement directly; there, the next prompt recovers instead of a resend.
			pi.appendEntry(ANTHROPIC_BLOCK_REJECTED_ENTRY, { compactionEntryId });
			notifyWarning(ctx, "provider rejected the Anthropic compaction block; replaying Pi's summary from now on");
			return undefined;
		}
		state.resendAfterBlockRejection = true;
		notifyWarning(ctx, "provider rejected the Anthropic compaction block; resending once with Pi's summary");
		return {
			entries: [
				// Later requests replay Pi's summary instead of the block.
				{ type: "custom", customType: ANTHROPIC_BLOCK_REJECTED_ENTRY, data: { compactionEntryId } },
				// Omit the failed reply from model context so the run can resend; the log keeps it.
				{ type: "context_edit", targetId: event.messageEntryId, replacement: null },
			],
		};
	});
	// Pi ends a run on an error turn and ignores turn_end continuation there, so the
	// resend happens at the settle boundary. The flag allows exactly one resend, and
	// that request no longer carries the retired block, so it cannot loop.
	pi.on("agent_before_settle", () => {
		if (!state.resendAfterBlockRejection && !state.resendAfterAffinityRecovery) return undefined;
		state.resendAfterBlockRejection = false;
		state.resendAfterAffinityRecovery = false;
		return { continue: true };
	});

	pi.on("model_select", (event, ctx) => {
		if (!ctx.hasUI || !dependencies.loadExtensionConfig().config.enabled) return;
		const warning = describeUnreadableCheckpoint(ctx.sessionManager.getBranch(), event.model);
		if (!warning) return;
		state.warnedCheckpointSwitches ??= new Set();
		if (state.warnedCheckpointSwitches.has(warning.key)) return;
		state.warnedCheckpointSwitches.add(warning.key);
		notifyWarning(ctx, warning.message);
	});

	pi.on("session_compact_failed", (event, ctx) => {
		const { config } = dependencies.loadExtensionConfig();
		if (!config.enabled) return;

		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_compact_failed",
				reason: event.reason,
				errorMessage: event.errorMessage,
				aborted: event.aborted,
				willRetry: event.willRetry,
				fromExtension: event.fromExtension,
			},
			config,
			ctx,
		);
	});
}

export default registerExtensionRuntime;
