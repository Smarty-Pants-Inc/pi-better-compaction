import type {
	BeforeProviderRequestEvent,
	CompactionEntry,
	CompactionResult,
	ExtensionAPI,
	ExtensionContext,
	SessionBeforeCompactEvent,
	SessionBeforeCompactResult,
	SessionEntry,
	TurnEndEvent,
	TurnEndEventResult,
} from "@earendil-works/pi-coding-agent";
import { convertToLlm, serializeConversation, SettingsManager } from "@earendil-works/pi-coding-agent";
import type { Api, Message, Model, OpenAIResponsesCompat } from "@earendil-works/pi-ai";
import type { AgentMessage, ThinkingLevel } from "@earendil-works/pi-agent-core";
import {
	ANTHROPIC_BLOCK_REJECTED_ENTRY,
	ANTHROPIC_MESSAGE_ID,
	ANTHROPIC_MESSAGES_API,
	type AnthropicCompactionBlock,
	type AnthropicReplay,
	executeAnthropicCompaction,
	getAnthropicTools,
	hasCompactionBeta,
	hasToolHistory,
	isAnthropicCompactionBlock,
	isAnthropicMessagesPayload,
	isContextManagementConflict,
	rememberAnthropicTools,
	replaceSummaryWithBlock,
	resolveAnthropicReplayDecision,
} from "./anthropic-compaction";
import {
	addRouteRegistration,
	bindRegistrationSession,
	countSessionRegistrations,
	isRouteTagLike,
	readRouteMask,
	removeRouteRegistration,
	type RouteBinding,
	type RouteMask,
	type RouteRegistration,
	sameRouteBinding,
	sha8,
	credentialFreeUrl,
} from "./route-binding";
import { executeNativeCompaction } from "./compact-client";
import { MASK_MESSAGES_EVENT, requestMaskedMessages, type MessageMasker } from "./credential-guard";
import { executeV2Compaction } from "./compact-client-v2";
import { loadExtensionConfig } from "./config";
import {
	buildAffinityRetiredSessionMessages,
	buildAffinitySafePayload,
	COMPACTION_AFFINITY_RETIRED_ENTRY,
	canUseAffinityPlainSummary,
	hasPlainSummary,
	isAffinityRebuildComplete,
	isAffinityRetired,
	isCompactionAffinityMissing,
	resolveReplayableNativeCompaction,
} from "./compaction-affinity";
import { writeDebugArtifact } from "./debug";
import { findLatestCompactionEntry, resolveLatestNativeCompactionEntry } from "./details-store";
import { parseModelSpec, runNativeFallbackCompaction } from "./native-fallback";
import {
	alignPrunedInput,
	extractFreshAuthoritativePreamble,
	rewriteResponsesPayloadWithNativeReplay,
	serializeLiveTailToResponsesInput,
	serializeNativeReplayTail,
} from "./payload-rewrite";
import { getCompactionRequestExtras, getHistoryProjection, rememberRequestContext } from "./request-context-cache";
import { compactFittingPrefix, estimateInput, InputBoundary, inputLimit, refusedBeforeOutput, requestFrame, sizeRequest } from "./fitting-prefix";
import {
	isResponsesCompatiblePayload,
	isSupportedApi,
	type ResponsesCompatibleRequestPayload,
	normalizeBaseUrl,
	resolveNativeCompactionEnvironment,
	type NativeCompactionRuntime,
} from "./runtime";
import { acceptStoppedReplyProjection, clearStoppedReplyProjection, serializeMessagesToCompactRequest, serializeMessagesToResponsesInput, STOPPED_REPLY_PROJECTION_EVENT, type NativeCompactionRequestBody, type ResponsesInputItem } from "./serializer";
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
	/** No masking hook answered: nothing was sent, and Pi runs its own compaction. */
	| { outcome: "unguarded" }
	| { outcome: "blocked" }
	| { outcome: "failed" };

export type ExtensionRuntimeDependencies = {
	loadExtensionConfig: typeof loadExtensionConfig;
	executeNativeCompaction: typeof executeNativeCompaction;
	executeV2Compaction: typeof executeV2Compaction;
	runNativeFallbackCompaction: typeof runNativeFallbackCompaction;
	executeAnthropicCompaction: typeof executeAnthropicCompaction;
	/** The launcher's per-launch route mask; default: read beside Pi's agent files. */
	readRouteMask?: () => RouteMask;
};

/** Custom session entry recording each Anthropic replay decision of a managed launch. Content-free. */
export const ANTHROPIC_REPLAY_DECISION_ENTRY = "pi-better-compaction.anthropic-replay-decision";

export type AnthropicReplayDecision = {
	v: 1;
	/** `request`: an ordinary provider request; `summarize`: the prior block in a summary request. */
	path: "request" | "summarize";
	decision: "inserted" | "declined";
	reason: string;
	/** First 8 hex digits of SHA-256 of the live route identity (tag or URL), when one was established. */
	routeTag: string | null;
	/** First 8 hex digits of SHA-256 of the candidate block's stored JSON, when there is one. */
	blockSha8: string | null;
	/** Whether the request as sent carries the compaction beta. */
	beta: boolean;
	compactionEntryId: string | null;
};

/** Per-registration state shared by the provider request and response hooks. */
type RuntimeState = {
	/** Asks the masking hook for masked clones; undefined when none answered. */
	maskMessages?: (ctx: ExtensionContext, messages: readonly AgentMessage[]) => AgentMessage[] | undefined;
	/** This registration in the process-wide registry, with the launcher's binding. */
	registration?: RouteRegistration;
	/** Reads the launcher's route mask for this launch (once, on first use). */
	readRouteMask?: () => RouteMask;
	routeMask?: RouteMask;
	/** Append a custom session entry (Pi's appendEntry). */
	record?: (customType: string, data: unknown) => void;
	pendingInline?: NativeCompactionDetails;
	measuring?: boolean;
	seenRequest?: boolean;
	inputLimits?: Map<string, number>;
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

const CREDENTIAL_GUARD_UNAVAILABLE = "credential-guard-unavailable";

function maskerFor(state: RuntimeState, ctx: ExtensionContext): MessageMasker {
	return (messages) => state.maskMessages?.(ctx, messages);
}

/** Nothing was sent: the masking hook did not answer, so Pi runs its own compaction. */
function logCredentialGuardUnavailable(
	ctx: ExtensionContext,
	config: ExtensionConfig,
	identity?: { provider?: string; api?: string; model?: string },
	instead = "using pi's own compaction",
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
	notifyWarning(ctx, `no masking hook answered ${MASK_MESSAGES_EVENT}; nothing was sent, ${instead}`);
}

type MaskableEntry = { type: string; message?: unknown; content?: unknown; summary?: unknown };

/** The model-visible text of an entry as a message, or undefined when the entry carries none. */
function entryAsMessage(entry: SessionEntry): AgentMessage | undefined {
	const e = entry as unknown as MaskableEntry;
	if (e.type === "message" && e.message) return e.message as AgentMessage;
	if (e.type === "custom_message") return { role: "custom", content: e.content } as unknown as AgentMessage;
	if ((e.type === "compaction" || e.type === "branch_summary") && typeof e.summary === "string") {
		return { role: e.type === "compaction" ? "compactionSummary" : "branchSummary", summary: e.summary } as unknown as AgentMessage;
	}
	return undefined;
}

/**
 * Clones of the entries with every message, custom message and summary replaced by the
 * masking hook's answer, in one request. Ids, order and other fields are kept, so replay
 * checks see the same branch. Undefined when the hook did not answer.
 */
function maskBranchEntries(mask: MessageMasker, entries: readonly SessionEntry[]): SessionEntry[] | undefined {
	const positions: number[] = [];
	const messages: AgentMessage[] = [];
	entries.forEach((entry, index) => {
		const message = entryAsMessage(entry);
		if (message) {
			positions.push(index);
			messages.push(message);
		}
	});
	const masked = mask(messages);
	if (!masked) return undefined;
	const out = [...entries];
	positions.forEach((index, i) => {
		const entry = entries[index] as unknown as MaskableEntry;
		const next = masked[i] as unknown as { content?: unknown; summary?: unknown };
		out[index] = (entry.type === "message"
			? { ...entry, message: next }
			: entry.type === "custom_message"
				? { ...entry, content: next.content }
				: { ...entry, summary: next.summary }) as unknown as SessionEntry;
	});
	return out;
}

/** Masked clone of everything the compaction model would read; undefined without a masking hook. */
function maskPreparation(
	mask: MessageMasker,
	preparation: SessionBeforeCompactEvent["preparation"],
): SessionBeforeCompactEvent["preparation"] | undefined {
	const { messagesToSummarize, turnPrefixMessages, previousSummary } = preparation;
	const summary = typeof previousSummary === "string"
		? [{ role: "compactionSummary", summary: previousSummary } as unknown as AgentMessage]
		: [];
	const masked = mask([...messagesToSummarize, ...turnPrefixMessages, ...summary]);
	if (!masked) return undefined;
	const end = messagesToSummarize.length + turnPrefixMessages.length;
	return {
		...preparation,
		messagesToSummarize: masked.slice(0, messagesToSummarize.length),
		turnPrefixMessages: masked.slice(messagesToSummarize.length, end),
		...(summary.length ? { previousSummary: (masked[end] as unknown as { summary: string }).summary } : {}),
	};
}

function buildCompactionInstructions(systemPrompt: string, customInstructions?: string): string {
	const guidance = customInstructions?.trim();
	if (!guidance) {
		return systemPrompt;
	}

	return `${systemPrompt}\n\nAdditional compaction guidance:\n${guidance}`;
}

// Pi already presents these summaries as text. Compact its projection, not the
// replaced transcript, an older matching window or a foreign signed block.
function canCompactFromSummary(entry: CompactionEntry | undefined): boolean {
	return !!entry && hasPlainSummary(entry) &&
		(!isNativeCompactionEntry(entry) || entry.details.strategy === ANTHROPIC_COMPACTION_STRATEGY);
}

async function runResponsesV1Compact(
	event: SessionBeforeCompactEvent,
	ctx: ExtensionContext,
	config: ExtensionConfig,
	runtime: NativeCompactionRuntime,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
	branchEntries: readonly SessionEntry[] = ctx.sessionManager.getBranch(),
	// The gate sent this branch native: the V1 request has no fitting prefix or spill, so it must fit whole.
	fitWhole = false,
): Promise<ResponsesCompactOutcome> {
	const instructions = buildCompactionInstructions(ctx.getSystemPrompt(), event.customInstructions);
	const mask = maskerFor(state, ctx);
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

	let requestSource: "session-context" | "non-native-session-context" | "latest-native-replay";
	let request: NativeCompactionRequestBody;
	if (latestNativeCompaction.ok) {
		// Only masked clones of the live tail are sent; the stored window is the provider's own output.
		const liveTailEntries = maskBranchEntries(mask, branchEntries.slice(latestNativeCompaction.index + 1));
		if (!liveTailEntries) {
			logCredentialGuardUnavailable(ctx, config, runtime);
			return { outcome: "unguarded" };
		}
		requestSource = "latest-native-replay";
		const input: ResponsesInputItem[] = [
			...(cloneOpaqueWindow(latestNativeCompaction.entry.details.compactedWindow) as ResponsesInputItem[]),
			...serializeLiveTailToResponsesInput({
				model: runtime.currentModel,
				entries: liveTailEntries,
				...getHistoryProjection(runtime.model, getSessionId(ctx)),
			}),
		];
		request = {
			model: runtime.currentModel.id,
			input,
			instructions,
		};
	} else if (
		latestNativeCompaction.reason === "no-compaction" ||
		// The gateway cannot use the retired signed item; recompact from the branch transcript it summarized.
		latestNativeCompaction.reason === "affinity-retired" ||
		canCompactFromSummary(latestNativeCompaction.latestCompaction) ||
		(latestNativeCompaction.reason === "latest-compaction-not-native" &&
			config.allowCompactionContinuityBreak)
	) {
		requestSource =
			latestNativeCompaction.reason === "no-compaction" ? "session-context" : "non-native-session-context";
		const messages = mask(
			latestNativeCompaction.reason === "affinity-retired"
				? buildAffinityRetiredSessionMessages(branchEntries, runtime.currentModel)
				: buildSessionMessages(ctx),
		);
		if (!messages) {
			logCredentialGuardUnavailable(ctx, config, runtime);
			return { outcome: "unguarded" };
		}
		request = serializeMessagesToCompactRequest({
			model: runtime.currentModel,
			messages,
			instructions,
			...getHistoryProjection(runtime.model, getSessionId(ctx)),
		});
	} else {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.v1-compact-skip",
				reason: latestNativeCompaction.reason,
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
				latestCompactionIndex: latestNativeCompaction.latestCompactionIndex,
				latestCompactionIdentity: getCompactionIdentityDebugInfo(latestNativeCompaction.latestCompaction),
			},
			config,
			ctx,
		);
		return { outcome: "failed" };
	}

	// Mirror the latest codex_rs CompactionInput fields captured from the most
	// recent live provider request for this model (tools, reasoning, etc.).
	const extras = getCompactionRequestExtras(runtime.model, getSessionId(ctx));
	if (extras) {
		request = { ...request, ...extras };
	}

	if (fitWhole) {
		const limit = routeInputLimit(ctx, runtime, event.preparation.settings?.reserveTokens);
		const { input, ...frame } = request;
		const size = input.reduce((sum, item) => sum + estimateInput(item), 0) + requestFrame(frame);
		if (size >= limit) {
			writeDebugArtifact("compaction-event", { event: "session_before_compact.v1-input-over-limit", size, inputLimit: limit }, config, ctx);
			return { outcome: "failed" };
		}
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
	inline?: { history: unknown[]; frame: number; limit: number },
): Promise<ResponsesCompactOutcome> {
	let starts = new Map<number, Message>();
	// Rebuild history as this session's live requests show it (grammar-tool calls, stopped replies), so an
	// inline history aligns and a split tail keeps Pi's item types (tracker #25624, #25654).
	const projection = getHistoryProjection(runtime.model, getSessionId(ctx));
	const { grammarTools } = projection;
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

	// Every rebuild reads masked clones only, asked for once. An inline compaction sends Pi's
	// own request history (already the model's view), so there the rebuild is only compared
	// with it and the raw transcript may stand in when no masking hook answers.
	const rebuildsFromSummary = !latestNativeCompaction.ok && (
		latestNativeCompaction.reason === "no-compaction" ||
		latestNativeCompaction.reason === "affinity-retired" ||
		canCompactFromSummary(latestNativeCompaction.latestCompaction) ||
		(latestNativeCompaction.reason === "latest-compaction-not-native" && config.allowCompactionContinuityBreak)
	);
	const mask = maskerFor(state, ctx);
	let maskedBranch: readonly SessionEntry[] | undefined;
	let maskedMessages: AgentMessage[] | undefined;
	if (latestNativeCompaction.ok) {
		maskedBranch = maskBranchEntries(mask, branchEntries) ?? (inline ? branchEntries : undefined);
	} else if (rebuildsFromSummary) {
		const messages = latestNativeCompaction.reason === "affinity-retired"
			? buildAffinityRetiredSessionMessages(branchEntries, runtime.currentModel)
			: buildSessionMessages(ctx);
		maskedMessages = mask(messages) ?? (inline ? messages : undefined);
	}
	if ((latestNativeCompaction.ok && !maskedBranch) || (rebuildsFromSummary && !maskedMessages)) {
		logCredentialGuardUnavailable(ctx, config, runtime);
		return { outcome: "unguarded" };
	}

	let requestSource: "session-context" | "non-native-session-context" | "latest-native-replay";
	let request: NativeCompactionRequestBody;
	// One projection for every rebuild: grammar-tool calls and stopped replies as this session's requests show them.
	const build = (stoppedReplies: boolean): NativeCompactionRequestBody | undefined => {
		starts = new Map<number, Message>();
		if (latestNativeCompaction.ok && maskedBranch) {
			requestSource = "latest-native-replay";
			const { entry } = latestNativeCompaction;
			// The live tail from the same whole-history projection replay verifies, numbered as Pi numbers it.
			// Pi keeps section updates in place only when the model takes mid-conversation system messages
			// (pi-ai openai-responses getCompat); otherwise it folds them into the leading prompt.
			const compat = runtime.currentModel.compat as OpenAIResponsesCompat | undefined;
			const tail = serializeNativeReplayTail({
				model: runtime.currentModel, branchEntries: maskedBranch, compactionEntry: entry, grammarTools, stoppedReplies,
				sectionUpdates: !!inline && compat?.supportsMidConvoSystemMessages === true, messageStarts: starts,
			});
			// The checkpoint's boundary or first kept entry is gone: never send an unverifiable inline history.
			if (!tail) {
				if (inline) throw new InputBoundary();
				return undefined;
			}
			const previous = cloneOpaqueWindow(entry.details.compactedWindow) as ResponsesInputItem[];
			starts = new Map([...starts].map(([i, message]) => [previous.length + i, message]));
			return { model: runtime.currentModel.id, input: [...previous, ...tail], instructions };
		}
		if (!latestNativeCompaction.ok && rebuildsFromSummary && maskedMessages) {
			requestSource =
				latestNativeCompaction.reason === "no-compaction" ? "session-context" : "non-native-session-context";
			return serializeMessagesToCompactRequest({
				model: runtime.currentModel,
				messages: maskedMessages,
				instructions,
				messageStarts: starts,
				grammarTools,
				stoppedReplies,
			});
		}
		return undefined;
	};
	const built = build(projection.stoppedReplies);
	if (!built) {
		writeDebugArtifact(
			"compaction-event",
			{
				event: "session_before_compact.v2-compact-skip",
				reason: latestNativeCompaction.ok ? undefined : latestNativeCompaction.reason,
				provider: runtime.provider,
				api: runtime.api,
				model: runtime.model,
				baseUrl: runtime.baseUrl,
				latestCompactionIndex: latestNativeCompaction.ok ? undefined : latestNativeCompaction.latestCompactionIndex,
				latestCompactionIdentity: latestNativeCompaction.ok ? undefined : getCompactionIdentityDebugInfo(latestNativeCompaction.latestCompaction),
			},
			config,
			ctx,
		);
		return { outcome: "failed" };
	}
	request = built;
	requestSource = requestSource!;

	const extras = getCompactionRequestExtras(runtime.model, getSessionId(ctx));
	if (extras) {
		request = { ...request, ...extras };
	}

	if (inline) {
		// Never replace history we cannot reconcile with the host. Keep the
		// provider's actual projected outputs, including any retained spill paths.
		// A session not yet known to show stopped replies may still do so: try the other projection too.
		if (!alignPrunedInput(inline.history, request.input)) {
			const other = build(!projection.stoppedReplies);
			if (!other || !alignPrunedInput(inline.history, other.input)) throw new InputBoundary();
			request = { ...other, ...(extras ?? {}) };
		}
		request.input = inline.history as ResponsesInputItem[];
	}
	const limit = inline?.limit ?? routeInputLimit(ctx, runtime, event.preparation.settings?.reserveTokens);
	// A following prompt may trigger threshold compaction before its
	// before_provider_request hook. Do not replay a previously uncertain
	// send through this earlier path, including after a session reopen.
	if (event.reason === "threshold" &&
		sizeRequest({ ...request }, runtime.currentModel, branchEntries, true, limit, projection.stoppedReplies).action === "block") {
		throw new InputBoundary();
	}
	let recovery = false;
	if (event.reason === "overflow" && event.willRetry) {
		for (let i = branchEntries.length - 1; i >= 0; i--) {
			const entry = branchEntries[i]!;
			if (entry.type !== "message" || entry.message.role !== "assistant") continue;
			if (entry.message.stopReason === "error") {
				if (!refusedBeforeOutput(entry.message)) throw new InputBoundary();
				recovery = true;
			}
			break;
		}
	}
	const fitted = await compactFittingPrefix({
		ctx, model: runtime.currentModel, request, starts, limit,
		maxItemTokens: config.retainedMessageMaxItemTokens,
		tokensBefore: event.preparation.tokensBefore,
		forcePrefix: !!inline || recovery,
		replayFrame: inline?.frame,
		execute: (prefix, split) => {
			writeDebugArtifact("compaction-event", {
				event: "responses-input-budget", inputLimit: limit, model: runtime.model, action: split ? "prefix" : "full",
			}, config, ctx);
			return dependencies.executeV2Compaction({
				runtime, request: prefix, signal: event.signal, settings: config, context: ctx,
				...(split ? { maxRetries: 0 } : {}),
			});
		},
	});
	if (!fitted.ok) {
		const v2Result = fitted.failure;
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

	const { result: v2Result, window: compactedWindow } = fitted;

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
		if (fitted.split) throw new InputBoundary();
		return { outcome: "failed" };
	}

	if (fitted.spills.length && !inline) details.spills = fitted.spills;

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
			requestInputItems: fitted.end,
			tailItems: request.input.length - fitted.end,
			requestExtras: extras ? Object.keys(extras) : [],
			compactResponseId: v2Result.responseId,
			retainedMessageCount: fitted.retained,
			compactedItems: compactedWindow.length,
			usage: v2Result.usage,
			firstKeptEntryId: event.preparation.firstKeptEntryId,
		},
		config,
		ctx,
	);

	return { outcome: "success", compaction };
}

type AnthropicRoute =
	| { ok: true; identity: NativeCompactionIdentity; binding?: RouteBinding }
	| { ok: false; reason: string };

function launchRouteMask(state: RuntimeState): RouteMask {
	if (!state.routeMask) {
		try {
			state.routeMask = (state.readRouteMask ?? readRouteMask)();
		} catch {
			// A mask that cannot be checked never makes the launch unmanaged.
			state.routeMask = { kind: "unreadable" };
		}
	}
	return state.routeMask;
}

function isManagedLaunch(state: RuntimeState): boolean {
	const bound = !!state.registration && state.registration.binding.kind !== "none";
	return bound || launchRouteMask(state).kind !== "absent";
}

/**
 * The identity a checkpoint is stored under and replayed by, or why there is none.
 *
 * - Unmanaged launch (no route mask, no binding): the normalized base URL, with
 *   any userinfo, query or fragment replaced by a hash of it (credentialFreeUrl).
 * - Managed launch: the binding's route tag, only when the launcher's route mask
 *   for this launch carries a valid expected binding, the registered binding equals
 *   it, this is the one current registration for the session, and the binding names
 *   the live model and broker. Any other managed state (an unreadable mask, no,
 *   invalid, stale, unexpected or duplicate binding) gets no identity: no signed
 *   block is read or written.
 */
function resolveAnthropicRoute(ctx: ExtensionContext, state: RuntimeState): AnthropicRoute {
	const model = ctx.model;
	const baseUrl = normalizeBaseUrl(model?.baseUrl);
	if (!model || model.api !== ANTHROPIC_MESSAGES_API || !baseUrl) {
		return { ok: false, reason: "not-anthropic" };
	}
	if (!isManagedLaunch(state)) {
		// A configured URL in the tag namespace could otherwise equal a stored tag.
		if (isRouteTagLike(baseUrl)) return { ok: false, reason: "not-routable" };
		return { ok: true, identity: { provider: model.provider, api: model.api, model: model.id, baseUrl: credentialFreeUrl(baseUrl) } };
	}
	const mask = launchRouteMask(state);
	if (mask.kind === "unreadable") return { ok: false, reason: "route-mask-unreadable" };
	const registration = state.registration;
	if (!registration || registration.binding.kind === "none") return { ok: false, reason: "no-binding" };
	if (registration.binding.kind === "invalid") return { ok: false, reason: "invalid-binding" };
	if (mask.kind !== "present" || mask.expected.kind !== "valid") return { ok: false, reason: "no-expected-binding" };
	const binding = registration.binding.binding;
	if (!sameRouteBinding(binding, mask.expected.binding)) return { ok: false, reason: "unexpected-binding" };
	const sessionId = getSessionId(ctx) ?? "";
	if (registration.sessionId === undefined) bindRegistrationSession(registration, sessionId);
	if (registration.sessionId !== sessionId || countSessionRegistrations(sessionId) !== 1) {
		return { ok: false, reason: "registration-count" };
	}
	if (model.provider !== binding.provider || model.api !== binding.api || model.id !== binding.model) {
		return { ok: false, reason: "binding-model-mismatch" };
	}
	if (baseUrl !== binding.broker) return { ok: false, reason: "broker-mismatch" };
	return { ok: true, identity: { provider: model.provider, api: model.api, model: model.id, baseUrl: binding.tag }, binding };
}

/** Pi lets resolved auth override the request URL; a bound route must still go to its broker. */
function authLeavesBroker(auth: unknown, binding: RouteBinding | undefined): boolean {
	if (!binding) return false;
	const override = (auth as { baseUrl?: unknown } | undefined)?.baseUrl;
	return override !== undefined && normalizeBaseUrl(typeof override === "string" ? override : "") !== binding.broker;
}

function blockSha8(block: unknown): string | null {
	return isAnthropicCompactionBlock(block) ? sha8(JSON.stringify(block)) : null;
}

/** The latest compaction's Anthropic block, for correlation only. */
function latestAnthropicCandidate(branchEntries: readonly SessionEntry[]): { block?: AnthropicCompactionBlock; entryId?: string } {
	const latest = findLatestCompactionEntry(branchEntries);
	if (!latest) return {};
	const block = isNativeCompactionEntry(latest) && latest.details.strategy === ANTHROPIC_COMPACTION_STRATEGY
		? latest.details.compactedWindow[0]
		: undefined;
	return { block: isAnthropicCompactionBlock(block) ? block : undefined, entryId: latest.id };
}

/**
 * Record one replay decision. Only managed launches record, and only once the
 * branch has a compaction to decide about. The record holds no content, no
 * signature and no header: reason codes, eight-digit hashes and a flag.
 */
function recordReplayDecision(
	state: RuntimeState,
	branchEntries: readonly SessionEntry[],
	input: {
		path: AnthropicReplayDecision["path"];
		decision: AnthropicReplayDecision["decision"];
		reason: string;
		identity?: NativeCompactionIdentity;
		block?: unknown;
		entryId?: string;
		beta: boolean;
	},
): void {
	if (!state.record || !isManagedLaunch(state) || !findLatestCompactionEntry(branchEntries)) return;
	const fallback = input.block === undefined && input.entryId === undefined ? latestAnthropicCandidate(branchEntries) : {};
	const data: AnthropicReplayDecision = {
		v: 1,
		path: input.path,
		decision: input.decision,
		reason: input.reason,
		routeTag: input.identity ? sha8(input.identity.baseUrl) : null,
		blockSha8: blockSha8(input.block ?? fallback.block),
		beta: input.beta,
		compactionEntryId: input.entryId ?? fallback.entryId ?? null,
	};
	try {
		state.record(ANTHROPIC_REPLAY_DECISION_ENTRY, data);
	} catch { /* A journal write failure must not change the request. */ }
}

/** A non-empty list of tool declarations, each a record with a name. */
function isToolDeclarationList(value: unknown): value is unknown[] {
	return Array.isArray(value) && value.length > 0 && value.every((tool) =>
		!!tool && typeof tool === "object" && !Array.isArray(tool) &&
		typeof (tool as { name?: unknown }).name === "string" && (tool as { name: string }).name.length > 0);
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
	const branchEntries = ctx.sessionManager.getBranch();
	// Whether a summary request was sent (the transport got a response), and whether it carried the beta.
	let sentRequest = false;
	let sentBeta = false;
	const summarizeDecision = (
		decision: AnthropicReplayDecision["decision"],
		reason: string,
		identity?: NativeCompactionIdentity,
		extra: { block?: unknown; entryId?: string } = {},
	) => recordReplayDecision(state, branchEntries, { path: "summarize", decision, reason, identity, beta: sentBeta, ...extra });
	const route = resolveAnthropicRoute(ctx, state);
	if (!route.ok || !ctx.model) {
		if (!route.ok && route.reason !== "not-anthropic") {
			writeDebugArtifact("compaction-event", { event: "session_before_compact.anthropic-route-declined", reason: route.reason }, config, ctx);
			summarizeDecision("declined", route.reason);
		}
		return { outcome: "failed" };
	}
	const identity = route.identity;

	let auth: { ok: true; apiKey?: string; headers?: Record<string, string | null>; baseUrl?: string } | { ok: false; error: string };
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
		summarizeDecision("declined", "auth-failed", identity);
		return { outcome: "failed" };
	}
	if (authLeavesBroker(auth, route.binding)) {
		writeDebugArtifact("compaction-event", { event: "session_before_compact.anthropic-route-declined", reason: "auth-endpoint" }, config, ctx);
		summarizeDecision("declined", "auth-endpoint", identity);
		return { outcome: "failed" };
	}

	const previous = findLatestCompactionEntry(branchEntries);
	const resolution = omitPriorReplay ? undefined : resolveAnthropicReplayDecision(branchEntries, identity);
	const priorReplay: AnthropicReplay | undefined = resolution?.ok ? resolution.replay : undefined;
	// Only masked clones are sent: never the session's own copy of what Pi prepared.
	const messages = maskerFor(state, ctx)([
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
	]);
	if (!messages) {
		logCredentialGuardUnavailable(ctx, config, identity);
		return { outcome: "unguarded" };
	}
	const headers = Object.fromEntries(
		Object.entries(auth.headers ?? {}).filter((header): header is [string, string] => header[1] !== null),
	);

	// Anthropic reads tool_use history only with declarations, and they must be
	// the ones Pi projects now. Pi exposes them only through a live request, so
	// only this session's latest request in this process counts; a copy from an
	// earlier process can be stale or incomplete. Without current, non-empty
	// declarations a history with tool calls is not sent: a managed launch cancels
	// (the launcher's guard then declines), an ordinary install falls back. The
	// summary request itself is checked once more, as serialized: every tool its
	// history uses must be declared with an input schema (executeAnthropicCompaction).
	const live = getAnthropicTools(identity.model, getSessionId(ctx));
	const tools = isToolDeclarationList(live) ? live : undefined;
	if (!tools && hasToolHistory(messages)) {
		const reason = live === undefined ? "no-live-declarations" : "invalid-declarations";
		writeDebugArtifact("compaction-event", { event: "session_before_compact.anthropic-tools-unavailable", reason, ...identity }, config, ctx);
		notifyWarning(ctx, `Anthropic server compaction skipped: this history has tool calls and no current tool declarations (${reason}); send a message first`);
		summarizeDecision("declined", "tools-unavailable", identity);
		return route.binding ? { outcome: "blocked" } : { outcome: "failed" };
	}

	let inserted: boolean | undefined;
	const result = await dependencies.executeAnthropicCompaction({
		model: ctx.model,
		apiKey: auth.apiKey,
		headers,
		systemPrompt: ctx.getSystemPrompt(),
		messages,
		priorReplay,
		tools,
		instructions: event.customInstructions,
		reasoning: state.getThinkingLevel?.(),
		sessionId: getSessionId(ctx),
		signal: event.signal,
		onPriorReplay: (value) => {
			inserted = value;
		},
		onRequest: (payload) => {
			sentRequest = true;
			sentBeta = hasCompactionBeta(payload);
		},
	});
	if (!result.ok && result.reason === "tools-undeclared") {
		// Nothing was sent: the live declarations do not cover the summarized history.
		writeDebugArtifact(
			"compaction-event",
			{ event: "session_before_compact.anthropic-tools-undeclared", undeclaredTools: result.undeclaredTools, ...identity },
			config,
			ctx,
		);
		notifyWarning(ctx, "Anthropic server compaction skipped: the current tool declarations do not cover every tool this history uses");
		summarizeDecision("declined", "tools-undeclared", identity);
		return route.binding ? { outcome: "blocked" } : { outcome: "failed" };
	}
	if (omitPriorReplay) {
		summarizeDecision("declined", "omitted", identity);
	} else if (!resolution?.ok) {
		if (resolution) summarizeDecision("declined", resolution.reason, identity, { block: resolution.candidate, entryId: resolution.entryId });
	} else {
		const { entry, block } = resolution.replay;
		// Inserted counts only when the request carrying the block was sent.
		const sentInserted = inserted === true && sentRequest;
		summarizeDecision(
			sentInserted ? "inserted" : "declined",
			sentInserted ? "ok" : inserted === false ? "leading-summary-mismatch" : "not-sent",
			identity,
			{ block, entryId: entry.id },
		);
	}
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

	// Validate the provider id as received: a padded id never becomes valid by trimming.
	const rawId = result.messageId;
	const messageId = typeof rawId === "string" && (route.binding ? ANTHROPIC_MESSAGE_ID.test(rawId) : rawId.length > 0 && rawId === rawId.trim())
		? rawId
		: undefined;
	if (route.binding && !messageId) {
		writeDebugArtifact("compaction-event", { event: "session_before_compact.anthropic-invalid-message-id", ...identity }, config, ctx);
		notifyWarning(ctx, "Anthropic server compaction returned no valid message id; using fallback compaction");
		return { outcome: "failed" };
	}
	// The block belongs to the model the request was serialized for, which may not be the live model.
	const made = { ...identity, model: result.model };
	const details = createNativeCompactionDetails(
		{
			...made,
			compactedWindow: [result.block],
			compactResponseId: messageId,
			requestMeta: buildCompactionRequestMeta(event),
		},
		ANTHROPIC_COMPACTION_STRATEGY,
	);
	writeDebugArtifact(
		"compaction-event",
		{
			event: "session_before_compact.anthropic-compact-success",
			...made,
			compactResponseId: messageId,
			priorBlockReplayed: inserted === true,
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

type NativeFailure = "native_refused" | "owner_failed" | "invalid_native_result";

// On a Responses route only a branch whose latest compaction is a native Responses
// checkpoint continues natively; any other branch compacts with Pi's own summary.
function usesPiSummary(api: string | undefined, branch: readonly SessionEntry[] | undefined, config: ExtensionConfig): boolean {
	if (config.responsesNativeNewChains || !api || !isSupportedApi(api)) return false;
	const latest = findLatestCompactionEntry(branch ?? []);
	return !isNativeCompactionEntry(latest) || latest.details.strategy === ANTHROPIC_COMPACTION_STRATEGY;
}

// Pi's standalone summary request: the serialized conversation plus at most this much prompt.
const PI_SUMMARY_PROMPT_CHARS = 3_000;
// A conservative token estimate for a summary request. Prose runs near four characters per token,
// but dense code and punctuation can come close to two; 2.5 keeps such a history from passing as
// roomy. The margin is the larger of Pi's fixed 4,096 and 15% of the window.
const SUMMARY_CHARS_PER_TOKEN = 2.5;
const summaryMarginTokens = (contextWindow: number) => Math.max(4_096, Math.ceil(0.15 * contextWindow));

// The gate decides between Pi's summary and native compaction only where native compaction is configured.
function gatesPiSummary(ctx: ExtensionContext, config: ExtensionConfig): boolean {
	const api = ctx.model?.api;
	return config.enabled && !!api && config.responsesCompactApis.includes(api) && usesPiSummary(api, ctx.sessionManager.getBranch(), config);
}

/**
 * The model that writes the text summary: a usable configured `compactionModel` other than the
 * current model, else the current model (Pi's own summary).
 */
function configuredSummaryModel(ctx: ExtensionContext, config: ExtensionConfig): Model<Api> | undefined {
	const spec = config.compactionModel?.trim();
	const parsed = spec ? parseModelSpec(spec) : undefined;
	if (!parsed) return undefined;
	try {
		const model = ctx.modelRegistry.find(parsed.provider, parsed.modelId);
		if (!model || (ctx.model && model.provider === ctx.model.provider && model.id === ctx.model.id)) return undefined;
		return model;
	} catch {
		return undefined;
	}
}

/**
 * The messages Pi keeps after the cut, as the model sees them: Pi's session projection (the one the
 * native request is built from, see buildSessionMessages), from the projected entry whose source is
 * the first kept entry. Context edits are applied there: a replacement is sized as replaced, and an
 * omitted message is not sized at all.
 */
function keptMessages(ctx: ExtensionContext, firstKeptEntryId: string): AgentMessage[] {
	const manager = ctx.sessionManager as unknown as {
		buildSessionProjection?: () => { entries?: ReadonlyArray<{ sourceEntry: SessionEntry; messages: readonly AgentMessage[] }> };
	};
	const projected = typeof manager.buildSessionProjection === "function" ? manager.buildSessionProjection().entries : undefined;
	if (Array.isArray(projected)) {
		const first = projected.findIndex(entry => entry.sourceEntry.id === firstKeptEntryId);
		return first < 0 ? [] : projected.slice(first).flatMap(entry => [...entry.messages]);
	}
	// A Pi without projected entries has no context edits: the raw messages are what the model sees.
	const branch = ctx.sessionManager.getBranch();
	const first = branch.findIndex(entry => entry.id === firstKeptEntryId);
	return first < 0 ? [] : branch.slice(first).flatMap(entry => entry.type === "message" ? [entry.message] : []);
}

/**
 * (S1) Every summary request Pi sends leaves its summary real output room on the model that writes it.
 * Pi sends the history (with the previous summary) asking for 0.8 x reserve, and on a split turn also
 * the turn prefix asking for 0.5 x reserve; each is sized on its own. The custom focus is counted on
 * both (Pi 0.87 sends it with the history only, later Pi with both).
 */
function summaryHasRoom(event: SessionBeforeCompactEvent, summarizer: Model<Api>): boolean {
	if (!(summarizer.contextWindow > 0)) return true;
	const { messagesToSummarize, turnPrefixMessages, isSplitTurn, previousSummary, settings } = event.preparation;
	const reserve = settings?.reserveTokens ?? 0;
	const prompt = PI_SUMMARY_PROMPT_CHARS + (event.customInstructions?.length ?? 0);
	const conversation = (messages: AgentMessage[]) => serializeConversation(convertToLlm(messages)).length;
	const split = isSplitTurn && turnPrefixMessages.length > 0;
	const requests: Array<{ chars: number; allowance: number }> = [];
	if (!split || messagesToSummarize.length > 0) {
		requests.push({ chars: conversation(messagesToSummarize) + (previousSummary?.length ?? 0) + prompt, allowance: 0.8 * reserve });
	}
	if (split) requests.push({ chars: conversation(turnPrefixMessages) + prompt, allowance: 0.5 * reserve });
	return requests.every(request => {
		const room = summarizer.contextWindow - Math.ceil(request.chars / SUMMARY_CHARS_PER_TOKEN) - summaryMarginTokens(summarizer.contextWindow);
		// Real output room, not the whole allowance: at least 16,384 tokens, and the allowance up to 32,768.
		return room >= Math.max(16_384, Math.min(request.allowance, 32_768));
	});
}

/**
 * The native request's frame on this route: the compaction instructions plus this session's cached
 * request fields (tool schemas included), as the native request is sized.
 */
function nativeFrame(event: SessionBeforeCompactEvent, ctx: ExtensionContext, model: Model<Api>): number {
	return requestFrame({
		model: model.id, instructions: buildCompactionInstructions(ctx.getSystemPrompt(), event.customInstructions),
		...getCompactionRequestExtras(model.id, getSessionId(ctx)),
	});
}

/**
 * (S3) Pi keeps the recent messages whole after its summary. They must fit together, with the native
 * request's frame, under the route's native input limit; the native path spills what does not.
 */
function keptTailFits(event: SessionBeforeCompactEvent, ctx: ExtensionContext, model: Model<Api>): boolean {
	const kept = keptMessages(ctx, event.preparation.firstKeptEntryId);
	if (!kept.length) return true;
	const limit = routeInputLimit(ctx, { currentModel: model }, event.preparation.settings?.reserveTokens);
	const items = serializeMessagesToResponsesInput(model, kept).reduce((sum, item) => sum + estimateInput(item), 0);
	return items + nativeFrame(event, ctx, model) < limit;
}

// Pi's summary is safe on this summarizer when it has output room and the kept tail fits; otherwise native.
function piSummaryIsSafe(event: SessionBeforeCompactEvent, ctx: ExtensionContext, summarizer: Model<Api>): boolean {
	const model = ctx.model;
	if (!model) return false;
	try {
		return summaryHasRoom(event, summarizer) && keptTailFits(event, ctx, model);
	} catch {
		return false;
	}
}

// Own only the managed V2 Responses path. Decide synchronously, before auth or
// provider work; no event-bus publisher or later handler identifies this attempt.
function ownsNativeAttempt(event: SessionBeforeCompactEvent, ctx: ExtensionContext, config: ExtensionConfig): boolean {
	const model = ctx.model;
	return (event.reason === "manual" || event.reason === "threshold") &&
		config.enabled && config.compactionVersion === "v2" && model?.provider === "openai" &&
		model.api === "openai-responses" && config.responsesCompactApis.includes(model.api) &&
		!!model.id?.trim() && !!normalizeBaseUrl(model.baseUrl);
}

async function runOwnedAttempt(
	event: SessionBeforeCompactEvent,
	ctx: ExtensionContext,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
	config: ExtensionConfig,
): Promise<SessionBeforeCompactResult & { nativeFailure?: NativeFailure }> {
	let failure: NativeFailure = "owner_failed";
	try {
		// Preserve the provider outcome even if the fitting-prefix guard later
		// rejects the window. Only an explicit input overflow can try a smaller cut.
		const result = await handleSessionBeforeCompact(event, ctx, {
			...dependencies,
			async executeV2Compaction(options) {
				const response = await dependencies.executeV2Compaction({ ...options, maxRetries: 0 });
				if (response.ok) {
					const item = response.compactionItem;
					if (item?.type !== "compaction" || typeof item.id !== "string" || !item.id.trim() ||
						typeof item.encrypted_content !== "string" || !item.encrypted_content.trim()) {
						failure = "invalid_native_result";
						return { ok: false, reason: "no-compaction-output" };
					}
				} else if (response.reason !== "context-too-large") {
					failure = response.reason === "no-compaction-output" || response.reason === "multiple-compaction-outputs" ||
						response.reason === "uncertain-output" ? "invalid_native_result" : "native_refused";
				}
				return response;
			},
		}, state, config, true);
		if (event.signal.aborted) return { cancel: true };
		if (result?.compaction) return result;
	} catch {
		// A claimed handler must not throw into Pi's ordinary extension fallback.
	}
	return event.signal.aborted ? { cancel: true } : { nativeFailure: failure };
}

async function handleSessionBeforeCompact(
	event: SessionBeforeCompactEvent,
	ctx: ExtensionContext,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
	config: ExtensionConfig,
	claimed: boolean,
	/**
	 * The gate's ruling. nativeOnly: Pi's summary is not safe, so only a native checkpoint may stand, and a V1
	 * request must fit whole. piDefault false: Pi's summary on the current model is not safe either, so a
	 * failed configured model does not announce Pi's default.
	 */
	gate: { nativeOnly?: boolean; piDefault?: boolean } = {},
) {
	if (!config.enabled) return undefined;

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
		if (anthropicOutcome.outcome === "aborted" || anthropicOutcome.outcome === "blocked") {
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
			responsesOutcome = await runResponsesV1Compact(event, ctx, config, resolution.runtime, dependencies, state, undefined, gate.nativeOnly);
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

	if (claimed || (event.reason === "overflow" && event.willRetry && config.compactionVersion === "v2" &&
		ctx.model && isSupportedApi(ctx.model.api) && config.responsesCompactApis.includes(ctx.model.api))) throw new InputBoundary();
	// The gate ruled out a text summary for this branch: no configured-model summary stands in either.
	if (gate.nativeOnly) return undefined;

	// Branch 2: run pi's native compaction method with the configured model.
	const fallback = await dependencies.runNativeFallbackCompaction({
		ctx,
		event,
		config,
		sessionId: getSessionId(ctx),
		maskPreparation: (preparation) => maskPreparation(maskerFor(state, ctx), preparation),
	});
	if (!fallback.ok && fallback.reason === CREDENTIAL_GUARD_UNAVAILABLE) {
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
	if (gate.piDefault !== false && fallback.reason !== "no-model-configured" && fallback.reason !== "same-as-current-model") {
		notifyWarning(
			ctx,
			`compaction model "${fallback.modelSpec}" unusable (${fallback.reason}${fallback.errorMessage ? `: ${fallback.errorMessage}` : ""}); using pi's default compaction`,
		);
	}

	// Branch 3: pi's default native compaction with the current model.
	return undefined;
}

async function rewriteAnthropicRequest(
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
	const branchEntries = ctx.sessionManager.getBranch();

	const decline = (reason: string, identity?: NativeCompactionIdentity, extra: { block?: unknown; entryId?: string } = {}) => {
		recordReplayDecision(state, branchEntries, {
			path: "request", decision: "declined", reason, identity, beta: hasCompactionBeta(payload), ...extra,
		});
		return undefined;
	};
	const route = resolveAnthropicRoute(ctx, state);
	if (!route.ok) {
		return decline(route.reason);
	}
	const identity = route.identity;
	if (payload.model !== identity.model) {
		return decline("payload-model-mismatch", identity);
	}
	const resolution = resolveAnthropicReplayDecision(branchEntries, identity);
	if (!resolution.ok) {
		return decline(resolution.reason, identity, { block: resolution.candidate, entryId: resolution.entryId });
	}
	const replay = resolution.replay;
	if (route.binding) {
		// The signed block goes only where the binding says this route goes.
		let auth: unknown;
		try {
			auth = await ctx.modelRegistry.getApiKeyAndHeaders(ctx.model!);
		} catch {
			auth = undefined;
		}
		if (!(auth as { ok?: unknown } | undefined)?.ok || authLeavesBroker(auth, route.binding)) {
			return decline("auth-endpoint", identity, { block: replay.block, entryId: replay.entry.id });
		}
	}

	const rewritten = replaceSummaryWithBlock(payload, replay.entry.summary, replay.block);
	recordReplayDecision(state, branchEntries, {
		path: "request",
		decision: rewritten ? "inserted" : "declined",
		reason: rewritten ? "ok" : "leading-summary-mismatch",
		identity,
		block: replay.block,
		entryId: replay.entry.id,
		beta: hasCompactionBeta(rewritten ?? payload),
	});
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

function refuseInput(ctx: ExtensionContext, error: unknown): void {
	const calls = error instanceof InputBoundary && error.calls.length ? ` (calls: ${error.calls.join(", ")})` : "";
	notifyWarning(ctx, `Request blocked: native compaction could not safely fit the input${calls}. ` +
		"Your message and results are saved. Do not repeat tool calls. Try /compact, use a larger context model, or branch with /tree before this input and send smaller parts.");
	ctx.abort();
}

// getCompactionSettings resolves reserveTokens but drops extension fields.
// Read the merged per-model override through Pi, respecting project trust.
function routeInputLimit(ctx: ExtensionContext, runtime: Pick<NativeCompactionRuntime, "currentModel">, reserve?: number): number {
	const model = runtime.currentModel;
	if (!(model.contextWindow > 0)) return Infinity;
	try {
		const manager = SettingsManager.create(ctx.cwd, undefined, { projectTrusted: ctx.isProjectTrusted?.() ?? false });
		// Earlier hosts only expose getGlobalSettings().
		const settings = (manager as { getSettings?: () => ReturnType<typeof manager.getGlobalSettings> }).getSettings?.()
			?? manager.getGlobalSettings();
		const key = `${model.provider}/${model.id}`;
		const override = settings.compaction?.modelOverrides?.[key] as { inputLimit?: number } | undefined;
		return inputLimit(model.contextWindow, override?.inputLimit, reserve ?? manager.getCompactionReserveTokens(model));
	} catch {
		return model.contextWindow;
	}
}

// Inline and replay replace the input, not the caller's output ceiling.
// Pi exposes an explicit cap and its own clamp in the same field. Supply
// the route reserve only when the rewritten request has no ceiling.
function withOutputReserve(payload: ResponsesCompatibleRequestPayload, runtime: NativeCompactionRuntime, limit: number) {
	const model = runtime.currentModel;
	const reserve = Math.min(model.maxTokens, model.contextWindow - limit);
	if (runtime.api !== "openai-responses" || !(reserve > 0)) return payload;
	if (payload.max_output_tokens !== undefined || payload.max_tokens !== undefined ||
		payload.max_completion_tokens !== undefined) return payload;
	if (model.compat && "supportsMaxOutputTokens" in model.compat && !model.compat.supportsMaxOutputTokens) return payload;
	return { ...payload, max_output_tokens: reserve };
}

// Pi can be below its trigger even when the complete request cannot fit.
// This hook cannot append a checkpoint. Send the verified window now and
// commit it at the first public boundary, turn_end, keeping the reply live.
async function preflight(
	payload: ResponsesCompatibleRequestPayload,
	runtime: NativeCompactionRuntime,
	branch: readonly SessionEntry[],
	ctx: ExtensionContext,
	config: ExtensionConfig,
	dependencies: ExtensionRuntimeDependencies,
	state: RuntimeState,
	// A replay already verified the fresh preamble, including interior section updates it validated.
	verifiedPreamble?: { leadingInput: unknown[]; trailingInput: unknown[] },
) {
	const model = runtime.currentModel;
	if (config.compactionVersion !== "v2" || !(model.contextWindow > 0)) return payload;
	// Per-registration and lazy: no settings I/O at startup or on each turn.
	const cache = state.inputLimits ??= new Map();
	const key = `${model.provider}/${model.id}:${model.contextWindow}`;
	const limit = cache.get(key) ?? routeInputLimit(ctx, runtime);
	cache.set(key, limit);
	try {
		const { stoppedReplies } = getHistoryProjection(runtime.model, getSessionId(ctx));
		const { action, tokens: tokensBefore } = sizeRequest(payload, model, branch, !state.seenRequest, limit, stoppedReplies);
		state.seenRequest = true;
		state.measuring = action === "measure";
		writeDebugArtifact("compaction-event", {
			event: "responses-input-budget", inputLimit: limit, model: runtime.model, action, tokensBefore,
		}, config, ctx);
		if (action === "send" || action === "measure") {
			return state.pendingResponsesReplay ? withOutputReserve(payload, runtime, limit) : payload;
		}
		if (action === "block") throw new InputBoundary();
		const preamble = verifiedPreamble ?? extractFreshAuthoritativePreamble(payload);
		if (!preamble) throw new InputBoundary();
		const { leadingInput, trailingInput } = preamble as { leadingInput: ResponsesInputItem[]; trailingInput: ResponsesInputItem[] };
		const history = payload.input.slice(leadingInput.length, payload.input.length - trailingInput.length);
		const frame = estimateInput({ ...payload, input: [...leadingInput, ...trailingInput] });
		const event = {
			type: "session_before_compact", branchEntries: branch,
			preparation: { firstKeptEntryId: branch.at(-1)?.id, tokensBefore },
			signal: ctx.signal ?? new AbortController().signal,
		} as SessionBeforeCompactEvent;
		const result = await runResponsesV2Compact(event, ctx, config, runtime, dependencies, state, branch, { history, frame, limit });
		if (result.outcome !== "success" || !result.compaction.details) throw new InputBoundary();
		const details = result.compaction.details;
		const rewritten = withOutputReserve({
			...payload, input: [...leadingInput, ...details.compactedWindow, ...trailingInput],
		}, runtime, limit);
		if (estimateInput(rewritten) >= limit) throw new InputBoundary();
		state.pendingInline = { ...details, keepResponse: true };
		return rewritten;
	} catch (error) {
		refuseInput(ctx, error);
		return { ...payload, input: [] };
	}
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
		if (usesPiSummary(runtime.api, branchEntries, config)) return undefined;
		const checked = await preflight(payload, runtime, branchEntries, ctx, config, dependencies, state);
		return checked === payload ? undefined : checked;
	}

	const latestNativeCompactionEntry = latestNativeCompaction.entry;
	// The gateway rejected this compaction's signed item: never inject it again.
	if (isAffinityRetired(branchEntries, latestNativeCompactionEntry.id)) {
		// A rebuild from the transcript is sent as is: build it from masked clones only.
		const maskedEntries = maskBranchEntries(maskerFor(state, ctx), branchEntries);
		if (!maskedEntries) logCredentialGuardUnavailable(ctx, config, runtime, "the request was blocked");
		const safe = maskedEntries
			? buildAffinitySafePayload(runtime.currentModel, payload, maskedEntries,
				maskedEntries.find((entry) => entry.id === latestNativeCompactionEntry.id) as NativeCompactionEntry)
			: { ok: false as const };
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

	let rewrite = rewriteResponsesPayloadWithNativeReplay({
		model: runtime.currentModel,
		payload,
		branchEntries,
		compactionEntry: latestNativeCompactionEntry,
	});
	if (!rewrite.ok && rewrite.reason === "expected-pi-replay-mismatch") {
		// A masking extension may have changed Pi's request. The projection is only compared
		// with Pi's request, never sent, so compare it with masked clones of the branch too.
		const maskedEntries = maskBranchEntries(maskerFor(state, ctx), branchEntries);
		const masked = maskedEntries && rewriteResponsesPayloadWithNativeReplay({
			model: runtime.currentModel,
			payload,
			branchEntries: maskedEntries,
			compactionEntry: latestNativeCompactionEntry,
		});
		if (masked?.ok) rewrite = masked;
	}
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
		// Returning undefined sends Pi's original request. A matching opaque
		// checkpoint has only a placeholder there, not a usable fallback summary.
		if (!hasPlainSummary(latestNativeCompactionEntry)) {
			ctx.abort();
			notifyWarning(
				ctx,
				`Request blocked: cannot replay compacted history (${rewrite.reason}). Nothing was sent to the model. ` +
				"Your message is saved in this session. Resending it can repeat the instruction after recovery. " +
				"Restore access to the history (check the resource path or configuration), then continue with a new message instead of retyping this one.",
			);
			return { ...payload, input: [] };
		}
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

	return preflight(rewrite.rewrittenPayload, runtime, branchEntries, ctx, config, dependencies, state, {
		leadingInput: rewrite.segments.freshPreamble, trailingInput: rewrite.segments.trailingPreamble,
	});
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

/**
 * @param binding The launcher's immutable route binding for a managed Anthropic
 *   route (see route-binding.ts). Ordinary installs pass nothing.
 */
export function registerExtensionRuntime(
	pi: ExtensionAPI,
	dependencies: ExtensionRuntimeDependencies = DEFAULT_DEPENDENCIES,
	binding?: unknown,
): void {
	const host = pi as unknown as {
		appendEntry?: (customType: string, data: unknown) => void;
	};
	// The route mask belongs to this launch's agent directory, as it was when Pi loaded the extension.
	const launchEnv = { PI_CODING_AGENT_DIR: process.env.PI_CODING_AGENT_DIR };
	const state: RuntimeState = {
		getThinkingLevel: () => pi.getThinkingLevel?.(),
		maskMessages: (ctx, messages) => requestMaskedMessages(pi, getSessionId(ctx), messages),
		registration: addRouteRegistration(binding),
		readRouteMask: dependencies.readRouteMask ?? (() => readRouteMask(launchEnv)),
		record: typeof host.appendEntry === "function" ? (customType, data) => host.appendEntry!(customType, data) : undefined,
	};

	pi.on("session_shutdown", () => {
		// This registration no longer serves a session; a reload registers anew.
		if (state.registration) removeRouteRegistration(state.registration);
	});

	pi.on("session_start", (_event, ctx) => {
		state.seenRequest = false;
		state.inputLimits = undefined;
		if (state.registration) bindRegistrationSession(state.registration, getSessionId(ctx) ?? "");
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

	// Some hosts clone the event per observer, but preserve AbortSignal identity.
	// Claim synchronously, pin the decision for this invocation only, and never
	// let a claimed failure fall through to a local summary.
	const claims = new WeakMap<AbortSignal, ExtensionConfig>();
	function offer(data: unknown) {
		try {
			const request = data as {
				ctx?: ExtensionContext; event?: SessionBeforeCompactEvent;
				model?: ExtensionContext["model"]; signal?: AbortSignal; claim?: () => void;
			};
			const model = request?.ctx?.model ?? request?.model;
			const signal = request?.event?.signal ?? request?.signal;
			if (!model?.id || !model.provider || !signal || typeof request.claim !== "function" ||
				!isSupportedApi(model.api) || !normalizeBaseUrl(model.baseUrl)) return;
			const { config } = dependencies.loadExtensionConfig();
			if (!config.enabled || config.compactionVersion !== "v2" || !config.responsesCompactApis.includes(model.api) ||
				usesPiSummary(model.api, request.ctx?.sessionManager?.getBranch() ?? request.event?.branchEntries, config)) return;
			claims.set(signal, config);
			request.claim();
		} catch { /* Optional synchronous host query: never disrupt event dispatch. */ }
	}
	pi.events?.on?.("pi:private-native-compaction:v1", offer);
	// The Paperclip Pi driver announces how it shows aborted replies.
	pi.events?.on?.(STOPPED_REPLY_PROJECTION_EVENT, acceptStoppedReplyProjection);
	// Per session: the driver announces again at every session start (and at load), so a session never inherits
	// a projection from an earlier session's extensions.
	pi.on("session_shutdown", () => clearStoppedReplyProjection());
	pi.events?.on?.("pi:native-overflow-eligible:v1", offer);
	pi.on("session_before_compact", async (event, ctx) => {
		const claimed = claims.get(event.signal);
		claims.delete(event.signal);
		// Set once the gate rules Pi's summary out: then only a native checkpoint may replace the
		// conversation, and anything else cancels. The ruling is set before any diagnostic is written;
		// writeDebugArtifact drops a failed write, so a diagnostic never changes it.
		let nativeOnly = false;
		// Set when Pi's own summary on the current model is not safe: then a failure here never returns to Pi.
		let piDefaultUnsafe = false;
		let config: ExtensionConfig | undefined;
		const note = (data: Record<string, unknown>) => {
			if (config) writeDebugArtifact("compaction-event", data, config, ctx);
		};
		const cancelUnsafe = (reason: string) => {
			note({ event: "session_before_compact.native-required-cancel", reason });
			try {
				notifyWarning(ctx, "compaction cancelled: native compaction did not complete and Pi's summary is not safe for this branch. The history is unchanged.");
			} catch { /* The cancel stands without the notice. */ }
			return { cancel: true };
		};
		try {
			config = claimed ?? dependencies.loadExtensionConfig().config;
			if (gatesPiSummary(ctx, config)) {
				// The model that writes the summary: the configured compactionModel, else the current model.
				const configured = configuredSummaryModel(ctx, config);
				const currentSafe = !!ctx.model && piSummaryIsSafe(event, ctx, ctx.model);
				const safe = configured ? piSummaryIsSafe(event, ctx, configured) : currentSafe;
				piDefaultUnsafe = !currentSafe;
				if (!safe) {
					nativeOnly = true;
					note({ event: "session_before_compact.pi-summary-unsafe", summarizer: configured ? `${configured.provider}/${configured.id}` : "current" });
				} else {
					// No native request: compact as if this API were not configured (compactionModel, else Pi's own
					// summary, which Pi writes itself when this hook returns nothing).
					const summary = await handleSessionBeforeCompact(event, ctx, dependencies, state, { ...config, responsesCompactApis: [] }, !!claimed,
						{ piDefault: currentSafe });
					if (summary || currentSafe) return summary;
					// The configured model did not write it, and Pi's summary on the current model is not safe.
					nativeOnly = true;
					note({ event: "session_before_compact.pi-summary-unsafe", summarizer: "current" });
				}
			}
			const nativeOrCancel = <T extends SessionBeforeCompactResult | undefined>(result: T) =>
				!nativeOnly || result?.cancel || isNativeCompactionDetails(result?.compaction?.details) ? result : cancelUnsafe("no-native-checkpoint");
			if (ownsNativeAttempt(event, ctx, config)) {
				if (event.signal.aborted) return { cancel: true };
				return nativeOrCancel(await runOwnedAttempt(event, ctx, dependencies, state, config));
			}
			const result = await handleSessionBeforeCompact(event, ctx, dependencies, state, config, !!claimed, { nativeOnly });
			if (claimed && !result?.compaction && !event.signal.aborted) throw new InputBoundary();
			return nativeOrCancel(result);
		} catch (error) {
			if (!claimed && !(error instanceof InputBoundary) && event.reason !== "overflow") {
				// Pi treats a throwing handler as no result and would summarize in its place.
				if (nativeOnly || piDefaultUnsafe) return cancelUnsafe("native-error");
				throw error;
			}
			refuseInput(ctx, error);
			return { cancel: true };
		}
	});
	// Pi admits converted messages before before_provider_request. A raw
	// kept result can fail that admission even though its checkpoint already
	// contains the durable, readable spill. Project that same reference only
	// for the original call; leave the journal and subsequent calls untouched.
	pi.on("context", (event, ctx) => {
		if (!ctx.model || !event.messages.some(message => message.role === "compactionSummary")) return;
		const entry = findLatestCompactionEntry(ctx.sessionManager.getBranch());
		if (!isNativeCompactionEntry(entry) || entry.details.strategy !== NATIVE_COMPACTION_STRATEGY_V2 ||
			!entry.details.spills?.length) return;
		const { provider, api, model, spills, compactedWindow } = entry.details;
		if (provider !== ctx.model.provider || api !== ctx.model.api || model !== ctx.model.id) return;
		const { config } = dependencies.loadExtensionConfig();
		if (!config.enabled || !config.responsesCompactApis.includes(api)) return;
		return { messages: event.messages.map(message => {
			if (message.role !== "toolResult") return message;
			const spill = spills.find(s => s.toolCallId === message.toolCallId && s.timestamp === message.timestamp);
			if (!spill) return message;
			const item = compactedWindow[spill.index] as Record<string, unknown> | undefined;
			// A grammar tool's spilled result keeps its custom output type.
			if ((item?.type !== "function_call_output" && item?.type !== "custom_tool_call_output") ||
				item.call_id !== message.toolCallId.split("|")[0] ||
				typeof item.output !== "string") return message;
			return { ...message, content: [{ type: "text" as const, text: item.output }] };
		}) };
	});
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
		state.measuring = false;
		state.pendingInline = undefined;
		state.affinityRecoveryUsed = false;
		return undefined;
	});
	pi.on("turn_end", (event, ctx) => {
		const measuring = state.measuring;
		state.measuring = false;
		if (measuring && event.message.role === "assistant" && event.message.stopReason === "error" &&
			(event.toolResults.length || !refusedBeforeOutput(event.message))) {
			notifyWarning(ctx, "Request blocked: no confirmed input refusal before output. The message is saved. " +
				"Check the last turn and tool effects before continuing with /compact; nothing was retried.");
			ctx.abort();
			return undefined;
		}
		const inline = state.pendingInline;
		state.pendingInline = undefined;
		if (inline && event.messageEntryId) {
			return { entries: [{
				type: "compaction", summary: NATIVE_COMPACTION_FALLBACK_SUMMARY,
				firstKeptEntryId: event.messageEntryId, details: inline,
			}] };
		}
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
