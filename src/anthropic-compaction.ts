/**
 * Anthropic on-demand server-side compaction (beta `compact-2026-09-04`).
 *
 * A request with `compaction: {type: "summarize"}` returns one signed
 * `{type: "compaction", content, signature}` block (stop_reason "compaction").
 * Later requests send that block first, verbatim, in place of the messages it
 * summarizes. Reference: docker/docker-agent pkg/model/provider/anthropic/compaction.go.
 */

import type { AgentMessage, ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { Api, Model } from "@earendil-works/pi-ai";
import { convertToLlm, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { resolveLatestNativeCompactionEntry } from "./details-store";
import { isRouteTag, isRouteTagLike } from "./route-binding";
import {
	ANTHROPIC_COMPACTION_STRATEGY,
	type NativeCompactionEntry,
	type NativeCompactionIdentity,
} from "./types";

type CompleteSimple = typeof import("@earendil-works/pi-ai/compat").completeSimple;

export const ANTHROPIC_MESSAGES_API = "anthropic-messages";
export const ANTHROPIC_COMPACTION_BETA = "compact-2026-09-04";
/** Custom session entry recorded when the provider rejects a replayed block. */
export const ANTHROPIC_BLOCK_REJECTED_ENTRY = "pi-better-compaction.anthropic-block-rejected";

export type AnthropicCompactionBlock = Record<string, unknown> & {
	type: "compaction";
	content: string;
	signature: string;
};

export type AnthropicMessagesPayload = {
	model: string;
	messages: unknown[];
	[key: string]: unknown;
};

export type AnthropicReplay = {
	entry: NativeCompactionEntry;
	block: AnthropicCompactionBlock;
};

function isRecord(value: unknown): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value);
}

function isNonEmptyString(value: unknown): value is string {
	return typeof value === "string" && value.trim().length > 0;
}

export function isAnthropicMessagesPayload(payload: unknown): payload is AnthropicMessagesPayload {
	return isRecord(payload) && typeof payload.model === "string" && Array.isArray(payload.messages);
}

export function isAnthropicCompactionBlock(value: unknown): value is AnthropicCompactionBlock {
	return (
		isRecord(value) &&
		value.type === "compaction" &&
		isNonEmptyString(value.content) &&
		isNonEmptyString(value.signature)
	);
}

function withCompactionBeta(betas: unknown): string[] {
	const list = Array.isArray(betas) ? betas.filter((beta): beta is string => typeof beta === "string") : [];
	return list.includes(ANTHROPIC_COMPACTION_BETA) ? list : [...list, ANTHROPIC_COMPACTION_BETA];
}

/** Pi's framing of a compaction summary (coding-agent `core/messages.ts`). */
export const COMPACTION_SUMMARY_PREFIX =
	"The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
export const COMPACTION_SUMMARY_SUFFIX = "\n</summary>";

/** Anthropic's provider-origin message id, validated raw (never trimmed first). */
export const ANTHROPIC_MESSAGE_ID = /^msg_[A-Za-z0-9_-]{1,124}$/;

/**
 * The parts of messages[0] after Pi's exact summary text, or undefined when its
 * first text part is not exactly that summary (a substring or a prefixed copy is
 * not the summary).
 */
function partsAfterSummary(first: Record<string, unknown>, summary: string): unknown[] | undefined {
	const expected = COMPACTION_SUMMARY_PREFIX + summary + COMPACTION_SUMMARY_SUFFIX;
	const { content } = first;
	if (typeof content === "string") return content === expected ? [] : undefined;
	if (!Array.isArray(content)) return undefined;
	const head = content[0];
	return isRecord(head) && head.type === "text" && head.text === expected ? content.slice(1) : undefined;
}

/**
 * Replace Pi's compaction summary (always messages[0] after a compaction) with the
 * signed block. Returns undefined when messages[0] does not start with exactly that
 * summary, so the caller keeps Pi's own payload. The block is sent as stored; any
 * further parts of messages[0] stay, in order, right after it.
 */
export function replaceSummaryWithBlock(
	payload: AnthropicMessagesPayload,
	summary: string,
	block: AnthropicCompactionBlock,
): AnthropicMessagesPayload | undefined {
	const first: unknown = payload.messages[0];
	const rest = isRecord(first) && first.role === "user" ? partsAfterSummary(first, summary) : undefined;
	if (!rest) {
		return undefined;
	}

	return {
		...payload,
		betas: withCompactionBeta(payload.betas),
		// ponytail: assistant role, because CLIProxyAPI prepends text to the first user
		// message and Anthropic requires the block at content index 0. The beta accepts
		// either role; the gateway's own replay uses assistant too.
		messages: [
			{ role: "assistant", content: [structuredClone(block)] },
			...(rest.length > 0 ? [{ ...(first as Record<string, unknown>), content: rest }] : []),
			...payload.messages.slice(1),
		],
	};
}

/** True when the payload's betas carry the compaction beta. */
export function hasCompactionBeta(payload: Record<string, unknown>): boolean {
	return Array.isArray(payload.betas) && payload.betas.includes(ANTHROPIC_COMPACTION_BETA);
}

/** Turn Pi's serialized request into an on-demand summary request. */
export function buildCompactionPayload(
	payload: unknown,
	options: {
		priorReplay?: AnthropicReplay;
		instructions?: string;
		tools?: unknown[];
		omitThinking?: boolean;
		/** Told whether the prior block replaced Pi's summary in this request. */
		onPriorReplay?: (inserted: boolean) => void;
	},
): AnthropicMessagesPayload | undefined {
	if (!isAnthropicMessagesPayload(payload)) {
		return undefined;
	}

	// Without a usable prior block, Pi's text summary stays as ordinary input.
	const replaced = options.priorReplay &&
		replaceSummaryWithBlock(payload, options.priorReplay.entry.summary, options.priorReplay.block);
	if (options.priorReplay) options.onPriorReplay?.(!!replaced);
	const next: AnthropicMessagesPayload = replaced || { ...payload };
	const instructions = options.instructions?.trim();
	next.compaction = { type: "summarize", ...(instructions ? { instructions } : {}) };
	next.betas = withCompactionBeta(next.betas);
	if (options.tools && options.tools.length > 0 && next.tools === undefined) {
		next.tools = structuredClone(options.tools);
	}

	// Fields the API rejects on a summary request.
	delete next.context_management;
	delete next.stop_sequences;
	if (isRecord(next.output_config) && "format" in next.output_config) {
		const { format: _format, ...outputConfig } = next.output_config;
		next.output_config = outputConfig;
	}
	if (isRecord(next.tool_choice) && (next.tool_choice.type === "any" || next.tool_choice.type === "tool")) {
		delete next.tool_choice;
	}
	// Thinking blocks already in the history stay; only this request stops thinking.
	if (options.omitThinking) {
		delete next.thinking;
	}
	return next;
}

/**
 * Anthropic rejects `compaction` together with `context_management`. This plugin
 * never sends both, but some gateways add `context_management` themselves when
 * thinking is on: CLIProxyAPI (<= 8.0.8 at least) injects
 * `clear_thinking_20251015` into every thinking request it forwards with a
 * Claude subscription. The request is rejected before inference, so it is free
 * to retry without thinking.
 */
const CONTEXT_MANAGEMENT_CONFLICT = /compaction and context_management cannot be used/i;

export function isContextManagementConflict(status: number, body: string): boolean {
	return status === 400 && CONTEXT_MANAGEMENT_CONFLICT.test(body);
}

export type AnthropicCompactionParseResult =
	| { ok: true; block: AnthropicCompactionBlock; messageId?: string }
	| { ok: false; errorMessage: string };

function parseMessageObject(message: Record<string, unknown>): AnthropicCompactionParseResult {
	const content = Array.isArray(message.content) ? message.content : [];
	if (message.stop_reason !== "compaction") {
		return { ok: false, errorMessage: `unexpected stop reason ${JSON.stringify(message.stop_reason)}` };
	}
	if (content.length !== 1 || !isAnthropicCompactionBlock(content[0])) {
		return { ok: false, errorMessage: "expected exactly one signed compaction block" };
	}
	return {
		ok: true,
		block: content[0],
		messageId: typeof message.id === "string" ? message.id : undefined,
	};
}

/** Accumulate an Anthropic Messages SSE body (or a JSON message) into one compaction block. */
export function parseAnthropicCompactionResponse(body: string): AnthropicCompactionParseResult {
	const trimmed = body.trim();
	if (trimmed.startsWith("{")) {
		try {
			const json = JSON.parse(trimmed);
			if (isRecord(json) && isRecord(json.error)) {
				return { ok: false, errorMessage: String(json.error.message ?? JSON.stringify(json.error)) };
			}
			return isRecord(json) ? parseMessageObject(json) : { ok: false, errorMessage: "invalid response" };
		} catch {
			return { ok: false, errorMessage: "invalid JSON response" };
		}
	}

	const message: Record<string, unknown> = { content: [] };
	const blocks: Record<string, unknown>[] = [];
	for (const line of body.split("\n")) {
		if (!line.startsWith("data:")) continue;
		let event: unknown;
		try {
			event = JSON.parse(line.slice(5).trim());
		} catch {
			continue;
		}
		if (!isRecord(event)) continue;

		if (event.type === "error") {
			const error = isRecord(event.error) ? event.error : event;
			return { ok: false, errorMessage: String(error.message ?? JSON.stringify(error)) };
		}
		if (event.type === "message_start" && isRecord(event.message)) {
			message.id = event.message.id;
		} else if (event.type === "content_block_start" && typeof event.index === "number" && isRecord(event.content_block)) {
			blocks[event.index] = structuredClone(event.content_block);
		} else if (event.type === "content_block_delta" && typeof event.index === "number" && isRecord(event.delta)) {
			const block = blocks[event.index];
			const delta = event.delta;
			if (!block) continue;
			if (delta.type === "compaction_delta") {
				if (typeof delta.content === "string") block.content = `${block.content ?? ""}${delta.content}`;
				if (typeof delta.encrypted_content === "string") block.encrypted_content = delta.encrypted_content;
			} else if (delta.type === "signature_delta" && typeof delta.signature === "string") {
				block.signature = delta.signature;
			}
		} else if (event.type === "message_delta" && isRecord(event.delta)) {
			message.stop_reason = event.delta.stop_reason;
		}
	}
	message.content = blocks.filter(Boolean);
	return parseMessageObject(message);
}

// ── Live request context ────────────────────────────────────────────────

let lastTools: { model: string; sessionId?: string; tools: unknown[] } | undefined;

/**
 * Remember tools from the latest live request. Pi does not expose its tool
 * definitions to session_before_compact, and Anthropic needs them to read
 * tool_use blocks in the conversation to summarize.
 */
export function rememberAnthropicTools(payload: AnthropicMessagesPayload, sessionId?: string): void {
	lastTools = Array.isArray(payload.tools)
		? { model: payload.model, sessionId, tools: structuredClone(payload.tools) }
		: undefined;
}

export function getAnthropicTools(model: string, sessionId?: string): unknown[] | undefined {
	if (!lastTools || lastTools.model !== model || lastTools.sessionId !== sessionId) return undefined;
	return structuredClone(lastTools.tools);
}

export function clearAnthropicTools(): void {
	lastTools = undefined;
}

// ── Session state ───────────────────────────────────────────────────────

/**
 * The latest compaction's signed block, when it was made by this strategy for
 * exactly this provider, API, model and base URL, and the provider has not
 * rejected it. Anything else replays Pi's own summary.
 */
export function resolveAnthropicReplay(
	branchEntries: readonly SessionEntry[],
	identity: NativeCompactionIdentity,
): AnthropicReplay | undefined {
	const resolution = resolveAnthropicReplayDecision(branchEntries, identity);
	return resolution.ok ? resolution.replay : undefined;
}

/** Why the latest checkpoint's block is not replayed. Content-free. */
export type AnthropicReplayDeclineReason =
	| "no-checkpoint"
	| "plain-checkpoint"
	| "other-strategy"
	| "model-mismatch"
	| "legacy"
	| "tag-mismatch"
	| "invalid-tag"
	| "unbound-tag"
	| "url-mismatch"
	| "invalid-block"
	| "summary-mismatch"
	| "rejected";

export type AnthropicReplayResolution =
	| { ok: true; replay: AnthropicReplay }
	| { ok: false; reason: AnthropicReplayDeclineReason; candidate?: AnthropicCompactionBlock; entryId?: string };

function routeMismatchReason(stored: string, live: string): AnthropicReplayDeclineReason {
	if (isRouteTagLike(stored) && !isRouteTag(stored)) return "invalid-tag";
	if (isRouteTag(stored) && isRouteTag(live)) return "tag-mismatch";
	if (isRouteTag(live)) return "legacy";
	if (isRouteTag(stored)) return "unbound-tag";
	return "url-mismatch";
}

/**
 * Resolve the latest compaction against the live identity, with the reason when
 * its block must not be replayed. Only the latest compaction counts: an older
 * matching block never replaces a newer summary.
 */
export function resolveAnthropicReplayDecision(
	branchEntries: readonly SessionEntry[],
	identity: NativeCompactionIdentity,
): AnthropicReplayResolution {
	const latest = resolveLatestNativeCompactionEntry(branchEntries, identity);
	if (!latest.ok) {
		if (latest.reason === "no-compaction") return { ok: false, reason: "no-checkpoint" };
		if (latest.reason === "latest-compaction-not-native") {
			return { ok: false, reason: "plain-checkpoint", entryId: latest.latestCompaction?.id };
		}
		const entry = latest.latestCompaction as NativeCompactionEntry;
		const details = entry.details;
		const candidate = details.strategy === ANTHROPIC_COMPACTION_STRATEGY &&
			isAnthropicCompactionBlock(details.compactedWindow[0]) ? details.compactedWindow[0] : undefined;
		if (details.strategy !== ANTHROPIC_COMPACTION_STRATEGY) return { ok: false, reason: "other-strategy", entryId: entry.id };
		const reason = details.provider !== identity.provider || details.api !== identity.api || details.model !== identity.model
			? "model-mismatch"
			: routeMismatchReason(details.baseUrl, identity.baseUrl);
		return { ok: false, reason, candidate, entryId: entry.id };
	}
	const entry = latest.entry;
	if (entry.details.strategy !== ANTHROPIC_COMPACTION_STRATEGY) {
		return { ok: false, reason: "other-strategy", entryId: entry.id };
	}

	const window = entry.details.compactedWindow;
	const block = window[0];
	if (window.length !== 1 || !isAnthropicCompactionBlock(block)) {
		return { ok: false, reason: "invalid-block", entryId: entry.id };
	}
	// Pi frames exactly the entry summary; it must be the block's own text.
	if (entry.summary !== block.content.trim()) {
		return { ok: false, reason: "summary-mismatch", candidate: block, entryId: entry.id };
	}

	const rejected = branchEntries
		.slice(latest.index + 1)
		.some(
			(candidate) =>
				candidate.type === "custom" &&
				candidate.customType === ANTHROPIC_BLOCK_REJECTED_ENTRY &&
				isRecord(candidate.data) &&
				candidate.data.compactionEntryId === entry.id,
		);
	return rejected
		? { ok: false, reason: "rejected", candidate: block, entryId: entry.id }
		: { ok: true, replay: { entry, block } };
}

// ── Cold tool declarations ──────────────────────────────────────────────

/**
 * Session entry holding the tool declarations of the latest live Anthropic
 * request, with what they were projected from. A cold compaction (no live
 * request since this process started) reuses them only while the active tools,
 * in order, and every registered tool definition are unchanged, so Pi would
 * project the same declarations (order, overridden descriptions, hidden ones).
 */
export const ANTHROPIC_TOOLS_ENTRY = "pi-better-compaction.anthropic-tools";

export type AnthropicToolsSnapshot = {
	v: 1;
	model: string;
	/** Active tool names, in Pi's order, when the request was made. */
	active: string[];
	/** SHA-256 over every registered tool definition (without source paths). */
	registry: string;
	/** The request's `tools`, exactly as sent. */
	tools: unknown[];
};

export function isAnthropicToolsSnapshot(value: unknown): value is AnthropicToolsSnapshot {
	return isRecord(value) && value.v === 1 && typeof value.model === "string" &&
		Array.isArray(value.active) && value.active.every((name) => typeof name === "string") &&
		typeof value.registry === "string" && /^[0-9a-f]{64}$/.test(value.registry) && Array.isArray(value.tools);
}

/** The latest tools snapshot on the branch, if any. */
export function findLatestToolsSnapshot(branchEntries: readonly SessionEntry[]): AnthropicToolsSnapshot | undefined {
	for (let index = branchEntries.length - 1; index >= 0; index--) {
		const entry = branchEntries[index];
		if (entry?.type === "custom" && entry.customType === ANTHROPIC_TOOLS_ENTRY) {
			return isAnthropicToolsSnapshot(entry.data) ? entry.data : undefined;
		}
	}
	return undefined;
}

/** True when Pi messages hold a tool call or a tool result, which Anthropic reads only with declarations. */
export function hasToolHistory(messages: readonly AgentMessage[]): boolean {
	return messages.some((message) => {
		const record = message as unknown as Record<string, unknown>;
		if (record.role === "toolResult") return true;
		return record.role === "assistant" && Array.isArray(record.content) &&
			record.content.some((part) => isRecord(part) && part.type === "toolCall");
	});
}

// ── Summary request ─────────────────────────────────────────────────────

export type AnthropicCompactionFailureReason = "aborted" | "request-failed" | "invalid-response";

export type AnthropicCompactionResult =
	| { ok: true; block: AnthropicCompactionBlock; messageId?: string; retriedWithoutThinking?: true }
	| { ok: false; reason: AnthropicCompactionFailureReason; status?: number; errorMessage?: string };

export type ExecuteAnthropicCompactionOptions = {
	model: Model<Api>;
	apiKey?: string;
	headers?: Record<string, string>;
	systemPrompt: string;
	/** Pi messages to summarize; a leading compactionSummary is replaced by priorReplay's block. */
	messages: AgentMessage[];
	priorReplay?: AnthropicReplay;
	tools?: unknown[];
	instructions?: string;
	reasoning?: ThinkingLevel;
	sessionId?: string;
	signal?: AbortSignal;
	/** Told, per request, whether priorReplay's block replaced Pi's summary. */
	onPriorReplay?: (inserted: boolean) => void;
	/** Injectable for tests. */
	complete?: CompleteSimple;
};

/**
 * Send the summary request through pi-ai, so auth, headers, thinking and message
 * serialization match Pi's own Anthropic requests. pi-ai does not know the
 * `compaction` stop reason, so a fetch wrapper keeps the raw body for parsing.
 *
 * If a gateway turns a thinking request into a compaction/context_management
 * conflict, the summary is requested once more without thinking.
 */
export async function executeAnthropicCompaction(
	options: ExecuteAnthropicCompactionOptions,
): Promise<AnthropicCompactionResult> {
	const first = await requestAnthropicCompaction(options, false);
	if (!first.retryWithoutThinking) {
		return first.result;
	}
	const retry = await requestAnthropicCompaction(options, true);
	return retry.result.ok ? { ...retry.result, retriedWithoutThinking: true } : retry.result;
}

async function requestAnthropicCompaction(
	options: ExecuteAnthropicCompactionOptions,
	omitThinking: boolean,
): Promise<{ result: AnthropicCompactionResult; retryWithoutThinking?: boolean }> {
	let captured: { status: number; body: string } | undefined;
	let sentThinking = false;
	const captureFetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
		const response = await fetch(input, init);
		const body = await response.text();
		captured = { status: response.status, body };
		const headers = new Headers(response.headers);
		headers.delete("content-encoding");
		headers.delete("content-length");
		return new Response(body, { status: response.status, statusText: response.statusText, headers });
	};

	let result: Awaited<ReturnType<CompleteSimple>>;
	try {
		const complete = options.complete ?? (await import("@earendil-works/pi-ai/compat")).completeSimple;
		result = await complete(
			options.model,
			{ systemPrompt: options.systemPrompt, messages: convertToLlm(options.messages) },
			{
				apiKey: options.apiKey,
				headers: options.headers,
				signal: options.signal,
				sessionId: options.sessionId,
				reasoning: options.reasoning === "off" ? undefined : options.reasoning,
				fetch: captureFetch as typeof fetch,
				onPayload: (payload: unknown) => {
					const next = buildCompactionPayload(payload, { ...options, omitThinking });
					if (!next) throw new Error("unexpected Anthropic payload shape");
					sentThinking = isRecord(next.thinking) && (next.thinking.type === "enabled" || next.thinking.type === "adaptive");
					return next;
				},
			},
		);
	} catch (error) {
		if (options.signal?.aborted) return { result: { ok: false, reason: "aborted" } };
		return {
			result: { ok: false, reason: "request-failed", errorMessage: error instanceof Error ? error.message : String(error) },
		};
	}

	if (options.signal?.aborted || result.stopReason === "aborted") {
		return { result: { ok: false, reason: "aborted" } };
	}
	if (!captured) {
		return { result: { ok: false, reason: "request-failed", errorMessage: result.errorMessage ?? "no response" } };
	}
	if (captured.status < 200 || captured.status >= 300) {
		return {
			result: {
				ok: false,
				reason: "request-failed",
				status: captured.status,
				errorMessage: result.errorMessage ?? captured.body.slice(0, 500),
			},
			retryWithoutThinking: sentThinking && isContextManagementConflict(captured.status, captured.body),
		};
	}

	const parsed = parseAnthropicCompactionResponse(captured.body);
	return {
		result: parsed.ok
			? { ok: true, block: parsed.block, messageId: parsed.messageId }
			: { ok: false, reason: "invalid-response", status: captured.status, errorMessage: parsed.errorMessage },
	};
}
