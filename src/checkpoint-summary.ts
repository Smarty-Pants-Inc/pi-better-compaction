/**
 * Pi's own text summary beside an opaque Responses checkpoint.
 *
 * The provider's compaction item is opaque and need not keep what the conversation recorded: on gpt-6-luna a
 * 10-item decision register was answered 0/10 straight after the first native compaction, while Pi's own
 * summary of the same history answered 10/10. Each native checkpoint therefore also carries Pi's text summary,
 * written by Pi's compaction method (the configured compaction model, else the current one, at the endpoint the
 * credential resolves to), as Pi places it: one user item before the retained messages. The entry stores the
 * same text as its summary, so Pi's next compaction updates it and any non-native continuation reads it.
 */
import { SettingsManager, type ExtensionContext, type SessionBeforeCompactEvent, type SessionEntry } from "@earendil-works/pi-coding-agent";
import type { AgentMessage, ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { Api, Model } from "@earendil-works/pi-ai";
import { runNativeFallbackCompaction } from "./native-fallback";
import { collectKeptMessages } from "./payload-rewrite";
import { isCheckpointSummaryItem } from "./retained-messages";
import { serializeMessagesToResponsesInput, type ResponsesInputItem } from "./serializer";
import { NATIVE_COMPACTION_FALLBACK_SUMMARY, type ExtensionConfig } from "./types";

type CompactionPreparation = SessionBeforeCompactEvent["preparation"];

export type CheckpointSummaryResult =
	| { ok: true; summary: string; model?: { provider: string; id: string }; usage?: unknown }
	/** `reason` is content-free; `errorMessage` may carry provider text and goes to debug artifacts only. */
	| { ok: false; reason: string; errorMessage?: string };

export type GenerateCheckpointSummary = (args: {
	ctx: ExtensionContext;
	event: SessionBeforeCompactEvent;
	config: ExtensionConfig;
	branchEntries: readonly SessionEntry[];
	signal: AbortSignal;
	thinkingLevel?: ThinkingLevel;
	sessionId?: string;
	/** A checkpoint Pi did not prepare (inline, before a request): summarize what Pi's projection still shows. */
	inline?: { messages: AgentMessage[]; previousSummary?: string };
}) => Promise<CheckpointSummaryResult>;

/** The summary as one Responses input item, serialized as Pi serializes its compaction summary message. */
export function checkpointSummaryItem(model: Model<Api>, summary: string, tokensBefore: number): ResponsesInputItem | undefined {
	const items = serializeMessagesToResponsesInput(model, [
		{ role: "compactionSummary", summary, tokensBefore, timestamp: Date.now() } as unknown as AgentMessage,
	]);
	return items.length === 1 && isCheckpointSummaryItem(items[0]) ? items[0] : undefined;
}

function inlineSettings(ctx: ExtensionContext): CompactionPreparation["settings"] {
	try {
		const manager = SettingsManager.create(ctx.cwd, undefined, { projectTrusted: ctx.isProjectTrusted?.() ?? false });
		return manager.getCompactionSettings(ctx.model) as CompactionPreparation["settings"];
	} catch {
		return { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 } as CompactionPreparation["settings"];
	}
}

/**
 * What the summary covers. Prepared by Pi: what Pi summarizes plus what it keeps, because the opaque item
 * replaces the kept messages too. Inline: every message Pi's projection still shows. A previous summary is
 * the one Pi updates, never the native placeholder.
 */
function summaryPreparation(args: Parameters<GenerateCheckpointSummary>[0]): CompactionPreparation | undefined {
	const { ctx, event, branchEntries, inline } = args;
	const prepared = event.preparation;
	if (inline) {
		return {
			firstKeptEntryId: prepared.firstKeptEntryId,
			messagesToSummarize: inline.messages.filter((message) => message.role !== "compactionSummary"),
			turnPrefixMessages: [],
			isSplitTurn: false,
			tokensBefore: prepared.tokensBefore,
			previousSummary: inline.previousSummary === NATIVE_COMPACTION_FALLBACK_SUMMARY ? undefined : inline.previousSummary,
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
			settings: prepared.settings ?? inlineSettings(ctx),
		} as CompactionPreparation;
	}
	if (!Array.isArray(prepared?.messagesToSummarize) || !prepared.settings) return undefined;
	const kept = collectKeptMessages(branchEntries, prepared.firstKeptEntryId) ?? [];
	return {
		...prepared,
		messagesToSummarize: [...prepared.messagesToSummarize, ...(prepared.turnPrefixMessages ?? []), ...kept],
		turnPrefixMessages: [],
		isSplitTurn: false,
		previousSummary: prepared.previousSummary === NATIVE_COMPACTION_FALLBACK_SUMMARY ? undefined : prepared.previousSummary,
	};
}

/** Pi's compaction method through the native fallback's model, auth and endpoint resolution. Never rejects. */
export function createCheckpointSummaryGenerator(run: typeof runNativeFallbackCompaction = runNativeFallbackCompaction): GenerateCheckpointSummary {
	return async function generateCheckpointSummary(args) {
		try {
			const preparation = summaryPreparation(args);
			if (!preparation) return { ok: false, reason: "no-preparation" };
			if (!preparation.messagesToSummarize.length) {
				// Nothing new: the previous summary still describes the history.
				return preparation.previousSummary?.trim()
					? { ok: true, summary: preparation.previousSummary }
					: { ok: false, reason: "nothing-to-summarize" };
			}
			const result = await run({
				ctx: args.ctx,
				event: { ...args.event, preparation, signal: args.signal },
				config: args.config,
				sessionId: args.sessionId,
				currentModel: { thinkingLevel: args.thinkingLevel },
			});
			if (!result.ok) return { ok: false, reason: result.reason, errorMessage: result.errorMessage };
			return { ok: true, summary: result.result.summary.trim(), model: result.model, usage: result.usage };
		} catch (error) {
			return { ok: false, reason: args.signal.aborted ? "aborted" : "compact-failed", errorMessage: error instanceof Error ? error.message : String(error) };
		}
	};
}
