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
import {
	buildSessionContext,
	SettingsManager,
	type CompactionEntry,
	type ExtensionContext,
	type SessionBeforeCompactEvent,
	type SessionEntry,
} from "@earendil-works/pi-coding-agent";
import type { AgentMessage, ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { Api, Model } from "@earendil-works/pi-ai";
import { hasPlainSummary } from "./compaction-affinity";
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
	/**
	 * A checkpoint Pi did not prepare (inline, before a request; a recompaction), or one summarized from masked
	 * clones: summarize these messages, which are what the native request was built from.
	 */
	inline?: { messages: AgentMessage[]; previousSummary?: string };
	/**
	 * The branch the messages project from (masked clones in a masking build). When its latest checkpoint has no
	 * readable summary, Pi's projection starts after a range only the opaque item covered: the summary is then
	 * rebuilt from this branch since the last readable summary (see `summaryCoverage`). Omitted when the messages
	 * already are the whole transcript.
	 */
	history?: readonly SessionEntry[];
}) => Promise<CheckpointSummaryResult>;

/** At most this many native-only checkpoints are summarized again, one range each, before a new summary. */
export const MAX_REBUILT_CHECKPOINTS = 3;

/**
 * What a new summary must cover when the latest checkpoint has no readable summary (native-only: the
 * placeholder). Pi would update nothing and summarize only what follows that checkpoint's kept boundary, so the
 * last readable summary and the ranges only opaque items covered would be lost. Instead: the last readable
 * summary (none: from the start of the branch) is updated with each range in turn, from the branch entries,
 * split at each native-only checkpoint's kept boundary, then with everything up to the leaf.
 * `{ ok: true }` alone: the latest checkpoint is readable (or there is none), and Pi's projection covers it.
 * `{ ok: false }`: the ranges cannot be established from the branch.
 */
export function summaryCoverage(entries: readonly SessionEntry[]):
	| { ok: true; rebuilt?: undefined }
	| { ok: true; rebuilt: true; previousSummary?: string; ranges: AgentMessage[][] }
	| { ok: false } {
	let latest = -1;
	for (let i = entries.length - 1; i >= 0 && latest < 0; i--) if (entries[i]!.type === "compaction") latest = i;
	if (latest < 0 || hasPlainSummary(entries[latest] as CompactionEntry)) return { ok: true };
	let readable = -1;
	for (let i = latest - 1; i >= 0 && readable < 0; i--) {
		const entry = entries[i]!;
		if (entry.type === "compaction" && hasPlainSummary(entry)) readable = i;
	}
	const positions = new Map(entries.map((entry, index) => [entry.id, index]));
	// Where a checkpoint's kept messages start; Pi's retain-none sentinel is the checkpoint's own ID.
	const keptStart = (index: number) => {
		const at = positions.get((entries[index] as CompactionEntry).firstKeptEntryId);
		return at === undefined || at > index ? undefined : at === index ? index + 1 : at;
	};
	const boundaries: number[] = [];
	let cursor = 0;
	if (readable >= 0) {
		const start = keptStart(readable);
		if (start === undefined) return { ok: false };
		cursor = start;
	}
	for (let i = readable + 1; i < entries.length; i++) {
		if (entries[i]!.type !== "compaction") continue;
		const start = keptStart(i);
		if (start === undefined) return { ok: false };
		if (start > cursor) boundaries.push(cursor = start);
	}
	if (boundaries.length > MAX_REBUILT_CHECKPOINTS) return { ok: false };
	const from = readable >= 0 ? keptStart(readable)! : 0;
	const ranges: AgentMessage[][] = [];
	for (const [at, end] of [...boundaries, entries.length].entries()) {
		const start = at === 0 ? from : boundaries[at - 1]!;
		const transcript = entries.slice(start, end).filter((entry) => entry.type !== "compaction");
		// Pi's projector over just this range, linked root-to-leaf.
		const messages = buildSessionContext(transcript.map((entry, index) => ({ ...entry, parentId: transcript[index - 1]?.id ?? null })) as SessionEntry[]).messages;
		if (messages.length) ranges.push(messages);
	}
	return { ok: true, rebuilt: true, previousSummary: readable >= 0 ? (entries[readable] as CompactionEntry).summary : undefined, ranges };
}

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
			const coverage = args.history ? summaryCoverage(args.history) : { ok: true as const };
			// The history only opaque items cover cannot be read back: no summary, the checkpoint stays native-only.
			if (!coverage.ok) return { ok: false, reason: "coverage-unknown" };
			// Each range updates the summary so far, the last one with what Pi prepared for its own fields.
			const steps = coverage.rebuilt
				? coverage.ranges.map((messages, index, all): CompactionPreparation => ({
					...preparation, messagesToSummarize: messages,
					...(index < all.length - 1 ? { fileOps: { read: new Set(), written: new Set(), edited: new Set() } } : {}),
				}))
				: [preparation];
			let summary = coverage.rebuilt ? coverage.previousSummary : preparation.previousSummary;
			let last: Extract<Awaited<ReturnType<typeof run>>, { ok: true }> | undefined;
			for (const step of steps) {
				if (!step.messagesToSummarize.length) continue;
				const result = await run({
					ctx: args.ctx,
					event: { ...args.event, preparation: { ...step, previousSummary: summary }, signal: args.signal },
					config: args.config,
					sessionId: args.sessionId,
					currentModel: { thinkingLevel: args.thinkingLevel },
				});
				if (!result.ok) return { ok: false, reason: result.reason, errorMessage: result.errorMessage };
				summary = result.result.summary.trim();
				last = result;
			}
			// Nothing new: the previous summary still describes the history.
			if (!last) return summary?.trim() ? { ok: true, summary } : { ok: false, reason: "nothing-to-summarize" };
			return { ok: true, summary: summary!, model: last.model, usage: last.usage };
		} catch (error) {
			return { ok: false, reason: args.signal.aborted ? "aborted" : "compact-failed", errorMessage: error instanceof Error ? error.message : String(error) };
		}
	};
}
