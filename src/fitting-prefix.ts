import { mkdir, mkdtemp, writeFile } from "node:fs/promises";
import { dirname, isAbsolute, join } from "node:path";
import type { Message } from "@earendil-works/pi-ai";
import type { ExtensionContext, SessionEntry } from "@earendil-works/pi-coding-agent";
import type { ResponsesCompatibleRequestPayload } from "./runtime";
import type { V2CompactionResult } from "./compact-client-v2";
import { buildRetainedMessages, estimateItemTokens, RETAINED_MESSAGE_TOKEN_BUDGET } from "./retained-messages";
import { isPiUserMessage, type NativeCompactionRequestBody, type ResponsesInputItem } from "./serializer";

// Pi's projection uses four characters per token; pi-ai's no-usage and
// trailing-text estimate uses 3.5. Count serialized framing as well. These
// are estimates, not a tokenizer: a structured server rejection is decisive.
function inputChars(value: unknown): number {
	return JSON.stringify(value, (key, item) =>
		key === "image_url" && typeof item === "string" && item.startsWith("data:") ? " ".repeat(4800) : item,
	).length;
}

export function estimateInput(value: unknown): number {
	return Math.ceil(inputChars(value) / 3.5);
}

// Pi's window is its input bound. Only an explicitly configured route
// reserves output separately; never move Pi's automatic cut point earlier.
export function inputLimit(window: number, override?: number, reserve?: number): number {
	if (!(window > 0)) return Infinity;
	if (!override || override < 1 || !Number.isSafeInteger(override) || reserve === undefined) return window;
	return Math.min(window, Math.max(override, window - reserve));
}

function sameModelUsage(message: Message, model: NonNullable<ExtensionContext["model"]>): number {
	if (message.role !== "assistant" || message.stopReason === "error" || message.stopReason === "aborted" ||
		message.provider !== model.provider || message.api !== model.api || message.model !== model.id) return 0;
	const usage = message.usage;
	return usage?.totalTokens || (usage && usage.input + usage.output + usage.cacheRead + usage.cacheWrite) || 0;
}

// The two Responses adapters can surface the code, the complete OpenAI
// diagnostic, or the provider's normalized context-length classification.
// Do not infer rejection from status, missing usage, or a generic error.
export function refusedBeforeOutput(message: Message): boolean {
	if (message.role !== "assistant" || message.stopReason !== "error" || message.content.length ||
		message.usage?.totalTokens || message.usage?.output || message.usage?.input ||
		message.usage?.cacheRead || message.usage?.cacheWrite) return false;
	// Older Pi versions expose only the provider diagnostic. A structured
	// decision, when present, takes precedence even over matching text.
	const { recovery } = message as { recovery?: string | { recovery?: string } };
	const decision = typeof recovery === "string" ? recovery : recovery?.recovery;
	if (decision !== undefined) return decision === "context_length_exceeded";
	const error = message.errorMessage?.trim() ?? "";
	const label = /^(.+?) API error(?: \([1-5]\d{2}\))?: context length exceeded$/.exec(error)?.[1];
	return /^(?:Error Code )?(?:context_too_large|context_length_exceeded)(?::|$)/.test(error) ||
		error === "Your input exceeds the context window of this model. Please adjust your input and try again." ||
		label?.toLowerCase() === message.provider.toLowerCase();
}

type InputSizing = { action: "send" | "measure" | "compact" | "block"; tokens: number };

// Both bounds are estimates, not tokenizer guarantees. Sparse controls
// (415,074 fresh; 486,199 with a measured prefix) used ~8 chars/token
// for the new text, versus ~4 bytes/token for measured dense text. Even
// with prior usage, the *delta* is still unmeasured. A straddle risks one
// ordinary send; only an explicit pre-output refusal permits recovery.
function sizeDelta(usage: number, delta: unknown, limit: number, failure?: "block" | "compact"): InputSizing {
	const chars = inputChars(delta);
	const tokens = usage + Math.ceil(chars / 3.5);
	if (tokens < limit) return { action: "send", tokens };
	if (failure) return { action: failure, tokens };
	return { action: usage + Math.ceil(chars / 8) < limit ? "measure" : "compact", tokens };
}

/** Count only the unmeasured suffix when provider usage already covers the prefix. */
export function sizeRequest(
	payload: ResponsesCompatibleRequestPayload,
	model: NonNullable<ExtensionContext["model"]>,
	branch: readonly SessionEntry[],
	firstRequest: boolean,
	limit: number,
	// The session shows each aborted reply as one stopped assistant reply.
	stoppedReplies = false,
): InputSizing {
	let failure: "block" | "compact" | undefined;
	let unmeasuredReplies = 0;
	for (let i = branch.length - 1; i >= 0; i--) {
		const entry = branch[i]!;
		if (entry.type === "compaction") break;
		if (entry.type === "context_edit") continue;
		if (entry.type !== "message") continue;
		const message = entry.message;
		if (message.role === "assistant") {
			if (message.provider !== model.provider || message.api !== model.api || message.model !== model.id) break;
			// A process can exit after a confirmed refusal but before the
			// checkpoint is committed. On reopen rebuild the prefix once,
			// never resend the refused payload or replay an uncertain turn.
			if (message.stopReason === "error") {
				failure = firstRequest && !failure && refusedBeforeOutput(message) ? "compact" : "block";
			}
			const usage = sameModelUsage(message, model);
			if (usage > 0) {
				// Measure the actual wire delta, not the journal (which can include
				// private details or edits). Usage already includes the request
				// frame and tool schemas, so do not charge for them a second time.
				let end = payload.input.length;
				while (end > 0) {
					const item = payload.input[end - 1] as { role?: string; type?: string };
					if (item?.role === "assistant" || item?.type === "function_call" || item?.type === "custom_tool_call") {
						if (unmeasuredReplies === 0) break;
						unmeasuredReplies--;
					}
					end--;
				}
				if (!end) break;
				return sizeDelta(usage, payload.input.slice(end), limit, failure);
			}
			if (message.stopReason !== "error" && message.stopReason !== "aborted") {
				unmeasuredReplies += message.content.filter(block => block.type !== "thinking").length;
			} else if (message.stopReason === "aborted" && stoppedReplies) {
				unmeasuredReplies += 1;
			}
		}
	}
	return sizeDelta(0, payload, limit, failure);
}

export class InputBoundary extends Error {
	constructor(readonly calls: string[] = []) {
		super("Cannot compact a complete prefix within the model input limit");
	}
}

// No scratch-store dependency: a replayed reference must still work after
// process exit. Persist exactly the projected wire item, never raw history.
export async function retainOutput(ctx: ExtensionContext, item: ResponsesInputItem): Promise<ResponsesInputItem> {
	// Keep the file beside the session file itself. A session opened by path
	// need not live in the configured session directory, and that directory
	// may not exist yet; create the parent privately instead of failing.
	const sessionFile = ctx.sessionManager.getSessionFile?.();
	const parent = sessionFile ? dirname(sessionFile) : ctx.sessionManager.getSessionDir();
	if (!parent || !isAbsolute(parent)) throw new InputBoundary();
	await mkdir(parent, { recursive: true, mode: 0o700 });
	if (!("output" in item)) throw new InputBoundary();
	const { output, ...header } = item;
	const text = typeof output === "string" ? output : JSON.stringify(output);
	// read's offset and limit count lines. Even six-byte JSON escapes fit
	// under its 50 KiB line limit. Concatenate decoded strings losslessly.
	const lines = [JSON.stringify({ ...header, encoding: typeof output === "string" ? "text" : "json" })];
	for (let start = 0; start < text.length;) {
		let end = Math.min(start + 8192, text.length);
		if (end < text.length && /[\uD800-\uDBFF]/.test(text[end - 1]!)) end--;
		lines.push(JSON.stringify(text.slice(start, end)));
		start = end;
	}
	const directory = await mkdtemp(join(parent, "pi-better-compaction-"));
	const path = join(directory, "result.jsonl");
	await writeFile(path, lines.join("\n") + "\n", { flag: "wx", mode: 0o600 });
	return { ...header, output: `Full output saved to: ${JSON.stringify(path)}. Use read with offset and limit. ` +
		`Line 1 is metadata; concatenate the JSON strings on lines 2–${lines.length}. Do not repeat the call.` };
}

type Plan = {
	request: NativeCompactionRequestBody;
	starts: Map<number, Message>;
	// The newest message the person wrote in a prepended previous checkpoint (its recorded position, else that
	// window's last user item), if any.
	previousUser?: number;
	model: NonNullable<ExtensionContext["model"]>;
	ctx: ExtensionContext;
	maxItemTokens: number;
	limit: number;
	// The actual provider envelope at inline preflight, if available.
	replayFrame?: number;
	forcePrefix: boolean;
	tokensBefore: number;
	execute: (request: NativeCompactionRequestBody, split: boolean) => Promise<V2CompactionResult>;
	/**
	 * Pi's own text summary of the compacted range, already requested (it never rejects). Once the native item
	 * arrives it opens the window, as Pi places its own summary, and counts against the retained budget first.
	 */
	textSummary?: Promise<TextSummaryOutcome>;
};

export type TextSummaryOutcome = { ok: true; item: ResponsesInputItem; chars: number; summary: string } | { ok: false; reason: string };

/** What the window carries beside the opaque item: a text summary (its text, size and position), or why not. */
export type TextSummaryRecord = { ok: true; summary: string; chars: number; index: number } | { ok: false; reason: string };

/**
 * Boundaries are serializer offsets, not inferred runs of function_call items:
 * reasoning, commentary and every sibling in one assistant message are atomic.
 * The previous opaque checkpoint, if present, is a single indivisible prefix.
 */
export async function compactFittingPrefix(plan: Plan) {
	const { request, starts, model, ctx, limit } = plan;
	const { input } = request;
	const frame = estimateInput({ ...request, input: [{ type: "compaction_trigger" }], stream: true, store: false });
	const replayFrame = plan.replayFrame ?? frame;
	const costs = [0];
	for (const item of input) costs.push(costs.at(-1)! + estimateInput(item));
	const cuts: { index: number; tokens: number }[] = [];
	let used = frame;
	let anchor = 0;
	const trigger = estimateInput({ type: "compaction_trigger" });
	const estimate = (end: number) => used + costs[end]! - costs[anchor]!;
	const pending = new Set<string>();
	let valid = true;
	let calls: string[] = [];
	let hasRetainedOutput = false;
	let finalGroup = input.length;
	for (const [index, message] of starts) {
		if (message.role === "toolResult") {
			if (!pending.delete(message.toolCallId)) valid = false;
			const details = message.details as { toolContextGuard?: { spillPath?: string } } | undefined;
			if (details?.toolContextGuard?.spillPath) hasRetainedOutput = true;
			continue;
		}
		if (pending.size) valid = false;
		const usage = sameModelUsage(message, model);
		if (message.role === "assistant" && usage > 0) {
			// The response's input usage measures the prefix just before it.
			// Do not extrapolate a chars/token ratio over that known prefix.
			used = Math.max(0, usage - message.usage.output) + trigger;
			anchor = index;
		}
		if (index > 0) cuts.push({ index, tokens: estimate(index) });
		if (message.role === "assistant") {
			const siblings = message.content.filter(block => block.type === "toolCall");
			hasRetainedOutput = false;
			finalGroup = siblings.length ? index : input.length;
			calls = siblings.map(call => call.id.split("|")[0]!);
			for (const call of siblings) pending.add(call.id);
			if (pending.size !== siblings.length || new Set(calls).size !== calls.length) valid = false;
		}
	}
	// The newest message the person wrote, by provenance, in the prefix or the live tail: Pi serializes custom
	// messages, bash executions and summaries as user items too, and those must not displace it.
	let latestUser = -1;
	for (const [index, message] of starts) if (isPiUserMessage(message) && index > latestUser) latestUser = index;
	const boundary = () => new InputBoundary(calls);
	let split = hasRetainedOutput || plan.forcePrefix || Math.max(plan.tokensBefore, estimate(input.length)) >= limit;
	let end = input.length;
	let tail: ResponsesInputItem[] = [];
	let retained: unknown[];
	let retainedIndices: number[] = [];
	let newestRetained = -1;
	let prefix: ResponsesInputItem[] = [];
	let newestUser = -1;
	let result: V2CompactionResult;
	const spills: { toolCallId: string; timestamp: number; index: number }[] = [];
	while (true) {
		if (split) {
			if (!valid || pending.size) throw boundary();
			let cut = cuts.pop();
			while (cut && (cut.index > finalGroup || cut.tokens >= limit)) cut = cuts.pop();
			if (!cut) throw boundary();
			end = cut.index;
			// Persist the wire form. Optional id/phase fields can be undefined
			// in the serializer, but are absent in Responses JSON and Pi details.
			tail = input.slice(end).map(item => Object.fromEntries(Object.entries(item).filter(([, v]) => v !== undefined)));
			for (let i = 0; i < tail.length; i++) {
				const item = tail[i]!;
				if (!("type" in item) || (item.type !== "function_call_output" && item.type !== "custom_tool_call_output") ||
					estimateInput(item) + replayFrame < limit) continue;
				const message = starts.get(end + i);
				if (message?.role !== "toolResult" || message.toolCallId.split("|")[0] !== item.call_id) throw boundary();
				try {
					tail[i] = await retainOutput(ctx, item);
					spills.push({ toolCallId: message.toolCallId, timestamp: message.timestamp, index: i });
				} catch { throw boundary(); }
			}
		}
		prefix = input.slice(0, end);
		// Keep it whole if it is in the prefix. If it is in the live tail it is sent there verbatim, and no
		// older prefix item is exempt from the per-item cap. With none written since a previous checkpoint,
		// the turn being continued is still the one that checkpoint kept, so a later checkpoint in the same
		// turn keeps it by the same rule.
		newestUser = latestUser < end ? latestUser : -1;
		if (latestUser < 0 && plan.previousUser !== undefined && plan.previousUser < end) newestUser = plan.previousUser;
		retainedIndices = [];
		retained = buildRetainedMessages(prefix, undefined, plan.maxItemTokens, newestUser, retainedIndices);
		newestRetained = retainedIndices.indexOf(newestUser);
		if (split && replayFrame + estimateInput([...retained, ...tail]) >= limit) throw boundary();
		try {
			result = await plan.execute({ ...request, input: prefix }, split);
		} catch (error) {
			if (split) throw boundary();
			throw error;
		}
		if (result.ok) break;
		if (result.reason !== "context-too-large") {
			if (split || result.reason === "uncertain-output") throw boundary();
			return { ok: false as const, failure: result };
		}
		// At most one smaller recovery. A rejected prefix is terminal too.
		if (split) throw boundary();
		split = true;
	}
	let window = [...retained, result.compactionItem, ...tail];
	if (replayFrame + estimateInput(window) >= limit) throw boundary();
	// Pi's text summary opens the window, where Pi puts its own summary, so the model reads it beside the opaque
	// item. It is the most important carried content, so it takes the retained budget first and the retained
	// messages get what is left; an earlier summary it replaces is not retained again. A summary that does not
	// fit leaves the window native-only, as it was.
	let textSummary: TextSummaryRecord | undefined;
	if (plan.textSummary) {
		const outcome = await plan.textSummary;
		if (!outcome.ok) textSummary = outcome;
		else {
			const tokens = estimateItemTokens(outcome.item);
			const indices: number[] = [];
			const kept = tokens < RETAINED_MESSAGE_TOKEN_BUDGET
				? buildRetainedMessages(prefix, RETAINED_MESSAGE_TOKEN_BUDGET - tokens, plan.maxItemTokens, newestUser, indices, true)
				: undefined;
			const candidate = kept && [outcome.item, ...kept, result.compactionItem, ...tail];
			if (!kept) textSummary = { ok: false, reason: "over-budget" };
			else if (replayFrame + estimateInput(candidate) >= limit) textSummary = { ok: false, reason: "no-room" };
			else {
				retained = kept;
				window = candidate!;
				newestRetained = indices.indexOf(newestUser);
				if (newestRetained >= 0) newestRetained++;
				textSummary = { ok: true, summary: outcome.summary, chars: outcome.chars, index: 0 };
			}
		}
	}
	// The items before the live tail: the text summary, if there is one, the retained messages and the opaque item.
	const items = retained.length + (textSummary?.ok ? 2 : 1);
	for (const spill of spills) spill.index += items;
	// Where the newest message the person wrote sits in the new window, for the next compaction: in the live
	// tail if it is there, else among the retained messages.
	const newestUserIndex = latestUser >= end ? items + latestUser - end : newestRetained >= 0 ? newestRetained : undefined;
	return { ok: true as const, result, window, retained: retained.length, end, split, spills, newestUserIndex, textSummary };
}
