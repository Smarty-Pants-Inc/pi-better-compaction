import { mkdtemp, writeFile } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import type { Message } from "@earendil-works/pi-ai";
import type { ExtensionContext, SessionEntry } from "@earendil-works/pi-coding-agent";
import type { ResponsesCompatibleRequestPayload } from "./runtime";
import type { V2CompactionResult } from "./compact-client-v2";
import { buildRetainedMessages } from "./retained-messages";
import type { NativeCompactionRequestBody, ResponsesInputItem } from "./serializer";

// Pi's projection uses four characters per token; pi-ai's no-usage and
// trailing-text estimate uses 3.5. Count serialized framing as well. These
// are estimates, not a tokenizer: a structured server rejection is decisive.
export function estimateInput(value: unknown): number {
	return Math.ceil(JSON.stringify(value, (key, item) =>
		key === "image_url" && typeof item === "string" && item.startsWith("data:") ? " ".repeat(4800) : item,
	).length / 3.5);
}

export function inputLimit(model: { contextWindow: number; maxTokens: number }): number {
	const limit = model.contextWindow - model.maxTokens;
	return limit > 0 ? limit : Infinity;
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
	const error = message.errorMessage?.trim() ?? "";
	return /^(?:Error Code )?(?:context_too_large|context_length_exceeded)(?::|$)/.test(error) ||
		error === "Your input exceeds the context window of this model. Please adjust your input and try again." ||
		error === `${message.provider} API error: context length exceeded`;
}

type InputSizing = { action: "send" | "measure" | "compact" | "block"; tokens: number };

/** Count only the unmeasured suffix when provider usage already covers the prefix. */
export function sizeRequest(
	payload: ResponsesCompatibleRequestPayload,
	model: NonNullable<ExtensionContext["model"]>,
	branch: readonly SessionEntry[],
): InputSizing {
	const limit = inputLimit(model);
	let failed = false;
	let unmeasuredReplies = 0;
	for (let i = branch.length - 1; i >= 0; i--) {
		const entry = branch[i]!;
		if (entry.type === "compaction") break;
		if (entry.type === "context_edit") continue;
		if (entry.type !== "message") continue;
		const message = entry.message;
		if (message.role === "assistant") {
			if (message.provider !== model.provider || message.api !== model.api || message.model !== model.id) break;
			if (message.stopReason === "error") failed = true;
			const usage = sameModelUsage(message, model);
			if (usage > 0) {
				// Measure the actual wire delta, not the journal (which can include
				// private details or edits). Include request framing and tool schemas.
				let end = payload.input.length;
				while (end > 0) {
					const item = payload.input[end - 1] as { role?: string; type?: string };
					if (item?.role === "assistant" || item?.type === "function_call") {
						if (unmeasuredReplies === 0) break;
						unmeasuredReplies--;
					}
					end--;
				}
				if (!end) break;
				const tokens = usage + estimateInput({ ...payload, input: payload.input.slice(end) });
				return { action: tokens >= limit ? (failed ? "block" : "compact") : "send", tokens };
			}
			if (message.stopReason !== "error" && message.stopReason !== "aborted") {
				unmeasuredReplies += message.content.filter(block => block.type !== "thinking").length;
			}
		}
	}
	const tokens = estimateInput(payload);
	if (tokens < limit) return { action: "send", tokens };
	if (failed) return { action: "block", tokens };
	// No tokenizer or measured prefix: if the /4 and /3.5 estimates straddle
	// the limit, allow one ordinary attempt. Only an unambiguous refusal can
	// authorize native recovery. Sparse text must not be cut on a ratio alone.
	return { action: tokens * 3.5 / 4 < limit ? "measure" : "compact", tokens };
}

export class InputBoundary extends Error {
	constructor(readonly calls: string[] = []) {
		super("Cannot compact a complete prefix within the model input limit");
	}
}

// No scratch-store dependency: a replayed reference must still work after
// process exit. Persist exactly the projected wire item, never raw history.
async function retainOutput(ctx: ExtensionContext, item: ResponsesInputItem): Promise<ResponsesInputItem> {
	const parent = ctx.sessionManager.getSessionDir();
	if (!parent || !isAbsolute(parent)) throw new InputBoundary();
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
	model: NonNullable<ExtensionContext["model"]>;
	ctx: ExtensionContext;
	maxItemTokens: number;
	// The actual provider envelope at inline preflight, if available.
	replayFrame?: number;
	forcePrefix: boolean;
	tokensBefore: number;
	execute: (request: NativeCompactionRequestBody, split: boolean) => Promise<V2CompactionResult>;
};

/**
 * Boundaries are serializer offsets, not inferred runs of function_call items:
 * reasoning, commentary and every sibling in one assistant message are atomic.
 * The previous opaque checkpoint, if present, is a single indivisible prefix.
 */
export async function compactFittingPrefix(plan: Plan) {
	const { request, starts, model, ctx } = plan;
	const { input } = request;
	const limit = inputLimit(model);
	const frame = estimateInput({ ...request, input: [{ type: "compaction_trigger" }], stream: true, store: false });
	const replayFrame = plan.replayFrame ?? frame;
	const costs = [0];
	for (const item of input) costs.push(costs.at(-1)! + estimateInput(item));
	const cuts: { index: number; tokens: number }[] = [];
	let used = 0;
	let anchor = 0;
	const estimate = (end: number) => frame + used + costs[end]! - costs[anchor]!;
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
			used = Math.max(0, usage - message.usage.output);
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
	const boundary = () => new InputBoundary(calls);
	let split = hasRetainedOutput || plan.forcePrefix || Math.max(plan.tokensBefore, estimate(input.length)) >= limit;
	let end = input.length;
	let tail: ResponsesInputItem[] = [];
	let retained: unknown[];
	let result: V2CompactionResult;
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
				if (!("type" in item) || item.type !== "function_call_output" || estimateInput(item) + replayFrame < limit) continue;
				try {
					tail[i] = await retainOutput(ctx, item);
				} catch { throw boundary(); }
			}
		}
		const prefix = input.slice(0, end);
		retained = buildRetainedMessages(prefix, undefined, plan.maxItemTokens);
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
	const window = [...retained, result.compactionItem, ...tail];
	if (replayFrame + estimateInput(window) >= limit) throw boundary();
	return { ok: true as const, result, window, retained: retained.length, end, split };
}
