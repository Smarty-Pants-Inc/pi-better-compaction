import {
	compact,
	type CompactionResult,
	type ExtensionContext,
	type SessionBeforeCompactEvent,
} from "@earendil-works/pi-coding-agent";
import type { AssistantMessage, AssistantMessageEventStream } from "@earendil-works/pi-ai";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { ExtensionConfig } from "./types";

export type ParsedModelSpec = {
	provider: string;
	modelId: string;
};

export type NativeFallbackFailureReason =
	| "no-model-configured"
	| "invalid-model-spec"
	| "model-not-found"
	| "same-as-current-model"
	| "auth-failed"
	| "aborted"
	| "empty-summary"
	| "refused-summary"
	| "unchecked-summary"
	| "compact-failed"
	| "credential-guard-unavailable";

export type NativeFallbackResult =
	| {
			ok: true;
			result: CompactionResult;
			model: { provider: string; id: string };
			usage?: CompactionResult["usage"];
	  }
	| {
			ok: false;
			reason: NativeFallbackFailureReason;
			modelSpec?: string;
			errorMessage?: string;
	  };

/** pi's exported native compact(); injectable for tests. */
export type NativeCompactFn = typeof compact;
type NativeStreamFn = NonNullable<Parameters<NativeCompactFn>[7]>;

type ResolvedAuth =
	| { ok: true; apiKey?: string; headers?: Record<string, string | null>; env?: Record<string, string> }
	| { ok: false; error: string };

/** Strip null-valued entries so downstream consumers receive a clean Record<string, string>. */
function filterNullHeaders(headers: Record<string, string | null> | undefined): Record<string, string> | undefined {
	if (!headers) return undefined;
	const filtered: Record<string, string> = {};
	for (const [key, value] of Object.entries(headers)) {
		if (value !== null) {
			filtered[key] = value;
		}
	}
	return Object.keys(filtered).length > 0 ? filtered : undefined;
}

/** Parse "provider/model-id" (model ids may themselves contain slashes). */
export function parseModelSpec(spec: string): ParsedModelSpec | undefined {
	const trimmed = spec.trim();
	const separatorIndex = trimmed.indexOf("/");
	if (separatorIndex <= 0 || separatorIndex >= trimmed.length - 1) {
		return undefined;
	}

	const provider = trimmed.slice(0, separatorIndex).trim();
	const modelId = trimmed.slice(separatorIndex + 1).trim();
	if (!provider || !modelId) {
		return undefined;
	}

	return { provider, modelId };
}

function isAbortError(error: unknown): boolean {
	return (
		(error instanceof DOMException && error.name === "AbortError") ||
		(error instanceof Error && (error.name === "AbortError" || error.name === "ABORT_ERR"))
	);
}

function toErrorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

// Pi accepts any completed reply as the summary. A Responses refusal reaches it as ordinary
// text; only the provider's event stream marks it (an escaped quote cannot match here).
const REFUSAL_EVENT = /"type"\s*:\s*"(?:response\.refusal\.(?:delta|done)|refusal)"/;
// The events at which Pi stops reading a Responses stream.
const TERMINAL_EVENT = /"type"\s*:\s*"response\.(?:completed|done|incomplete|failed)"/;

/** What the refusal check saw of one provider body. */
type BodyWatch = { refused: boolean; complete: boolean };

/**
 * The provider body, passed to Pi unchanged. The source is read only when Pi reads, so Pi's
 * cancellation reaches the connection at once and every event Pi parses has been scanned first.
 * `complete` is set at a terminal event or a clean end: Pi then parsed nothing the scan did not see.
 * A read error errors Pi's copy too and leaves `complete` as it was.
 */
function watchBody(source: ReadableStream<Uint8Array>, watch: BodyWatch): ReadableStream<Uint8Array> {
	const reader = source.getReader();
	const decoder = new TextDecoder();
	let partial = "";
	const scan = (text: string, end: boolean) => {
		const lines = (partial + text).split("\n");
		partial = end ? "" : lines.pop()!;
		for (const line of lines) {
			if (REFUSAL_EVENT.test(line)) watch.refused = true;
			if (TERMINAL_EVENT.test(line)) watch.complete = true;
		}
	};
	return new ReadableStream<Uint8Array>({
		async pull(controller) {
			const { done, value } = await reader.read();
			if (done) {
				scan(decoder.decode(), true);
				watch.complete = true;
				controller.close();
				return;
			}
			scan(decoder.decode(value, { stream: true }), false);
			controller.enqueue(value);
		},
		cancel: reason => reader.cancel(reason),
	}, { highWaterMark: 0 });
}

/**
 * Pi's summary requests through the host's own model stream, keeping each reply and what was seen
 * of the provider bodies it arrived in. The request is pinned to HTTP (Codex tries a WebSocket first
 * otherwise), so every body passes the fetch hook; a reply whose body was not seen through to its
 * terminal event or end is not accepted.
 */
function checkedStream(ctx: ExtensionContext) {
	const registry = ctx.modelRegistry as { streamSimple?: (...args: Parameters<NativeStreamFn>) => AssistantMessageEventStream };
	if (typeof registry.streamSimple !== "function") return undefined;
	const calls: { reply: Promise<AssistantMessage>; bodies: BodyWatch[] }[] = [];
	const streamFn: NativeStreamFn = (model, context, options) => {
		const send = options?.fetch ?? globalThis.fetch;
		const bodies: BodyWatch[] = [];
		const stream = registry.streamSimple!(model, context, { ...options, transport: "sse", fetch: (async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
			const response = await send(input, init);
			if (!response.body) return response;
			const watch: BodyWatch = { refused: false, complete: false };
			bodies.push(watch);
			return new Response(watchBody(response.body, watch), response);
		}) as typeof fetch });
		calls.push({ reply: stream.result(), bodies });
		return stream;
	};
	const rejected = async (): Promise<"empty-summary" | "refused-summary" | "unchecked-summary" | undefined> => {
		let unchecked = false;
		for (const call of calls) {
			const reply = await call.reply;
			if (call.bodies.some(body => body.refused)) return "refused-summary";
			if (reply.stopReason === "error" || reply.stopReason === "aborted") continue;
			if (!reply.content.some(block => block.type === "text" && block.text.trim())) return "empty-summary";
			// Another transport, a provider that ignores the fetch option, or a body that failed before
			// its terminal event: a refusal could not be ruled out.
			if (!call.bodies.at(-1)?.complete) unchecked = true;
		}
		return unchecked ? "unchecked-summary" : undefined;
	};
	return { streamFn, rejected };
}

/**
 * Run pi's native compaction method with the user-configured compaction model.
 *
 * Only handles the "configured model differs from the current one" case: when no model
 * is configured (or it equals the current model), the caller should return undefined from
 * session_before_compact so pi runs the same native path itself, keeping its internal
 * streamFn/thinkingLevel wiring.
 */
export async function runNativeFallbackCompaction(args: {
	ctx: ExtensionContext;
	event: SessionBeforeCompactEvent;
	config: ExtensionConfig;
	compactFn?: NativeCompactFn;
	sessionId?: string;
	/**
	 * Masks the preparation before it reaches the compaction model. Returns undefined when no
	 * masking hook answered; the original preparation is then never sent.
	 */
	maskPreparation?: (preparation: SessionBeforeCompactEvent["preparation"]) => SessionBeforeCompactEvent["preparation"] | undefined;
	/** Pi's own summary with the current model, checked before it replaces the conversation. */
	piSummary?: { thinkingLevel?: ThinkingLevel };
}): Promise<NativeFallbackResult> {
	const { ctx, event, config } = args;
	const compactFn = args.compactFn ?? compact;
	if (args.piSummary) {
		const model = ctx.model;
		const checked = checkedStream(ctx);
		if (!model) return { ok: false, reason: "model-not-found" };
		if (!checked) return { ok: false, reason: "compact-failed", errorMessage: "the host exposes no model stream" };
		// Only the masking hook's clones are sent. Without an answer nothing is sent: the original
		// preparation never reaches the provider from here.
		let preparation = event.preparation;
		if (args.maskPreparation) {
			const masked = args.maskPreparation(preparation);
			if (!masked) return { ok: false, reason: "credential-guard-unavailable" };
			preparation = masked;
		}
		try {
			// As Pi summarizes: the host's stream resolves auth; no routing session id.
			const result = await compactFn(preparation, model, undefined, undefined, event.customInstructions,
				event.signal, args.piSummary.thinkingLevel, checked.streamFn);
			if (event.signal.aborted) return { ok: false, reason: "aborted" };
			const reason = await checked.rejected();
			if (reason) return { ok: false, reason };
			return { ok: true, result, model: { provider: model.provider, id: model.id }, usage: result.usage };
		} catch (error) {
			if (event.signal.aborted || isAbortError(error)) return { ok: false, reason: "aborted" };
			return { ok: false, reason: "compact-failed", errorMessage: toErrorMessage(error) };
		}
	}

	const spec = config.compactionModel?.trim();
	if (!spec) {
		return { ok: false, reason: "no-model-configured" };
	}

	const parsed = parseModelSpec(spec);
	if (!parsed) {
		return { ok: false, reason: "invalid-model-spec", modelSpec: spec };
	}

	const model = ctx.modelRegistry.find(parsed.provider, parsed.modelId);
	if (!model) {
		return { ok: false, reason: "model-not-found", modelSpec: spec };
	}

	if (ctx.model && ctx.model.provider === model.provider && ctx.model.id === model.id) {
		return { ok: false, reason: "same-as-current-model", modelSpec: spec };
	}

	let auth: ResolvedAuth;
	try {
		auth = (await ctx.modelRegistry.getApiKeyAndHeaders(model)) as ResolvedAuth;
	} catch (error) {
		return { ok: false, reason: "auth-failed", modelSpec: spec, errorMessage: toErrorMessage(error) };
	}
	if (!auth.ok) {
		return { ok: false, reason: "auth-failed", modelSpec: spec, errorMessage: auth.error };
	}

	let preparation = event.preparation;
	if (args.maskPreparation) {
		const masked = args.maskPreparation(preparation);
		if (!masked) return { ok: false, reason: "credential-guard-unavailable", modelSpec: spec };
		preparation = masked;
	}

	try {
		const result = await compactFn(
			preparation,
			model,
			auth.apiKey,
			filterNullHeaders(auth.headers),
			event.customInstructions,
			event.signal,
			config.compactionThinkingLevel,
			undefined, // streamFn
			auth.env,
			undefined, // retry (use pi defaults)
			undefined, // callbacks
			args.sessionId,
		);

		if (event.signal.aborted) {
			return { ok: false, reason: "aborted", modelSpec: spec };
		}
		if (!result.summary || result.summary.trim().length === 0) {
			return { ok: false, reason: "empty-summary", modelSpec: spec };
		}

		return {
			ok: true,
			result,
			model: { provider: model.provider, id: model.id },
			usage: result.usage,
		};
	} catch (error) {
		if (event.signal.aborted || isAbortError(error)) {
			return { ok: false, reason: "aborted", modelSpec: spec };
		}
		return { ok: false, reason: "compact-failed", modelSpec: spec, errorMessage: toErrorMessage(error) };
	}
}
