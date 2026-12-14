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

/** Pi's summary requests through the host's own model stream, keeping each reply and a refusal mark. */
function checkedStream(ctx: ExtensionContext) {
	const registry = ctx.modelRegistry as { streamSimple?: (...args: Parameters<NativeStreamFn>) => AssistantMessageEventStream };
	if (typeof registry.streamSimple !== "function") return undefined;
	const replies: Promise<AssistantMessage>[] = [];
	const refusals: Promise<boolean>[] = [];
	const streamFn: NativeStreamFn = (model, context, options) => {
		const send = options?.fetch ?? globalThis.fetch;
		const stream = registry.streamSimple!(model, context, { ...options, fetch: (async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
			const response = await send(input, init);
			if (!response.body) return response;
			const [body, copy] = response.body.tee();
			refusals.push(new Response(copy).text().then(text => REFUSAL_EVENT.test(text), () => false));
			return new Response(body, response);
		}) as typeof fetch });
		replies.push(stream.result());
		return stream;
	};
	const rejected = async (): Promise<"empty-summary" | "refused-summary" | undefined> => {
		if ((await Promise.all(refusals)).some(Boolean)) return "refused-summary";
		const accepted = (await Promise.all(replies)).filter(reply => reply.stopReason !== "error" && reply.stopReason !== "aborted");
		return accepted.some(reply => !reply.content.some(block => block.type === "text" && block.text.trim())) ? "empty-summary" : undefined;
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
		try {
			// As Pi summarizes: the host's stream resolves auth; no routing session id. Masked when a masking
			// hook answers; otherwise exactly what Pi itself would send.
			const preparation = args.maskPreparation?.(event.preparation) ?? event.preparation;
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
