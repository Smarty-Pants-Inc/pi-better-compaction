import {
	compact,
	type CompactionResult,
	type ExtensionContext,
	type SessionBeforeCompactEvent,
} from "@earendil-works/pi-coding-agent";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import { normalizeBaseUrl } from "./runtime";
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
	| "compact-failed"
	| "credential-guard-unavailable";

export type NativeFallbackResult =
	| {
			ok: true;
			result: CompactionResult;
			model: { provider: string; id: string };
			usage?: CompactionResult["usage"];
			/** The current model wrote it, because no other model is configured (see `currentModel`). */
			viaCurrentModel?: true;
	  }
	| {
			ok: false;
			reason: NativeFallbackFailureReason;
			modelSpec?: string;
			errorMessage?: string;
	  };

/** pi's exported native compact(); injectable for tests. */
export type NativeCompactFn = typeof compact;

type ResolvedAuth =
	| { ok: true; apiKey?: string; headers?: Record<string, string | null>; baseUrl?: string; env?: Record<string, string> }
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

/**
 * Run pi's native compaction method with the user-configured compaction model.
 *
 * Only handles the "configured model differs from the current one" case: when no model
 * is configured (or it equals the current model), the caller should return undefined from
 * session_before_compact so pi runs the same native path itself, keeping its internal
 * streamFn/thinkingLevel wiring.
 *
 * `currentModel` is for Pi's text summary beside a native checkpoint: then the current
 * model runs here too (at the session's thinking level) when no other model is configured.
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
	currentModel?: { thinkingLevel?: ThinkingLevel };
}): Promise<NativeFallbackResult> {
	const { ctx, event, config } = args;
	const compactFn = args.compactFn ?? compact;

	const spec = config.compactionModel?.trim();
	const current = args.currentModel && ctx.model ? ctx.model : undefined;
	let model: NonNullable<ExtensionContext["model"]>;
	let thinkingLevel = config.compactionThinkingLevel;
	if (!spec) {
		if (!current) return { ok: false, reason: "no-model-configured" };
		model = current;
	} else {
		const parsed = parseModelSpec(spec);
		if (!parsed) {
			return { ok: false, reason: "invalid-model-spec", modelSpec: spec };
		}
		const found = ctx.modelRegistry.find(parsed.provider, parsed.modelId);
		if (!found) {
			return { ok: false, reason: "model-not-found", modelSpec: spec };
		}
		model = found;
		if (ctx.model && ctx.model.provider === model.provider && ctx.model.id === model.id && !current) {
			return { ok: false, reason: "same-as-current-model", modelSpec: spec };
		}
	}
	const viaCurrentModel = !!current && current.provider === model.provider && current.id === model.id;
	// Like Pi's own summary, the current model summarizes at the session's thinking level.
	if (viaCurrentModel && args.currentModel?.thinkingLevel) thinkingLevel = args.currentModel.thinkingLevel;
	const modelSpec = spec ?? `${model.provider}/${model.id}`;

	let auth: ResolvedAuth;
	try {
		auth = (await ctx.modelRegistry.getApiKeyAndHeaders(model)) as ResolvedAuth;
	} catch (error) {
		return { ok: false, reason: "auth-failed", modelSpec, errorMessage: toErrorMessage(error) };
	}
	if (!auth.ok) {
		return { ok: false, reason: "auth-failed", modelSpec, errorMessage: auth.error };
	}
	// The credential can route the model to another deployment (Copilot Individual vs
	// Enterprise). A summary beside a native checkpoint (`currentModel`) is written at the
	// resolved endpoint, as the native request is; the plain fallback keeps its behaviour.
	const authBaseUrl = args.currentModel ? normalizeBaseUrl(auth.baseUrl) : undefined;
	if (authBaseUrl) model = { ...model, baseUrl: authBaseUrl };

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
			thinkingLevel,
			undefined, // streamFn
			auth.env,
			undefined, // retry (use pi defaults)
			undefined, // callbacks
			args.sessionId,
		);

		if (event.signal.aborted) {
			return { ok: false, reason: "aborted", modelSpec };
		}
		if (!result.summary || result.summary.trim().length === 0) {
			return { ok: false, reason: "empty-summary", modelSpec };
		}

		return {
			ok: true,
			result,
			model: { provider: model.provider, id: model.id },
			usage: result.usage,
			...(viaCurrentModel ? { viaCurrentModel: true as const } : {}),
		};
	} catch (error) {
		if (event.signal.aborted || isAbortError(error)) {
			return { ok: false, reason: "aborted", modelSpec };
		}
		return { ok: false, reason: "compact-failed", modelSpec, errorMessage: toErrorMessage(error) };
	}
}
