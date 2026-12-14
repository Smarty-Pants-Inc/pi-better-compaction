import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { CompactionEntry, CompactionResult, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { MAX_SINGLE_ITEM_TOKENS } from "./retained-messages";

export const EXTENSION_ID = "pi-better-compaction";
export const DEFAULT_ARTIFACT_ROOT = "~/.pi/agent/artifacts/pi-better-compaction";
export const REDACTED_VALUE = "[REDACTED]";
/**
 * APIs the extension knows how to build a `/responses/compact` URL for.
 * `responsesCompactApis` in config.json may only narrow this set.
 */
export const RESPONSES_COMPACT_CAPABLE_APIS = ["openai-responses", "openai-codex-responses"] as const;
export const NATIVE_COMPACTION_STRATEGY = "openai-native-compact-v1";
export const NATIVE_COMPACTION_STRATEGY_V2 = "openai-native-compact-v2";
/** Anthropic on-demand compaction; compactedWindow holds the one signed compaction block. */
export const ANTHROPIC_COMPACTION_STRATEGY = "anthropic-native-compact-v1";
/** Used as CompactionEntry.summary only when no summary text could be extracted from the compact response. */
export const NATIVE_COMPACTION_FALLBACK_SUMMARY = "[OpenAI native compaction checkpoint]";

export const THINKING_LEVELS: readonly ThinkingLevel[] = [
	"off",
	"minimal",
	"low",
	"medium",
	"high",
	"xhigh",
	"max",
];

export type CompactionVersion = "v1" | "v2";
export const COMPACTION_VERSIONS: readonly CompactionVersion[] = ["v1", "v2"];

export type DebugArtifactKind =
	| "provider-request"
	| "compact-response"
	| "compaction-event"
	| "lifecycle";

export type ExtensionConfig = {
	enabled: boolean;
	/**
	 * Allow restarting Responses compaction even when the latest non-native
	 * compaction has no readable summary. Plain summaries need no opt-in.
	 */
	allowCompactionContinuityBreak: boolean;
	/**
	 * "provider/model-id" used for native-method fallback compaction (non-Responses APIs,
	 * or when the compact endpoint fails). Unset = current model via pi's default path.
	 */
	compactionModel?: string;
	/** Thinking level passed to pi's native compact() when the fallback model runs. */
	compactionThinkingLevel: ThinkingLevel;
	/** Subset of RESPONSES_COMPACT_CAPABLE_APIS that should use the compact endpoint. */
	responsesCompactApis: string[];
	/**
	 * Which compaction protocol to use for Responses-family APIs.
	 * - "v2" (default): streaming CompactionTrigger via /responses endpoint.
	 * - "v1": POST /responses/compact endpoint.
	 * V2 failures automatically fall back to V1.
	 */
	compactionVersion: CompactionVersion;
	/**
	 * Streaming compaction protocol only: a user/developer/system message estimated above this many tokens is not kept
	 * beside the compaction blob. Default 32768, so a host's long first prompt envelope is kept.
	 */
	retainedMessageMaxItemTokens: number;
	notifyOnLoad: boolean;
	debug: boolean;
	logProviderPayloads: boolean;
	logCompactResponses: boolean;
	redactSensitiveData: boolean;
	artifactRoot: string;
};

export type LoadedExtensionConfig = {
	config: ExtensionConfig;
	/** Path of the config file that was applied, if it existed and parsed. */
	source?: string;
	warnings: string[];
};

export type ArtifactPaths = {
	rootDir: string;
	sessionDir: string;
	providerRequestsDir: string;
	compactResponsesDir: string;
	compactionDir: string;
	lifecycleDir: string;
};

export type ArtifactSessionInfo = {
	cwd: string;
	sessionId?: string;
	sessionFile?: string;
	sessionDir?: string;
};

export type ArtifactContext = ArtifactSessionInfo | Pick<ExtensionContext, "cwd" | "sessionManager">;

export type DebugArtifactEnvelope = {
	extension: string;
	kind: DebugArtifactKind;
	timestamp: string;
	cwd: string;
	sessionId?: string;
	sessionFile?: string;
	sessionDir?: string;
	redaction: {
		enabled: boolean;
	};
	data: unknown;
};

export type RedactOptions = {
	placeholder?: string;
};

export type NativeCompactionStrategy = typeof NATIVE_COMPACTION_STRATEGY;
export type NativeCompactionStrategyV2 = typeof NATIVE_COMPACTION_STRATEGY_V2;
export type AnthropicCompactionStrategy = typeof ANTHROPIC_COMPACTION_STRATEGY;
export type CompactionStrategy = NativeCompactionStrategy | NativeCompactionStrategyV2 | AnthropicCompactionStrategy;
const COMPACTION_STRATEGIES: readonly unknown[] = [
	NATIVE_COMPACTION_STRATEGY,
	NATIVE_COMPACTION_STRATEGY_V2,
	ANTHROPIC_COMPACTION_STRATEGY,
];

export type NativeCompactionRequestMeta = {
	tokensBefore?: number;
	previousSummaryPresent?: boolean;
};

export type NativeCompactionIdentity = {
	provider: string;
	api: string;
	model: string;
	baseUrl: string;
};

export type NativeCompactionDetails = NativeCompactionIdentity & {
	/** Inline checkpoint committed at turn_end: the responding assistant and tools are live history. */
	keepResponse?: boolean;
	/** Only native spills: source tool identity and position of its reference in compactedWindow. */
	spills?: { toolCallId: string; timestamp: number; index: number }[];
	/**
	 * Responses V2 only: whether Pi's own text summary of the compacted range opens compactedWindow (the
	 * provider's item need not carry every fact). Content-free: its size, its position, or why there is none.
	 */
	textSummary?: boolean;
	textSummaryChars?: number;
	textSummaryIndex?: number;
	textSummaryReason?: string;
	/**
	 * Responses V2 only: the positions in compactedWindow of the messages the person wrote, known from their source
	 * when the window was built. Pi shows extension messages, bash output and branch summaries as user items too;
	 * the next checkpoint protects the newest of these positions, not the newest user item. Absent on older entries.
	 */
	personIndexes?: number[];
	/** Responses V2 only: the positions in compactedWindow of Fabric's inbound instructions, known from their source. */
	instructionIndexes?: number[];
	/**
	 * Responses V2 only: for each compactedWindow item, the session entry it was serialized from (null: the
	 * summary, the opaque item, or unknown), so a later context_edit can be applied to the window on replay.
	 */
	entryIds?: (string | null)[];
	strategy: CompactionStrategy;
	compactedWindow: unknown[];
	compactResponseId?: string;
	createdAt: string;
	requestMeta?: NativeCompactionRequestMeta;
};

export type NativeCompactionEntry = CompactionEntry<NativeCompactionDetails> & { details: NativeCompactionDetails };

export type CreateNativeCompactionDetailsInput = NativeCompactionIdentity & {
	compactedWindow: unknown[];
	compactResponseId?: string;
	createdAt?: string;
	requestMeta?: NativeCompactionRequestMeta;
};

export type CreateNativeCompactionResultInput = {
	firstKeptEntryId: string;
	tokensBefore: number;
	details: NativeCompactionDetails;
	/**
	 * Summary text extracted from the compact response. Stored as the entry summary so
	 * pi's default replay still has real context after switching to an unsupported model.
	 */
	summary?: string;
};

function isRecord(value: unknown): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value);
}

function isNonEmptyString(value: unknown): value is string {
	return typeof value === "string" && value.trim().length > 0;
}

function isFiniteNonNegativeNumber(value: unknown): value is number {
	return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function normalizeString(value: string): string {
	return value.trim();
}

function isStructuredValue(value: unknown): boolean {
	if (
		value === null ||
		typeof value === "string" ||
		typeof value === "number" ||
		typeof value === "boolean"
	) {
		return true;
	}

	if (Array.isArray(value)) {
		return value.every(isStructuredValue);
	}

	if (isRecord(value)) {
		return Object.values(value).every(isStructuredValue);
	}

	return false;
}

function cloneStructuredValue(value: unknown): unknown {
	if (
		value === null ||
		typeof value === "string" ||
		typeof value === "number" ||
		typeof value === "boolean"
	) {
		return value;
	}

	if (Array.isArray(value)) {
		return value.map(cloneStructuredValue);
	}

	if (isRecord(value)) {
		const clone: Record<string, unknown> = {};
		for (const [key, nested] of Object.entries(value)) {
			clone[key] = cloneStructuredValue(nested);
		}
		return clone;
	}

	throw new Error(`Unsupported structured value: ${typeof value}`);
}

function isCompactedWindowItem(value: unknown): value is Record<string, unknown> {
	return isRecord(value) && Object.values(value).every(isStructuredValue);
}

export function isNativeCompactionRequestMeta(value: unknown): value is NativeCompactionRequestMeta {
	if (!isRecord(value)) {
		return false;
	}

	const { tokensBefore, previousSummaryPresent } = value;
	if (tokensBefore !== undefined && !isFiniteNonNegativeNumber(tokensBefore)) {
		return false;
	}

	if (previousSummaryPresent !== undefined && typeof previousSummaryPresent !== "boolean") {
		return false;
	}

	return true;
}

export function isNativeCompactionIdentity(value: unknown): value is NativeCompactionIdentity {
	if (!isRecord(value)) {
		return false;
	}

	return (
		isNonEmptyString(value.provider) &&
		isNonEmptyString(value.api) &&
		isNonEmptyString(value.model) &&
		isNonEmptyString(value.baseUrl)
	);
}

/** Absent, or positions inside the window. */
function isWindowPositions(value: unknown, window: unknown): boolean {
	return value === undefined || (Array.isArray(value) && Array.isArray(window) && value.every((index) =>
		Number.isSafeInteger(index) && index >= 0 && index < window.length));
}

export function isNativeCompactionDetails(value: unknown): value is NativeCompactionDetails {
	if (!isRecord(value)) {
		return false;
	}

	return (
		COMPACTION_STRATEGIES.includes(value.strategy) &&
		isNativeCompactionIdentity(value as unknown) &&
		(value.keepResponse === undefined || typeof value.keepResponse === "boolean") &&
		(value.spills === undefined || (Array.isArray(value.spills) && value.spills.every(spill =>
			isRecord(spill) && isNonEmptyString(spill.toolCallId) && isFiniteNonNegativeNumber(spill.timestamp) &&
			Number.isSafeInteger(spill.index)))) &&
		Array.isArray(value.compactedWindow) &&
		(value.textSummary === undefined || typeof value.textSummary === "boolean") &&
		(value.textSummaryIndex === undefined || (Number.isSafeInteger(value.textSummaryIndex) &&
			(value.textSummaryIndex as number) >= 0 && (value.textSummaryIndex as number) < value.compactedWindow.length)) &&
		isWindowPositions(value.personIndexes, value.compactedWindow) &&
		isWindowPositions(value.instructionIndexes, value.compactedWindow) &&
		(value.entryIds === undefined || (Array.isArray(value.entryIds) && value.entryIds.length === value.compactedWindow.length &&
			value.entryIds.every((id) => id === null || isNonEmptyString(id)))) &&
		value.compactedWindow.every(isCompactedWindowItem) &&
		isNonEmptyString(value.createdAt) &&
		(value.compactResponseId === undefined || isNonEmptyString(value.compactResponseId)) &&
		(value.requestMeta === undefined || isNativeCompactionRequestMeta(value.requestMeta))
	);
}

export function isNativeCompactionEntry(value: unknown): value is NativeCompactionEntry {
	return isRecord(value) && value.type === "compaction" && isNativeCompactionDetails(value.details);
}

export function createNativeCompactionDetails(
	input: CreateNativeCompactionDetailsInput,
	strategy: CompactionStrategy = NATIVE_COMPACTION_STRATEGY,
): NativeCompactionDetails {
	return {
		strategy,
		provider: normalizeString(input.provider),
		api: normalizeString(input.api),
		model: normalizeString(input.model),
		baseUrl: normalizeString(input.baseUrl),
		compactedWindow: input.compactedWindow.map((item) => cloneStructuredValue(item)),
		compactResponseId: isNonEmptyString(input.compactResponseId) ? normalizeString(input.compactResponseId) : undefined,
		createdAt: isNonEmptyString(input.createdAt) ? normalizeString(input.createdAt) : new Date().toISOString(),
		requestMeta: input.requestMeta
			? {
				...(input.requestMeta.tokensBefore !== undefined ? { tokensBefore: input.requestMeta.tokensBefore } : {}),
				...(input.requestMeta.previousSummaryPresent !== undefined
					? { previousSummaryPresent: input.requestMeta.previousSummaryPresent }
					: {}),
			}
			: undefined,
	};
}

export function createNativeCompactionResult(
	input: CreateNativeCompactionResultInput,
): CompactionResult<NativeCompactionDetails> {
	const summary = input.summary?.trim();
	return {
		summary: summary && summary.length > 0 ? summary : NATIVE_COMPACTION_FALLBACK_SUMMARY,
		firstKeptEntryId: input.firstKeptEntryId,
		tokensBefore: input.tokensBefore,
		details: input.details,
	};
}

export const DEFAULT_EXTENSION_CONFIG: ExtensionConfig = {
	enabled: true,
	allowCompactionContinuityBreak: false,
	compactionModel: undefined,
	compactionThinkingLevel: "off",
	responsesCompactApis: [...RESPONSES_COMPACT_CAPABLE_APIS],
	compactionVersion: "v2",
	retainedMessageMaxItemTokens: MAX_SINGLE_ITEM_TOKENS,
	notifyOnLoad: false,
	debug: false,
	logProviderPayloads: false,
	logCompactResponses: false,
	redactSensitiveData: true,
	artifactRoot: DEFAULT_ARTIFACT_ROOT,
};
