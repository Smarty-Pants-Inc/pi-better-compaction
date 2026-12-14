/**
 * Route identity for managed Anthropic launches.
 *
 * A managed launch reaches the provider through a loopback broker whose port and
 * token change on every launch, and the operating system can hand a later launch
 * for a different upstream the same port. The broker URL therefore says nothing
 * about where a signed compaction block was made. The launcher passes one
 * immutable binding through the registration instead:
 *
 *   { v: 1, provider, api: "anthropic-messages", model, broker, tag }
 *
 * where `tag` is `pbc-route/v1/<64 hex>`, an HMAC over the canonical upstream
 * origin and path, the auth mode and the sorted headers, and never over the
 * broker port, the broker token or the session. Checkpoints made through a bound
 * route store the tag in `details.baseUrl`; it is never used as a transport URL.
 *
 * A launch is managed when the launcher wrote its route mask beside Pi's agent
 * files, when that file cannot be checked, or when any binding (valid or not) was
 * passed. The launcher rewrites the mask for every launch, and it carries the
 * launch's expected binding:
 *
 *   route-mask.json = { forms: [...], binding: { v: 1, provider, api, model, broker, tag } }
 *
 * A managed launch reads and writes signed blocks only when the mask's expected
 * binding is valid, the registered binding equals it field for field, exactly one
 * current registration serves the session, and that binding matches the live model
 * and broker. A registered binding alone proves nothing: a stale generated
 * registration at a recycled broker port names the old route. Every other managed
 * state disables signed reads and writes. Unmanaged launches keep URL matching.
 */

import { createHash, createHmac } from "node:crypto";
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

export const ROUTE_TAG_PREFIX = "pbc-route/";
export const ROUTE_TAG_PATTERN = /^pbc-route\/v1\/[0-9a-f]{64}$/;
/** The launcher writes this file beside Pi's agent files for every managed route, and removes it otherwise. */
export const ROUTE_MASK_FILE = "route-mask.json";
const ROUTE_TAG_DOMAIN = "paperclip-pi-route/v1";
const BINDING_KEYS = ["api", "broker", "model", "provider", "tag", "v"];

export type RouteBinding = Readonly<{
	v: 1;
	provider: string;
	api: "anthropic-messages";
	model: string;
	broker: string;
	tag: string;
}>;

export type ParsedRouteBinding =
	| { kind: "none" }
	| { kind: "invalid" }
	| { kind: "valid"; binding: RouteBinding };

function isRecord(value: unknown): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value);
}

function isExactString(value: unknown): value is string {
	return typeof value === "string" && value.length > 0 && value === value.trim();
}

/** True when the value is a well-formed versioned route tag. */
export function isRouteTag(value: unknown): value is string {
	return typeof value === "string" && ROUTE_TAG_PATTERN.test(value);
}

/** True when the value claims the route-tag namespace, valid or not. */
export function isRouteTagLike(value: unknown): boolean {
	return typeof value === "string" && value.startsWith(ROUTE_TAG_PREFIX);
}

/**
 * The broker's plain base URL exactly as Pi's model carries it after
 * normalization: http(s), no userinfo, query or fragment, no trailing slash.
 */
function isBrokerUrl(value: string): boolean {
	let url: URL;
	try {
		url = new URL(value);
	} catch {
		return false;
	}
	return (url.protocol === "http:" || url.protocol === "https:") && !url.username && !url.password &&
		!url.search && !url.hash && !value.endsWith("/") && !value.includes("?") && !value.includes("#");
}

/**
 * Accept exactly the binding shape. Anything else that was passed is invalid,
 * which still marks the launch as managed and fails closed.
 */
export function parseRouteBinding(value: unknown): ParsedRouteBinding {
	if (value === undefined) return { kind: "none" };
	if (!isRecord(value)) return { kind: "invalid" };
	const keys = Object.keys(value).sort();
	if (keys.length !== BINDING_KEYS.length || keys.some((key, index) => key !== BINDING_KEYS[index])) {
		return { kind: "invalid" };
	}
	const { v, provider, api, model, broker, tag } = value;
	if (v !== 1 || api !== "anthropic-messages" || !isExactString(provider) || !isExactString(model) ||
		!isExactString(broker) || !isBrokerUrl(broker) || !isRouteTag(tag)) {
		return { kind: "invalid" };
	}
	return { kind: "valid", binding: Object.freeze({ v: 1, provider, api, model, broker, tag }) };
}

/**
 * Canonical upstream: http(s) only, no userinfo, query or fragment; protocol,
 * lowercased host, non-default port and the path without trailing slashes.
 */
export function canonicalRouteUrl(baseUrl: string): string {
	const url = new URL(baseUrl);
	if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error("route must be http(s)");
	if (url.username || url.password || url.search || url.hash) throw new Error("route must be a plain base URL");
	// URL already lowercases the host and drops a default port.
	return `${url.protocol}//${url.host.toLowerCase()}${url.pathname.replace(/\/+$/, "")}`;
}

/**
 * Reference computation of the route tag the launcher writes. pbc only compares
 * tags; this keeps the definition next to its consumer and serves the tests.
 */
export function computeRouteTag(input: {
	key: string;
	provider: string;
	protocol: string;
	baseUrl: string;
	auth?: string | null;
	headers?: Record<string, string> | null;
}): string {
	const headers = input.headers
		? Object.keys(input.headers).sort().map((name) => [name, input.headers![name]])
		: null;
	const material = JSON.stringify([
		ROUTE_TAG_DOMAIN, input.provider, input.protocol, canonicalRouteUrl(input.baseUrl), input.auth ?? null, headers,
	]);
	return `${ROUTE_TAG_PREFIX}v1/${createHmac("sha256", input.key).update(material).digest("hex")}`;
}

/** Two bindings name the same launch route: every field is equal. */
export function sameRouteBinding(a: RouteBinding, b: RouteBinding): boolean {
	return a.v === b.v && a.provider === b.provider && a.api === b.api && a.model === b.model &&
		a.broker === b.broker && a.tag === b.tag;
}

/**
 * What the launcher's route mask says about this launch.
 *
 * - `absent`: no mask, so the launcher manages no route (unless a binding was passed).
 * - `present`: a managed route, with the launch's expected binding as parsed
 *   (`none` when the mask carries no binding, `invalid` when it is malformed).
 * - `unreadable`: the mask could not be checked. Treated as managed with no
 *   expected binding, never as unmanaged.
 */
export type RouteMask =
	| { kind: "absent" }
	| { kind: "present"; expected: ParsedRouteBinding }
	| { kind: "unreadable" };

/** Pi's agent directory, resolved as Pi resolves it. */
function agentDir(env: NodeJS.ProcessEnv): string {
	const configured = env.PI_CODING_AGENT_DIR;
	if (!configured) return join(homedir(), ".pi", "agent");
	if (configured === "~") return homedir();
	return configured.startsWith("~/") ? join(homedir(), configured.slice(2)) : configured;
}

/** Read the launcher's per-launch route mask. Only a missing file means unmanaged. */
export function readRouteMask(env: NodeJS.ProcessEnv = process.env): RouteMask {
	let text: string;
	try {
		text = readFileSync(join(agentDir(env), ROUTE_MASK_FILE), "utf8");
	} catch (error) {
		return (error as NodeJS.ErrnoException | undefined)?.code === "ENOENT" ? { kind: "absent" } : { kind: "unreadable" };
	}
	let mask: unknown;
	try {
		mask = JSON.parse(text);
	} catch {
		return { kind: "present", expected: { kind: "invalid" } };
	}
	if (!isRecord(mask)) return { kind: "present", expected: { kind: "invalid" } };
	return { kind: "present", expected: parseRouteBinding(mask.binding) };
}

/**
 * A base URL as an identity that holds no credential: the userinfo
 * (`user:password@`, up to the last `@` of the authority), the query and the
 * fragment are removed. When anything was removed, a hash of it is appended
 * (`#pbc-cred-<16 hex>`), so two URLs that differ only there stay two identities.
 * A URL without any of these parts is returned exactly as it was.
 */
export function credentialFreeUrl(value: string): string {
	const match = /^([a-z][a-z0-9+.-]*:\/\/)([^/?#]*)([^?#]*)([?#].*)?$/is.exec(value);
	if (!match) return value;
	const [, scheme, authority, path, tail = ""] = match as unknown as [string, string, string, string, string | undefined];
	const at = authority.lastIndexOf("@");
	const userinfo = at >= 0 ? authority.slice(0, at + 1) : "";
	if (!userinfo && !tail) return value;
	const host = authority.slice(at + 1);
	const removed = createHash("sha256").update(JSON.stringify([scheme + host + path, userinfo, tail])).digest("hex").slice(0, 16);
	return `${scheme}${host}${path}#pbc-cred-${removed}`;
}

/** First eight hex digits of SHA-256, for content-free correlation. */
export function sha8(value: string): string {
	return createHash("sha256").update(value).digest("hex").slice(0, 8);
}

// ── Registrations ────────────────────────────────────────────────────────

/**
 * One registration of this extension in this process. Module instances can be
 * duplicated (two entry points, two loaders), so the registry lives on
 * globalThis. A registration serves the session it last saw start and leaves the
 * registry at session shutdown (reload, switch, quit).
 */
export type RouteRegistration = {
	binding: ParsedRouteBinding;
	sessionId?: string;
};

const REGISTRY_KEY = Symbol.for("pi-better-compaction.route-registrations/v1");

function registry(): Set<RouteRegistration> {
	const holder = globalThis as unknown as Record<symbol, Set<RouteRegistration> | undefined>;
	return (holder[REGISTRY_KEY] ??= new Set());
}

export function addRouteRegistration(binding: unknown): RouteRegistration {
	const registration: RouteRegistration = { binding: parseRouteBinding(binding) };
	registry().add(registration);
	return registration;
}

export function bindRegistrationSession(registration: RouteRegistration, sessionId: string): void {
	registration.sessionId = sessionId;
	registry().add(registration);
}

export function removeRouteRegistration(registration: RouteRegistration): void {
	registry().delete(registration);
}

/** Registrations currently serving a session. */
export function countSessionRegistrations(sessionId: string): number {
	let count = 0;
	for (const registration of registry()) if (registration.sessionId === sessionId) count++;
	return count;
}

/** Tests only: forget every registration in this process. */
export function resetRouteRegistrations(): void {
	registry().clear();
}
