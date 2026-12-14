import { describe, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { zstdDecompressSync } from "node:zlib";
import { estimateInput } from "../src/fitting-prefix";
import { NATIVE_COMPACTION_STRATEGY_V2 } from "../src/types";

/*
 * End to end: a real Pi in RPC mode loads this package and compacts a branch that has no native
 * checkpoint. Pi's own result handling (agent-session's compaction path) decides what is appended:
 * a returned compaction, a cancel, or, for anything else, Pi's default summary. The only stand-in
 * is the model endpoint, a local server that answers like a Responses server over HTTP and, for
 * the Codex route, over WebSocket, and records every request.
 */
const packageDir = path.resolve(import.meta.dir, "..");
const piCli = path.join(packageDir, "node_modules", "@earendil-works", "pi-coding-agent", "dist", "cli.js");
// A masking extension, as installed beside this package; this line sends only its clones.
const guardExtension = path.join(import.meta.dir, "fixtures", "mask-guard-extension.ts");

type Kind = "turn" | "summary" | "native";
type Recorded = { kind: Kind; transport: "http" | "websocket"; url: string; body: Record<string, unknown> };
type Item = Record<string, unknown>;
type Script = {
	/**
	 * Pi's summary request: summary text or the provider's refusal content. `after` ends the body
	 * otherwise than cleanly once every event, `response.completed` included, is sent: "reset" closes
	 * the connection before the body's end, "open" keeps the body open until the client goes away.
	 */
	summary?: { text: string } | { refusal: string; after?: "reset" | "open" };
	/** The native compaction request: a compaction item, or an HTTP 400. */
	native?: "ok" | "fail";
	/** Reported input usage: about four characters per token, or a small fixed count. */
	usage?: "measured" | "fixed";
	/** Output items for a turn request; a text reply when undefined. */
	turn?: (body: Record<string, unknown>, index: number) => Item[] | undefined;
};

// Usage as a provider reports it: about four characters per input token.
const usageFor = (body: Record<string, unknown>, fixed = false) => {
	const input = fixed ? 100 : Math.ceil(JSON.stringify(body.input ?? []).length / 4);
	return { input_tokens: input, output_tokens: 10, total_tokens: input + 10, input_tokens_details: { cached_tokens: 0 } };
};

function responseEvents(id: string, items: Item[], usage: Item): Item[] {
	const events: Item[] = [{ type: "response.created", response: { id, status: "in_progress", output: [] } }];
	items.forEach((item, index) => {
		if (item.type === "message") {
			events.push({ type: "response.output_item.added", output_index: index, item: { ...item, status: "in_progress", content: [] } });
			for (const part of item.content as Item[]) {
				events.push(part.type === "refusal"
					? { type: "response.refusal.delta", output_index: index, item_id: item.id, content_index: 0, delta: part.refusal }
					: { type: "response.output_text.delta", output_index: index, item_id: item.id, content_index: 0, delta: part.text });
			}
		} else if (item.type === "function_call") {
			events.push({ type: "response.output_item.added", output_index: index, item: { ...item, arguments: "" } });
			events.push({ type: "response.function_call_arguments.done", output_index: index, item_id: item.id, arguments: item.arguments });
		}
		events.push({ type: "response.output_item.done", output_index: index, item });
	});
	events.push({ type: "response.completed", response: { id, status: "completed", created_at: 1, output: items, usage } });
	return events;
}

const message = (id: string, part: Item): Item => ({ type: "message", id, role: "assistant", status: "completed", content: [part] });
const text = (value: string): Item => ({ type: "output_text", text: value, annotations: [] });

async function startServer(script: Script) {
	const recorded: Recorded[] = [];
	let n = 0;
	let turns = 0;
	const classify = (body: Record<string, unknown>): Kind =>
		(body.input as Item[] | undefined)?.some(item => item?.type === "compaction_trigger") ? "native"
			// Pi's history summary wraps the conversation in tags; its turn-prefix summary uses a heading.
			: /<conversation>|# Conversation\\n/.test(JSON.stringify(body)) ? "summary"
			: "turn";
	const answer = (kind: Kind, body: Record<string, unknown>): { error: string } | { events: Item[] } => {
		const id = `resp_${++n}`;
		if (kind === "native") {
			if (script.native === "fail") return { error: "native compaction is unavailable" };
			return { events: responseEvents(id, [{ type: "compaction", id: `cmp_${n}`, encrypted_content: `opaque-${n}` }], usageFor(body, script.usage === "fixed")) };
		}
		if (kind === "summary") {
			const reply = script.summary ?? { text: "## Goal\nPi's summary." };
			return { events: responseEvents(id, [message(`msg_${n}`, "refusal" in reply
				? { type: "refusal", refusal: reply.refusal }
				: text(reply.text))], usageFor(body, script.usage === "fixed")) };
		}
		return { events: responseEvents(id, script.turn?.(body, turns++) ?? [message(`msg_${n}`, text("Noted."))], usageFor(body, script.usage === "fixed")) };
	};
	const after = script.summary && "after" in script.summary ? script.summary.after : undefined;
	if (after) return startRawServer(recorded, classify, answer, after);
	const server = Bun.serve({
		port: 0,
		hostname: "127.0.0.1",
		async fetch(request, srv) {
			const url = new URL(request.url).pathname;
			if (request.headers.get("upgrade")?.toLowerCase() === "websocket") {
				return srv.upgrade(request, { data: { url } }) ? undefined : new Response("upgrade failed", { status: 400 });
			}
			let raw = new Uint8Array(await request.arrayBuffer());
			if (request.headers.get("content-encoding") === "zstd") raw = new Uint8Array(zstdDecompressSync(raw));
			const body = JSON.parse(new TextDecoder().decode(raw)) as Record<string, unknown>;
			const kind = classify(body);
			recorded.push({ kind, transport: "http", url, body });
			const out = answer(kind, body);
			if ("error" in out) return Response.json({ error: { message: out.error } }, { status: 400 });
			return new Response(sse(out.events), { headers: { "content-type": "text/event-stream" } });
		},
		websocket: {
			message(ws, data) {
				const body = JSON.parse(String(data)) as Record<string, unknown>;
				const kind = classify(body);
				recorded.push({ kind, transport: "websocket", url: (ws.data as { url: string }).url, body });
				const out = answer(kind, body);
				if ("error" in out) ws.send(JSON.stringify({ type: "error", code: "unavailable", message: out.error }));
				else for (const event of out.events) ws.send(JSON.stringify(event));
			},
		},
	});
	return { recorded, port: server.port, stop: () => server.stop(true) };
}

const sse = (events: Item[]) => events.map(event => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join("");

/**
 * A bare HTTP/1.1 server, for the summary replies Bun.serve cannot send: every event, then a body
 * that does not end cleanly. One request per connection; a WebSocket upgrade is refused, so a Codex
 * client falls back to HTTP.
 */
async function startRawServer(recorded: Recorded[], classify: (body: Record<string, unknown>) => Kind,
	answer: (kind: Kind, body: Record<string, unknown>) => { error: string } | { events: Item[] }, after: "reset" | "open") {
	const sockets = new Set<net.Socket>();
	const server = net.createServer(socket => {
		sockets.add(socket);
		socket.on("close", () => sockets.delete(socket));
		socket.on("error", () => {});
		let buffer = Buffer.alloc(0);
		const onData = (chunk: Buffer) => {
			buffer = Buffer.concat([buffer, chunk]);
			const head = buffer.indexOf("\r\n\r\n");
			if (head < 0) return;
			const lines = buffer.subarray(0, head).toString("latin1").split("\r\n");
			const headers = Object.fromEntries(lines.slice(1).map(line => [line.slice(0, line.indexOf(":")).trim().toLowerCase(), line.slice(line.indexOf(":") + 1).trim()]));
			const length = Number(headers["content-length"] ?? 0);
			if (buffer.length < head + 4 + length) return;
			socket.off("data", onData);
			if (headers.upgrade) return void socket.end("HTTP/1.1 400 Bad Request\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
			let raw: Uint8Array = buffer.subarray(head + 4, head + 4 + length);
			if (headers["content-encoding"] === "zstd") raw = zstdDecompressSync(raw);
			const body = JSON.parse(Buffer.from(raw).toString("utf8")) as Record<string, unknown>;
			const kind = classify(body);
			recorded.push({ kind, transport: "http", url: lines[0]!.split(" ")[1]!, body });
			const out = answer(kind, body);
			if ("error" in out) {
				const json = JSON.stringify({ error: { message: out.error } });
				return void socket.end(`HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\ncontent-length: ${Buffer.byteLength(json)}\r\nconnection: close\r\n\r\n${json}`);
			}
			const events = Buffer.from(sse(out.events));
			socket.write("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n");
			// The events follow the headers in a later turn of the event loop, so the client reads them as they come.
			setImmediate(() => {
				socket.write(`${events.length.toString(16)}\r\n`);
				socket.write(events);
				socket.write("\r\n");
				if (kind !== "summary") socket.end("0\r\n\r\n");
				// No terminating chunk: the body errors before its end.
				else if (after === "reset") socket.end();
			});
		};
		socket.on("data", onData);
	});
	await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
	return { recorded, port: (server.address() as net.AddressInfo).port, stop: () => {
		for (const socket of sockets) socket.destroy();
		server.close();
	} };
}

type RpcMessage = Record<string, unknown> & { type?: string; id?: string };

// A Codex access token carries the ChatGPT account id; this one is a placeholder for the local server.
const codexToken = () => {
	const part = (value: object) => Buffer.from(JSON.stringify(value)).toString("base64url");
	return `${part({ alg: "none" })}.${part({ "https://api.openai.com/auth": { chatgpt_account_id: "acct_local" } })}.sig`;
};

type Route = "recorder" | "openai" | "codex";
type Setup = {
	route: Route;
	script: Script;
	contextWindow: number;
	compaction: Record<string, unknown>;
	config?: Record<string, unknown>;
	files?: Record<string, string>;
	/** Load the masking extension (default true). */
	guard?: boolean;
	/** Another extension loaded beside this package, and its environment. */
	extension?: { path: string; env: Record<string, string> };
};

/** A real Pi session against the local server; the caller drives it and then reads what was recorded. */
async function startPi(setup: Setup) {
	const server = await startServer(setup.script);
	const home = mkdtempSync(path.join(os.tmpdir(), "pbc-gate-e2e-"));
	const agentDir = path.join(home, ".pi", "agent");
	const work = path.join(home, "work");
	mkdirSync(path.join(agentDir, "extensions", "pi-better-compaction"), { recursive: true });
	mkdirSync(work, { recursive: true });
	for (const [name, content] of Object.entries(setup.files ?? {})) writeFileSync(path.join(work, name), content);
	const model = { id: "gate-model", name: "gate-model", reasoning: false, input: ["text"], contextWindow: setup.contextWindow,
		maxTokens: 8192, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } };
	const base = `http://127.0.0.1:${server.port}`;
	// A second model on the same route, for a configured compactionModel.
	const models = [model, { ...model, id: "gate-summary", name: "gate-summary" }];
	const provider = setup.route === "codex"
		? { baseUrl: base, api: "openai-codex-responses", apiKey: codexToken(), models }
		: { baseUrl: `${base}/v1`, api: "openai-responses", apiKey: "test-key", models };
	writeFileSync(path.join(agentDir, "models.json"), JSON.stringify({ providers: { [setup.route]: provider } }));
	const settingsPath = path.join(agentDir, "settings.json");
	const writeSettings = (compaction: Record<string, unknown>) =>
		writeFileSync(settingsPath, JSON.stringify({ compaction: { enabled: false, ...compaction } }));
	writeSettings(setup.compaction);
	writeFileSync(path.join(agentDir, "extensions", "pi-better-compaction", "config.json"),
		JSON.stringify({ responsesNativeNewChains: false, ...setup.config }));

	// Pi reads keys from models.json; keep host credentials out of the child.
	const env: Record<string, string | undefined> = { HOME: home, PATH: process.env.PATH, PI_OFFLINE: "1", ...setup.extension?.env };
	const args = [piCli, "--mode", "rpc", "--offline", "--no-extensions", "--no-skills", "--no-prompt-templates",
		...(setup.guard === false ? [] : ["-e", guardExtension]), ...(setup.extension ? ["-e", setup.extension.path] : []),
		"-e", packageDir, "--provider", setup.route, "--model", model.id];
	const child = spawn("node", args, { env, cwd: work, stdio: ["pipe", "pipe", "pipe"] });
	let stderr = "";
	child.stderr.on("data", chunk => (stderr += String(chunk)));
	const messages: RpcMessage[] = [];
	const waiters: Array<{ match: (m: RpcMessage) => boolean; resolve: (m: RpcMessage) => void }> = [];
	createInterface({ input: child.stdout }).on("line", line => {
		let parsed: RpcMessage;
		try {
			parsed = JSON.parse(line) as RpcMessage;
		} catch {
			return;
		}
		messages.push(parsed);
		for (const waiter of [...waiters]) {
			if (!waiter.match(parsed)) continue;
			waiters.splice(waiters.indexOf(waiter), 1);
			waiter.resolve(parsed);
		}
	});
	const exited = new Promise<number | null>(resolve => child.on("exit", resolve));
	const waitFor = (match: (m: RpcMessage) => boolean, what: string) => Promise.race([
		new Promise<RpcMessage>(resolve => waiters.push({ match, resolve })),
		exited.then((code): never => {
			throw new Error(`pi exited (${code}) while waiting for ${what}: ${stderr}`);
		}),
	]);
	let ids = 0;
	const send = (command: Record<string, unknown>) => {
		const id = `c${++ids}`;
		const reply = waitFor(m => m.type === "response" && m.id === id, String(command.type));
		child.stdin.write(`${JSON.stringify({ ...command, id })}\n`);
		return reply;
	};
	return {
		recorded: server.recorded,
		messages,
		writeSettings,
		modelKey: `${setup.route}/${model.id}`,
		async prompt(value: string) {
			const settled = waitFor(m => m.type === "agent_settled", "agent_settled");
			expect((await send({ type: "prompt", message: value })).success).toBe(true);
			await settled;
		},
		compact: () => send({ type: "compact" }) as Promise<RpcMessage & { success: boolean; error?: string; data?: { summary: string; details?: { strategy?: string; compactedWindow?: unknown[]; readFiles?: string[]; modifiedFiles?: string[] } } }>,
		notices: () => messages.filter(m => m.type === "extension_ui_request" && m.method === "notify").map(m => String(m.message)),
		async close() {
			child.stdin.end();
			child.kill("SIGTERM");
			await exited;
			server.stop();
			rmSync(home, { recursive: true, force: true });
		},
	};
}

const kinds = (recorded: Recorded[], kind: Kind) => recorded.filter(r => r.kind === kind);
type Compacted = Awaited<ReturnType<Awaited<ReturnType<typeof startPi>>["compact"]>>;
/** What compaction sent (request kinds after the turns, over which transport) and what Pi did with it. */
const story = (recorded: Recorded[], result: Compacted) => ({
	requests: recorded.filter(r => r.kind !== "turn").map(r => `${r.kind}/${r.transport}`),
	success: result.success,
	cancelled: !result.success && String(result.error).includes("cancelled"),
	strategy: result.data?.details?.strategy,
	summary: result.data?.details?.strategy ? undefined : result.data?.summary,
});
const prose = (chars: number) => "The review covered the plan, the risks and the open questions in plain words. ".repeat(Math.ceil(chars / 79)).slice(0, chars);

// Pi's summary request would leave its summary too little output: window 32,000, reserve 16,384, ~60,000 characters to summarize.
const S1 = { contextWindow: 32_000, compaction: { keepRecentTokens: 1, reserveTokens: 16_384 } };
async function unsafeOutputRoom(pi: Awaited<ReturnType<typeof startPi>>) {
	await pi.prompt(`Background for the task: ${prose(60_000)}`);
	await pi.prompt("What is the next step?");
}

// With keepRecentTokens 1, Pi keeps the last reply: its summary is a split turn, so a history request and a
// turn-prefix request ("summary/http" twice).

// A kept `read` result. Pi keeps the turn that read it (keepRecentTokens) and summarizes the turn before.
const BIG_FILE = Array.from({ length: 400 }, (_, i) => `line ${String(i).padStart(4, "0")} ${"x".repeat(89)}`).join("\n");
const KEPT = { contextWindow: 200_000, compaction: { keepRecentTokens: 11_000, reserveTokens: 190_000 } };
const readFile = (file: string) => (_body: Record<string, unknown>, index: number): Item[] | undefined => index === 1
	? [{ type: "function_call", id: "fc_read", call_id: "call_read", name: "read", arguments: JSON.stringify({ path: file }), status: "completed" }]
	: undefined;
const readBigFile = readFile("big.txt");
async function keptReadResult(pi: Awaited<ReturnType<typeof startPi>>, file = "big.txt") {
	await pi.prompt("Remember the release marker AMBER-7.");
	await pi.prompt(`Read ${file}. Context for the read: ${prose(8_000)}`);
}

describe("the gate's native decision, end to end with a real Pi", () => {
	// (A) After a preflight rejection, a failed native attempt must not hand Pi the summary the gate ruled out.
	for (const route of ["recorder", "openai"] as const) {
		test(`${route}: unsafe output room and a failed native attempt cancel the compaction`, async () => {
			const pi = await startPi({ route, script: { native: "fail" }, ...S1 });
			try {
				await unsafeOutputRoom(pi);
				const result = await pi.compact();
				expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
			} finally {
				await pi.close();
			}
		}, 60_000);

		test(`${route}: an oversized kept result and a failed native attempt cancel the compaction`, async () => {
			// With a small reported usage, native compaction sends the whole input in one request, so its
			// failure is an ordinary native failure rather than the split path's input boundary.
			const pi = await startPi({ route, script: { native: "fail", turn: readBigFile, usage: "fixed" }, files: { "big.txt": BIG_FILE }, ...KEPT });
			try {
				await keptReadResult(pi);
				pi.writeSettings({ ...KEPT.compaction, modelOverrides: { [pi.modelKey]: { inputLimit: 10_000 } } });
				const result = await pi.compact();
				expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
			} finally {
				await pi.close();
			}
		}, 60_000);
	}

	test("unsafe output room and a failed native attempt cancel the compaction; a configured compactionModel does not stand in", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "fail" }, ...S1, config: { compactionModel: "recorder/gate-summary" } });
		try {
			await unsafeOutputRoom(pi);
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
		} finally {
			await pi.close();
		}
	}, 60_000);

	test("a refused summary and a failed native attempt cancel the compaction", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "fail", summary: { refusal: "I can't help with that." } },
			contextWindow: 200_000, compaction: { keepRecentTokens: 1 } });
		try {
			await pi.prompt("Remember the release marker AMBER-7.");
			await pi.prompt("What is the next step?");
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["summary/http", "summary/http", "native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (B) Codex tries WebSocket first; the summary must travel where its refusal can be seen.
	test("codex: a refused summary is seen and the branch compacts natively", async () => {
		const pi = await startPi({ route: "codex", script: { native: "ok", summary: { refusal: "I can't help with that." } },
			contextWindow: 200_000, compaction: { keepRecentTokens: 1 } });
		try {
			await pi.prompt("Remember the release marker AMBER-7.");
			await pi.prompt("What is the next step?");
			expect(pi.recorded.some(r => r.kind === "turn" && r.transport === "websocket")).toBe(true);
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["summary/http", "summary/http", "native/http"], success: true, cancelled: false, strategy: NATIVE_COMPACTION_STRATEGY_V2, summary: undefined });
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (D) Without a masking hook's answer the extension sends nothing; on a safe branch Pi compacts on its own.
	test("no masking hook: the extension sends no summary request and Pi compacts on its own", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "ok" }, contextWindow: 200_000, compaction: { keepRecentTokens: 1 }, guard: false });
		try {
			await pi.prompt("Remember the release marker AMBER-7.");
			await pi.prompt("What is the next step?");
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["summary/http", "summary/http"], success: true, cancelled: false, strategy: undefined,
				summary: expect.stringContaining("Pi's summary.") });
			expect(pi.notices().filter(n => n.includes("no masking hook answered"))).toHaveLength(1);
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (C) The spill check sizes a kept result with the native request's frame, cached tool schemas included.
	test("a kept result that crosses the limit only with the cached tools compacts natively and spills", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "ok", turn: readBigFile }, files: { "big.txt": BIG_FILE }, ...KEPT });
		try {
			await keptReadResult(pi);
			// Size the limit from Pi's own last request: the read result fits beside the bare frame, not beside the tools.
			const last = kinds(pi.recorded, "turn").at(-1)!.body;
			const input = last.input as Item[];
			const output = input.find(item => item.type === "function_call_output")!;
			const system = input.find(item => item.role === "developer" || item.role === "system");
			const instructions = typeof last.instructions === "string" ? last.instructions : String(system?.content ?? "");
			const bare = { model: last.model, input: [{ type: "compaction_trigger" }], instructions, stream: true, store: false };
			const extras = Object.fromEntries(["tools", "parallel_tool_calls", "reasoning", "service_tier", "prompt_cache_key", "text"]
				.filter(key => last[key] !== undefined).map(key => [key, last[key]]));
			const item = estimateInput(output);
			const without = estimateInput(bare);
			const withTools = estimateInput({ ...bare, ...extras });
			expect(withTools - without).toBeGreaterThan(400);
			const limit = item + without + Math.floor((withTools - without) / 2);
			pi.writeSettings({ ...KEPT.compaction, modelOverrides: { [pi.modelKey]: { inputLimit: limit } } });

			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: true, cancelled: false, strategy: NATIVE_COMPACTION_STRATEGY_V2, summary: undefined });
			// The raw result is gone from the window that replaces the conversation; the spill file holds it.
			const window = JSON.stringify(result.data?.details?.compactedWindow);
			expect(window).toContain("Full output saved to");
			expect(window).not.toContain("line 0399");
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (1) The refusal check reads the summary's events as Pi reads them, so a body that fails or stays
	// open after its terminal event can neither hide a refusal nor hold up Pi's cancellation.
	for (const after of ["reset", "open"] as const) {
		test(`codex: a refusal whose body ${after === "reset" ? "resets" : "stays open"} after response.completed is seen, and the branch compacts natively`, async () => {
			const pi = await startPi({ route: "codex", script: { native: "ok", summary: { refusal: "I can't help with that.", after } },
				contextWindow: 200_000, compaction: { keepRecentTokens: 1 } });
			try {
				await pi.prompt("Remember the release marker AMBER-7.");
				await pi.prompt("What is the next step?");
				const result = await pi.compact();
				expect(story(pi.recorded, result)).toEqual({ requests: ["summary/http", "summary/http", "native/http"], success: true, cancelled: false, strategy: NATIVE_COMPACTION_STRATEGY_V2, summary: undefined });
			} finally {
				await pi.close();
			}
		}, 60_000);
	}

	// (2) Pi carries a checkpoint's file lists into the next one, except from a checkpoint a hook returned.
	test("an edit before the first of two Pi summaries is still listed by the second", async () => {
		const editNotes = (_body: Record<string, unknown>, index: number): Item[] | undefined => index === 0
			? [{ type: "function_call", id: "fc_edit", call_id: "call_edit", name: "edit", status: "completed",
				arguments: JSON.stringify({ path: "notes.txt", edits: [{ oldText: "draft", newText: "final" }] }) }]
			: undefined;
		const pi = await startPi({ route: "recorder", script: { native: "ok", turn: editNotes }, files: { "notes.txt": "status: draft\n" },
			contextWindow: 200_000, compaction: { keepRecentTokens: 1 } });
		try {
			await pi.prompt("Mark the notes final.");
			await pi.prompt("What is the next step?");
			const first = await pi.compact();
			expect(first.success).toBe(true);
			expect(first.data?.details).toEqual({ readFiles: [], modifiedFiles: ["notes.txt"] });
			await pi.prompt("Anything else to check?");
			await pi.prompt("Then wrap up.");
			const second = await pi.compact();
			expect(story(pi.recorded, second)).toMatchObject({ success: true, strategy: undefined });
			expect(kinds(pi.recorded, "native")).toHaveLength(0);
			expect(second.data?.details).toEqual({ readFiles: [], modifiedFiles: ["notes.txt"] });
			expect(second.data?.summary).toContain("<modified-files>\nnotes.txt\n</modified-files>");
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (3) Pi summarizes a split turn's history and its turn prefix in separate requests; each is sized on its own.
	test("split turn: history and turn prefix each fit, so Pi's summary compacts with native compaction unavailable", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "fail" }, ...S1 });
		try {
			await pi.prompt(`First part of the brief: ${prose(24_000)}`);
			await pi.prompt(`Second part of the brief: ${prose(24_000)}`);
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["summary/http", "summary/http"], success: true, cancelled: false, strategy: undefined,
				summary: expect.stringContaining("**Turn Context (split turn):**") });
			// Each request carries one part only.
			const [history, prefix] = kinds(pi.recorded, "summary").map(r => JSON.stringify(r.body));
			expect(history).toContain("First part of the brief");
			expect(history).not.toContain("Second part of the brief");
			expect(prefix).toContain("Second part of the brief");
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (4) The spill check sizes the kept messages as Pi's projection shows them, context edits applied: the
	// projection the native request is built from. Native compaction fails here, so its use shows as a cancel.
	const contextEditor = path.join(import.meta.dir, "fixtures", "context-edit-extension.ts");
	// Pi cuts by the projected sizes too: with the result edited small, a smaller keepRecentTokens keeps the read turn.
	const EDITED = { contextWindow: 200_000, compaction: { keepRecentTokens: 1_000, reserveTokens: 190_000 } };
	for (const mode of ["shrink", "omit"] as const) {
		test(`a context edit that ${mode === "shrink" ? "shrinks" : "omits"} a kept oversized result leaves Pi's summary in use`, async () => {
			const pi = await startPi({ route: "recorder", script: { native: "fail", turn: readBigFile, usage: "fixed" }, files: { "big.txt": BIG_FILE },
				...EDITED, extension: { path: contextEditor, env: { PBC_TEST_CONTEXT_EDIT: mode } } });
			try {
				await keptReadResult(pi);
				pi.writeSettings({ ...EDITED.compaction, modelOverrides: { [pi.modelKey]: { inputLimit: 10_000 } } });
				const result = await pi.compact();
				expect(story(pi.recorded, result)).toMatchObject({ success: true, cancelled: false, strategy: undefined, summary: expect.stringContaining("Pi's summary.") });
				expect(kinds(pi.recorded, "native")).toHaveLength(0);
				// The read turn was kept, as edited: the next request shows the edit, not the raw lines.
				await pi.prompt("Go on.");
				const next = JSON.stringify(kinds(pi.recorded, "turn").at(-1)?.body);
				expect(next).toContain("Read big.txt.");
				expect(next).not.toContain("line 0399");
				if (mode === "shrink") expect(next).toContain("its lines are not needed any more");
			} finally {
				await pi.close();
			}
		}, 60_000);
	}

	test("a context edit that leaves a kept result oversized compacts natively (here: cancelled, native failing)", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "fail", turn: readFile("small.txt"), usage: "fixed" }, files: { "small.txt": "status: draft\n" },
			...KEPT, extension: { path: contextEditor, env: { PBC_TEST_CONTEXT_EDIT: "grow" } } });
		try {
			await keptReadResult(pi, "small.txt");
			pi.writeSettings({ ...KEPT.compaction, modelOverrides: { [pi.modelKey]: { inputLimit: 10_000 } } });
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
		} finally {
			await pi.close();
		}
	}, 60_000);
});
