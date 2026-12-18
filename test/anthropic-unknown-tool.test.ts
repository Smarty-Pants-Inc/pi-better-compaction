import { expect, test } from "bun:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { computeRouteTag } from "../src/route-binding";

interface MessagesRequest {
	compaction?: { type: string };
	tools: { name: string }[];
	messages: { content: unknown[] }[];
}

const testTimeoutMs = 30_000;
const childTimeoutMs = testTimeoutMs - 10_000; // Leave time to report failures and clean up.

// A model can return a tool_use that was never advertised. Pi records both the
// attempt and its error. Neither should prevent the next native checkpoint.
test("managed Anthropic auto-compaction includes a rejected, never-declared tool call", async () => {
	const unknown = "mcp__example__finish";
	const notFound = `Tool ${unknown} not found`;
	const model = "claude-opus-5-5";
	const requests: MessagesRequest[] = [];
	const server = Bun.serve({
		hostname: "127.0.0.1", port: 0,
		async fetch(req) {
			const request = await req.json() as MessagesRequest;
			const turn = requests.push(request);
			// Cross the 872k threshold on the reply after Pi returns the tool error.
			const usage = { input_tokens: turn === 2 ? 873_000 : 100, output_tokens: 1 };
			const block = request.compaction
				? { type: "compaction", content: "Task summary", signature: "test-signature" }
				: turn === 1 ? { type: "tool_use", id: "toolu_attempt", name: unknown, input: {} } : { type: "text", text: "" };
			const stop_reason = block.type === "text" ? "end_turn" : block.type;
			const events = [
				{ type: "message_start", message: { id: `msg_${turn}`, type: "message", role: "assistant", model, content: [], stop_reason: null, usage } },
				{ type: "content_block_start", index: 0, content_block: block },
				...(block.type === "text" ? [{ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Finished." } }] : []),
				{ type: "content_block_stop", index: 0 },
				{ type: "message_delta", delta: { stop_reason }, usage: { output_tokens: 1 } },
				{ type: "message_stop" },
			];
			return new Response(events.map(event => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join(""),
				{ headers: { "content-type": "text/event-stream" } });
		},
	});
	let dir: string | undefined;
	try {
		dir = await mkdtemp(join(tmpdir(), "pi-unknown-tool-"));
		const broker = `http://127.0.0.1:${server.port}`;
		const provider = "local-test", api = "anthropic-messages", key = "fixture";
		const tag = computeRouteTag({ key, provider, protocol: "messages", baseUrl: broker });
		const binding = { v: 1, provider, api, model, broker, tag };
		await writeFile(join(dir, "models.json"), JSON.stringify({ providers: { [provider]: {
			baseUrl: broker, api, apiKey: key, models: [{ id: model, contextWindow: 1_000_000, maxTokens: 128_000 }],
		} } }));
		// Keep only the final answer, putting the failed call in the summarized prefix.
		await writeFile(join(dir, "settings.json"), JSON.stringify({ compaction: { reserveTokens: 128_000, keepRecentTokens: 1 } }));
		await writeFile(join(dir, "route-mask.json"), JSON.stringify({ binding }));
		const extension = join(dir, "managed.mjs");
		await writeFile(extension, `import register from ${JSON.stringify(resolve(import.meta.dir, "../index.ts"))};
			export default pi => register(pi, undefined, ${JSON.stringify(binding)});`);
		// A separate Pi process exercises the actual serializer, extension hooks,
		// threshold and session writer, independent of the suite's module mocks.
		// Keep the session trace separate from the disposable home and caches.
		const session = join(await mkdtemp(join(tmpdir(), "pi-session-")), "session.jsonl");
		const pi = Bun.spawn(["node", resolve(import.meta.dir, "../node_modules/.bin/pi"), "--offline", "--no-extensions",
			"-e", extension, "--provider", provider, "--model", model, "--tools", "read", "--session", session, "-p", "Finish the task."], {
			cwd: dir, env: { PATH: process.env.PATH, HOME: dir, TMPDIR: dir, PI_CODING_AGENT_DIR: dir },
			stdin: "ignore", stdout: "pipe", stderr: "pipe", timeout: childTimeoutMs,
		});
		const [exitCode, stdout, stderr] = await Promise.all([
			pi.exited, new Response(pi.stdout).text(), new Response(pi.stderr).text(),
		]);
		const diagnostics = `Pi stdout tail: ${stdout.slice(-1000)}\nPi stderr tail: ${stderr.slice(-1000)}`;
		expect(exitCode, diagnostics).toBe(0);

		const entries = (await readFile(session, "utf8")).trim().split("\n").map(line => JSON.parse(line));
		expect(entries.find(e => e.message?.role === "toolResult")?.message).toMatchObject({
			toolName: unknown, isError: true, content: [{ type: "text", text: notFound }],
		});
		const names = requests[0].tools.map(tool => tool.name);
		expect(names).toContain("read");
		expect(names).not.toContain(unknown);
		const summaries = requests.filter(r => r.compaction);
		expect(summaries, diagnostics).toHaveLength(1);
		const [summary] = summaries;
		expect(summary.tools.map(tool => tool.name)).toEqual(names);
		const history = summary.messages.flatMap(message => message.content);
		expect(history).toContainEqual(expect.objectContaining({ type: "tool_use", id: "toolu_attempt", name: unknown }));
		expect(history).toContainEqual(expect.objectContaining({
			type: "tool_result", tool_use_id: "toolu_attempt", is_error: true, content: notFound,
		}));
		expect(entries.find(e => e.type === "compaction")?.details).toMatchObject({ strategy: "anthropic-native-compact-v1", baseUrl: tag });
	} finally {
		server.stop(true);
		if (dir) await rm(dir, { recursive: true, force: true });
	}
}, testTimeoutMs);
