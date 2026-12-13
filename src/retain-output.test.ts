import { expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { retainOutput } from "./fitting-prefix";

function context(sessionFile: string | undefined, sessionDir: string): ExtensionContext {
	return { sessionManager: { getSessionFile: () => sessionFile, getSessionDir: () => sessionDir } } as unknown as ExtensionContext;
}

function savedPath(item: { output?: unknown }): string {
	const match = /Full output saved to: (".*?")\./.exec(String(item.output));
	if (!match) throw new Error("no saved path");
	return JSON.parse(match[1]!) as string;
}

test("retains an oversized output beside a session opened by path when the session directory is missing", async () => {
	const root = mkdtempSync(join(tmpdir(), "pbc-retain-"));
	const sessionFile = join(root, "elsewhere", "session.jsonl");
	mkdirSync(dirname(sessionFile));
	const missing = join(root, "missing", "sessions");
	const text = `start ${"x".repeat(20_000)} middle ${"y".repeat(20_000)} end`;
	const item = await retainOutput(context(sessionFile, missing), { type: "function_call_output", call_id: "call_1", output: text } as never);
	const path = savedPath(item as { output?: unknown });
	expect(dirname(dirname(path))).toBe(dirname(sessionFile));
	expect(existsSync(missing)).toBe(false);
	const lines = readFileSync(path, "utf8").trimEnd().split("\n");
	expect(lines.every(line => Buffer.byteLength(line) < 50 * 1024)).toBe(true);
	expect(lines.slice(1).map(line => JSON.parse(line) as string).join("")).toBe(text);
});

test("creates a missing session directory privately when no session file is known", async () => {
	const root = mkdtempSync(join(tmpdir(), "pbc-retain-"));
	const missing = join(root, "missing", "sessions");
	const item = await retainOutput(context(undefined, missing), { type: "function_call_output", call_id: "call_2", output: "small" } as never);
	expect(dirname(dirname(savedPath(item as { output?: unknown })))).toBe(missing);
	expect(existsSync(missing)).toBe(true);
});
