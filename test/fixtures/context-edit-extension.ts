import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/**
 * Test fixture: a context editor, loaded into a real Pi beside this package. When a run settles
 * after a `read` result, it appends one `context_edit` for that result, as a context-management
 * extension does: `shrink` replaces it with a short note, `omit` drops it from model context, and
 * `grow` replaces it with an oversized text. The mode comes from PBC_TEST_CONTEXT_EDIT.
 */
const GROWN = Array.from({ length: 400 }, (_, i) => `edited ${String(i).padStart(4, "0")} ${"y".repeat(87)}`).join("\n");

export default function contextEditor(pi: ExtensionAPI) {
	const mode = process.env.PBC_TEST_CONTEXT_EDIT;
	pi.on("agent_before_settle", (_event, ctx) => {
		const branch = ctx.sessionManager.getBranch();
		if (branch.some(entry => entry.type === "context_edit")) return;
		const target = branch.find(entry => entry.type === "message" && entry.message.role === "toolResult" && entry.message.toolName === "read");
		if (!target) return;
		const replacement = mode === "omit" ? null
			: { content: [{ type: "text" as const, text: mode === "grow" ? GROWN : "The file was read; its lines are not needed any more." }] };
		return { entries: [{ type: "context_edit" as const, targetId: target.id, replacement }] };
	});
}
