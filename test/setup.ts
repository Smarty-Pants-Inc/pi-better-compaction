import { mock } from "bun:test";
import { SettingsManager } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/settings-manager.js";
// Pi's real context builder (compaction kept window, context edits); the package entry is mocked below.
import { buildSessionContext, buildSessionProjection } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/session-manager.js";
import { convertToLlm } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/messages.js";

mock.module("@earendil-works/pi-coding-agent", () => ({
	buildSessionContext,
	buildSessionProjection,
	SettingsManager,
	compact: async () => {
		throw new Error("unexpected call to pi's real compact() in tests");
	},
	// Pi's real conversion: extension messages, bash output and summaries become user items, as Pi sends them.
	convertToLlm,
}));
