// 鍵を入れたあとの確認用。Discord には何も送らず、実際の API に 1 回だけ聞いて返事を表示する。
//   npm run chat:try -- こんにちは
import { readFileSync } from "node:fs";
import { chatConfig, cleanReply, createLlm } from "./chat.ts";

try {
  process.loadEnvFile(new URL("./chat.env", import.meta.url));
} catch (err) {
  if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err;
}
const config = chatConfig(process.env);
if (!config) throw new Error("CHAT_API_KEY がありません。chat.env に書いてください。");

const text = process.argv.slice(2).join(" ") || "こんにちは";
const startedAt = performance.now();
const raw = await createLlm(config)([
  { role: "system", content: readFileSync(new URL("./chat_prompt.md", import.meta.url), "utf8") },
  { role: "user", content: `ご学友: ${text}` },
]);
console.log(`モデル: ${config.model} (${Math.round(performance.now() - startedAt)} ms)`);
console.log(`ご学友: ${text}`);
console.log(`トウフ: ${cleanReply(raw)}`);
