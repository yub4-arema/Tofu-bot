// 鍵を入れたあとの確認用。Discord には何も送らず、実際の API に 1 回だけ聞いて返事を表示する。
//   npm run chat:try -- こんにちは
//   npm run chat:try -- --model gemini-3.5-flash-lite こんにちは
import { readFileSync } from "node:fs";
import { chatConfig, cleanReply, createLlm } from "./chat.ts";

try {
  process.loadEnvFile(new URL("./chat.env", import.meta.url));
} catch (err) {
  if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err;
}
const baseConfig = chatConfig(process.env);
if (!baseConfig)
  throw new Error(
    "認証情報 (CHAT_API_USER / CHAT_API_PASS、CHAT_AUTH_HEADER、または CHAT_API_KEY) がありません。chat.env に書いてください。",
  );

const args = process.argv.slice(2);
let overrideModel: string | undefined;
let noFallback = false;
const textParts: string[] = [];

for (let i = 0; i < args.length; i++) {
  const arg = args[i];
  if (arg === "--no-fallback") {
    noFallback = true;
  } else if (arg === "--model" && args[i + 1]) {
    overrideModel = args[++i];
  } else if (arg.startsWith("--model=")) {
    overrideModel = arg.slice("--model=".length);
  } else {
    textParts.push(arg);
  }
}

const config = {
  ...baseConfig,
  ...(overrideModel ? { model: overrideModel } : {}),
  fallbackModels: noFallback
    ? []
    : baseConfig.fallbackModels.filter((m) => m !== (overrideModel ?? baseConfig.model)),
};

const text = textParts.join(" ") || "こんにちは";
const startedAt = performance.now();
const llm = createLlm(config);
const messages = [
  {
    role: "system" as const,
    content: readFileSync(new URL("./chat_prompt.md", import.meta.url), "utf8"),
  },
  { role: "user" as const, content: `ご学友: ${text}` },
];
const result = llm.callWithMeta
  ? await llm.callWithMeta(messages)
  : {
      text: await llm(messages),
      meta: { model: config.model, fallback: false, attempts: [] },
    };
const totalMs = Math.round(performance.now() - startedAt);
const trace = result.meta.attempts
  .map((a) => `${a.model} [${a.ok ? `${a.ms}ms` : a.error}]`)
  .join(" -> ");
console.log(
  `モデル: ${result.meta.model} (${totalMs} ms${result.meta.fallback ? `, フォールバック: ${trace}` : ""})`,
);
console.log(`ご学友: ${text}`);
console.log(`トウフ: ${cleanReply(result.text)}`);
