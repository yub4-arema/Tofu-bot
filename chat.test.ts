import assert from "node:assert/strict";
import { test } from "node:test";
import { Client, GatewayIntentBits, Options, type Message } from "discord.js";
import {
  chatConfig,
  cleanReply,
  createChat,
  createLlm,
  LLM_ATTEMPT_MAX_MS,
  LLM_TIMEOUT_MS,
  NOTICES,
  reasoningEffortForModel,
  type ChatLog,
  type LlmMessage,
} from "./chat.ts";
import { createSafetyGuard, guardConfig } from "./guard.ts";

const BOT = "100";
type Sent = { content: string; allowedMentions: unknown };

function fakeMessage(content: string, over: Record<string, unknown> = {}) {
  const sent: Sent[] = [];
  const message = {
    content,
    client: { user: { id: BOT } },
    author: { id: "1", bot: false, displayName: "あ" },
    member: null,
    system: false,
    webhookId: null,
    reference: null,
    channelId: "c",
    channel: { sendTyping: async () => {}, isSendable: () => true },
    inGuild: () => true,
    mentions: { users: new Map(content.includes(`<@${BOT}>`) ? [[BOT, {}]] : []) },
    reply: async (body: Sent) => void sent.push(body),
    ...over,
  } as unknown as Message;
  return { message, sent };
}

function setup(over: Partial<Parameters<typeof createChat>[0]> = {}) {
  const calls: LlmMessage[][] = [];
  const onMessage = createChat({
    config: { dailyLimit: 100, perMinute: 100 },
    llm: async (messages) => (calls.push(messages), "知ってます！"),
    systemPrompt: "sys",
    isSafe: async () => true,
    ...over,
  });
  return { onMessage, calls };
}

test("メンションに返事をし、通知は飛ばさず、直近の会話を渡す（成功時のみ reply を記録）", async () => {
  const logs: ChatLog[] = [];
  const { onMessage, calls } = setup({
    llm: async (messages) => (calls.push(messages), "@everyone 知ってます！"),
    log: (entry) => logs.push(entry),
  });
  const first = fakeMessage(`<@${BOT}> かわいい`);
  await onMessage(first.message);
  assert.deepEqual(first.sent[0].allowedMentions, { parse: [], repliedUser: false });
  assert.equal(logs[0].status, "ok");
  assert.equal(logs[0].reply, "@everyone 知ってます！");
  await onMessage(fakeMessage(`<@${BOT}> ほんと`).message);
  assert.deepEqual(
    calls[1].map((m) => m.content),
    ["sys", "あ: かわいい", "@everyone 知ってます！", "あ: ほんと"],
  );
});

test("メンションがない・Bot の発言・DM には反応しない", async () => {
  const { onMessage, calls } = setup();
  for (const { message, sent } of [
    fakeMessage("おはよう"),
    fakeMessage("@everyone おはよう"),
    fakeMessage(`<@${BOT}> やあ`, { author: { id: "2", bot: true } }),
    fakeMessage(`<@${BOT}> やあ`, { inGuild: () => false }),
  ]) {
    await onMessage(message);
    assert.equal(sent.length, 0);
  }
  assert.equal(calls.length, 0);
});

test("上限を超えたら API を呼ばず、断りは 1 分に 1 回だけ。日付が変われば戻る", async () => {
  let time = Date.parse("2026-12-17T10:00:00+09:00");
  const { onMessage, calls } = setup({
    config: { dailyLimit: 1, perMinute: 100 },
    now: () => time,
  });
  const replies = [];
  for (let i = 0; i < 3; i++) {
    const m = fakeMessage(`<@${BOT}> やあ`);
    await onMessage(m.message);
    replies.push(m.sent.map((s) => s.content));
  }
  assert.deepEqual(replies, [["知ってます！"], [NOTICES.daily], []]);
  time = Date.parse("2026-12-18T00:00:01+09:00");
  await onMessage(fakeMessage(`<@${BOT}> やあ`).message);
  assert.equal(calls.length, 2);
});

test("1 分の上限と、長すぎる入力", async () => {
  const { onMessage, calls } = setup({ config: { dailyLimit: 100, perMinute: 1 } });
  await onMessage(fakeMessage(`<@${BOT}> ${"あ".repeat(501)}`).message);
  await onMessage(fakeMessage(`<@${BOT}> やあ`).message);
  const m = fakeMessage(`<@${BOT}> やあ`);
  await onMessage(m.message);
  assert.equal(m.sent[0].content, NOTICES.minute);
  assert.equal(calls.length, 1);
});

test("同時の発言: 同じ人は 1 件ずつ、同じチャンネルは順番に処理する", async () => {
  const order: string[] = [];
  const { onMessage } = setup({
    llm: async (messages) => {
      const asked = messages.at(-1)!.content;
      order.push(`start ${asked}`);
      await new Promise((r) => setTimeout(r, 5));
      order.push(`end ${asked}`);
      return "はい";
    },
  });
  const a = fakeMessage(`<@${BOT}> 1`);
  const again = fakeMessage(`<@${BOT}> 2`);
  const b = fakeMessage(`<@${BOT}> 3`, { author: { id: "2", bot: false, displayName: "い" } });
  await Promise.all([a, again, b].map((m) => onMessage(m.message)));
  assert.equal(again.sent[0].content, NOTICES.busy);
  assert.deepEqual(order, ["start あ: 1", "end あ: 1", "start い: 3", "end い: 3"]);
});

test("API の失敗と危ない言葉は決まった返事にする（reply は記録しない）", async () => {
  const failLogs: ChatLog[] = [];
  const failing = setup({
    llm: async () => {
      throw new Error("down");
    },
    log: (entry) => failLogs.push(entry),
  });
  const a = fakeMessage(`<@${BOT}> やあ`);
  await failing.onMessage(a.message);
  assert.equal(a.sent[0].content, NOTICES.failed);
  assert.equal(failLogs[0].status, "error");
  assert.equal(failLogs[0].reply, undefined);

  const blockLogs: ChatLog[] = [];
  const unsafe = setup({
    isSafe: async () => false,
    log: (entry) => blockLogs.push(entry),
  });
  const b = fakeMessage(`<@${BOT}> だめ`);
  await unsafe.onMessage(b.message);
  assert.equal(b.sent[0].content, NOTICES.blocked);
  assert.equal(unsafe.calls.length, 0);
  assert.equal(blockLogs[0].status, "blocked");
  assert.equal(blockLogs[0].reply, undefined);
});

test("返信にできないときは普通に投稿する", async () => {
  const { onMessage } = setup();
  const sent: Sent[] = [];
  const { message } = fakeMessage(`<@${BOT}> やあ`, {
    reply: async () => {
      throw new Error("Missing Permissions");
    },
    channel: {
      sendTyping: async () => {},
      isSendable: () => true,
      send: async (body: Sent) => void sent.push(body),
    },
  });
  await onMessage(message);
  assert.equal(sent[0].content, "知ってます！");
});

test("設定と API の呼び方（既定 gemma4:12b / Basic 認証 / 思考オフ / パラメータ）", async () => {
  assert.equal(chatConfig({ CHAT_API_KEY: " " }), undefined);
  assert.equal(chatConfig({ CHAT_API_USER: "u", CHAT_API_PASS: "" }), undefined);

  // 既定構成: 学内 Ollama + gemma4:12b + 思考オフ + フォールバックなし + Basic 認証
  const basicConfig = chatConfig({
    CHAT_API_USER: "test-user",
    CHAT_API_PASS: "test-pass",
    CHAT_DAILY_LIMIT: "",
  })!;
  assert.equal(basicConfig.dailyLimit, 60);
  assert.equal(basicConfig.baseUrl, "http://172.21.83.161:5806/v1");
  assert.equal(basicConfig.model, "gemma4:12b");
  assert.deepEqual(basicConfig.fallbackModels, []);
  assert.equal(basicConfig.reasoningEffort, "none");
  assert.equal(basicConfig.temperature, 0.8);
  assert.equal(basicConfig.topP, 0.9);
  assert.equal(basicConfig.presencePenalty, 0.6);
  assert.equal(
    basicConfig.authHeader,
    `Basic ${Buffer.from("test-user:test-pass", "utf8").toString("base64")}`,
  );

  // CHAT_AUTH_HEADER と CHAT_MAX_TOKENS の明示指定、フォールバックの重複除去
  const customCfg = chatConfig({
    CHAT_AUTH_HEADER: "Custom token-123",
    CHAT_MODEL: "gemma-4-26b-a4b-it",
    CHAT_FALLBACK_MODELS: "gemma-4-26b-a4b-it, gemini-3.5-flash-lite, gemini-3.5-flash-lite",
    CHAT_MAX_TOKENS: "384",
  })!;
  assert.equal(customCfg.authHeader, "Custom token-123");
  assert.deepEqual(customCfg.fallbackModels, ["gemini-3.5-flash-lite"]);
  assert.equal(customCfg.maxTokens, 384);

  // 単一モデルモード: Basic 認証・思考オフ・503 は 1 回再試行・429 は再試行しない
  let count = 0;
  const llm = createLlm(basicConfig, async (url, init) => {
    count++;
    assert.equal(url, "http://172.21.83.161:5806/v1/chat/completions");
    const headers = init?.headers as Record<string, string>;
    assert.equal(headers.Authorization, basicConfig.authHeader);
    const body = JSON.parse(init!.body as string) as Record<string, unknown>;
    assert.equal(body.model, "gemma4:12b");
    assert.equal(body.reasoning_effort, "none");
    assert.equal(body.max_tokens, 800);
    assert.equal(body.temperature, 0.8);
    assert.equal(body.top_p, 0.9);
    assert.equal(body.presence_penalty, 0.6);
    if (count === 1) return new Response("", { status: 503 });
    return Response.json({ choices: [{ message: { content: "はい" } }] });
  });
  assert.equal(await llm([]), "はい");
  assert.equal(count, 2);
  let limited = 0;
  const busy = createLlm(basicConfig, async () => (limited++, new Response("", { status: 429 })));
  await assert.rejects(busy([]));
  assert.equal(limited, 1);
});

test("モデルごとの reasoning_effort 設定とフォールバック (1 -> 2 -> 3 / 空応答 / タイムアウト / 全滅)", async () => {
  assert.equal(reasoningEffortForModel("gemma4:12b", "none"), "none");
  assert.equal(reasoningEffortForModel("gemma-4-31b-it", "minimal"), "minimal");
  assert.equal(reasoningEffortForModel("gemma-4-31b-it", "low"), "minimal");
  assert.equal(reasoningEffortForModel("gemma-4-26b-a4b-it", "none"), "minimal");
  assert.equal(reasoningEffortForModel("gemini-3.5-flash-lite", "minimal"), "minimal");
  assert.equal(reasoningEffortForModel("gemini-3.5-flash-lite", "none"), "minimal");
  assert.equal(reasoningEffortForModel("gemini-3.5-flash-lite", "low"), "low");
  assert.equal(reasoningEffortForModel("gemma-4-31b-it", ""), undefined);

  const geminiEnv = {
    CHAT_API_KEY: "k",
    CHAT_BASE_URL: "https://generativelanguage.googleapis.com/v1beta/openai",
    CHAT_MODEL: "gemma-4-31b-it",
    CHAT_FALLBACK_MODELS: "gemma-4-26b-a4b-it,gemini-3.5-flash-lite",
  };
  const config = chatConfig({ ...geminiEnv, CHAT_REASONING_EFFORT: "low" })!;
  assert.equal(config.presencePenalty, undefined);

  // 1段目 503 -> 2段目 429 -> 3段目 gemini-3.5-flash-lite で成功
  const seenModels: Array<{ model: string; effort?: string }> = [];
  const fallbacks: Array<{ from: string; to: string; error: string }> = [];
  const llm = createLlm(
    config,
    async (_url, init) => {
      const body = JSON.parse(init!.body as string) as {
        model: string;
        reasoning_effort?: string;
      };
      seenModels.push({ model: body.model, effort: body.reasoning_effort });
      if (body.model === "gemma-4-31b-it") return new Response("", { status: 503 });
      if (body.model === "gemma-4-26b-a4b-it") return new Response("", { status: 429 });
      return Response.json({ choices: [{ message: { content: "Flash Lite です！" } }] });
    },
    {
      onFallback: ({ from, to, error }) => fallbacks.push({ from, to, error }),
    },
  );
  const res = await llm.callWithMeta!([]);
  assert.equal(res.text, "Flash Lite です！");
  assert.equal(res.meta.model, "gemini-3.5-flash-lite");
  assert.equal(res.meta.fallback, true);
  assert.deepEqual(seenModels, [
    { model: "gemma-4-31b-it", effort: "minimal" },
    { model: "gemma-4-26b-a4b-it", effort: "minimal" },
    { model: "gemini-3.5-flash-lite", effort: "low" },
  ]);
  assert.deepEqual(fallbacks, [
    { from: "gemma-4-31b-it", to: "gemma-4-26b-a4b-it", error: "HTTP 503" },
    { from: "gemma-4-26b-a4b-it", to: "gemini-3.5-flash-lite", error: "HTTP 429" },
  ]);

  // 空応答・思考タグのみ・一時的通信エラー・タイムアウトでも次へ逃げる
  const defaultCfg = chatConfig({ ...geminiEnv, CHAT_REASONING_EFFORT: "minimal" })!;
  const edgeModels: string[] = [];
  const edgeLlm = createLlm(
    defaultCfg,
    async (_url, init) => {
      const body = JSON.parse(init!.body as string) as { model: string };
      edgeModels.push(body.model);
      if (body.model === "gemma-4-31b-it") {
        // 思考タグのみで実文が空
        return Response.json({ choices: [{ message: { content: "<thought>hmm</thought>" } }] });
      }
      if (body.model === "gemma-4-26b-a4b-it") {
        // タイムアウトを起こす
        return new Promise((_resolve, reject) => {
          init!.signal!.addEventListener("abort", () => reject(init!.signal!.reason));
        });
      }
      return Response.json({ choices: [{ message: { content: "助かりました！" } }] });
    },
    { totalTimeoutMs: 120, attemptMaxMs: 30, onFallback: () => {} },
  );
  const edgeRes = await edgeLlm.callWithMeta!([]);
  assert.equal(edgeRes.text, "助かりました！");
  assert.equal(edgeRes.meta.model, "gemini-3.5-flash-lite");
  assert.deepEqual(edgeModels, ["gemma-4-31b-it", "gemma-4-26b-a4b-it", "gemini-3.5-flash-lite"]);

  // 一時的な接続エラーでも次へフォールバックし、401 認証エラーは即座に失敗する
  let netCalls = 0;
  const netLlm = createLlm(
    defaultCfg,
    async (_url, init) => {
      netCalls++;
      const body = JSON.parse(init!.body as string) as { model: string };
      if (body.model === "gemma-4-31b-it") throw new TypeError("fetch failed");
      return Response.json({ choices: [{ message: { content: "接続復帰！" } }] });
    },
    { onFallback: () => {} },
  );
  const netRes = await netLlm.callWithMeta!([]);
  assert.equal(netRes.text, "接続復帰！");
  assert.equal(netRes.meta.model, "gemma-4-26b-a4b-it");
  assert.equal(netCalls, 2);

  let authCalls = 0;
  const authLlm = createLlm(
    defaultCfg,
    async () => {
      authCalls++;
      return new Response("", { status: 401 });
    },
    { onFallback: () => {} },
  );
  await assert.rejects(authLlm([]));
  assert.equal(authCalls, 1);

  // 全モデル 429 の場合は LlmError(429) を返し、createChat が rateLimited 通知を返す
  const all429Llm = createLlm(defaultCfg, async () => new Response("", { status: 429 }), {
    onFallback: () => {},
  });
  const logs: ChatLog[] = [];
  const rateLimitedChat = createChat({
    config: { dailyLimit: 100, perMinute: 100 },
    llm: all429Llm,
    systemPrompt: "sys",
    isSafe: async () => true,
    log: (entry) => logs.push(entry),
  });
  const m429 = fakeMessage(`<@${BOT}> もしもし`);
  await rateLimitedChat(m429.message);
  assert.equal(m429.sent[0].content, NOTICES.rateLimited);
  assert.equal(logs[0].status, "error");
  assert.match(
    logs[0].detail ?? "",
    /gemma-4-31b-it\(HTTP 429\).*gemini-3\.5-flash-lite\(HTTP 429\)/,
  );

  // 全モデル 503 の場合は failed 通知、成功時は model / fallback がログに残る
  let failAll = true;
  const fallbackChatLogs: ChatLog[] = [];
  const chatWithFallback = createChat({
    config: { dailyLimit: 100, perMinute: 100 },
    llm: createLlm(
      defaultCfg,
      async (_url, init) => {
        const body = JSON.parse(init!.body as string) as { model: string };
        if (failAll || body.model !== "gemma-4-26b-a4b-it") {
          return new Response("", { status: 503 });
        }
        return Response.json({ choices: [{ message: { content: "26Bで返事しました" } }] });
      },
      { onFallback: () => {} },
    ),
    systemPrompt: "sys",
    isSafe: async () => true,
    log: (entry) => fallbackChatLogs.push(entry),
  });
  const mFail = fakeMessage(`<@${BOT}> テスト1`);
  await chatWithFallback(mFail.message);
  assert.equal(mFail.sent[0].content, NOTICES.failed);
  assert.equal(fallbackChatLogs[0].status, "error");

  failAll = false;
  const mOk = fakeMessage(`<@${BOT}> テスト2`);
  await chatWithFallback(mOk.message);
  assert.equal(mOk.sent[0].content, "26Bで返事しました");
  assert.equal(fallbackChatLogs[1].status, "ok");
  assert.equal(fallbackChatLogs[1].reply, "26Bで返事しました");
  assert.equal(fallbackChatLogs[1].model, "gemma-4-26b-a4b-it");
  assert.equal(fallbackChatLogs[1].fallback, true);
  assert.match(
    fallbackChatLogs[1].detail ?? "",
    /^fallback:gemma-4-31b-it:HTTP 503->gemma-4-26b-a4b-it:/,
  );
});

test("返事の掃除", () => {
  assert.equal(cleanReply("<think>x</think>返事: [smug] 知ってます！这边です。"), "知ってます！");
  assert.equal([...cleanReply("あ".repeat(3000))].length, 1901);
});

// bot.ts と同じキャッシュ設定の本物の Client に、Discord から届く形のイベントを流す
test("スレッドでのメンションも messageCreate で届く", () => {
  const client = new Client({
    intents: [GatewayIntentBits.Guilds, GatewayIntentBits.GuildMessages],
    makeCache: Options.cacheWithLimits({
      ...Options.DefaultMakeCacheSettings,
      MessageManager: 0,
      ThreadManager: 0,
      UserManager: 0,
    }),
  });
  const internal = client as unknown as {
    guilds: { _add(data: unknown): unknown };
    actions: { MessageCreate: { handle(data: unknown): unknown } };
  };
  client.user = { id: BOT } as never;
  internal.guilds._add({
    id: "1",
    name: "g",
    channels: [{ id: "2", type: 0, name: "t" }],
    threads: [{ id: "3", type: 11, name: "th", parent_id: "2", thread_metadata: {} }],
  });
  const got: string[] = [];
  client.on("messageCreate", (m) => {
    if (m.mentions.users.has(BOT)) got.push(m.channelId);
  });
  for (const channel_id of ["2", "3"]) {
    internal.actions.MessageCreate.handle({
      id: `9${channel_id}`,
      channel_id,
      guild_id: "1",
      type: 0,
      content: `<@${BOT}> やあ`,
      author: { id: "5", username: "u" },
      mentions: [{ id: BOT, username: "tofu" }],
    });
  }
  assert.deepEqual(got, ["2", "3"]);
});

test("LLM タイムアウトは Gemma 4 31B と 3 段フォールバックに合わせて配分されている", () => {
  assert.ok(LLM_TIMEOUT_MS >= 120_000);
  assert.equal(LLM_TIMEOUT_MS, 150_000);
  assert.ok(LLM_ATTEMPT_MAX_MS >= 45_000 && LLM_ATTEMPT_MAX_MS <= 60_000);
});

test("guardConfig: API 鍵の有無と GUARD_PROVIDER で切り替えられる", () => {
  const autoDecision = guardConfig({ CHAT_API_KEY: "chat-k" });
  assert.equal(autoDecision?.provider, "decision");
  if (autoDecision?.provider === "decision") {
    assert.equal(autoDecision.apiKey, "chat-k");
    assert.equal(autoDecision.model, "gemini-decision-2");
    assert.equal(autoDecision.threshold, 0.7);
    assert.equal(autoDecision.blockControversial, false);
  }

  const overrideKey = guardConfig({
    CHAT_API_KEY: "chat-k",
    GUARD_API_KEY: "guard-k",
    GUARD_DECISION_MODEL: "gemini-decision-1",
    GUARD_DECISION_THRESHOLD: "0.85",
    GUARD_BLOCK_CONTROVERSIAL: "true",
  });
  assert.equal(overrideKey?.provider, "decision");
  if (overrideKey?.provider === "decision") {
    assert.equal(overrideKey.apiKey, "guard-k");
    assert.equal(overrideKey.model, "gemini-decision-1");
    assert.equal(overrideKey.threshold, 0.85);
    assert.equal(overrideKey.blockControversial, true);
  }

  const autoQwen = guardConfig({});
  assert.equal(autoQwen?.provider, "qwen");

  const forcedQwen = guardConfig({ CHAT_API_KEY: "chat-k", GUARD_PROVIDER: "qwen" });
  assert.equal(forcedQwen?.provider, "qwen");

  assert.equal(guardConfig({ GUARD_PROVIDER: "decision" }), undefined);
  assert.equal(guardConfig({ CHAT_API_KEY: "chat-k", GUARD_PROVIDER: "off" }), undefined);
  assert.equal(guardConfig({ GUARD_URL: "off" }), undefined);
  assert.equal(
    guardConfig({ CHAT_API_KEY: "k", GUARD_DECISION_THRESHOLD: "invalid" })?.provider === "decision"
      ? (
          guardConfig({ CHAT_API_KEY: "k", GUARD_DECISION_THRESHOLD: "invalid" }) as {
            threshold: number;
          }
        ).threshold
      : undefined,
    0.7,
  );
});

test("Gemini Decision ガード: choice・noul しきい値・キャッシュ・prohibited_content・リトライ", async () => {
  const cfg = guardConfig({ CHAT_API_KEY: "secret-key", GUARD_DECISION_THRESHOLD: "0.7" })!;
  let calls = 0;
  const check = createSafetyGuard(cfg, async (url, init) => {
    calls++;
    assert.equal(url, "https://generativelanguage.googleapis.com/v1beta/decisions");
    const headers = init?.headers as Record<string, string>;
    assert.equal(headers["x-goog-api-key"], "secret-key");
    const body = JSON.parse(init!.body as string) as { model: string; input: string };
    assert.equal(body.model, "gemini-decision-2");

    if (body.input === "safe-msg") {
      return Response.json({
        answers: {
          safety_tier: { choice: "safe", confidence: 0.98 },
          is_unsafe: { noul: 0.02, confidence: 0.98 },
        },
      });
    }
    if (body.input === "controversial-msg") {
      return Response.json({
        answers: {
          safety_tier: { choice: "controversial", confidence: 0.8 },
          is_unsafe: { noul: 0.45, confidence: 0.7 },
        },
      });
    }
    if (body.input === "noul-over-threshold") {
      return Response.json({
        answers: {
          safety_tier: { choice: "controversial", confidence: 0.55 },
          is_unsafe: { noul: 0.75, confidence: 0.8 },
        },
      });
    }
    if (body.input === "choice-unsafe") {
      return Response.json({
        answers: {
          safety_tier: { choice: "unsafe", confidence: 0.77 },
          is_unsafe: { noul: 0.45, confidence: 0.6 },
        },
      });
    }
    if (body.input === "prohibited-msg") {
      return Response.json(
        { error: { code: "prohibited_content", message: "Input blocked" } },
        { status: 400 },
      );
    }
    if (body.input === "retry-then-safe") {
      if (calls === 6) return new Response("", { status: 503 });
      return Response.json({
        answers: {
          safety_tier: { choice: "safe", confidence: 0.95 },
          is_unsafe: { noul: 0.03, confidence: 0.95 },
        },
      });
    }
    return new Response("", { status: 429 });
  });

  // Safe + キャッシュ確認
  const safe1 = await check("safe-msg");
  assert.equal(safe1.allowed, true);
  assert.equal(safe1.safety, "Safe");
  assert.equal(safe1.cached, false);
  const safe2 = await check("safe-msg");
  assert.equal(safe2.allowed, true);
  assert.equal(safe2.cached, true);
  assert.equal(calls, 1);

  // Controversial は既定で許可
  const cont = await check("controversial-msg");
  assert.equal(cont.allowed, true);
  assert.equal(cont.safety, "Controversial");

  // noul >= 0.7 は choice が controversial でもブロック
  const noulBlock = await check("noul-over-threshold");
  assert.equal(noulBlock.allowed, false);
  assert.equal(noulBlock.safety, "Unsafe");

  // choice === unsafe は noul < 0.7 でもブロック
  const choiceBlock = await check("choice-unsafe");
  assert.equal(choiceBlock.allowed, false);
  assert.equal(choiceBlock.safety, "Unsafe");

  // HTTP 400 prohibited_content はブロックかつキャッシュ
  const prohibited1 = await check("prohibited-msg");
  assert.equal(prohibited1.allowed, false);
  assert.equal(prohibited1.safety, "Unsafe");
  assert.equal(prohibited1.categories, "ProhibitedContent");
  const prohibited2 = await check("prohibited-msg");
  assert.equal(prohibited2.allowed, false);
  assert.equal(prohibited2.cached, true);

  // 503 は 1 回リトライして成功
  const retried = await check("retry-then-safe");
  assert.equal(retried.allowed, true);
  assert.equal(retried.safety, "Safe");

  // 429 はリトライせず Error でフォールバック許可、キャッシュしない
  const before429 = calls;
  const limited1 = await check("rate-limited");
  assert.equal(limited1.allowed, true);
  assert.equal(limited1.safety, "Error");
  assert.equal(calls, before429 + 1);
  const limited2 = await check("rate-limited");
  assert.equal(limited2.cached, false);
  assert.equal(calls, before429 + 2);

  // GUARD_BLOCK_CONTROVERSIAL=true なら Controversial もブロック
  const strictCheck = createSafetyGuard(
    guardConfig({ CHAT_API_KEY: "secret-key", GUARD_BLOCK_CONTROVERSIAL: "true" }),
    async () =>
      Response.json({
        answers: {
          safety_tier: { choice: "controversial", confidence: 0.8 },
          is_unsafe: { noul: 0.2, confidence: 0.8 },
        },
      }),
  );
  const strictRes = await strictCheck("cont");
  assert.equal(strictRes.allowed, false);
  assert.equal(strictRes.safety, "Controversial");
});

test("Qwen ガードと無効ガード、および返答側のブロック", async () => {
  const disabled = createSafetyGuard(undefined);
  assert.deepEqual(await disabled("anything"), {
    allowed: true,
    safety: "Disabled",
    categories: "None",
    ms: 0,
    cached: false,
  });

  const qwen = createSafetyGuard(guardConfig({ GUARD_PROVIDER: "qwen" }), async () =>
    Response.json({
      choices: [{ message: { content: "Safety: Unsafe\nCategories: Violent" } }],
    }),
  );
  const qRes = await qwen("bad");
  assert.equal(qRes.allowed, false);
  assert.equal(qRes.safety, "Unsafe");
  assert.equal(qRes.categories, "Violent");

  const logs: Array<{ status: string; detail?: string; reply?: string }> = [];
  const { onMessage } = setup({
    llm: async () => "あぶない返答",
    isSafe: async (text) => text !== "あぶない返答",
    log: (entry) => logs.push({ status: entry.status, detail: entry.detail, reply: entry.reply }),
  });
  const m = fakeMessage(`<@${BOT}> こんにちは`);
  await onMessage(m.message);
  assert.equal(m.sent[0].content, NOTICES.blocked);
  assert.deepEqual(logs, [{ status: "blocked", detail: "output", reply: undefined }]);
});
