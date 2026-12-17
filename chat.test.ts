import assert from "node:assert/strict";
import { test } from "node:test";
import { Client, GatewayIntentBits, Options, type Message } from "discord.js";
import { chatConfig, cleanReply, createChat, createLlm, NOTICES, type LlmMessage } from "./chat.ts";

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

test("メンションに返事をし、通知は飛ばさず、直近の会話を渡す", async () => {
  const { onMessage, calls } = setup({
    llm: async (messages) => (calls.push(messages), "@everyone 知ってます！"),
  });
  const first = fakeMessage(`<@${BOT}> かわいい`);
  await onMessage(first.message);
  assert.deepEqual(first.sent[0].allowedMentions, { parse: [], repliedUser: false });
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

test("API の失敗と危ない言葉は決まった返事にする", async () => {
  const failing = setup({
    llm: async () => {
      throw new Error("down");
    },
  });
  const a = fakeMessage(`<@${BOT}> やあ`);
  await failing.onMessage(a.message);
  assert.equal(a.sent[0].content, NOTICES.failed);

  const unsafe = setup({ isSafe: async () => false });
  const b = fakeMessage(`<@${BOT}> だめ`);
  await unsafe.onMessage(b.message);
  assert.equal(b.sent[0].content, NOTICES.blocked);
  assert.equal(unsafe.calls.length, 0);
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

test("設定と API の呼び方", async () => {
  assert.equal(chatConfig({ CHAT_API_KEY: " " }), undefined);
  const config = chatConfig({ CHAT_API_KEY: "k", CHAT_DAILY_LIMIT: "" })!;
  assert.equal(config.dailyLimit, 60);
  let count = 0;
  const llm = createLlm(config, async (url, init) => {
    count++;
    assert.equal(url, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions");
    assert.equal(JSON.parse(init!.body as string).reasoning_effort, "minimal");
    if (count === 1) return new Response("", { status: 503 });
    return Response.json({ choices: [{ message: { content: "はい" } }] });
  });
  assert.equal(await llm([]), "はい");
  assert.equal(count, 2);
  let limited = 0;
  const busy = createLlm(config, async () => (limited++, new Response("", { status: 429 })));
  await assert.rejects(busy([]));
  assert.equal(limited, 1);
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
