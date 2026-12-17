// Discord で Bot にメンション (返信を含む) すると、トウフの口調で文字の返事をする。
// 返事は OpenAI 互換の Chat Completions API で書く。鍵 (CHAT_API_KEY) がなければこの機能は動かない。
import { MessageFlags, type Message } from "discord.js";

export type ChatConfig = {
  baseUrl: string;
  apiKey: string;
  model: string;
  reasoningEffort: string;
  dailyLimit: number;
  perMinute: number;
};

export type LlmMessage = { role: "system" | "user" | "assistant"; content: string };
export type Llm = (messages: LlmMessage[]) => Promise<string>;

export type ChatLog = {
  message: Message;
  text: string;
  status: "ok" | "blocked" | "rejected" | "queue_full" | "error";
  detail?: string;
  ms: number;
};

const INPUT_MAX_CHARS = 500;
const REPLY_MAX_CHARS = 1900;
const HISTORY_EXCHANGES = 6;
const HISTORY_TTL_MS = 30 * 60 * 1000;
const HISTORY_CHANNELS = 100;
const MAX_PENDING = 5;
const NOTICE_INTERVAL_MS = 60 * 1000;
const TYPING_INTERVAL_MS = 8 * 1000;
export const LLM_TIMEOUT_MS = 150 * 1000;

export const NOTICES = {
  tooLong: `長いです！${INPUT_MAX_CHARS}文字までにしてください。トウフは長文を読むと寝たふりをします。`,
  busy: "ちょっと待ってください！いま順番に返事をしています。",
  minute: "話しかけるのが早すぎます！少し間をあけてください。",
  daily: "今日のおしゃべりはここまでです。続きはまた明日にしてください。",
  blocked: "それは聞かなかったことにしますね。",
  rateLimited: "いま回線の向こうが混んでいます。少し待ってから、もう一度どうぞ。",
  failed: "うまく返事ができませんでした。時間をおいて、もう一度話しかけてください。",
};

const positive = (value: string | undefined, fallback: number) => {
  const n = Number(value);
  return value?.trim() && Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
};

export function chatConfig(env: Record<string, string | undefined>): ChatConfig | undefined {
  const apiKey = env.CHAT_API_KEY?.trim();
  if (!apiKey) return undefined;
  return {
    apiKey,
    baseUrl: (
      env.CHAT_BASE_URL?.trim() || "https://generativelanguage.googleapis.com/v1beta/openai"
    ).replace(/\/+$/, ""),
    model: env.CHAT_MODEL?.trim() || "gemma-4-31b-it",
    reasoningEffort: (env.CHAT_REASONING_EFFORT ?? "minimal").trim(),
    dailyLimit: positive(env.CHAT_DAILY_LIMIT, 60),
    perMinute: positive(env.CHAT_PER_MINUTE, 10),
  };
}

export class LlmError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** 通信エラーと 5xx は 1 回だけやり直す。429 や時間切れはやり直さない (回数を無駄にしない)。 */
export function createLlm(config: ChatConfig, fetchImpl: typeof fetch = fetch): Llm {
  const request = async (messages: LlmMessage[]) => {
    const thinking = config.reasoningEffort !== "" && config.reasoningEffort !== "none";
    const res = await fetchImpl(`${config.baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${config.apiKey}`,
      },
      body: JSON.stringify({
        model: config.model,
        messages,
        // 思考の分も max_tokens に含まれるので、考えさせるときは多めにする
        max_tokens: thinking ? 4096 : 800,
        ...(config.reasoningEffort ? { reasoning_effort: config.reasoningEffort } : {}),
      }),
      signal: AbortSignal.timeout(LLM_TIMEOUT_MS),
    });
    if (!res.ok) throw new LlmError(res.status, `LLM が HTTP ${res.status} を返しました`);
    const data = (await res.json()) as { choices?: Array<{ message?: { content?: string } }> };
    return data.choices?.[0]?.message?.content ?? "";
  };
  return async (messages) => {
    try {
      return await request(messages);
    } catch (err) {
      const retry =
        err instanceof LlmError ? err.status >= 500 : (err as Error).name !== "TimeoutError";
      if (!retry) throw err;
      return request(messages);
    }
  };
}

let japaneseKanji: Set<string> | undefined;
/** Shift_JIS にない漢字は日本語の文に使わない字 (簡体字など) とみなす。 */
function hasChinese(text: string): boolean {
  if (!japaneseKanji) {
    japaneseKanji = new Set();
    const decoder = new TextDecoder("shift_jis");
    for (let lead = 0x81; lead <= 0xfc; lead++) {
      if (lead > 0x9f && lead < 0xe0) continue;
      for (let trail = 0x40; trail <= 0xfc; trail++) {
        const c = decoder.decode(new Uint8Array([lead, trail]));
        if (c.length === 1 && /\p{Script=Han}/u.test(c)) japaneseKanji.add(c);
      }
    }
  }
  return [...text].some((c) => /\p{Script=Han}/u.test(c) && !japaneseKanji!.has(c));
}

/** モデルの出力から、思考・声のタグ・中国語が混ざった文を除き、Discord に書ける長さにする。 */
export function cleanReply(raw: string): string {
  let text = raw
    .replace(/<(think|thought)>[\s\S]*?(<\/\1>|$)/g, "")
    .replace(/<\/?(?:whisper|emphasis|soft|fast|slow|stress|forceful)>/g, "")
    .replace(/\[(?:skip|[a-z][a-z ,'-]*)\]/gi, "")
    .replace(/^\s*(?:返事|トウフ)\s*[:：]\s*/, "")
    .trim();
  if (hasChinese(text))
    text = (text.match(/[^。！？!?\n]*[。！？!?\n]*/g) ?? [])
      .filter((sentence) => !hasChinese(sentence))
      .join("")
      .trim();
  const chars = [...text];
  return chars.length > REPLY_MAX_CHARS ? `${chars.slice(0, REPLY_MAX_CHARS).join("")}…` : text;
}

/** Bot 自身へのメンションを消し、他の人へのメンションは名前にする。 */
function plainText(message: Message, botId: string): string {
  return message.content
    .replace(new RegExp(`<@!?${botId}>`, "g"), "")
    .replace(/<@!?(\d+)>/g, (_, id: string) => {
      const user = message.mentions.users.get(id);
      return user ? `@${user.displayName}` : "";
    })
    .replace(/<a?:(\w+):\d+>/g, ":$1:")
    .replace(/<(?:@&|#)\d+>/g, "")
    .trim();
}

type History = { at: number; messages: LlmMessage[] };

export function createChat(deps: {
  config: Pick<ChatConfig, "dailyLimit" | "perMinute">;
  llm: Llm;
  systemPrompt: string;
  isSafe: (text: string) => Promise<boolean>;
  log?: (entry: ChatLog) => void;
  now?: () => number;
}) {
  const { config, llm, systemPrompt, isSafe, log = () => {}, now = Date.now } = deps;
  const histories = new Map<string, History>();
  const tails = new Map<string, Promise<unknown>>();
  const busyUsers = new Set<string>();
  const noticedAt = new Map<string, number>();
  let pending = 0;
  let day = "";
  let usedToday = 0;
  let recent: number[] = [];

  async function send(message: Message, content: string): Promise<void> {
    const body = {
      content,
      allowedMentions: { parse: [], repliedUser: false },
      flags: MessageFlags.SuppressEmbeds,
    } as const;
    try {
      await message.reply(body);
    } catch {
      // 「メッセージ履歴を読む」権限がないと返信にできないので、普通の投稿にする
      if (message.channel.isSendable()) await message.channel.send(body);
    }
  }

  // 断りの返事は、同じ理由ではチャンネルごとに 1 分に 1 回まで (連打で Bot が連投しないように)
  async function notice(message: Message, kind: keyof typeof NOTICES): Promise<void> {
    const key = `${message.channelId}:${kind}`;
    if (now() - (noticedAt.get(key) ?? -Infinity) < NOTICE_INTERVAL_MS) return;
    noticedAt.set(key, now());
    await send(message, NOTICES[kind]);
  }

  /** 使える回数があれば 1 回分を数える。なければ理由を返す。 */
  function take(): "daily" | "minute" | undefined {
    const today = new Date(now() + 9 * 60 * 60 * 1000).toISOString().slice(0, 10); // 日本の日付
    if (today !== day) {
      day = today;
      usedToday = 0;
    }
    recent = recent.filter((at) => now() - at < 60 * 1000);
    if (usedToday >= config.dailyLimit) return "daily";
    if (recent.length >= config.perMinute) return "minute";
    usedToday++;
    recent.push(now());
    return undefined;
  }

  // Bot の過去の発言 (/speak など) への返信なら、何への返事かを添える
  async function quotedOwnMessage(message: Message, botId: string, history: LlmMessage[]) {
    if (!message.reference?.messageId) return "";
    const source = await message.fetchReference().catch(() => null);
    if (source?.author.id !== botId || !source.content) return "";
    if (history.some((m) => m.role === "assistant" && m.content === source.content)) return "";
    return `（トウフの「${source.content.slice(0, 300)}」への返信）\n`;
  }

  async function answer(message: Message, botId: string, text: string): Promise<void> {
    const startedAt = now();
    const done = (status: ChatLog["status"], detail?: string) =>
      log({ message, text, status, detail, ms: now() - startedAt });
    const typing = () => {
      if ("sendTyping" in message.channel) void message.channel.sendTyping().catch(() => {});
    };
    typing();
    const timer = setInterval(typing, TYPING_INTERVAL_MS);
    try {
      if (text && !(await isSafe(text))) {
        await send(message, NOTICES.blocked);
        done("blocked", "input");
        return;
      }
      const old = histories.get(message.channelId);
      const history = old && now() - old.at < HISTORY_TTL_MS ? old.messages : [];
      const name = message.member?.displayName ?? message.author.displayName;
      const asked: LlmMessage = {
        role: "user",
        content: `${await quotedOwnMessage(message, botId, history)}${name}: ${text || "（名前を呼んだだけ）"}`,
      };
      const reply = cleanReply(
        await llm([{ role: "system", content: systemPrompt }, ...history, asked]),
      );
      if (!reply) throw new Error("LLM の返事が空でした");
      if (!(await isSafe(reply))) {
        await send(message, NOTICES.blocked);
        done("blocked", "output");
        return;
      }
      await send(message, reply);
      histories.delete(message.channelId);
      histories.set(message.channelId, {
        at: now(),
        messages: [...history, asked, { role: "assistant" as const, content: reply }].slice(
          -HISTORY_EXCHANGES * 2,
        ),
      });
      if (histories.size > HISTORY_CHANNELS) histories.delete(histories.keys().next().value!);
      done("ok");
    } catch (err) {
      done("error", err instanceof Error ? err.message : String(err));
      const limited = err instanceof LlmError && err.status === 429;
      await send(message, limited ? NOTICES.rateLimited : NOTICES.failed).catch(() => {});
    } finally {
      clearInterval(timer);
    }
  }

  return async function onMessage(message: Message): Promise<void> {
    const botId = message.client.user.id;
    // 人からの、Bot 本人へのメンション (通知ありの返信を含む) だけに反応する。
    // @everyone・@here・ロールへのメンションには反応しない。
    if (message.author.bot || message.system || message.webhookId || !message.inGuild()) return;
    if (!message.mentions.users.has(botId)) return;
    const text = plainText(message, botId);
    const reject = async (kind: keyof typeof NOTICES, status: ChatLog["status"]) => {
      log({ message, text: text.slice(0, INPUT_MAX_CHARS), status, detail: kind, ms: 0 });
      await notice(message, kind).catch((err) => console.warn("[chat] notice failed:", err));
    };
    if ([...text].length > INPUT_MAX_CHARS) return reject("tooLong", "rejected");
    if (busyUsers.has(message.author.id) || pending >= MAX_PENDING)
      return reject("busy", "queue_full");
    const limited = take();
    if (limited) return reject(limited, "rejected");

    pending++;
    busyUsers.add(message.author.id);
    // 同じチャンネルは 1 件ずつ (会話の順番が入れ替わらないように)
    const key = message.channelId;
    const run = (tails.get(key) ?? Promise.resolve())
      .then(() => answer(message, botId, text))
      .catch((err) => console.error("[chat]", err))
      .finally(() => {
        pending--;
        busyUsers.delete(message.author.id);
        if (tails.get(key) === run) tails.delete(key);
      });
    tails.set(key, run);
    await run;
  };
}
