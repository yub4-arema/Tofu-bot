// Discord で Bot にメンション (返信を含む) すると、トウフの口調で文字の返事をする。
// 返事は OpenAI 互換の Chat Completions API で書く。認証情報 (CHAT_API_USER / CHAT_API_PASS、CHAT_AUTH_HEADER、または CHAT_API_KEY) がなければこの機能は動かない。
import { MessageFlags, type Message } from "discord.js";

export type ChatConfig = {
  baseUrl: string;
  apiKey?: string;
  authHeader?: string;
  model: string;
  fallbackModels: string[];
  reasoningEffort: string;
  temperature?: number;
  topP?: number;
  presencePenalty?: number;
  maxTokens?: number;
  dailyLimit: number;
  perMinute: number;
};

export type LlmMessage = { role: "system" | "user" | "assistant"; content: string };

export type LlmAttempt = {
  model: string;
  ok: boolean;
  ms: number;
  error?: string;
};

export type LlmMeta = {
  model: string;
  fallback: boolean;
  attempts: LlmAttempt[];
};

export type LlmResult = {
  text: string;
  meta: LlmMeta;
};

export type Llm = ((messages: LlmMessage[]) => Promise<string>) & {
  callWithMeta?: (messages: LlmMessage[]) => Promise<LlmResult>;
};

export type ChatLog = {
  message: Message;
  text: string;
  reply?: string;
  status: "ok" | "blocked" | "rejected" | "queue_full" | "error";
  model?: string;
  fallback?: boolean;
  detail?: string;
  ms: number;
};

export const DEFAULT_CHAT_BASE_URL = "http://172.21.83.161:5806/v1";
export const DEFAULT_CHAT_MODEL = "gemma4:12b";
export const DEFAULT_FALLBACK_MODELS: readonly string[] = [];
export const DEFAULT_CHAT_REASONING_EFFORT = "none";

const INPUT_MAX_CHARS = 500;
const REPLY_MAX_CHARS = 1900;
const HISTORY_EXCHANGES = 6;
const HISTORY_TTL_MS = 30 * 60 * 1000;
const HISTORY_CHANNELS = 100;
const MAX_PENDING = 5;
const NOTICE_INTERVAL_MS = 60 * 1000;
const TYPING_INTERVAL_MS = 8 * 1000;
export const LLM_TIMEOUT_MS = 150 * 1000;
export const LLM_ATTEMPT_MAX_MS = 60 * 1000;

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

const optionalNumber = (value: string | undefined, fallback: number | undefined) => {
  if (value === undefined) return fallback;
  const trimmed = value.trim();
  if (!trimmed) return undefined;
  const n = Number(trimmed);
  return Number.isFinite(n) ? n : fallback;
};

const optionalPositiveInt = (value: string | undefined) => {
  const trimmed = value?.trim();
  if (!trimmed) return undefined;
  const n = Number(trimmed);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : undefined;
};

function resolveAuthHeader(env: Record<string, string | undefined>) {
  const custom = env.CHAT_AUTH_HEADER?.trim();
  const user = env.CHAT_API_USER?.trim();
  const pass = env.CHAT_API_PASS?.trim();
  const apiKey = env.CHAT_API_KEY?.trim() ?? "";

  if (custom) return { apiKey, authHeader: custom };
  if (user && pass) {
    const encoded = Buffer.from(`${user}:${pass}`, "utf8").toString("base64");
    return { apiKey, authHeader: `Basic ${encoded}` };
  }
  if (apiKey) return { apiKey, authHeader: `Bearer ${apiKey}` };
  return undefined;
}

function parseFallbackModels(primary: string, raw: string | undefined): string[] {
  const list =
    raw === undefined
      ? [...DEFAULT_FALLBACK_MODELS]
      : raw
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
  const seen = new Set<string>([primary]);
  const out: string[] = [];
  for (const model of list) {
    if (seen.has(model)) continue;
    seen.add(model);
    out.push(model);
  }
  return out;
}

export function chatConfig(env: Record<string, string | undefined>): ChatConfig | undefined {
  const auth = resolveAuthHeader(env);
  if (!auth) return undefined;
  const baseUrl = (env.CHAT_BASE_URL?.trim() || DEFAULT_CHAT_BASE_URL).replace(/\/+$/, "");
  const isGoogle = baseUrl.includes("generativelanguage.googleapis.com");
  const model = env.CHAT_MODEL?.trim() || DEFAULT_CHAT_MODEL;
  return {
    ...(auth.apiKey ? { apiKey: auth.apiKey } : {}),
    authHeader: auth.authHeader,
    baseUrl,
    model,
    fallbackModels: parseFallbackModels(model, env.CHAT_FALLBACK_MODELS),
    reasoningEffort: (env.CHAT_REASONING_EFFORT ?? DEFAULT_CHAT_REASONING_EFFORT).trim(),
    temperature: optionalNumber(env.CHAT_TEMPERATURE, 0.8),
    topP: optionalNumber(env.CHAT_TOP_P, 0.9),
    presencePenalty: optionalNumber(env.CHAT_PRESENCE_PENALTY, isGoogle ? undefined : 0.6),
    maxTokens: optionalPositiveInt(env.CHAT_MAX_TOKENS),
    dailyLimit: positive(env.CHAT_DAILY_LIMIT, 60),
    perMinute: positive(env.CHAT_PER_MINUTE, 10),
  };
}

/**
 * モデルごとに OpenAI 互換エンドポイントへ送る reasoning_effort を決める。
 * - Ollama の gemma4 系 (gemma4:12b など) は "none" で思考を完全にオフにできる。
 * - Google AI Studio の Gemma 4 系 (gemma-4-31b-it / gemma-4-26b-a4b-it) は "minimal" のみ受け付ける ("low" / "none" は 400)。
 * - Gemini 3.5 Flash Lite も "none" は 400 になるため、実測で最小・最速の "minimal" に寄せる。
 */
export function reasoningEffortForModel(
  model: string,
  configuredEffort: string,
): string | undefined {
  const effort = configuredEffort.trim().toLowerCase();
  if (!effort) return undefined;
  const normalized = model.trim().toLowerCase();
  if (normalized.startsWith("gemma-4")) return "minimal";
  if (normalized.startsWith("gemini-") && effort === "none") return "minimal";
  return effort;
}

export class LlmError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export type LlmOptions = {
  totalTimeoutMs?: number;
  attemptMaxMs?: number;
  now?: () => number;
  onFallback?: (info: { from: string; to: string; error: string; ms: number }) => void;
};

function describeAttemptError(err: unknown): string {
  if (err instanceof LlmError) return `HTTP ${err.status}`;
  if (err instanceof Error) {
    if (err.name === "TimeoutError") return "timeout";
    if (err.message === "LLM の返事が空でした") return "empty";
    return err.message || err.name;
  }
  return String(err);
}

/**
 * 既定のモデルを試し、429 / 5xx (503 など) / タイムアウト / 通信エラー / 空応答なら
 * fallbackModels へ順にフォールバックする。単一モデル時のみ 5xx と非タイムアウト通信エラーを 1 回再試行する。
 */
export function createLlm(
  config: ChatConfig,
  fetchImpl: typeof fetch = fetch,
  options: LlmOptions = {},
): Llm {
  const totalTimeoutMs = options.totalTimeoutMs ?? LLM_TIMEOUT_MS;
  const attemptMaxMs = options.attemptMaxMs ?? LLM_ATTEMPT_MAX_MS;
  const now = options.now ?? Date.now;
  const onFallback =
    options.onFallback ??
    (({ from, to, error, ms }) =>
      console.warn(`[chat] fallback: ${from} failed (${error}, ${ms}ms), trying ${to}`));

  const models = [
    config.model,
    ...parseFallbackModels(config.model, config.fallbackModels.join(",")),
  ];
  const authHeader =
    config.authHeader?.trim() || (config.apiKey?.trim() ? `Bearer ${config.apiKey.trim()}` : "");

  // parseFallbackModels は empty を [] にするが、config.fallbackModels が既に空でも primary だけ残る
  const requestOnce = async (model: string, messages: LlmMessage[], timeoutMs: number) => {
    const effort = reasoningEffortForModel(model, config.reasoningEffort);
    const thinking = effort !== undefined && effort !== "none";
    const maxTokens = config.maxTokens ?? (thinking ? 4096 : 800);
    const res = await fetchImpl(`${config.baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(authHeader ? { Authorization: authHeader } : {}),
      },
      body: JSON.stringify({
        model,
        messages,
        // 思考の分も max_tokens に含まれるので、考えさせるときは多めにする
        max_tokens: maxTokens,
        ...(config.temperature !== undefined ? { temperature: config.temperature } : {}),
        ...(config.topP !== undefined ? { top_p: config.topP } : {}),
        ...(config.presencePenalty !== undefined
          ? { presence_penalty: config.presencePenalty }
          : {}),
        ...(effort ? { reasoning_effort: effort } : {}),
      }),
      signal: AbortSignal.timeout(Math.max(1, timeoutMs)),
    });
    if (!res.ok) throw new LlmError(res.status, `LLM が HTTP ${res.status} を返しました`);
    const data = (await res.json()) as { choices?: Array<{ message?: { content?: string } }> };
    const content = data.choices?.[0]?.message?.content ?? "";
    if (!cleanReply(content)) throw new Error("LLM の返事が空でした");
    return content;
  };

  const call = async (messages: LlmMessage[]): Promise<LlmResult> => {
    const deadline = now() + totalTimeoutMs;
    const attempts: LlmAttempt[] = [];
    let lastErr: unknown;
    let allRateLimited = true;

    for (let i = 0; i < models.length; i++) {
      const model = models[i];
      const remainingMs = deadline - now();
      if (remainingMs <= 0) {
        lastErr = new DOMException("LLM 全体のタイムアウトに達しました", "TimeoutError");
        allRateLimited = false;
        break;
      }
      const remainingModels = models.length - i;
      const timeoutMs =
        remainingModels === 1
          ? remainingMs
          : Math.min(attemptMaxMs, Math.max(1, Math.floor(remainingMs / remainingModels)));
      const t0 = now();
      try {
        let text: string;
        if (models.length === 1) {
          try {
            text = await requestOnce(model, messages, timeoutMs);
          } catch (err) {
            const retry =
              err instanceof LlmError
                ? err.status >= 500
                : (err as Error).name !== "TimeoutError" &&
                  (err as Error).message !== "LLM の返事が空でした";
            const left = deadline - now();
            if (!retry || left <= 0) throw err;
            text = await requestOnce(model, messages, left);
          }
        } else {
          text = await requestOnce(model, messages, timeoutMs);
        }
        attempts.push({ model, ok: true, ms: Math.max(0, Math.round(now() - t0)) });
        return { text, meta: { model, fallback: i > 0, attempts } };
      } catch (err) {
        if (
          err instanceof LlmError &&
          (err.status === 400 || err.status === 401 || err.status === 403)
        ) {
          throw err;
        }
        const ms = Math.max(0, Math.round(now() - t0));
        const error = describeAttemptError(err);
        attempts.push({ model, ok: false, ms, error });
        lastErr = err;
        if (!(err instanceof LlmError && err.status === 429)) allRateLimited = false;
        if (i + 1 < models.length) {
          onFallback({ from: model, to: models[i + 1], error, ms });
        }
      }
    }

    if (models.length === 1) throw lastErr;
    const summary = attempts.map((a) => `${a.model}(${a.error})`).join(" -> ");
    const message = `すべてのモデルが失敗しました: ${summary}`;
    if (allRateLimited || (lastErr instanceof LlmError && lastErr.status === 429)) {
      throw new LlmError(429, message);
    }
    if (lastErr instanceof LlmError) throw new LlmError(lastErr.status, message);
    throw new Error(message);
  };

  const llm: Llm = async (messages) => (await call(messages)).text;
  llm.callWithMeta = call;
  return llm;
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
    const done = (status: ChatLog["status"], detail?: string, meta?: LlmMeta, reply?: string) =>
      log({
        message,
        text,
        ...(reply !== undefined ? { reply } : {}),
        status,
        model: meta?.model,
        fallback: meta?.fallback,
        detail,
        ms: now() - startedAt,
      });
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
      const llmMessages: LlmMessage[] = [
        { role: "system", content: systemPrompt },
        ...history,
        asked,
      ];
      const result = llm.callWithMeta
        ? await llm.callWithMeta(llmMessages)
        : { text: await llm(llmMessages), meta: undefined };
      const reply = cleanReply(result.text);
      if (!reply) throw new Error("LLM の返事が空でした");
      if (!(await isSafe(reply))) {
        await send(message, NOTICES.blocked);
        done("blocked", "output", result.meta);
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
      const detail = result.meta
        ? result.meta.fallback
          ? `fallback:${result.meta.attempts
              .map((a) => `${a.model}:${a.ok ? `${a.ms}ms` : a.error}`)
              .join("->")}`
          : `model:${result.meta.model}`
        : undefined;
      done("ok", detail, result.meta, reply);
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
