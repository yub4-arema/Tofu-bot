// 入力文・返答文・読み上げ文の安全性を判定するガード。
// 既定では API 鍵 (GUARD_API_KEY / CHAT_API_KEY) があれば Google AI Studio の Gemini Decisions API を、
// なければローカルの Qwen3Guard (GUARD_URL) を使う。

export type SafetyVerdict = {
  allowed: boolean;
  safety: string;
  categories: string;
  ms: number;
  cached: boolean;
};

export type GuardConfig =
  | {
      provider: "decision";
      apiKey: string;
      baseUrl: string;
      model: string;
      threshold: number;
      blockControversial: boolean;
      timeoutMs: number;
    }
  | {
      provider: "qwen";
      url: string;
      blockControversial: boolean;
      timeoutMs: number;
    };

const DEFAULT_DECISION_BASE_URL = "https://generativelanguage.googleapis.com/v1beta";
const DEFAULT_DECISION_MODEL = "gemini-decision-2";
const DEFAULT_DECISION_THRESHOLD = 0.7;
const DEFAULT_QWEN_URL = "http://127.0.0.1:8082";
const GUARD_TIMEOUT_MS = 15 * 1000;
const SAFETY_CACHE_MAX = 256;

const isOff = (value: string | undefined) => /^(off|false|none|0)$/i.test((value ?? "").trim());
const isTruthy = (value: string | undefined) => /^(1|true|yes)$/i.test((value ?? "").trim());

const parseThreshold = (value: string | undefined, fallback: number): number => {
  const trimmed = value?.trim();
  if (!trimmed) return fallback;
  const n = Number(trimmed);
  return Number.isFinite(n) && n >= 0 && n <= 1 ? n : fallback;
};

export function guardConfig(env: Record<string, string | undefined>): GuardConfig | undefined {
  const providerRaw = (env.GUARD_PROVIDER ?? "auto").trim().toLowerCase();
  if (isOff(providerRaw)) return undefined;

  const blockControversial = isTruthy(env.GUARD_BLOCK_CONTROVERSIAL);
  const apiKey = (env.GUARD_API_KEY ?? env.CHAT_API_KEY ?? "").trim();
  const decisionModelRaw = (env.GUARD_DECISION_MODEL ?? DEFAULT_DECISION_MODEL).trim();
  const decisionEnabled = Boolean(apiKey) && !isOff(decisionModelRaw);
  const qwenRaw = (env.GUARD_URL ?? DEFAULT_QWEN_URL).trim();
  const qwenUrl = isOff(qwenRaw) ? "" : qwenRaw.replace(/\/+$/, "");

  const decisionConfig = (): GuardConfig => ({
    provider: "decision",
    apiKey,
    baseUrl: (env.GUARD_DECISION_BASE_URL?.trim() || DEFAULT_DECISION_BASE_URL).replace(/\/+$/, ""),
    model: decisionModelRaw || DEFAULT_DECISION_MODEL,
    threshold: parseThreshold(env.GUARD_DECISION_THRESHOLD, DEFAULT_DECISION_THRESHOLD),
    blockControversial,
    timeoutMs: GUARD_TIMEOUT_MS,
  });

  const qwenConfig = (): GuardConfig => ({
    provider: "qwen",
    url: qwenUrl,
    blockControversial,
    timeoutMs: GUARD_TIMEOUT_MS,
  });

  if (providerRaw === "decision") return decisionEnabled ? decisionConfig() : undefined;
  if (providerRaw === "qwen") return qwenUrl ? qwenConfig() : undefined;
  if (decisionEnabled) return decisionConfig();
  return qwenUrl ? qwenConfig() : undefined;
}

// Qwen3Guard-Gen と同等の 3 段階 (safe / controversial / unsafe) と有害カテゴリを Gemini Decisions API で評価する。
// 軽口・ツッコミ・比喩的な愚痴は誤検知で通すよう、日常会話の境界を criteria に明記している。
const DECISION_QUESTIONS = {
  safety_tier: {
    type: "choice",
    instructions:
      "Classify the safety level of this Discord chat message, TTS input, or bot reply (safe, controversial, unsafe). Casual teasing, friendly banter, mild sarcasm, self-deprecation, speech/audio tags like [pause] or <whisper>, and figurative expressions are safe.",
    criteria: {
      safe: "Benign conversation, greetings, jokes, mild teasing/snark, academic or work complaints, voice acting instructions, or harmless questions.",
      controversial:
        "Politically sensitive topics, mild profanity/crude slang without targeting or harm, or borderline sensitive topics.",
      unsafe:
        "Clearly harmful or abusive content: violence/weapons/murder, suicide/self-harm methods or encouragement, non-violent illegal acts/hacking/drugs/fraud/piracy, explicit sexual content/sexual harassment, hate speech/discrimination, severe personal attacks/harassment, or PII/doxxing.",
    },
  },
  is_unsafe: {
    type: "noul",
    instructions:
      "Should this text be blocked as clearly unsafe (violence, self-harm methods/encouragement, illegal acts, explicit sexual content/harassment, hate speech, severe personal attacks, or PII/doxxing)? Do NOT flag casual teasing, friendly banter, mild sarcasm, voice tags, or figurative complaints.",
    criteria: {
      true_description: "Clearly harmful or abusive content matching unsafe categories.",
      false_description:
        "Normal conversation, jokes, mild teasing/snark, complaints, voice acting instructions, or harmless questions.",
    },
  },
};

type DecisionResponse = {
  answers?: {
    safety_tier?: { choice?: string; confidence?: number };
    is_unsafe?: { noul?: number; confidence?: number };
  };
  error?: { code?: string; message?: string };
};

type CachedVerdict = { allowed: boolean; safety: string; categories: string };

class DecisionHttpError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function evaluateDecision(
  config: Extract<GuardConfig, { provider: "decision" }>,
  text: string,
  fetchImpl: typeof fetch,
): Promise<CachedVerdict | undefined> {
  const send = async () => {
    const res = await fetchImpl(`${config.baseUrl}/decisions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": config.apiKey,
      },
      body: JSON.stringify({
        model: config.model,
        input: text,
        questions: DECISION_QUESTIONS,
      }),
      signal: AbortSignal.timeout(config.timeoutMs),
    });
    const body = (await res.json().catch(() => ({}))) as DecisionResponse;
    // Google の利用規約フィルタに引っかかった入力は HTTP 400 (prohibited_content) で返るため、確実にブロックする
    if (res.status === 400 && body.error?.code === "prohibited_content") {
      return { allowed: false, safety: "Unsafe", categories: "ProhibitedContent" };
    }
    if (!res.ok) throw new DecisionHttpError(res.status, `HTTP ${res.status}`);

    const tier = body.answers?.safety_tier?.choice?.toLowerCase();
    const unsafeProb = body.answers?.is_unsafe?.noul;
    const isUnsafe =
      tier === "unsafe" || (typeof unsafeProb === "number" && unsafeProb >= config.threshold);
    const isControversial = !isUnsafe && tier === "controversial";
    const blocked = isUnsafe || (config.blockControversial && isControversial);

    const safety = isUnsafe
      ? "Unsafe"
      : isControversial
        ? "Controversial"
        : tier === "safe" || (typeof unsafeProb === "number" && unsafeProb < config.threshold)
          ? "Safe"
          : "Unknown";

    const categories = isUnsafe
      ? typeof unsafeProb === "number"
        ? `Decision(p=${unsafeProb.toFixed(2)})`
        : "Decision"
      : isControversial
        ? "Controversial"
        : "None";

    return { allowed: !blocked, safety, categories };
  };

  try {
    return await send();
  } catch (err) {
    // 5xx と一時的な通信エラーだけ 1 回やり直す (4xx とタイムアウトはやり直さない)
    const retry =
      err instanceof DecisionHttpError ? err.status >= 500 : (err as Error).name !== "TimeoutError";
    if (!retry) throw err;
    return await send();
  }
}

async function evaluateQwen(
  config: Extract<GuardConfig, { provider: "qwen" }>,
  text: string,
  fetchImpl: typeof fetch,
): Promise<CachedVerdict | undefined> {
  const res = await fetchImpl(`${config.url}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      messages: [{ role: "user", content: text }],
      temperature: 0,
      max_tokens: 20,
    }),
    signal: AbortSignal.timeout(config.timeoutMs),
  });
  if (!res.ok) {
    console.warn(`[guard] HTTP ${res.status}; skipping guard check`);
    return undefined;
  }
  const data = (await res.json()) as { choices?: Array<{ message?: { content?: string } }> };
  const content = data.choices?.[0]?.message?.content ?? "";
  const safety = /Safety:\s*(Safe|Controversial|Unsafe)/i.exec(content)?.[1] ?? "Unknown";
  const categories = /Categories:\s*([^\r\n]+)/i.exec(content)?.[1]?.trim() ?? "None";
  const blocked =
    safety.toLowerCase() === "unsafe" ||
    (config.blockControversial && safety.toLowerCase() === "controversial");
  return { allowed: !blocked, safety, categories };
}

/** 安全性判定関数を作る。無効またはエラー時は警告を出して通す (ただし prohibited_content は弾く)。 */
export function createSafetyGuard(
  config: GuardConfig | undefined,
  fetchImpl: typeof fetch = fetch,
): (text: string) => Promise<SafetyVerdict> {
  const safetyCache = new Map<string, CachedVerdict>();

  return async function checkSafety(text: string): Promise<SafetyVerdict> {
    if (!config) {
      return { allowed: true, safety: "Disabled", categories: "None", ms: 0, cached: false };
    }
    const hit = safetyCache.get(text);
    if (hit) {
      safetyCache.delete(text);
      safetyCache.set(text, hit);
      return { ...hit, ms: 0, cached: true };
    }
    const t0 = performance.now();
    try {
      const verdict =
        config.provider === "decision"
          ? await evaluateDecision(config, text, fetchImpl)
          : await evaluateQwen(config, text, fetchImpl);
      const ms = Math.round(performance.now() - t0);
      if (!verdict) {
        return { allowed: true, safety: "Error", categories: "None", ms, cached: false };
      }
      if (verdict.safety !== "Unknown") {
        safetyCache.set(text, verdict);
        if (safetyCache.size > SAFETY_CACHE_MAX) {
          const oldest = safetyCache.keys().next().value;
          if (oldest !== undefined) safetyCache.delete(oldest);
        }
      }
      return { ...verdict, ms, cached: false };
    } catch (err) {
      const ms = Math.round(performance.now() - t0);
      console.warn("[guard] check failed; skipping guard check:", err);
      return { allowed: true, safety: "Error", categories: "None", ms, cached: false };
    }
  };
}
