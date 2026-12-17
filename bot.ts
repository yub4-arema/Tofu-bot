// トウフの声を作って、チャットに音声ファイルとして返す Discord Bot。
// Bot にメンションすると、トウフの口調で文字の返事もする (chat.ts)。
// ボイスチャンネルには入らない。合成は Irodori-TTS v5 Small CPU サーバー (irodori_v5_server.py) に任せる。
// Node 26 が型を取り除いて直接実行する。ビルドは要らない (型の確認は `npm run check`)。
import { spawn } from "node:child_process";
import { appendFile } from "node:fs/promises";
import { readFileSync, statSync } from "node:fs";
import {
  ApplicationCommandType,
  ChannelType,
  Client,
  ContextMenuCommandBuilder,
  EmbedBuilder,
  GatewayIntentBits,
  Options,
  PermissionFlagsBits,
  SlashCommandBuilder,
  type SlashCommandIntegerOption,
  type SlashCommandNumberOption,
  type SlashCommandStringOption,
  type ChatInputCommandInteraction,
  type MessageContextMenuCommandInteraction,
} from "discord.js";
import { chatConfig, createChat, createLlm, type ChatLog } from "./chat.ts";

// 会話の設定 (API の鍵など) は .env とは別の chat.env に置ける。.env に同じ名前があれば .env が優先。
try {
  process.loadEnvFile(new URL("./chat.env", import.meta.url));
} catch (err) {
  if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err;
}

type Interaction = ChatInputCommandInteraction | MessageContextMenuCommandInteraction;
type AudioFile = { attachment: Buffer; name: string };

const TOKEN = process.env.DISCORD_TOKEN;
const APP_ID = process.env.APP_ID;
const GUILD_ID = process.env.GUILD_ID;
const TTS_URL = (process.env.SPEECHCPP_BASE_URL || "http://127.0.0.1:8081").replace(/\/+$/, "");
const GUARD_RAW = (process.env.GUARD_URL ?? "http://127.0.0.1:8082").trim();
const GUARD_URL = /^(off|false|none|0)$/i.test(GUARD_RAW) ? "" : GUARD_RAW.replace(/\/+$/, "");
const GUARD_BLOCK_CONTROVERSIAL = /^(1|true|yes)$/i.test(
  process.env.GUARD_BLOCK_CONTROVERSIAL || "",
);
const GUARD_TIMEOUT_MS = 15 * 1000;
const MAX_CHARS = Number(process.env.MAX_CHARS || 100);
const MAX_QUEUE = Number(process.env.MAX_QUEUE || 5);
const COMMAND_LOG_RAW = (process.env.COMMAND_LOG_PATH ?? "commands.jsonl").trim();
const COMMAND_LOG_PATH = /^(off|false|none|0)$/i.test(COMMAND_LOG_RAW)
  ? ""
  : new URL(COMMAND_LOG_RAW, import.meta.url);
const SAFETY_CACHE_MAX = 256;
const AUDIO_CACHE_MAX_ITEMS = 64;
const AUDIO_CACHE_MAX_BYTES = 8 * 1024 * 1024; // 8 MiB
// /speak を管理者以外にも許す人・ロールの ID (カンマ区切り)。サーバーの「管理者」権限があれば不要。
const ids = (value: string | undefined) =>
  new Set(
    (value || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
  );
const ADMIN_USER_IDS = ids(process.env.ADMIN_USER_IDS);
const ADMIN_ROLE_IDS = ids(process.env.ADMIN_ROLE_IDS);
const SYNTH_TIMEOUT_MS = 10 * 60 * 1000;
if (!TOKEN || !APP_ID) throw new Error("DISCORD_TOKEN と APP_ID が .env にありません。");

const MENU_NAME = "トウフの声にする";

type EmotionPreset = {
  style: string;
  tag?: string;
  scope?: "whisper" | "soft" | "slow" | "fast" | "forceful";
};

// /say と /speak の emotion。v5 はテキスト側のタグと Style caption を併用すると感情がしっかり乗る。
const EMOTIONS: Record<string, EmotionPreset> = {
  嬉しい: { tag: "[cheerful, bright]", style: "嬉しそうに明るく弾むように話す" },
  楽しい: {
    tag: "[playful, cheerful, soft breathy chuckle]",
    style: "楽しそうに少し笑いながら軽快に話す",
  },
  怒り: { tag: "[pouting, annoyed]", style: "少し拗ねてぷんぷんしながら話す" },
  悲しい: { tag: "[sad, soft, breathy]", style: "悲しそうに沈んだ声でゆっくり話す" },
  驚き: { tag: "[surprised, quick gasp]", style: "驚いて少し高めの声で勢いよく話す" },
  焦り: { tag: "[flustered, hurried]", style: "少し慌てて焦りながら早口で話す" },
  得意げ: { tag: "[smug, playful, teasing]", style: "少し得意げに可愛くからかうように話す" },
  呆れ: { tag: "[weary, exasperated, soft breathy sigh]", style: "少し脱力してため息まじりに話す" },
  ささやき: {
    scope: "whisper",
    tag: "[hushed, breathy]",
    style: "ささやくように小さな息まじりの声で話す",
  },
  優しい: { tag: "[gentle, warm, soft]", style: "優しく穏やかに温かく話す" },
  眠い: { tag: "[sleepy, soft, slow]", style: "眠そうにぽわぽわとゆっくり話す" },
};

const QUALITY_STEPS: Record<string, number> = {
  高速: 8,
  標準: 10,
  高品質: 16,
};

type TtsOptions = {
  emotion?: string;
  style?: string;
  speed?: number;
  voiceDesign?: string;
  quality?: string;
  seed?: number;
};

const emotionOption = (o: SlashCommandStringOption) =>
  o
    .setName("emotion")
    .setDescription("話し方の感情プリセット（省略すると、ふつう）")
    .addChoices(...Object.keys(EMOTIONS).map((name) => ({ name, value: name })));

const styleOption = (o: SlashCommandStringOption) =>
  o
    .setName("style")
    .setDescription("話し方の自由指示（例: 落ち着いたナレーション風に、早口で元気に）")
    .setMaxLength(200);

const speedOption = (o: SlashCommandNumberOption) =>
  o
    .setName("speed")
    .setDescription("話す速さ（0.5〜2.0、既定: 1.0。1.2で速め、0.8でゆっくり）")
    .setMinValue(0.5)
    .setMaxValue(2.0);

const voiceDesignOption = (o: SlashCommandStringOption) =>
  o
    .setName("voice_design")
    .setDescription("声質を文章で指定（省略するとトウフの声。例: 低めの落ち着いた男性の声）")
    .setMaxLength(200);

const qualityOption = (o: SlashCommandStringOption) =>
  o
    .setName("quality")
    .setDescription("生成の速さと品質（既定: 標準）")
    .addChoices(
      { name: "高速 (8ステップ)", value: "高速" },
      { name: "標準 (10ステップ・おすすめ)", value: "標準" },
      { name: "高品質 (16ステップ)", value: "高品質" },
    );

const seedOption = (o: SlashCommandIntegerOption) =>
  o
    .setName("seed")
    .setDescription("抑揚のランダム種（省略: 1。別の数字にすると同じ文でも話し方が変わる）")
    .setMinValue(0)
    .setMaxValue(2147483647);

const TTS_HELP_TEXT = [
  "**Irodori-TTS v5 音声コマンドガイド**",
  "",
  "**基本コマンド**",
  "- `/say text:` — 文章をトウフの声で読み上げる（右クリック「トウフの声にする」も可）",
  "- `/speak text:` — 【管理者】Bot の発言として投稿＋読み上げ（`｜表記《読み》` で読み指定可）",
  "",
  "**使えるオプション (`/say`・`/speak` 共通)**",
  "- `emotion`: 感情プリセット（嬉しい / 楽しい / 怒り / 悲しい / 驚き / 焦り / 得意げ / 呆れ / ささやき / 優しい / 眠い）",
  "- `style`: 話し方の自由指示（日本語・英語どちらも可。例: `落ち着いたナレーション風に`）",
  "- `speed`: 話速 `0.5`〜`2.0`（既定 `1.0`）",
  "- `seed`: 抑揚のシード値（数値を変えると別テイクになる）",
  "",
  "**文章の中にそのまま書ける v5 タグ**",
  "- 動作・息遣い (英語): `[pause]` `[soft breathy giggle]` `[breathy sigh]` `[sharp gasp]` `[soft inhalation]`",
  "- 話し方指定 (英語): `[cheerful, bright]` `[shy, hesitant]` `[teasing, playful]` `[calm, gentle]`",
  "- 範囲タグ: `<whisper>ささやき</whisper>` `<soft>優しく</soft>` `<fast>早口</fast>` `<slow>ゆっくり</slow>` `<emphasis>強調</emphasis>` `<forceful>力強く</forceful>`",
  "- 例: `[soft breathy giggle]そんなこと、<whisper>誰にも言わないでね</whisper>。[pause]約束だよ！`",
].join("\n");

const commands = [
  new SlashCommandBuilder()
    .setName("say")
    .setDescription("トウフの声で読み上げた音声を作ります (Irodori-TTS v5)")
    .addStringOption((o) =>
      o
        .setName("text")
        .setDescription(`読む文章（${MAX_CHARS}文字まで。[pause]や<whisper>…</whisper>タグ対応）`)
        .setRequired(true)
        .setMaxLength(500),
    )
    .addStringOption(emotionOption)
    .addStringOption(styleOption)
    .addNumberOption(speedOption)
    .addIntegerOption(seedOption),
  new SlashCommandBuilder()
    .setName("speak")
    .setDescription("【管理者】Bot に好きな発言をさせます")
    .setDefaultMemberPermissions(PermissionFlagsBits.Administrator)
    .addStringOption((o) =>
      o
        .setName("text")
        .setDescription("発言する文章。｜表記《読み》で読み方指定、v5タグも使用可")
        .setRequired(true)
        .setMaxLength(2000),
    )
    .addChannelOption((o) =>
      o
        .setName("channel")
        .setDescription("発言するチャンネル（省略すると、このチャンネル）")
        .addChannelTypes(ChannelType.GuildText, ChannelType.GuildAnnouncement),
    )
    .addBooleanOption((o) => o.setName("voice").setDescription("音声もつける（既定: つける）"))
    .addStringOption(emotionOption)
    .addStringOption(styleOption)
    .addNumberOption(speedOption)
    .addIntegerOption(seedOption),
  new SlashCommandBuilder()
    .setName("tts-help")
    .setDescription("音声合成オプションと v5 タグの使い方を表示します"),
  new ContextMenuCommandBuilder().setName(MENU_NAME).setType(ApplicationCommandType.Message),
].map((c) => c.toJSON());

// 読み替え辞書（任意）。bot.ts と同じ場所の readings.json: {"トウフ": "とうふ"} の形。
// ファイルの更新時刻が変わったときだけ読み直す。
const READINGS_URL = new URL("./readings.json", import.meta.url);
let cachedReadingsMtime = -1;
let cachedReadings: [string, string][] = [];
function readings(): [string, string][] {
  try {
    const mtime = statSync(READINGS_URL).mtimeMs;
    if (mtime === cachedReadingsMtime) return cachedReadings;
    const value: unknown = JSON.parse(readFileSync(READINGS_URL, "utf8"));
    cachedReadingsMtime = mtime;
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      cachedReadings = [];
    } else {
      cachedReadings = Object.entries(value)
        .filter((e): e is [string, string] => e[0].length > 0 && typeof e[1] === "string")
        .sort((a, b) => b[0].length - a[0].length);
    }
    return cachedReadings;
  } catch {
    cachedReadingsMtime = -1;
    cachedReadings = [];
    return cachedReadings;
  }
}

// Irodori-TTS v5 のインラインタグ ([pause], [soft breathy giggle], <whisper>…</whisper> 等)。
const V5_TAG_RE =
  /(\[[^\[\]\r\n]{1,120}\]|<\/?(?:whisper|emphasis|soft|fast|slow|stress|forceful)>)/g;

function stripV5Tags(s: string): string {
  return s.replace(V5_TAG_RE, "");
}

function hasV5Tags(s: string): boolean {
  V5_TAG_RE.lastIndex = 0;
  return V5_TAG_RE.test(s);
}

// 普通の絵文字や v5 インラインタグは残す。サーバー絵文字・メンション・URL は取り除く。
// 読み替え辞書 (readings.json) はタグ以外の本文にだけ適用する。
function toSpeechText(raw: string): string {
  let s = raw
    .replace(/<a?:\w+:\d+>/g, "") // サーバー絵文字
    .replace(/<[@#&!]+\d+>/g, "") // メンション
    .replace(/https?:\/\/\S+/g, ""); // URL
  const dict = readings();
  if (dict.length > 0) {
    s = s
      .split(V5_TAG_RE)
      .map((part, idx) => {
        if (idx % 2 === 1) return part; // v5 タグは触らない
        let out = part;
        for (const [word, reading] of dict) out = out.split(word).join(reading);
        return out;
      })
      .join("");
  }
  s = s.replace(/\s+/g, " ").trim();
  return /[\p{L}\p{N}]/u.test(stripV5Tags(s)) ? s : "";
}

// 合成は 1 本ずつ直列に処理する。
let tail: Promise<unknown> = Promise.resolve();
let waiting = 0;
function enqueue<T>(job: () => Promise<T>): Promise<T> {
  waiting++;
  const run = tail.then(job, job).finally(() => waiting--);
  tail = run.catch(() => {});
  return run;
}

// 読みが分かれる語を、文脈に合う読みのかなにする (reading_server.py)。使えなければ元のまま読む。
// v5 の [...] / <...> タグ部分はそのまま保護して本文だけ変換する。
const READING_URL = process.env.READING_URL || "http://127.0.0.1:8084";
async function disambiguatePlain(text: string): Promise<string> {
  if (!text.trim()) return text;
  try {
    const res = await fetch(READING_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: AbortSignal.timeout(3000),
    });
    const data = (await res.json()) as { text?: unknown };
    return typeof data.text === "string" && data.text ? data.text : text;
  } catch (err) {
    console.warn("[reading] failed; reading the text as is:", err);
    return text;
  }
}

async function disambiguate(text: string): Promise<string> {
  if (!hasV5Tags(text)) return disambiguatePlain(text);
  const parts = text.split(V5_TAG_RE);
  for (let i = 0; i < parts.length; i += 2) {
    if (parts[i]) parts[i] = await disambiguatePlain(parts[i]);
  }
  return parts.join("");
}

function applyEmotionAndStyle(
  text: string,
  opts: TtsOptions,
): { input: string; styleCaption?: string } {
  const preset = opts.emotion ? EMOTIONS[opts.emotion] : undefined;
  let input = text;
  // すでにユーザーが自前の v5 タグを書いている場合は本文タグを尊重し、未指定のときだけ感情タグを付与する。
  if (preset && !hasV5Tags(input)) {
    if (preset.tag) input = `${preset.tag}${input}`;
    if (preset.scope) input = `<${preset.scope}>${input}</${preset.scope}>`;
  }
  const styleParts = [preset?.style, opts.style?.trim()].filter(Boolean);
  const styleCaption = styleParts.length > 0 ? styleParts.join("。") : undefined;
  return { input, styleCaption };
}

function readTtsOptions(interaction: ChatInputCommandInteraction): TtsOptions {
  const emotion = interaction.options.getString("emotion") ?? undefined;
  const style = interaction.options.getString("style")?.trim() || undefined;
  const speed = interaction.options.getNumber("speed") ?? undefined;
  const voiceDesign = interaction.options.getString("voice_design")?.trim() || undefined;
  const quality = interaction.options.getString("quality") ?? undefined;
  const seed = interaction.options.getInteger("seed") ?? undefined;
  return { emotion, style, speed, voiceDesign, quality, seed };
}

function formatTtsSummary(opts: TtsOptions): string {
  const items: string[] = [];
  if (opts.emotion) items.push(`感情: ${opts.emotion}`);
  if (opts.style) items.push(`指示: ${opts.style}`);
  if (opts.speed !== undefined && opts.speed !== 1) items.push(`速さ: ${opts.speed}x`);
  if (opts.voiceDesign) items.push(`声: ${opts.voiceDesign}`);
  if (opts.quality && opts.quality !== "標準") items.push(`品質: ${opts.quality}`);
  if (opts.seed !== undefined && opts.seed !== 1) items.push(`seed: ${opts.seed}`);
  return items.length > 0 ? `\n-# ${items.join(" / ")}` : "";
}

async function synthesize(text: string, opts: TtsOptions = {}): Promise<Buffer> {
  text = await disambiguate(text);
  const { input, styleCaption } = applyEmotionAndStyle(text, opts);
  const payload: Record<string, unknown> = {
    input,
    voice: "tofu",
    seed: opts.seed ?? 1,
    response_format: "wav",
  };
  if (styleCaption) payload.instructions = styleCaption; // v5 の Style caption (サーバーは instructions も受ける)
  if (opts.speed !== undefined) payload.speed = opts.speed;

  const res = await fetch(`${TTS_URL}/v1/audio/speech`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(SYNTH_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`TTS サーバーが HTTP ${res.status} を返しました`);
  return Buffer.from(await res.arrayBuffer());
}

type SafetyVerdict = {
  allowed: boolean;
  safety: string;
  categories: string;
  ms: number;
  cached: boolean;
};
const safetyCache = new Map<string, { allowed: boolean; safety: string; categories: string }>();

// ローカルの Qwen3Guard-Gen-0.6B (llama-server) で読み上げテキストの安全性を判定する。
// GUARD_URL が無効、またはガードサーバーへ接続できない場合は警告だけ出して通す。
async function checkSafety(text: string): Promise<SafetyVerdict> {
  if (!GUARD_URL)
    return { allowed: true, safety: "Disabled", categories: "None", ms: 0, cached: false };
  const hit = safetyCache.get(text);
  if (hit) {
    // LRU 更新
    safetyCache.delete(text);
    safetyCache.set(text, hit);
    return { ...hit, ms: 0, cached: true };
  }
  const t0 = performance.now();
  try {
    const res = await fetch(`${GUARD_URL}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: text }],
        temperature: 0,
        max_tokens: 20,
      }),
      signal: AbortSignal.timeout(GUARD_TIMEOUT_MS),
    });
    const ms = Math.round(performance.now() - t0);
    if (!res.ok) {
      console.warn(`[guard] HTTP ${res.status}; skipping guard check`);
      return { allowed: true, safety: "Error", categories: "None", ms, cached: false };
    }
    const data = (await res.json()) as { choices?: Array<{ message?: { content?: string } }> };
    const content = data.choices?.[0]?.message?.content ?? "";
    const safety = /Safety:\s*(Safe|Controversial|Unsafe)/i.exec(content)?.[1] ?? "Unknown";
    const categories = /Categories:\s*([^\r\n]+)/i.exec(content)?.[1]?.trim() ?? "None";
    const blocked =
      safety.toLowerCase() === "unsafe" ||
      (GUARD_BLOCK_CONTROVERSIAL && safety.toLowerCase() === "controversial");
    const verdict = { allowed: !blocked, safety, categories };
    if (safety !== "Unknown") {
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
}

// wav → mp3 (スマホでも保存・再生しやすい形式)。ffmpeg が無い、または失敗したら null (wav のまま返す)。
function toMp3(wav: Buffer): Promise<Buffer | null> {
  return new Promise((resolve) => {
    const ff = spawn("ffmpeg", [
      ...["-v", "error", "-i", "pipe:0"],
      ...["-c:a", "libmp3lame", "-b:a", "96k", "-f", "mp3", "pipe:1"],
    ]);
    const out: Buffer[] = [];
    ff.stdout.on("data", (d: Buffer) => out.push(d));
    ff.on("error", () => resolve(null));
    ff.on("close", (code) => resolve(code === 0 && out.length ? Buffer.concat(out) : null));
    ff.stdin.on("error", () => {});
    ff.stdin.end(wav);
  });
}

// 長い文章を、1 回の合成で読める長さずつに分ける。
// 文末 (。！？改行) で切り、それでも長い文は読点、最後は文字数で切る。
// v5 タグ ([...], <...>) の途中で切らない。
const SPEAK_CHUNK_CHARS = Math.max(MAX_CHARS, Number(process.env.SPEAK_CHUNK_CHARS || 100));
function splitForSpeech(text: string): string[] {
  const spokenLen = (s: string) => [...stripV5Tags(s)].length;
  if (spokenLen(text) <= SPEAK_CHUNK_CHARS) return [text.trim()].filter(Boolean);
  const pieces = (s: string, pattern: RegExp): string[] => s.match(pattern) ?? [s];
  const units: string[] = [];
  for (const sentence of pieces(text, /[^。！？!?\n]+[。！？!?\n]*|[。！？!?\n]+/g)) {
    if (spokenLen(sentence) <= SPEAK_CHUNK_CHARS) {
      units.push(sentence);
      continue;
    }
    for (const clause of pieces(sentence, /[^、，,]+[、，,]*|[、，,]+/g)) {
      if (spokenLen(clause) <= SPEAK_CHUNK_CHARS) {
        units.push(clause);
        continue;
      }
      // タグを壊さないようにトークン単位で分割する
      const tokens = clause.split(V5_TAG_RE).filter(Boolean);
      let buf = "";
      for (const tok of tokens) {
        if (V5_TAG_RE.test(tok)) {
          V5_TAG_RE.lastIndex = 0;
          buf += tok;
          continue;
        }
        V5_TAG_RE.lastIndex = 0;
        for (const ch of [...tok]) {
          if (spokenLen(buf) >= SPEAK_CHUNK_CHARS) {
            units.push(buf);
            buf = "";
          }
          buf += ch;
        }
      }
      if (buf) units.push(buf);
    }
  }
  // 短い単位は、上限を超えない範囲でまとめる (合成の回数を減らす)
  const chunks: string[] = [];
  for (const unit of units) {
    const last = chunks.length - 1;
    if (last >= 0 && spokenLen(chunks[last]) + spokenLen(unit) <= SPEAK_CHUNK_CHARS)
      chunks[last] += unit;
    else chunks.push(unit);
  }
  return chunks.map((c) => c.trim()).filter(Boolean);
}

// 同じ形式の wav をつなぐ。最初のヘッダーを使い、data の長さだけ直す。
function concatWav(wavs: Buffer[]): Buffer {
  if (wavs.length === 1) return wavs[0];
  const split = (wav: Buffer) => {
    let at = 12;
    while (at + 8 <= wav.length) {
      const size = wav.readUInt32LE(at + 4);
      if (wav.toString("ascii", at, at + 4) === "data")
        return { header: wav.subarray(0, at + 8), data: wav.subarray(at + 8, at + 8 + size) };
      at += 8 + size + (size % 2);
    }
    throw new Error("合成サーバーの wav に data がありません");
  };
  const parts = wavs.map(split);
  const header = Buffer.from(parts[0].header);
  const data = Buffer.concat(parts.map((p) => p.data));
  header.writeUInt32LE(header.length - 8 + data.length, 4);
  header.writeUInt32LE(data.length, header.length - 4);
  return Buffer.concat([header, data]);
}

class QueueFullError extends Error {}

type SynthStats = {
  chunks: number;
  audioBytes: number;
  format: string;
  ms: number;
  waitMs: number;
  cached: boolean;
};

// 同一テキストの音声を少量 LRU キャッシュする (voice/seed 固定で決定論的なため品質劣化なし)。
const audioCache = new Map<string, AudioFile>();
let audioCacheBytes = 0;

function getCachedAudio(text: string): AudioFile | undefined {
  const hit = audioCache.get(text);
  if (!hit) return undefined;
  audioCache.delete(text);
  audioCache.set(text, hit);
  return hit;
}

function setCachedAudio(text: string, file: AudioFile): void {
  const bytes = file.attachment.byteLength;
  if (bytes > AUDIO_CACHE_MAX_BYTES / 2) return;
  const prev = audioCache.get(text);
  if (prev) {
    audioCacheBytes -= prev.attachment.byteLength;
    audioCache.delete(text);
  }
  audioCache.set(text, file);
  audioCacheBytes += bytes;
  while (audioCache.size > AUDIO_CACHE_MAX_ITEMS || audioCacheBytes > AUDIO_CACHE_MAX_BYTES) {
    const oldestKey = audioCache.keys().next().value;
    if (oldestKey === undefined) break;
    const oldest = audioCache.get(oldestKey);
    if (oldest) audioCacheBytes -= oldest.attachment.byteLength;
    audioCache.delete(oldestKey);
  }
}

// 合成キューに入れて、音声ファイルを作る。進み具合は progress(文) で知らせる。
// 長い文章 (/speak) は分けて順に合成し、1 本につなぐ。合成中は 1 件としてキューを占める。
async function makeAudioFile(
  text: string,
  progress: (message: string) => Promise<unknown>,
  opts: TtsOptions = {},
): Promise<{ file: AudioFile; stats: SynthStats }> {
  const cacheKey = JSON.stringify([
    text,
    opts.emotion ?? "",
    opts.style ?? "",
    opts.speed ?? 1,
    opts.voiceDesign ?? "",
    opts.quality ?? "標準",
    opts.seed ?? 1,
  ]);
  const cached = getCachedAudio(cacheKey);
  if (cached) {
    return {
      file: cached,
      stats: {
        chunks: 1,
        audioBytes: cached.attachment.byteLength,
        format: cached.name.endsWith(".mp3") ? "mp3" : "wav",
        ms: 0,
        waitMs: 0,
        cached: true,
      },
    };
  }
  if (waiting >= MAX_QUEUE) throw new QueueFullError();
  const ahead = waiting;
  const enqueuedAt = performance.now();
  // 進捗メッセージの送信を合成と並行して走らせ、Discord API の RTT を隠す。
  // 最後の editReply と競合しないよう、最終返却前に pendingProgress を await する。
  let pendingProgress: Promise<unknown> = Promise.resolve();
  const notify = (msg: string) => {
    pendingProgress = pendingProgress.then(() => progress(msg).catch(() => {}));
  };
  if (ahead > 0) notify(`順番待ちです（前に ${ahead} 件）…`);
  return enqueue(async () => {
    const startedAt = performance.now();
    const waitMs = Math.round(startedAt - enqueuedAt);
    const chunks = splitForSpeech(text);
    const wavs: Buffer[] = [];
    for (const [i, chunk] of chunks.entries()) {
      notify(
        chunks.length === 1
          ? "合成中です。しばらくお待ちください…"
          : `合成中です（${i + 1}/${chunks.length}）…`,
      );
      wavs.push(await synthesize(chunk, opts));
    }
    const wav = concatWav(wavs);
    const mp3 = await toMp3(wav);
    const file = mp3
      ? { attachment: mp3, name: "tofu.mp3" }
      : { attachment: wav, name: "tofu.wav" };
    if (chunks.length === 1) setCachedAudio(cacheKey, file);
    await pendingProgress;
    return {
      file,
      stats: {
        chunks: chunks.length,
        audioBytes: file.attachment.byteLength,
        format: mp3 ? "mp3" : "wav",
        ms: Math.round(performance.now() - startedAt),
        waitMs,
        cached: false,
      },
    };
  });
}

const QUEUE_FULL_MESSAGE = "順番待ちがいっぱいです。少し待ってからもう一度どうぞ。";

function isAdmin(interaction: Interaction): boolean {
  if (interaction.memberPermissions?.has(PermissionFlagsBits.Administrator)) return true;
  if (ADMIN_USER_IDS.has(interaction.user.id)) return true;
  // member.roles は、キャッシュ済みなら RoleManager、そうでなければ ID の配列
  const roles = interaction.member?.roles;
  const roleIds = Array.isArray(roles) ? roles : roles ? [...roles.cache.keys()] : [];
  return roleIds.some((id) => ADMIN_ROLE_IDS.has(id));
}

type CommandLogEntry = {
  ts: string;
  command: string;
  userId: string;
  userTag: string;
  guildId: string | null;
  channelId: string | null;
  targetChannelId?: string;
  chars: number;
  text: string;
  withVoice?: boolean;
  emotion?: string;
  style?: string;
  speed?: number;
  voiceDesign?: string;
  quality?: string;
  seed?: number;
  guard?: SafetyVerdict;
  synth?: SynthStats;
  totalMs: number;
  status: "ok" | "blocked" | "rejected" | "queue_full" | "forbidden" | "error";
  detail?: string;
};

function logCommand(entry: CommandLogEntry): void {
  const parts = [
    `[cmd] ${entry.ts}`,
    `cmd=${entry.command}`,
    `status=${entry.status}`,
    `user=${entry.userTag}(${entry.userId})`,
    `chars=${entry.chars}`,
    `total=${entry.totalMs}ms`,
  ];
  if (entry.guard) {
    parts.push(
      `guard=${entry.guard.safety}(${entry.guard.ms}ms${entry.guard.cached ? ",cache" : ""})`,
    );
  }
  if (entry.synth) {
    parts.push(
      `synth=${entry.synth.ms}ms(wait=${entry.synth.waitMs}ms,chunks=${entry.synth.chunks},${entry.synth.format}${entry.synth.cached ? ",cache" : ""})`,
    );
  }
  if (entry.detail) parts.push(`detail=${entry.detail}`);
  console.log(parts.join(" "));
  if (COMMAND_LOG_PATH) {
    void appendFile(COMMAND_LOG_PATH, `${JSON.stringify(entry)}\n`, "utf8").catch((err) => {
      console.warn("[cmd-log] failed to write command log:", err);
    });
  }
}

// 音声つきで返信する (/say と右クリックメニュー)。
async function reply(
  interaction: Interaction,
  rawText: string,
  commandName: string,
  startedAt: number,
  opts: TtsOptions = {},
): Promise<void> {
  const baseLog = {
    emotion: opts.emotion,
    style: opts.style,
    speed: opts.speed,
    voiceDesign: opts.voiceDesign,
    quality: opts.quality,
    seed: opts.seed,
    ts: new Date().toISOString(),
    command: commandName,
    userId: interaction.user.id,
    userTag: interaction.user.tag,
    guildId: interaction.guildId,
    channelId: interaction.channelId,
    text: rawText,
  };
  const text = toSpeechText(rawText);
  if (!text) {
    await interaction.reply({ content: "読める文字がありませんでした。", ephemeral: true });
    logCommand({
      ...baseLog,
      chars: 0,
      totalMs: Math.round(performance.now() - startedAt),
      status: "rejected",
      detail: "empty",
    });
    return;
  }
  const length = [...stripV5Tags(text)].length;
  if (length > MAX_CHARS) {
    await interaction.reply({
      content: `長すぎます（${length}文字）。${MAX_CHARS}文字までにしてください。`,
      ephemeral: true,
    });
    logCommand({
      ...baseLog,
      chars: length,
      totalMs: Math.round(performance.now() - startedAt),
      status: "rejected",
      detail: "too_long",
    });
    return;
  }
  // deferReply のネットワーク待機とガード判定を並列実行する
  const guardInput = [text, opts.style, opts.voiceDesign].filter(Boolean).join("\n");
  const [verdict] = await Promise.all([checkSafety(guardInput), interaction.deferReply()]);
  if (!verdict.allowed) {
    await interaction.editReply("その文章は読み上げられません。");
    logCommand({
      ...baseLog,
      chars: length,
      guard: verdict,
      totalMs: Math.round(performance.now() - startedAt),
      status: "blocked",
      detail: verdict.categories,
    });
    return;
  }
  try {
    const { file, stats } = await makeAudioFile(text, (m) => interaction.editReply(m), opts);
    const summary = formatTtsSummary(opts);
    await interaction.editReply({ content: `> ${text}${summary}`.slice(0, 1900), files: [file] });
    logCommand({
      ...baseLog,
      chars: length,
      guard: verdict,
      synth: stats,
      totalMs: Math.round(performance.now() - startedAt),
      status: "ok",
    });
  } catch (e) {
    if (e instanceof QueueFullError) {
      await interaction.editReply(QUEUE_FULL_MESSAGE);
      logCommand({
        ...baseLog,
        chars: length,
        guard: verdict,
        totalMs: Math.round(performance.now() - startedAt),
        status: "queue_full",
      });
    } else {
      logCommand({
        ...baseLog,
        chars: length,
        guard: verdict,
        totalMs: Math.round(performance.now() - startedAt),
        status: "error",
        detail: e instanceof Error ? e.message : String(e),
      });
      throw e;
    }
  }
}

// /speak の文章の中の読み方の指定 (小説のルビと同じ書き方): ｜表記《読み》 (｜ は半角の | でもよい)。
// 投稿には表記だけを出し、音声は読みで読む。《》 を空にすると、その部分は読まない。
const RUBY = /[|｜]([^|｜《》\n]+)《([^《》\n]*)》/g;

// 管理者が Bot に発言させる。結果は本人にだけ見える返信で返す。メンションは飛ばさない。
async function speakAsBot(
  interaction: ChatInputCommandInteraction,
  startedAt: number,
): Promise<void> {
  const input = interaction.options.getString("text", true);
  // チャンネル投稿からは v5 タグを取り除き、音声合成にはタグを残す。
  const raw = stripV5Tags(input.replace(RUBY, "$1")).replace(/\s+/g, " ").trim();
  const spoken = input.replace(RUBY, "$2");
  const channel = interaction.options.getChannel("channel") ?? interaction.channel;
  const withVoice = interaction.options.getBoolean("voice") ?? true;
  const opts = readTtsOptions(interaction);
  const baseLog = {
    emotion: opts.emotion,
    style: opts.style,
    speed: opts.speed,
    voiceDesign: opts.voiceDesign,
    quality: opts.quality,
    seed: opts.seed,
    ts: new Date().toISOString(),
    command: "speak",
    userId: interaction.user.id,
    userTag: interaction.user.tag,
    guildId: interaction.guildId,
    channelId: interaction.channelId,
    targetChannelId: channel?.id,
    chars: [...raw].length,
    text: raw,
    withVoice,
  };
  if (!isAdmin(interaction)) {
    await interaction.reply({ content: "このコマンドは管理者だけが使えます。", ephemeral: true });
    logCommand({
      ...baseLog,
      totalMs: Math.round(performance.now() - startedAt),
      status: "forbidden",
    });
    return;
  }
  if (!channel || !("send" in channel)) {
    await interaction.reply({ content: "そのチャンネルには発言できません。", ephemeral: true });
    logCommand({
      ...baseLog,
      totalMs: Math.round(performance.now() - startedAt),
      status: "rejected",
      detail: "invalid_channel",
    });
    return;
  }
  const me = interaction.guild?.members.me;
  if (
    !me ||
    !("permissionsFor" in channel) ||
    !channel.permissionsFor(me)?.has(PermissionFlagsBits.SendMessages)
  ) {
    await interaction.reply({
      content: `<#${channel.id}> に発言する権限が Bot にありません。`,
      ephemeral: true,
    });
    logCommand({
      ...baseLog,
      totalMs: Math.round(performance.now() - startedAt),
      status: "rejected",
      detail: "no_send_permission",
    });
    return;
  }

  await interaction.deferReply({ ephemeral: true });

  // 長い合成では、返信を書き換えられる 15 分を過ぎることがある。途中経過と結果の返信は失敗しても続ける。
  const tell = (message: string) => interaction.editReply(message).catch(() => {});
  const files: AudioFile[] = [];
  let synthStats: SynthStats | undefined;
  if (withVoice) {
    const text = toSpeechText(spoken);
    if (!text) {
      await interaction.editReply(
        "読める文字がありません。voice を false にして、文字だけで送ることもできます。",
      );
      logCommand({
        ...baseLog,
        totalMs: Math.round(performance.now() - startedAt),
        status: "rejected",
        detail: "empty_voice",
      });
      return;
    }
    try {
      const result = await makeAudioFile(text, tell, opts);
      files.push(result.file);
      synthStats = result.stats;
    } catch (e) {
      if (e instanceof QueueFullError) {
        await interaction.editReply(QUEUE_FULL_MESSAGE);
        logCommand({
          ...baseLog,
          totalMs: Math.round(performance.now() - startedAt),
          status: "queue_full",
        });
        return;
      }
      logCommand({
        ...baseLog,
        totalMs: Math.round(performance.now() - startedAt),
        status: "error",
        detail: e instanceof Error ? e.message : String(e),
      });
      throw e;
    }
  }
  await channel.send({ content: raw || undefined, files, allowedMentions: { parse: [] } });
  await tell(`<#${channel.id}> に発言しました。`);
  logCommand({
    ...baseLog,
    synth: synthStats,
    totalMs: Math.round(performance.now() - startedAt),
    status: "ok",
  });
}

// Bot にメンションされたら、文字で返事をする。鍵がなければ会話機能は動かさない。
const CHAT = chatConfig(process.env);
const onChatMessage =
  CHAT &&
  createChat({
    config: CHAT,
    llm: createLlm(CHAT),
    systemPrompt: readFileSync(new URL("./chat_prompt.md", import.meta.url), "utf8"),
    isSafe: async (text) => (await checkSafety(text)).allowed,
    log: ({ message, text, status, detail, ms }: ChatLog) =>
      logCommand({
        ts: new Date().toISOString(),
        command: "chat",
        userId: message.author.id,
        userTag: message.author.tag,
        guildId: message.guildId,
        channelId: message.channelId,
        chars: [...text].length,
        text,
        totalMs: Math.round(ms),
        status,
        detail,
      }),
  });

// 不要なキャッシュを無効化して Node のメモリ使用量を抑える。
const client = new Client({
  // GuildMessages は特権ではない。Message Content Intent がなくても、Bot へのメンションは本文が届く。
  intents: [GatewayIntentBits.Guilds, ...(CHAT ? [GatewayIntentBits.GuildMessages] : [])],
  makeCache: Options.cacheWithLimits({
    ...Options.DefaultMakeCacheSettings,
    MessageManager: 0,
    PresenceManager: 0,
    ReactionManager: 0,
    ReactionUserManager: 0,
    GuildBanManager: 0,
    GuildEmojiManager: 0,
    GuildInviteManager: 0,
    GuildScheduledEventManager: 0,
    GuildStickerManager: 0,
    StageInstanceManager: 0,
    ThreadManager: 0,
    ThreadMemberManager: 0,
    UserManager: 0,
    VoiceStateManager: 0,
    GuildMemberManager: {
      maxSize: 10,
      keepOverLimit: (member) => member.id === member.client.user.id,
    },
  }),
});

client.once("clientReady", async (c) => {
  if (GUILD_ID) await c.application.commands.set(commands, GUILD_ID);
  else await c.application.commands.set(commands);
  console.log(
    `ready: ${c.user.tag} / commands registered ${GUILD_ID ? `(guild ${GUILD_ID})` : "(global)"}`,
  );
});

// フォーラム (FORUM_NOTIFY_SOURCE) に新しい投稿が立ったら、別チャンネル (FORUM_NOTIFY_TARGET) に埋め込みで知らせる。
// 本文は読まない (Message Content Intent 不要)。埋め込みの中のメンションは通知されないが、念のため allowedMentions も空にする。
const FORUM_NOTIFY_SOURCE = ids(process.env.FORUM_NOTIFY_SOURCE);
const FORUM_NOTIFY_TARGET = (process.env.FORUM_NOTIFY_TARGET || "").trim();

client.on("threadCreate", async (thread, newlyCreated) => {
  if (
    !newlyCreated ||
    !FORUM_NOTIFY_TARGET ||
    !thread.parentId ||
    !FORUM_NOTIFY_SOURCE.has(thread.parentId)
  )
    return;
  try {
    const target = await client.channels.fetch(FORUM_NOTIFY_TARGET);
    if (!target?.isSendable()) throw new Error(`通知先 ${FORUM_NOTIFY_TARGET} に送れません`);
    const owner = thread.ownerId
      ? await client.users.fetch(thread.ownerId).catch(() => null)
      : null;
    const embed = new EmbedBuilder()
      .setColor(0x8fb8de)
      .setTitle(thread.name.slice(0, 256))
      .setURL(thread.url)
      .setDescription(
        `${thread.parent ? `#${thread.parent.name}` : "フォーラム"} に新しい投稿があります`,
      )
      .setTimestamp(thread.createdAt ?? new Date());
    if (owner) embed.setAuthor({ name: owner.displayName, iconURL: owner.displayAvatarURL() });
    await target.send({ embeds: [embed], allowedMentions: { parse: [] } });
    console.log(`[forum] notified: ${thread.name} (${thread.id}) -> ${FORUM_NOTIFY_TARGET}`);
  } catch (err) {
    console.error(`[forum] notify failed: ${thread.id}`, err);
  }
});

if (onChatMessage) {
  client.on("messageCreate", (message) => {
    if (GUILD_ID && message.guildId !== GUILD_ID) return;
    void onChatMessage(message);
  });
  console.log(`[chat] enabled: ${CHAT.model} (${CHAT.dailyLimit}/day)`);
} else console.log("[chat] disabled: CHAT_API_KEY がありません");

client.on("interactionCreate", async (interaction) => {
  const startedAt = performance.now();
  try {
    if (interaction.isChatInputCommand() && interaction.commandName === "speak") {
      await speakAsBot(interaction, startedAt);
    } else if (interaction.isChatInputCommand() && interaction.commandName === "say") {
      await reply(
        interaction,
        interaction.options.getString("text", true),
        "say",
        startedAt,
        readTtsOptions(interaction),
      );
    } else if (interaction.isChatInputCommand() && interaction.commandName === "tts-help") {
      await interaction.reply({ content: TTS_HELP_TEXT, ephemeral: true });
    } else if (interaction.isMessageContextMenuCommand() && interaction.commandName === MENU_NAME) {
      await reply(
        interaction,
        interaction.targetMessage.content ?? "",
        `context:${MENU_NAME}`,
        startedAt,
      );
    }
  } catch (err) {
    console.error(err);
    if (!interaction.isRepliable()) return;
    const message = "うまく作れませんでした。時間をおいてもう一度試してください。";
    if (interaction.deferred || interaction.replied)
      await interaction.editReply(message).catch(() => {});
    else await interaction.reply({ content: message, ephemeral: true }).catch(() => {});
  }
});

void client.login(TOKEN);
