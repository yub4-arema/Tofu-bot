// トウフの声を作って、チャットに音声ファイルとして返す Discord Bot。
// ボイスチャンネルには入らない。合成は speech.cpp (irodori-tts) に任せる。
// Node 26 が型を取り除いて直接実行する。ビルドは要らない (型の確認は `npm run check`)。
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import {
  ApplicationCommandType,
  ChannelType,
  Client,
  ContextMenuCommandBuilder,
  GatewayIntentBits,
  PermissionFlagsBits,
  SlashCommandBuilder,
  type ChatInputCommandInteraction,
  type MessageContextMenuCommandInteraction,
} from "discord.js";

type Interaction = ChatInputCommandInteraction | MessageContextMenuCommandInteraction;
type AudioFile = { attachment: Buffer; name: string };

const TOKEN = process.env.DISCORD_TOKEN;
const APP_ID = process.env.APP_ID;
const GUILD_ID = process.env.GUILD_ID;
const TTS_URL = (process.env.SPEECHCPP_BASE_URL || "http://127.0.0.1:8081").replace(/\/+$/, "");
const MAX_CHARS = Number(process.env.MAX_CHARS || 100);
const MAX_QUEUE = Number(process.env.MAX_QUEUE || 5);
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
const commands = [
  new SlashCommandBuilder()
    .setName("say")
    .setDescription("トウフの声で読み上げた音声を作ります")
    .addStringOption((o) =>
      o.setName("text").setDescription(`読む文章（${MAX_CHARS}文字まで）`).setRequired(true),
    ),
  new SlashCommandBuilder()
    .setName("speak")
    .setDescription("【管理者】Bot に好きな発言をさせます")
    .setDefaultMemberPermissions(PermissionFlagsBits.Administrator)
    .addStringOption((o) =>
      o.setName("text").setDescription("発言する文章。｜表記《読み》で読み方を指定できる").setRequired(true).setMaxLength(2000),
    )
    .addChannelOption((o) =>
      o
        .setName("channel")
        .setDescription("発言するチャンネル（省略すると、このチャンネル）")
        .addChannelTypes(ChannelType.GuildText, ChannelType.GuildAnnouncement),
    )
    .addBooleanOption((o) =>
      o
        .setName("voice")
        .setDescription(`トウフの声の音声もつける（既定: つける。長いと数分かかります）`),
    ),
  new ContextMenuCommandBuilder().setName(MENU_NAME).setType(ApplicationCommandType.Message),
].map((c) => c.toJSON());

// 読み替え辞書（任意）。bot.ts と同じ場所の readings.json: {"トウフ": "とうふ"} の形。
function readings(): [string, string][] {
  try {
    const value: unknown = JSON.parse(
      readFileSync(new URL("./readings.json", import.meta.url), "utf8"),
    );
    if (!value || typeof value !== "object" || Array.isArray(value)) return [];
    return Object.entries(value)
      .filter((e): e is [string, string] => e[0].length > 0 && typeof e[1] === "string")
      .sort((a, b) => b[0].length - a[0].length);
  } catch {
    return [];
  }
}

const emoji =
  /\p{Extended_Pictographic}|\p{Emoji_Modifier}|[\u{1F1E6}-\u{1F1FF}]|‍|️|⃣/gu;
function toSpeechText(raw: string): string {
  let s = raw
    .replace(/<a?:\w+:\d+>/g, "") // サーバー絵文字
    .replace(/<[@#&!]+\d+>/g, "") // メンション
    .replace(/https?:\/\/\S+/g, "") // URL
    .replace(emoji, "");
  for (const [word, reading] of readings()) s = s.split(word).join(reading);
  s = s.replace(/\s+/g, " ").trim();
  return /[\p{L}\p{N}]/u.test(s) ? s : "";
}

// 合成は 1 本ずつ。CPU では 1 文に数十秒かかり、並べると全部が遅くなる。
let tail: Promise<unknown> = Promise.resolve();
let waiting = 0;
function enqueue<T>(job: () => Promise<T>): Promise<T> {
  waiting++;
  const run = tail.then(job, job).finally(() => waiting--);
  tail = run.catch(() => {});
  return run;
}

async function synthesize(text: string): Promise<Buffer> {
  const res = await fetch(`${TTS_URL}/v1/audio/speech`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input: text, voice: "tofu", seed: 1, response_format: "wav" }),
    signal: AbortSignal.timeout(SYNTH_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`speech.cpp が HTTP ${res.status} を返しました`);
  return Buffer.from(await res.arrayBuffer());
}

// wav → ogg(opus)。ffmpeg が無い、または失敗したら null (wav のまま返す)。
function toOgg(wav: Buffer): Promise<Buffer | null> {
  return new Promise((resolve) => {
    const ff = spawn("ffmpeg", [
      ...["-v", "error", "-i", "pipe:0"],
      ...["-c:a", "libopus", "-b:a", "64k", "-f", "ogg", "pipe:1"],
    ]);
    const out: Buffer[] = [];
    ff.stdout.on("data", (d: Buffer) => out.push(d));
    ff.on("error", () => resolve(null));
    ff.on("close", (code) => resolve(code === 0 && out.length ? Buffer.concat(out) : null));
    ff.stdin.on("error", () => {});
    ff.stdin.end(wav);
  });
}

// 長い文章を、1 回の合成で読める長さ (MAX_CHARS) ずつに分ける。
// 文末 (。！？改行) で切り、それでも長い文は読点、最後は文字数で切る。
function splitForSpeech(text: string): string[] {
  const pieces = (s: string, pattern: RegExp): string[] => s.match(pattern) ?? [s];
  const units: string[] = [];
  for (const sentence of pieces(text, /[^。！？!?\n]+[。！？!?\n]*|[。！？!?\n]+/g)) {
    if ([...sentence].length <= MAX_CHARS) {
      units.push(sentence);
      continue;
    }
    for (const clause of pieces(sentence, /[^、，,]+[、，,]*|[、，,]+/g)) {
      const chars = [...clause];
      for (let i = 0; i < chars.length; i += MAX_CHARS) units.push(chars.slice(i, i + MAX_CHARS).join(""));
    }
  }
  // 短い単位は、上限を超えない範囲でまとめる (合成の回数を減らす)
  const chunks: string[] = [];
  for (const unit of units) {
    const last = chunks.length - 1;
    if (last >= 0 && [...chunks[last]].length + [...unit].length <= MAX_CHARS) chunks[last] += unit;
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
    throw new Error("speech.cpp の wav に data がありません");
  };
  const parts = wavs.map(split);
  const header = Buffer.from(parts[0].header);
  const data = Buffer.concat(parts.map((p) => p.data));
  header.writeUInt32LE(header.length - 8 + data.length, 4);
  header.writeUInt32LE(data.length, header.length - 4);
  return Buffer.concat([header, data]);
}

class QueueFullError extends Error {}

// 合成キューに入れて、音声ファイルを作る。進み具合は progress(文) で知らせる。
// 長い文章 (/speak) は分けて順に合成し、1 本につなぐ。合成中は 1 件としてキューを占める。
async function makeAudioFile(
  text: string,
  progress: (message: string) => Promise<unknown>,
): Promise<AudioFile> {
  if (waiting >= MAX_QUEUE) throw new QueueFullError();
  const ahead = waiting;
  if (ahead > 0) await progress(`順番待ちです（前に ${ahead} 件）…`);
  return enqueue(async () => {
    const chunks = splitForSpeech(text);
    const wavs: Buffer[] = [];
    for (const [i, chunk] of chunks.entries()) {
      await progress(
        chunks.length === 1
          ? "合成中です。1 分ほどかかります…"
          : `合成中です（${i + 1}/${chunks.length}）。1 つに 1 分ほどかかります…`,
      );
      wavs.push(await synthesize(chunk));
    }
    const wav = concatWav(wavs);
    const ogg = await toOgg(wav);
    return ogg ? { attachment: ogg, name: "tofu.ogg" } : { attachment: wav, name: "tofu.wav" };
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

// 音声つきで返信する (/say と右クリックメニュー)。
async function reply(interaction: Interaction, rawText: string): Promise<void> {
  const text = toSpeechText(rawText);
  if (!text) {
    await interaction.editReply("読める文字がありませんでした。");
    return;
  }
  const length = [...text].length;
  if (length > MAX_CHARS) {
    await interaction.editReply(`長すぎます（${length}文字）。${MAX_CHARS}文字までにしてください。`);
    return;
  }
  try {
    const file = await makeAudioFile(text, (m) => interaction.editReply(m));
    await interaction.editReply({ content: `> ${text}`.slice(0, 1900), files: [file] });
  } catch (e) {
    if (e instanceof QueueFullError) await interaction.editReply(QUEUE_FULL_MESSAGE);
    else throw e;
  }
}

// /speak の文章の中の読み方の指定 (小説のルビと同じ書き方): ｜表記《読み》 (｜ は半角の | でもよい)。
// 投稿には表記だけを出し、音声は読みで読む。《》 を空にすると、その部分は読まない。
const RUBY = /[|｜]([^|｜《》\n]+)《([^《》\n]*)》/g;

// 管理者が Bot に発言させる。結果は本人にだけ見える返信で返す。メンションは飛ばさない。
async function speakAsBot(interaction: ChatInputCommandInteraction): Promise<void> {
  if (!isAdmin(interaction)) {
    await interaction.editReply("このコマンドは管理者だけが使えます。");
    return;
  }
  const input = interaction.options.getString("text", true);
  const raw = input.replace(RUBY, "$1");
  const spoken = input.replace(RUBY, "$2");
  const channel = interaction.options.getChannel("channel") ?? interaction.channel;
  const withVoice = interaction.options.getBoolean("voice") ?? true;
  if (!channel || !("send" in channel)) {
    await interaction.editReply("そのチャンネルには発言できません。");
    return;
  }
  const me = interaction.guild?.members.me;
  if (!me || !("permissionsFor" in channel) || !channel.permissionsFor(me)?.has(PermissionFlagsBits.SendMessages)) {
    await interaction.editReply(`<#${channel.id}> に発言する権限が Bot にありません。`);
    return;
  }

  // 長い合成では、返信を書き換えられる 15 分を過ぎることがある。途中経過と結果の返信は失敗しても続ける。
  const tell = (message: string) => interaction.editReply(message).catch(() => {});
  const files: AudioFile[] = [];
  if (withVoice) {
    const text = toSpeechText(spoken);
    if (!text) {
      await interaction.editReply("読める文字がありません。voice を false にして、文字だけで送ることもできます。");
      return;
    }
    try {
      files.push(await makeAudioFile(text, tell));
    } catch (e) {
      if (e instanceof QueueFullError) {
        await interaction.editReply(QUEUE_FULL_MESSAGE);
        return;
      }
      throw e;
    }
  }
  await channel.send({ content: raw, files, allowedMentions: { parse: [] } });
  await tell(`<#${channel.id}> に発言しました。`);
}

const client = new Client({ intents: [GatewayIntentBits.Guilds] });

client.once("clientReady", async (c) => {
  if (GUILD_ID) await c.application.commands.set(commands, GUILD_ID);
  else await c.application.commands.set(commands);
  console.log(`ready: ${c.user.tag} / commands registered ${GUILD_ID ? `(guild ${GUILD_ID})` : "(global)"}`);
});

client.on("interactionCreate", async (interaction) => {
  try {
    if (interaction.isChatInputCommand() && interaction.commandName === "speak") {
      await interaction.deferReply({ ephemeral: true });
      await speakAsBot(interaction);
    } else if (interaction.isChatInputCommand() && interaction.commandName === "say") {
      await interaction.deferReply();
      await reply(interaction, interaction.options.getString("text", true));
    } else if (interaction.isMessageContextMenuCommand() && interaction.commandName === MENU_NAME) {
      await interaction.deferReply();
      await reply(interaction, interaction.targetMessage.content ?? "");
    }
  } catch (err) {
    console.error(err);
    if (!interaction.isRepliable()) return;
    const message = "うまく作れませんでした。時間をおいてもう一度試してください。";
    if (interaction.deferred || interaction.replied) await interaction.editReply(message).catch(() => {});
    else await interaction.reply({ content: message, ephemeral: true }).catch(() => {});
  }
});

void client.login(TOKEN);
