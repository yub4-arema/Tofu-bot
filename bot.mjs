// トウフの声を作って、チャットに音声ファイルとして返す Discord Bot。
// ボイスチャンネルには入らない。合成は speech.cpp (irodori-tts) に任せる。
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
} from "discord.js";

const TOKEN = process.env.DISCORD_TOKEN;
const APP_ID = process.env.APP_ID;
const GUILD_ID = process.env.GUILD_ID;
const TTS_URL = (process.env.SPEECHCPP_BASE_URL || "http://127.0.0.1:8081").replace(/\/+$/, "");
const MAX_CHARS = Number(process.env.MAX_CHARS || 100);
const MAX_QUEUE = Number(process.env.MAX_QUEUE || 5);
// /speak を管理者以外にも許す人の ID (カンマ区切り)。サーバーの「管理者」権限があれば不要。
const ADMIN_USER_IDS = new Set((process.env.ADMIN_USER_IDS || "").split(",").map((s) => s.trim()).filter(Boolean));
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
    .addStringOption((o) => o.setName("text").setDescription("発言する文章").setRequired(true).setMaxLength(1900))
    .addChannelOption((o) =>
      o
        .setName("channel")
        .setDescription("発言するチャンネル（省略すると、このチャンネル）")
        .addChannelTypes(ChannelType.GuildText, ChannelType.GuildAnnouncement),
    )
    .addBooleanOption((o) => o.setName("voice").setDescription(`トウフの声の音声もつける（既定: つける。${MAX_CHARS}文字まで）`)),
  new ContextMenuCommandBuilder().setName(MENU_NAME).setType(ApplicationCommandType.Message),
].map((c) => c.toJSON());

// 読み替え辞書（任意）。bot.mjs と同じ場所の readings.json: {"トウフ": "とうふ"} の形。
function readings() {
  try {
    const value = JSON.parse(readFileSync(new URL("./readings.json", import.meta.url), "utf8"));
    return Object.entries(value)
      .filter(([k, v]) => k && typeof v === "string")
      .sort((a, b) => b[0].length - a[0].length);
  } catch {
    return [];
  }
}

const emoji = /\p{Extended_Pictographic}|\p{Emoji_Modifier}|[\u{1F1E6}-\u{1F1FF}]|‍|️|⃣/gu;
function toSpeechText(raw) {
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
let tail = Promise.resolve();
let waiting = 0;
function enqueue(job) {
  waiting++;
  const run = tail.then(job, job).finally(() => waiting--);
  tail = run.catch(() => {});
  return run;
}

async function synthesize(text) {
  const res = await fetch(`${TTS_URL}/v1/audio/speech`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input: text, voice: "tofu", seed: 1, response_format: "wav" }),
    signal: AbortSignal.timeout(SYNTH_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`speech.cpp が HTTP ${res.status} を返しました`);
  return Buffer.from(await res.arrayBuffer());
}

// wav → ogg(opus)。ffmpeg が無い、または失敗したら wav のまま返す。
function toOgg(wav) {
  return new Promise((resolve) => {
    const ff = spawn("ffmpeg", ["-v", "error", "-i", "pipe:0", "-c:a", "libopus", "-b:a", "64k", "-f", "ogg", "pipe:1"]);
    const out = [];
    ff.stdout.on("data", (d) => out.push(d));
    ff.on("error", () => resolve(null));
    ff.on("close", (code) => resolve(code === 0 && out.length ? Buffer.concat(out) : null));
    ff.stdin.on("error", () => {});
    ff.stdin.end(wav);
  });
}

// 合成キューに入れて、音声ファイルを作る。進み具合は progress(文) で知らせる。
async function makeAudioFile(text, progress) {
  if (waiting >= MAX_QUEUE) throw new Error("QUEUE_FULL");
  const ahead = waiting;
  if (ahead > 0) await progress(`順番待ちです（前に ${ahead} 件）…`);
  return enqueue(async () => {
    await progress("合成中です。1 分ほどかかります…");
    const wav = await synthesize(text);
    const ogg = await toOgg(wav);
    return ogg ? { attachment: ogg, name: "tofu.ogg" } : { attachment: wav, name: "tofu.wav" };
  });
}

function isAdmin(interaction) {
  return (
    interaction.memberPermissions?.has(PermissionFlagsBits.Administrator) ||
    ADMIN_USER_IDS.has(interaction.user.id)
  );
}

// 管理者が Bot に発言させる。結果は本人にだけ見える返信で返す。メンションは飛ばさない。
async function speakAsBot(interaction) {
  if (!isAdmin(interaction)) return interaction.editReply("このコマンドは管理者だけが使えます。");
  const raw = interaction.options.getString("text", true);
  const channel = interaction.options.getChannel("channel") ?? interaction.channel;
  const withVoice = interaction.options.getBoolean("voice") ?? true;
  if (!channel?.isTextBased?.()) return interaction.editReply("そのチャンネルには発言できません。");
  const me = interaction.guild?.members.me;
  if (!channel.permissionsFor(me)?.has(PermissionFlagsBits.SendMessages))
    return interaction.editReply(`<#${channel.id}> に発言する権限が Bot にありません。`);

  const payload = { content: raw, allowedMentions: { parse: [] } };
  if (withVoice) {
    const text = toSpeechText(raw);
    if (!text) return interaction.editReply("読める文字がありません。voice を false にして、文字だけで送ることもできます。");
    if ([...text].length > MAX_CHARS)
      return interaction.editReply(`音声にするには長すぎます（${[...text].length}文字）。${MAX_CHARS}文字までにするか、voice を false にしてください。`);
    try {
      payload.files = [await makeAudioFile(text, (m) => interaction.editReply(m))];
    } catch (e) {
      if (e.message === "QUEUE_FULL") return interaction.editReply("順番待ちがいっぱいです。少し待ってからもう一度どうぞ。");
      throw e;
    }
  }
  await channel.send(payload);
  await interaction.editReply(`<#${channel.id}> に発言しました。`);
}

async function speak(interaction, rawText, quote) {
  const text = toSpeechText(rawText);
  if (!text) return interaction.editReply("読める文字がありませんでした。");
  if ([...text].length > MAX_CHARS)
    return interaction.editReply(`長すぎます（${[...text].length}文字）。${MAX_CHARS}文字までにしてください。`);
  if (waiting >= MAX_QUEUE) return interaction.editReply("順番待ちがいっぱいです。少し待ってからもう一度どうぞ。");

  const ahead = waiting;
  if (ahead > 0) await interaction.editReply(`順番待ちです（前に ${ahead} 件）…`);
  await enqueue(async () => {
    await interaction.editReply("合成中です。1 分ほどかかります…");
    const wav = await synthesize(text);
    const ogg = await toOgg(wav);
    const file = ogg ? { attachment: ogg, name: "tofu.ogg" } : { attachment: wav, name: "tofu.wav" };
    await interaction.editReply({ content: `> ${quote ?? text}`.slice(0, 1900), files: [file] });
  });
}

const client = new Client({ intents: [GatewayIntentBits.Guilds] });

client.once("clientReady", async (c) => {
  const route = GUILD_ID
    ? c.application.commands.set(commands, GUILD_ID)
    : c.application.commands.set(commands);
  await route;
  console.log(`ready: ${c.user.tag} / commands registered ${GUILD_ID ? `(guild ${GUILD_ID})` : "(global)"}`);
});

client.on("interactionCreate", async (interaction) => {
  try {
    if (interaction.isChatInputCommand() && interaction.commandName === "speak") {
      await interaction.deferReply({ ephemeral: true });
      await speakAsBot(interaction);
    } else if (interaction.isChatInputCommand() && interaction.commandName === "say") {
      await interaction.deferReply();
      await speak(interaction, interaction.options.getString("text", true));
    } else if (interaction.isMessageContextMenuCommand() && interaction.commandName === MENU_NAME) {
      await interaction.deferReply();
      await speak(interaction, interaction.targetMessage.content ?? "", undefined);
    }
  } catch (err) {
    console.error(err);
    const msg = "うまく作れませんでした。時間をおいてもう一度試してください。";
    if (interaction.isRepliable()) {
      if (interaction.deferred || interaction.replied) await interaction.editReply(msg).catch(() => {});
      else await interaction.reply({ content: msg, ephemeral: true }).catch(() => {});
    }
  }
});

client.login(TOKEN);
