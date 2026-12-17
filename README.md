# Tofu-bot

トウフの声で読み上げた音声を作り、Discord のチャットに音声ファイルとして返す Bot。
ボイスチャンネルには入らない。合成は **Irodori-TTS v5 Small (RF) + 学習済み Speaker Inversion** (CPU 最適化サーバー `irodori_v5_server.py`) に任せる。

## コマンド

- `/say text: [emotion] [style] [speed] [seed]` — 文章を音声にして添付する（既定はトウフの声）
- `/tts-help` — 使えるオプションと v5 インラインタグの一覧を自分だけに表示する
- メッセージの右クリック → アプリ → 「トウフの声にする」 — 発言をトウフの声にする
- `/speak text: [channel] [voice] [emotion] [style] [speed] [seed]` — **管理者だけ**。Bot に好きな発言をさせる。
  - `channel` を省略すると今のチャンネル。文章は 2000 文字まで。`voice` (既定: つける) で音声も添付する。
  - 読み方は文章の中で `｜表記《読み》` (半角 `|` でも可) と指定できる。投稿には表記だけが出て、音声は読みで読む（`《》` を空にすると読まない）。
  - 文章中の v5 タグ (`[pause]`、`<whisper>…</whisper>` 等) は投稿文からは除き、音声合成にだけ渡す。
  - RP 用に「○○さんが /speak を使用」を出さず Bot 自身の発言として投稿する。`@everyone` 等のメンションは飛ばさない。
  - サーバーの「管理者」権限、または `.env` の `ADMIN_USER_IDS` / `ADMIN_ROLE_IDS` に当てはまる人が使える。

### 会話

Bot に **メンション** する (または Bot の発言に通知ありで返信する) と、トウフの口調で文字の返事をする。声は付けない。
それ以外の発言、`@everyone`・`@here`・ロールへのメンション、Bot や DM の発言には反応しない。

- 返事は OpenAI 互換の API で書く。既定は開発環境と合わせた学内 Ollama の `gemma4:12b`（`CHAT_BASE_URL=http://172.21.83.161:5806/v1`、Basic 認証は `CHAT_API_USER` / `CHAT_API_PASS`、思考オフ `CHAT_REASONING_EFFORT=none`、フォールバックなし `CHAT_FALLBACK_MODELS=`）。
  サンプリングも開発環境に合わせて `CHAT_TEMPERATURE=0.8`、`CHAT_TOP_P=0.9`、`CHAT_PRESENCE_PENALTY=0.6` を既定にしている。Google AI Studio など別サービスへ戻す場合は `CHAT_BASE_URL`・`CHAT_API_KEY`・`CHAT_MODEL`・`CHAT_FALLBACK_MODELS`・`CHAT_REASONING_EFFORT` を設定で切り替えられる。
  性格と口調は `chat_prompt.md` (正本は Tofu の `characters/tofu.md`。変えたら Bot を再起動する)。
- 設定は `chat.env` (git に入れない)。認証情報 (`CHAT_API_USER` + `CHAT_API_PASS`、`CHAT_AUTH_HEADER`、または `CHAT_API_KEY`) がなければ会話機能は動かない。
- 上限は 1 日 60 回・1 分 10 回 (全員の合計。`CHAT_DAILY_LIMIT` / `CHAT_PER_MINUTE`)、同時に 5 件、1 人 1 件ずつ、入力は 500 文字まで。
  回数は Bot を再起動すると 0 に戻る。
- 会話は、チャンネルごとに直近 6 往復を 30 分だけメモリに持つ。
- 話しかけた内容・表示名・直近の会話は API の提供元に送られ、`commands.jsonl` に発言本文 (`text`) と成功時の返事本文 (`reply`) が残る。
- メンションなしの本文は読まない (Message Content Intent は不要)。
- 設定を入れたあとの確認: `npm run chat:try -- こんにちは` (Discord には投稿しない。API を 1 回使う)。
- 安全ガードは、既定でローカルの Qwen3Guard (`GUARD_PROVIDER=qwen`、`GUARD_URL=http://127.0.0.1:8082`) を使い、会話の入力・返答と `/say`（右クリック「トウフの声にする」含む）の問題発言を弾く（管理者の `/speak` は対象外）。`GUARD_PROVIDER=decision`（または `GUARD_API_KEY` ありで `auto`）を指定すると Google AI Studio の Gemini Decisions API も使える。

### フォーラムの新着通知

`FORUM_NOTIFY_SOURCE` のフォーラム (今は「議論-開発」) に新しい投稿が立つと、`FORUM_NOTIFY_TARGET` (今は「雑談-開発」) に
タイトル (投稿へのリンク)・投稿者・フォーラム名の埋め込みを送る。本文は読まない。メンションは飛ばさない。
Bot にはフォーラムの「チャンネルを見る」と、通知先の「メッセージを送る」「埋め込みリンク」が要る。

### TTS オプション (`/say`・`/speak` 共通)

- `emotion`: 感情プリセット（嬉しい / 楽しい / 怒り / 悲しい / 驚き / 焦り / 得意げ / 呆れ / ささやき / 優しい / 眠い）。v5 の配信タグと Style caption を併用して感情を乗せる
- `style`: 話し方の自由指示（v5 Style caption。例: `落ち着いたナレーション風に`）
- `speed`: 話す速さ (`0.5`〜`2.0`、既定 `1.0`)
- `seed`: 抑揚のシード値（既定 `1`。別の数字で別テイクを生成）
- 文章内タグ: `[pause]`, `[soft breathy giggle]`, `[breathy sigh]`, `[sharp gasp]`, `<whisper>…</whisper>`, `<soft>…</soft>`, `<fast>…</fast>`, `<slow>…</slow>`, `<emphasis>…</emphasis>`, `<forceful>…</forceful>`

サーバー絵文字・メンション・URL は取り除き、通常の絵文字と v5 タグは残す。
合成は 1 本ずつ直列に処理する。`/say` と右クリックは 100 文字まで（タグ除く）、順番待ちは 5 件まで。

## 動かし方

1. Irodori-TTS v5 CPU サーバー (`irodori_v5_server.py`) を `127.0.0.1:8081` で起動する。
2. `.env.example` を `.env` にコピーして、トークンなどを書く。`.env` はコミットしない。
3. `npm install && npm start`

音声を mp3 にするため `ffmpeg` が要る。無ければ wav のまま返す。
`readings.json` (`{"単語": "読み"}`) があれば、v5 タグ以外の本文に読み替えを適用する。

Bot の権限は「メッセージを送る」と「ファイルを添付」。会話を返信の形にするには「メッセージ履歴を読む」も (なければ普通の投稿になる)、
スレッドで話すには「スレッドでメッセージを送る」も要る。Privileged Intent は不要。

## VM での常駐

VM (`ssh tofu-bot`) では 4 つとも systemd のユーザーサービス (定義は `systemd/`) で動く。
落ちても自動で起き直し、VM 再起動後も立ち上がる (linger 有効)。

| サービス       | 中身                                                                                                                                    |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `tofu-tts`     | `run_v5.sh` → Irodori-TTS v5 Small CPU サーバー (`~/irodori-v5`、FBGEMM INT8 + ONNX Runtime DACVAE、声は `tofu-v5.speaker.safetensors`) |
| `tofu-guard`   | llama-server (言葉のセーフガード: Qwen3Guard-Gen-0.6B、`~/guard`)                                                                       |
| `tofu-reading` | 読み分けサーバー (`reading_server.py`。止まっていても Bot は元の文章のまま読む)                                                         |
| `tofu-bot`     | Bot 本体                                                                                                                                |

```sh
systemctl --user status tofu-tts tofu-guard tofu-reading tofu-bot
systemctl --user restart tofu-bot
systemctl --user stop tofu-tts   # 止めるとき
```

`run_v5.sh` はサーバーが落ちたら 5 秒後に起こし直すラッパー (VM でまれに SIGILL で落ちるため)。`MALLOC_ARENA_MAX=2` もこの中で設定している。

確認:

```sh
curl -s http://127.0.0.1:8081/health
tail -5 ~/irodori-v5/server.log   # Ready at http://127.0.0.1:8081/
tail -5 ~/tofu-bot/bot.log        # ready: tofu-bot#0320 / commands registered
pgrep -af "run_v5|irodori_v5_server|llama-server|reading_server|bot.ts"
```

VM のスペック: 4 vCPU (AVX2)・メモリ約 8 GB・ディスク 23 GB。
Irodori-TTS v5 Small CPU サーバーは FBGEMM AVX2 qint8 動的量子化・線形層融合・バッチパック alternating CFG・ONNX Runtime FP32 DACVAE により、5 秒程度の音声を約 10〜11 秒 (RTF 約 2.0x) で合成する。

メモリ (Swap なし) の目安: v5 サーバーは待機時 約 3.0 GB。100 文字・高品質で一時的に約 4.5 GB、終われば約 3.0 GB に戻る
(ONNX Runtime のアリーナを毎回縮め、`malloc_trim` で OS に返している)。
`/speak` の長文は `SPEAK_CHUNK_CHARS` (既定 100 文字) ごとに分けて合成するので、ピークはこれ以上増えない。
v5 サーバーとは別に重いサーバー (旧 speech.cpp など) を同時に起動しないこと。
