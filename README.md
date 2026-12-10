# Tofu-bot

トウフの声で読み上げた音声を作り、Discord のチャットに音声ファイルとして返す Bot。
ボイスチャンネルには入らない。合成は **Irodori-TTS v5 Small (CPU 最適化サーバー `irodori_v5_server.py`)** に任せる。

## コマンド

- `/say text: [emotion] [style] [speed] [voice_design] [quality] [seed]` — 文章を音声にして添付する（既定はトウフの声）
- `/tts-help` — 使えるオプションと v5 インラインタグの一覧を自分だけに表示する
- メッセージの右クリック → アプリ → 「トウフの声にする」 — 発言をトウフの声にする
- `/speak text: [channel] [voice] [emotion] [style] [speed] [voice_design] [quality] [seed]` — **管理者だけ**。Bot に好きな発言をさせる。
  - `channel` を省略すると今のチャンネル。文章は 2000 文字まで。`voice` (既定: つける) で音声も添付する。
  - 読み方は文章の中で `｜表記《読み》` (半角 `|` でも可) と指定できる。投稿には表記だけが出て、音声は読みで読む（`《》` を空にすると読まない）。
  - 文章中の v5 タグ (`[pause]`、`<whisper>…</whisper>` 等) は投稿文からは除き、音声合成にだけ渡す。
  - RP 用に「○○さんが /speak を使用」を出さず Bot 自身の発言として投稿する。`@everyone` 等のメンションは飛ばさない。
  - サーバーの「管理者」権限、または `.env` の `ADMIN_USER_IDS` / `ADMIN_ROLE_IDS` に当てはまる人が使える。

### フォーラムの新着通知

`FORUM_NOTIFY_SOURCE` のフォーラム (今は「議論-開発」) に新しい投稿が立つと、`FORUM_NOTIFY_TARGET` (今は「雑談-開発」) に
タイトル (投稿へのリンク)・投稿者・フォーラム名の埋め込みを送る。本文は読まない。メンションは飛ばさない。
Bot にはフォーラムの「チャンネルを見る」と、通知先の「メッセージを送る」「埋め込みリンク」が要る。

### TTS オプション (`/say`・`/speak` 共通)

- `emotion`: 感情プリセット（嬉しい / 楽しい / 怒り / 悲しい / 驚き / 焦り / 得意げ / 呆れ / ささやき / 優しい / 眠い）。v5 の配信タグと Style caption を併用して感情を乗せる
- `style`: 話し方の自由指示（v5 Style caption。例: `落ち着いたナレーション風に`）
- `speed`: 話す速さ (`0.5`〜`2.0`、既定 `1.0`)
- `voice_design`: 声質デザイン（v5 Voice caption。省略するとトウフの声。例: `温かみのある低めの男性の声`）
- `quality`: `高速` (8ステップ) / `標準` (10ステップ・既定) / `高品質` (16ステップ)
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

Bot の権限は「メッセージを送る」と「ファイルを添付」だけ。Privileged Intent は不要。

## VM を再起動したあとの手順

VM (`ssh tofu-bot`) では各サーバーも Bot も自動では起動しない。再起動したら、次の順に起動する。
いずれも `setsid nohup` で切り離すので、SSH を閉じても動き続ける。

```sh
# 1. Irodori-TTS v5 Small CPU サーバー (~/irodori-v5/.venv, FBGEMM INT8 + ONNX Runtime DACVAE)
#    起動・ウォームアップに約 20〜40 秒かかる。Ready ログが出てから Bot を起動する
#    run_v5.sh は落ちたら 5 秒後に起こし直すラッパー (VM でまれに SIGILL で落ちるため)。
#    MALLOC_ARENA_MAX=2 もこの中で設定している
cd ~/irodori-v5
setsid nohup sh ~/tofu-bot/run_v5.sh > /dev/null 2>&1 < /dev/null &

# 2. llama-server (言葉のセーフガード: Qwen3Guard-Gen-0.6B)。~/guard に置いてある
cd ~/guard
export LD_LIBRARY_PATH=$PWD/llama-b13042
setsid nohup ./llama-b13042/llama-server -m Qwen3Guard-Gen-0.6B.Q4_K_M.gguf \
  --host 127.0.0.1 --port 8082 -np 1 -c 512 -t 4 -fa on -lm none \
  --threads-http 1 --cache-ram 0 --no-webui \
  > guard.log 2>&1 < /dev/null &

# 3. 読み分けサーバー (任意。止まっていても Bot は元の文章のまま読む)
cd ~/reading
setsid nohup ./venv/bin/python ~/tofu-bot/reading_server.py > reading.log 2>&1 < /dev/null &

# 4. Bot (node 直接起動で親プロセス分のメモリを節約)
export PATH=$HOME/.local/node/bin:$PATH
cd ~/tofu-bot
setsid nohup node --env-file=.env bot.ts > bot.log 2>&1 < /dev/null &
```

確認:

```sh
curl -s http://127.0.0.1:8081/health
tail -5 ~/irodori-v5/server.log   # Ready at http://127.0.0.1:8081/
tail -5 ~/tofu-bot/bot.log        # ready: tofu-bot#0320 / commands registered
pgrep -af "run_v5|irodori_v5_server|llama-server|reading_server|bot.ts"
```

止めるとき: `pgrep -af "run_v5|irodori_v5_server|bot.ts"` で PID を確認して `kill <PID>`。
v5 サーバーはラッパー (`run_v5.sh`) を先に止めないと、サーバーを kill しても 5 秒後に起き直す。
`pkill -f` に Bot のコマンドの文字列を渡すと SSH のシェル自身も巻き込まれて切れるので使わない。

VM のスペック: 4 vCPU (AVX2)・メモリ約 8 GB・ディスク 23 GB。
Irodori-TTS v5 Small CPU サーバーは FBGEMM AVX2 qint8 動的量子化・線形層融合・バッチパック alternating CFG・ONNX Runtime FP32 DACVAE により、5 秒程度の音声を約 10〜11 秒 (RTF 約 2.0x) で合成する。

メモリ (Swap なし) の目安: v5 サーバーは待機時 約 3.0 GB。100 文字・高品質で一時的に約 4.5 GB、終われば約 3.0 GB に戻る
(ONNX Runtime のアリーナを毎回縮め、`malloc_trim` で OS に返している)。
`/speak` の長文は `SPEAK_CHUNK_CHARS` (既定 100 文字) ごとに分けて合成するので、ピークはこれ以上増えない。
v5 サーバーとは別に重いサーバー (旧 speech.cpp など) を同時に起動しないこと。
