# Tofu-bot

トウフの声で読み上げた音声を作り、Discord のチャットに音声ファイルとして返す Bot。
ボイスチャンネルには入らない。合成は [speech.cpp](https://github.com/nyosegawa/speech.cpp) (`irodori-tts:q8_0`) に任せる。

## コマンド

- `/say text:` — 文章をトウフの声にして添付する
- メッセージの右クリック → アプリ → 「トウフの声にする」 — 発言を音声にする

- `/speak text: channel: voice:` — **管理者だけ**。Bot に好きな発言をさせる。`channel` を省略すると今のチャンネル。文章は 2000 文字 (Discord の 1 メッセージの上限) まで。`voice` (既定: つける) で、トウフの声の音声も添付する。長い文章は文末で `MAX_CHARS` (既定 100 文字) 以内ずつに分けて順に合成し、1 本につなぐ (2000 文字なら 20 回ほど合成するので、数分〜十数分かかる)。RP 用に、チャンネルには「○○さんが /speak を使用」の表示を出さず、Bot 自身の発言として文章と音声だけを投稿する (実行の成否は、本人にだけ見える返信で返す)。`@everyone` などのメンションは飛ばさない。サーバーの「管理者」権限、または `.env` の `ADMIN_USER_IDS` (ユーザー ID)・`ADMIN_ROLE_IDS` (ロール ID。どちらもカンマ区切り) に当てはまる人が使える。管理者以外のロールに使わせるときは、サーバー設定 → 連携サービス → Bot → `/speak` で、そのロールにコマンドの使用を許可する (許可しないとコマンドが表示されない)。
- `/reading add word: reading:` / `/reading remove word:` / `/reading list` — **管理者だけ**。読み上げの読み方を登録・削除・一覧する (例: `/say` → スラッシュセイ)。単語は 50 文字、読み方は 100 文字、登録は 500 件まで。長い単語から先に置き換える。結果は本人にだけ見える返信で返す。

合成は 1 本ずつ直列に処理する（CPU では 1 文に数十秒かかる）。`/say` と右クリックは 100 文字まで、順番待ちは 5 件まで。

## 動かし方

1. speech.cpp を `serve` で起動する（既定は `127.0.0.1:8081`）。
   ```
   speech serve irodori-tts:q8_0 --port 8081 --add-voice tofu=<voice.gguf> --voice tofu --steps 16
   ```
2. `.env.example` を `.env` にコピーして、トークンなどを書く。`.env` はコミットしない。
3. `npm install && npm start`

音声を ogg (opus) にするため `ffmpeg` が要る。無ければ wav のまま返す。
`readings.json` (`{"単語": "読み"}`) があれば、読み替えに使う。`/reading` で足し引きでき、次の読み上げからすぐ効く (Bot の再起動は要らない)。VM ごとの中身なので git では管理しない。

Bot の権限は「メッセージを送る」と「ファイルを添付」だけ。Privileged Intent は不要。

## VM を再起動したあとの手順

VM (`ssh tofu-bot`) では speech.cpp も Bot も自動では起動しない。再起動したら、次の 2 つを順に起動する。
どちらも `setsid nohup` で切り離すので、SSH を閉じても動き続ける。

```sh
# 1. speech.cpp (合成サーバー)。~/speech に置いてある。起動に 30 秒ほどかかる
cd ~/speech
export LD_LIBRARY_PATH=$PWD
setsid nohup ./speech serve irodori-tts:q8_0 --device cpu --port 8081 \
  --add-voice tofu=$PWD/tofu-enhanced.voice.gguf --voice tofu --steps 16 \
  > serve.log 2>&1 < /dev/null &

# 2. Bot。speech.cpp が Ready になってから (serve.log に "Ready at" が出る)
export PATH=$HOME/.local/node/bin:$PATH
cd ~/tofu-bot
setsid nohup npm start > bot.log 2>&1 < /dev/null &
```

確認:

```sh
tail -3 ~/speech/serve.log      # Ready at http://127.0.0.1:8081/
tail -3 ~/tofu-bot/bot.log      # ready: tofu-bot#0320 / commands registered
pgrep -a speech; pgrep -a node  # どちらも出る
```

止めるとき: `pkill -f "speech serve"` と、Bot は `pgrep -a node` で PID を調べて `kill <PID>`。
`pkill -f` に Bot のコマンドの文字列を渡すと、SSH のシェル自身も巻き込まれて切れるので使わない。

コードを更新するとき:

```sh
cd ~/tofu-bot && git pull && npm install   # そのあと Bot だけ止めて、上の 2. で起動し直す
```

VM のスペック: 4 vCPU・メモリ約 8 GB・ディスク 23 GB。
CPU の種類は AVX2 が見えるもの (Proxmox で `host` か `x86-64-v3`) にしておく。`kvm64` のままだと speech.cpp が `Illegal instruction` で落ちる。
合成は CPU で実時間の約 4 倍かかる (10 秒の音声に約 40 秒)。
