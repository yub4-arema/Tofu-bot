# Tofu-bot

トウフの声で読み上げた音声を作り、Discord のチャットに音声ファイルとして返す Bot。
ボイスチャンネルには入らない。合成は [speech.cpp](https://github.com/nyosegawa/speech.cpp) (`irodori-tts:q8_0`) に任せる。

## コマンド

- `/say text:` — 文章をトウフの声にして添付する
- メッセージの右クリック → アプリ → 「トウフの声にする」 — 発言を音声にする

合成は 1 本ずつ直列に処理する（CPU では 1 文に数十秒かかる）。100 文字まで、順番待ちは 5 件まで。

## 動かし方

1. speech.cpp を `serve` で起動する（既定は `127.0.0.1:8081`）。
   ```
   speech serve irodori-tts:q8_0 --port 8081 --add-voice tofu=<voice.gguf> --voice tofu --steps 16
   ```
2. `.env.example` を `.env` にコピーして、トークンなどを書く。`.env` はコミットしない。
3. `npm install && npm start`

音声を ogg (opus) にするため `ffmpeg` が要る。無ければ wav のまま返す。
`readings.json` (`{"単語": "読み"}`) があれば、読み替えに使う。

Bot の権限は「メッセージを送る」と「ファイルを添付」だけ。Privileged Intent は不要。
