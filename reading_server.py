# 読みが分かれる語 (人気: ひとけ/にんき など) を、文脈で選んだ読みのかなに置き換えるサーバー。
# pyopenjtalk-plus の tsqyomi を使う。ほかの部分は元の文章のまま返す。
#   POST / {"text": "..."} -> {"text": "..."}   (127.0.0.1:8084)
# 準備: uv venv --python 3.12 venv
#       uv pip install --python venv "pyopenjtalk-plus[tsqyomi]" onnxruntime
import json
import re
import sys
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pyopenjtalk

KANJI = re.compile(r"[㐀-鿿々]")

pyopenjtalk.tsqyomi.load_model()
SURFACES = pyopenjtalk.tsqyomi.get_loaded_model().metadata.model_scored_surfaces


def hiragana(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def convert(text: str) -> str:
    out, copied, pos = [], 0, 0
    for word in pyopenjtalk.run_frontend(text, use_tsqyomi=True):
        surface = word["string"]
        # 解析結果は全角になるので、元の文章の表記は NFKC 後の形でも探す。
        for candidate in (surface, unicodedata.normalize("NFKC", surface)):
            at = text.find(candidate, pos)
            if at >= 0:
                break
        else:
            continue
        pos = at + len(candidate)
        if surface in SURFACES and KANJI.search(surface) and word["read"]:
            out += [text[copied:at], hiragana(word["read"])]
            copied = pos
    return "".join(out) + text[copied:]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 64 * 1024:
                return self.send_error(413)
            text = json.loads(self.rfile.read(length))["text"]
            body = json.dumps({"text": convert(text)}, ensure_ascii=False).encode()
        except Exception as error:
            print(f"failed: {error!r}", file=sys.stderr, flush=True)
            return self.send_error(500)
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8084
server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
print(f"Ready at http://127.0.0.1:{port}/", flush=True)
server.serve_forever()
