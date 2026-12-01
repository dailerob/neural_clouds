"""Static server for viewer/ that also accepts PUT /frames/<name>.png, saved to out/movie/<run>/.
Used by movie/render_movie.js: the viewer renders each frame and uploads it here.
  python movie/frame_server.py [port]      (default 8766)
"""
import http.server
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "movie")


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=os.path.join(ROOT, "viewer"), **k)

    def do_PUT(self):
        m = re.fullmatch(r"/frames/([\w-]+)/([\w-]+\.png)", self.path)
        if not m:
            self.send_error(400); return
        d = os.path.join(OUT, m.group(1)); os.makedirs(d, exist_ok=True)
        n = int(self.headers["Content-Length"])
        with open(os.path.join(d, m.group(2)), "wb") as fh:
            fh.write(self.rfile.read(n))
        self.send_response(204); self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
    http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
