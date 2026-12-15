import os
import subprocess
import threading

from flask import Flask, request, jsonify, render_template

BASE = os.path.dirname(os.path.abspath(__file__))
ENGINE_PATH = os.path.join(BASE, "build/shelly-server")

app = Flask(__name__)


class ShellyEngine:
    def __init__(self, name):
        print(f"Starting {name}...", flush=True)

        self.process = subprocess.Popen(
            [ENGINE_PATH],
            cwd=BASE,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0
        )

        self.lock = threading.Lock()
        print(f"{name} started!", flush=True)

    def read_exact(self, length):
        result = bytearray()

        while len(result) < length:
            chunk = self.process.stdout.read(length - len(result))

            if not chunk:
                raise RuntimeError("Shelly engine stopped unexpectedly.")

            result.extend(chunk)

        return bytes(result)

    def generate(self, prompt):
        encoded = prompt.encode("utf-8")

        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError("Shelly engine is not running.")

            self.process.stdin.write(str(len(encoded)).encode() + b"\n")
            self.process.stdin.write(encoded)
            self.process.stdin.write(b"\n")
            self.process.stdin.flush()

            length_line = self.process.stdout.readline()

            if not length_line:
                raise RuntimeError("No response from Shelly.")

            length = int(length_line.strip())

            if length > 100000:
                raise RuntimeError("Invalid response length.")

            reply = self.read_exact(length)
            self.process.stdout.read(1)

            return reply.decode("utf-8", errors="replace").strip()


# Two independent Shelly instances!
chat_engine = ShellyEngine("Chat engine")
title_engine = ShellyEngine("Title engine")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}

    message = data.get("message", "")
    history = data.get("history", [])

    if not isinstance(message, str) or not message.strip():
        return jsonify({"reply": "Type something first!"}), 400

    message = message.strip()

    if len(message) > 1000:
        return jsonify({"reply": "That message is too long."}), 400

    if not isinstance(history, list):
        history = []

    conversation = f"User: {message}\nShelly:"

    try:
        return jsonify({"reply": chat_engine.generate(conversation)})
    except Exception:
        app.logger.exception("Chat generation failed")
        return jsonify({"reply": "Shelly encountered an error."}), 500


@app.route("/title", methods=["POST"])
def make_title():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "")

    if not isinstance(message, str):
        return jsonify({"title": "New chat"}), 400

    try:
        title = " ".join(message.split())[:40] or "New chat"


        return jsonify({"title": title.strip('"') or "New chat"})

    except Exception:
        app.logger.exception("Title generation failed")
        return jsonify({"title": "New chat"}), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=True
    )
