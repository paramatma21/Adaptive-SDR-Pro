"""AES-256-GCM sealing with session binding and replay protection. Needs the `cryptography` package.
The shared secret comes from a key file or ASDR_KEY (64 hex characters); nothing is built in.

  python -m ext.secure keygen  sdr.key
  python -m ext.secure encrypt sdr.key photo.jpg photo.jpg.enc
  python -m ext.secure decrypt sdr.key photo.jpg.enc photo.jpg
"""
import os, struct, sys
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

HEAD = struct.Struct(">4s16sQ")          # magic, session id, counter (all authenticated)
MAGIC = b"ASE1"


def load_key(path=None):
    text = Path(path).read_text() if path else os.environ.get("ASDR_KEY", "")
    key = bytes.fromhex(text.strip())
    if len(key) != 32:
        raise ValueError("key must be 64 hex characters")
    return key


class Channel:
    def __init__(self, key, session=None):
        self.aead, self.session = AESGCM(key), session or os.urandom(16)
        self.sent, self.seen = 0, {}

    def seal(self, data: bytes, kind=b"data") -> bytes:
        self.sent += 1
        head, nonce = HEAD.pack(MAGIC, self.session, self.sent), os.urandom(12)
        return head + nonce + self.aead.encrypt(nonce, data, head + kind)

    def open(self, blob: bytes, kind=b"data") -> bytes:
        """Raises on tampering, wrong key, wrong message kind or replay."""
        head, nonce, body = blob[:HEAD.size], blob[HEAD.size:HEAD.size + 12], blob[HEAD.size + 12:]
        magic, session, counter = HEAD.unpack(head)
        data = self.aead.decrypt(nonce, body, head + kind)
        if magic != MAGIC or counter <= self.seen.get(session, 0):
            raise ValueError("replayed or unknown message")
        self.seen[session] = counter
        return data


if __name__ == "__main__":
    cmd, keyfile, *files = sys.argv[1:]
    if cmd == "keygen":
        with open(keyfile, "x") as f:
            f.write(os.urandom(32).hex())
    else:
        ch = Channel(load_key(keyfile))
        src, dst = map(Path, files)
        dst.write_bytes((ch.seal if cmd == "encrypt" else ch.open)(src.read_bytes()))
