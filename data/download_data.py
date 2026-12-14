"""Download Shakespeare (1MB, fast, reliable) + optional TinyStories sample."""
import os
import urllib.request

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = "data/shakespeare.txt"


def main():
    os.makedirs("data", exist_ok=True)
    if os.path.exists(OUT) and os.path.getsize(OUT) > 500_000:
        print(f"[data] {OUT} already exists ({os.path.getsize(OUT):,} bytes), skipping.")
        return
    print(f"[data] downloading {SHAKESPEARE_URL} ...", flush=True)
    urllib.request.urlretrieve(SHAKESPEARE_URL, OUT)
    print(f"[data] saved {OUT} ({os.path.getsize(OUT):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
