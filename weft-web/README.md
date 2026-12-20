# WEFT — offline browser runtime

A single-file web app that runs the WEFT model entirely inside your
browser — no server, no install, no Play Store, no telemetry. Everything
executes locally in JavaScript (the same runtime that is proven
byte-identical to the Python reference on all 1,879 battery items).

## Use it (Firefox, Chrome, any modern browser)

1. Download **`index.html`** from this folder (or from the
   [release asset](https://github.com/agentprojectai/new-ai/releases/download/v0.2.0/weft-web.html)).
2. Download the model once:
   **[weft.gguf (23 MB)](https://github.com/agentprojectai/new-ai/releases/download/v0.2.0/weft.gguf)**.
3. Open `index.html` in the browser and load the model — click
   *Load weft.gguf…*, drag-and-drop the file, or use *Fetch from URL*
   (first time only; it is then remembered in browser storage and the
   app works fully offline).
4. Chat:
   - **Multiple choice**: paste a question that includes options like
     `(A) … (B) …` — WEFT answers with the letter (PMI choice).
   - **Generation**: add `Input:`/`Output:` example pairs in the side
     panel — WEFT induces a program from them and applies it to your
     query (the same few-shot rule as the battery protocol).

You can also just open the file directly from disk (`file://`) — it has
no external dependencies. On `file://` some browsers restrict storage,
so the model may need to be re-selected after a restart.

## Security

- No network calls except the optional one-time model download from the
  official GitHub release of this repository.
- No scripts, fonts, or CDNs are loaded from anywhere else: the whole
  runtime is inlined in `index.html`.
- Your chats and examples never leave the browser (localStorage), and
  the model file stays in your browser's IndexedDB.

## Rebuild (developers)

```bash
npx -y -p typescript tsc pocketpal/src/weft/*.ts \
  --outDir work/weft-js --module commonjs --target es2020 \
  --esModuleInterop --skipLibCheck
node scripts/build_weft_web.js          # writes weft-bundle.js + index.html
node scripts/run_weft_web_battery.js    # 1,879/1,879 byte-equivalence gate
```
