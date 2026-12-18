"""
Two backends behind one interface:

  * WeftBackend   — the invented weightless machine (this repo's paradigm).
  * LlamaBackend  — MiniCPM5-2B running in llama.cpp on CPU (the baseline).

Both receive exactly the same task items and demonstration records.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def format_mc_prompt(item: dict, demos: list = None) -> str:
    opts = item["options"]
    lines = []
    if demos:
        lines.append("The following are multiple choice questions (with answers).")
        lines.append("")
        for d in demos:
            lines.append(d["input"].strip())
            lines.append(f"Answer: {d['target']}")
            lines.append("")
    lines.append(item["input"].strip())
    lines.append("")
    lines.append("Reply with only the letter of the correct option.")
    return "\n".join(lines)


def parse_letter(text: str, n_opts: int) -> int:
    m = re.search(r"[A-" + LETTERS[n_opts - 1] + r"]", text.strip().upper())
    return LETTERS.index(m.group()) if m else 0


def format_gen_prompt(task: str, demos: list, inp: str) -> str:
    parts = ["Complete the following task. Output only the answer.",
             ""]
    for d in demos:
        parts.append(f"Input: {d['input']}")
        parts.append(f"Output: {d['target']}")
        parts.append("")
    parts.append(f"Input: {inp}")
    parts.append("Output:")
    return "\n".join(parts)


# --------------------------------------------------------------------------

class WeftBackend:
    name = "weft"

    def __init__(self, system):
        self.system = system

    def mc(self, item: dict, demos: list = None) -> int:
        return self.system.answer_mc(item, demos)

    def gen(self, task: str, demos: list, inp: str, max_tokens: int = None) -> str:
        if demos and all("target_value" in d for d in demos):
            return self.system.answer_letter(demos, inp)
        return self.system.answer_gen(task, demos, inp)


class LlamaBackend:
    name = "minicpm5-2b"

    def __init__(self, host: str = "http://127.0.0.1:8090",
                 max_tokens_mc: int = 128,
                 max_tokens_gen: int = 256,
                 enable_thinking: bool = False):
        self.host = host.rstrip("/")
        self.max_tokens_mc = max_tokens_mc
        self.max_tokens_gen = max_tokens_gen
        self.enable_thinking = enable_thinking

    def _chat(self, prompt: str, max_tokens: int) -> str:
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        last_err = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.host + "/v1/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=1800) as r:
                    resp = json.load(r)
                msg = resp["choices"][0]["message"]
                txt = msg.get("content") or ""
                if not txt and msg.get("reasoning_content"):
                    txt = msg["reasoning_content"]
                return txt
            except Exception as e:  # noqa: BLE001 — resilience over purity
                last_err = e
                time.sleep(3 + 5 * attempt)
        print(f"[llama-backend] giving up on request: {last_err}", flush=True)
        return ""

    def mc(self, item: dict, demos: list = None) -> int:
        txt = self._chat(format_mc_prompt(item, demos), self.max_tokens_mc)
        return parse_letter(txt, len(item["options"]))

    def gen(self, task: str, demos: list, inp: str, max_tokens: int = None) -> str:
        txt = self._chat(format_gen_prompt(task, demos, inp),
                         max_tokens or self.max_tokens_gen)
        # strip deep-thinking blocks if present
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
        return txt.strip()
