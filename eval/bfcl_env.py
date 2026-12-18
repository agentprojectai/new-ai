"""BFCL v4 agentic tool-use environment.

Vendors the official Berkeley Function Calling Leaderboard v4 evaluation
contract: real function-doc corpora, simulated API implementations and the
state-based multi-turn checker, loaded from the pinned gorilla checkout.

This module is the *environment* (the world + the official scorekeeper).
It contains no model-side solvers: both backends face the same tool docs,
the same observation loop, and the same checker.
"""
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BFCL = os.path.join(
    HERE, "..", "work", "deps", "gorilla_repo", "berkeley-function-call-leaderboard")


class BFCL:
    def __init__(self, root: str = None):
        self.root = os.path.abspath(root or os.environ.get("BFCL_ROOT", DEFAULT_BFCL))
        if self.root not in sys.path:
            sys.path.insert(0, self.root)
        self.data_dir = os.path.join(self.root, "bfcl_eval", "data")
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (  # noqa: E402
            multi_turn_checker, multi_turn_irrelevance_checker)
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (  # noqa: E402
            execute_multi_turn_func_call)
        from bfcl_eval.constants.executable_backend_config import (  # noqa: E402
            CLASS_FILE_PATH_MAPPING)
        self.multi_turn_checker = multi_turn_checker
        self.multi_turn_irrelevance_checker = multi_turn_irrelevance_checker
        self.execute = execute_multi_turn_func_call
        self.class_module = {k: v.rsplit(".", 1)[-1] for k, v in
                             CLASS_FILE_PATH_MAPPING.items()}

    # ---------- data loading ----------
    def _jsonl(self, path):
        out = []
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def load_category(self, category: str):
        entries = self._jsonl(os.path.join(self.data_dir, f"BFCL_v4_{category}.json"))
        gold_path = os.path.join(self.data_dir, "possible_answer",
                                 f"BFCL_v4_{category}.json")
        gold = {}
        if os.path.exists(gold_path):
            for g in self._jsonl(gold_path):
                gold[g["id"]] = g["ground_truth"]
        return entries, gold

    def func_docs(self, involved_classes):
        docs = []
        for cls in involved_classes:
            mod = self.class_module[cls]
            path = os.path.join(self.data_dir, "multi_turn_func_doc", f"{mod}.json")
            if os.path.exists(path):
                docs.extend(self._jsonl(path))
        return docs

    def simple_docs(self, entry):
        return entry.get("function", [])

    # ---------- prompt construction (identical for every backend) ----------
    @staticmethod
    def format_docs(docs, names_only=False):
        lines = []
        for d in docs:
            name = d["name"]
            params = d.get("parameters", {}).get("properties", {})
            sig = ", ".join(params.keys())
            desc = (d.get("description") or "").split("Tool description:")[-1].strip()
            if names_only:
                lines.append(f"{name}({sig})")
            else:
                desc = " ".join(desc.split())[:220]
                lines.append(f"{name}({sig}) — {desc}")
        return "\n".join(lines)

    @staticmethod
    def format_prompt(docs_text, turns, instruction, demos_text=""):
        """turns: list of (instruction, [call, ...], [result, ...]) history."""
        convo = []
        for instr, calls, results in turns:
            convo.append(f"USER: {instr}")
            convo.append("ASSISTANT: " + ("\n".join(calls) if calls else "DONE"))
            if results:
                convo.append("TOOL: " + " | ".join(str(r)[:200] for r in results))
        convo.append(f"USER: {instruction}")
        convo.append("ASSISTANT:")
        return (
            "You are an agent controlling tools. Each turn, respond with one or "
            "more tool calls, one per line, exactly in the form "
            "method_name(arg='value', other=3). Use only the tools listed. When "
            "the request is complete or impossible, respond with exactly: DONE\n\n"
            f"TOOLS:\n{docs_text}\n\n"
            + (f"{demos_text}\n" if demos_text else "")
            + "CONVERSATION:\n" + "\n".join(convo)
        )

    # ---------- call extraction (format parser, shared by all backends) ----------
    CALL_START = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")

    @classmethod
    def parse_calls(cls, text: str):
        """Extract `name(args)` call strings; strip Class. prefixes; balanced parens."""
        text = re.sub(r"```.*?```", "\n", text, flags=re.S)
        calls, i = [], 0
        while True:
            m = cls.CALL_START.search(text, i)
            if not m:
                break
            name = m.group(1)
            if name.lower() in ("done", "none", "note", "output", "example"):
                i = m.end()
                continue
            depth, j = 1, m.end()
            in_str = None
            while j < len(text) and depth:
                c = text[j]
                if in_str:
                    if c == in_str and text[j - 1] != "\\":
                        in_str = None
                elif c in "'\"":
                    in_str = c
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                j += 1
            if depth == 0:
                args = text[m.end():j - 1]
                if "." in name:
                    name = name.rsplit(".", 1)[-1]
                calls.append(f"{name}({args})")
                i = j
            else:
                i = m.end()
        return calls

    # ---------- execution ----------
    def execute_calls(self, calls, entry, model_name):
        if not calls:
            return [], {}
        results, instances = self.execute(
            func_call_list=calls,
            initial_config=entry.get("initial_config", {}),
            involved_classes=entry.get("involved_classes", ["MathAPI"]),
            model_name=model_name,
            test_entry_id=entry["id"],
            long_context=("long_context" in entry["id"] or "composite" in entry["id"]),
            is_evaL_run=True,
        )
        return [str(r) for r in results], instances

    # ---------- official scoring ----------
    def score_multi_turn(self, decoded, entry, gold, model_name):
        """decoded: list[turn][substep][calls]; gold: list[turn][calls]."""
        res = self.multi_turn_checker(decoded, gold, entry, entry["id"], model_name)
        if not res.get("valid"):
            return False, json.dumps(res.get("error_type", "?")) + " " + json.dumps(
                res.get("error_message", ""))[-200:] + " " + json.dumps(
                res.get("metadata", ""))[-260:]
        res2 = self.multi_turn_irrelevance_checker(decoded, gold)
        if not res2.get("valid"):
            return False, json.dumps(res2.get("error_type", "?"))
        return True, "ok"


# ---------- simple (AST) category support ----------
def load_ast_checker():
    path = os.path.join(BFCL().root, "bfcl_eval", "eval_checker", "ast_eval",
                        "ast_checker.py")
    spec = importlib.util.spec_from_file_location("bfcl_ast_checker", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("bfcl_eval.eval_checker.ast_eval.ast_checker", mod)
    spec.loader.exec_module(mod)
    return mod
