#!/usr/bin/env python3
"""
16-prompt knowledge, reasoning, and coding eval + optional llama-perplexity check.

Example:
  python3 scripts/eval_quality.py \
    --server ./build-p100-fa/bin/llama-server \
    --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
    --ctk q8_0 --ctv q8_0 --thinking
"""

import argparse
import glob
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request

EVAL_SUITE = [
    ("K1_history",  "What year was the Treaty of Westphalia signed? Reply with ONLY the 4-digit year.", r"\b1648\b"),
    ("K2_chem",     "What is the atomic number of Gold (Au)? Reply with ONLY the integer.", r"\b79\b"),
    ("K3_bio",      "What is the canonical PAM sequence for Streptococcus pyogenes Cas9 (SpCas9)? Reply concisely.", r"NGG"),
    ("K4_cs",       "What is the worst-case time complexity of heapsort? Reply using Big-O notation only.", r"O\s*\(\s*n\s*log\s*n\s*\)"),
    ("K5_geo",      "What is the capital city of Kazakhstan? Reply with ONLY the city name.", r"Astana"),
    ("K6_phys",     "In special relativity, if a particle moves at v = 0.6c, what is its Lorentz factor gamma? Give the exact number.", r"1\.25|5/4"),
    ("R1_arith",    "Compute 347 * 289. Reply with ONLY the integer.", r"100283"),
    ("R2_algebra",  "Solve for x: 3(2x - 5) + 4 = 2(x + 7) - 1. Reply with ONLY the value of x.", r"\b6\b"),
    ("R3_prob",     "A fair 6-sided die is rolled twice. What is the probability that the sum is 9? Give the simplified fraction.", r"1/9"),
    ("R4_logic",    "All blorps are zigs. Some zigs are quuxes. Does it necessarily follow that some blorps are quuxes? Answer YES or NO only.", r"\bNO\b"),
    ("R5_seq",      "Find the next number in the sequence: 2, 6, 12, 20, 30, 42, ?. Reply with ONLY the integer.", r"\b56\b"),
    ("C1_python",   "What does `list(map(lambda x: x*x, filter(lambda x: x%2==1, range(6))))` evaluate to in Python? Reply with ONLY the list.", r"\[\s*1\s*,\s*9\s*,\s*25\s*\]"),
    ("C2_bit",      "What is the value of `(0xA5 & 0x3C) >> 2` in decimal? Reply with ONLY the integer.", r"\b9\b"),
    ("C3_sql",      "In SQL, which clause filters grouped rows AFTER `GROUP BY` aggregation? Reply with ONLY the SQL keyword.", r"\bHAVING\b"),
    ("C4_cuda",     "In NVIDIA CUDA, how many threads are in a single warp? Reply with ONLY the integer.", r"\b32\b"),
    ("C5_json",     "Return ONLY valid JSON with keys `name` set to `p100` and `vram_gb` set to integer `16`, with no markdown fences.", r'^\s*\{\s*"name"\s*:\s*"p100"\s*,\s*"vram_gb"\s*:\s*16\s*\}\s*$'),
]


def build_unique_corpus(dest: str) -> int:
    chunks = []
    seen = set()
    candidates = (
        sorted(glob.glob("/usr/share/doc/*/README*"))[:40]
        + sorted(glob.glob("/usr/lib/python3.*/email/*.py"))[:15]
        + sorted(glob.glob("/usr/lib/python3.*/urllib/*.py"))[:10]
    )
    total = 0
    for path in candidates:
        if path.endswith(".gz") or os.path.isdir(path):
            continue
        try:
            text = open(path, "r", errors="ignore").read()
            if len(text) < 300:
                continue
            text = text[:3500]
            h = hash(text[:200])
            if h in seen:
                continue
            seen.add(h)
            chunks.append(text)
            total += len(text)
            if total >= 48000:
                break
        except Exception:
            pass
    with open(dest, "w") as f:
        f.write("\n\n".join(chunks))
    return total


def run_perplexity(binary: str, model: str, corpus: str, ctk: str, ctv: str, chunks: int) -> tuple[float, float]:
    cmd = [
        binary,
        "-m", model,
        "-f", corpus,
        "-ngl", "99",
        "-fa", "on",
        "-c", "512",
        "-b", "512",
        "-ub", "512",
        "-ctk", ctk,
        "-ctv", ctv,
        "--chunks", str(chunks),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    matches = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout)
    if matches:
        return float(matches[-1][0]), float(matches[-1][1])
    raise RuntimeError(f"Failed to parse perplexity output:\n{p.stdout[-400:]}")


def run_eval(server: str, model: str, ctk: str, ctv: str, thinking: bool, port: int) -> dict:
    cmd = [
        server,
        "-m", model,
        "-a", "nanbeige",
        "-ngl", "99",
        "-np", "1",
        "--fit", "off",
        "--cache-ram", "0",
        "-fa", "on",
        "-ctk", ctk,
        "-ctv", ctv,
        "-c", "8192",
        "-b", "1024",
        "-ub", "512",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ready = False
        for _ in range(45):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1)
        if not ready:
            raise RuntimeError("llama-server failed to start")

        passed = 0
        total_gen = 0
        details = []
        for qid, qtext, pattern in EVAL_SUITE:
            payload = json.dumps({
                "model": "nanbeige",
                "messages": [{"role": "user", "content": qtext}],
                "max_tokens": 1024 if thinking else 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": thinking},
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            ans = (d["choices"][0]["message"].get("content") or "").strip()
            total_gen += d.get("usage", {}).get("completion_tokens", 0)
            ok = bool(re.search(pattern, ans, re.IGNORECASE))
            if ok:
                passed += 1
            details.append({"id": qid, "ok": ok, "answer": ans[:120]})

        pct = round(100.0 * passed / len(EVAL_SUITE), 1)
        fails = [x["id"] for x in details if not x["ok"]]
        return {
            "passed": passed,
            "total": len(EVAL_SUITE),
            "pct": pct,
            "completion_tokens": total_gen,
            "fails": fails,
            "details": details,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 16-prompt eval and optional perplexity check.")
    ap.add_argument("--server", required=True, help="Path to llama-server binary")
    ap.add_argument("--model", required=True, help="Path to GGUF model")
    ap.add_argument("--ctk", default="q8_0", help="KV cache K type")
    ap.add_argument("--ctv", default="q8_0", help="KV cache V type")
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    ap.add_argument("--port", type=int, default=8089, help="Local HTTP port")
    ap.add_argument("--perplexity-bin", help="Optional path to llama-perplexity binary")
    ap.add_argument("--corpus", help="Optional text corpus for perplexity (auto-built on Linux if omitted)")
    ap.add_argument("--chunks", type=int, default=20, help="Perplexity chunks")
    args = ap.parse_args()

    out = {}
    if args.perplexity_bin:
        corpus = args.corpus
        tmp = None
        if not corpus:
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
            corpus = tmp.name
            tmp.close()
            nbytes = build_unique_corpus(corpus)
            if nbytes == 0:
                raise RuntimeError("Could not auto-build corpus; pass --corpus explicitly")
        try:
            ppl, err = run_perplexity(args.perplexity_bin, args.model, corpus, args.ctk, args.ctv, args.chunks)
            out["perplexity"] = {"ppl": ppl, "err": err}
            print(f"Perplexity ({args.ctk}/{args.ctv}): {ppl:.4f} +/- {err:.4f}", flush=True)
        finally:
            if tmp and os.path.exists(tmp.name):
                os.unlink(tmp.name)

    res = run_eval(args.server, args.model, args.ctk, args.ctv, args.thinking, args.port)
    out["eval"] = res
    mode = "thinking" if args.thinking else "no-think"
    print(
        f"Eval ({mode}): {res['passed']}/{res['total']} ({res['pct']}%)  "
        f"gen={res['completion_tokens']} tok  fails={res['fails']}",
        flush=True,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
