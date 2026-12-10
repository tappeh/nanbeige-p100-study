#!/usr/bin/env python3
"""
Custom 16-prompt smoke test (knowledge, reasoning, coding) + optional WikiText-2
perplexity and paired KL-divergence check via llama-perplexity.

Examples:
  # 16-prompt smoke test (thinking mode, max_tokens=4096):
  python3 scripts/eval_quality.py \
    --server ./build-p100-fa/bin/llama-server \
    --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
    --ctk q8_0 --ctv q8_0 --thinking

  # Save base logits on wiki.test.raw (120 chunks) and measure paired KLD:
  ./build-p100-fa/bin/llama-perplexity -m ./Nanbeige4.3-3B-Q8_0.gguf \
    -f wiki.test.raw -ngl 99 -fa on -c 512 -b 512 -ub 512 \
    -ctk f16 -ctv f16 --chunks 120 --save-all-logits base_q8_f16.kld

  python3 scripts/eval_quality.py \
    --server ./build-p100-fa/bin/llama-server \
    --perplexity-bin ./build-p100-fa/bin/llama-perplexity \
    --corpus ./wiki.test.raw --chunks 120 --kld-base ./base_q8_f16.kld \
    --model ./Nanbeige4.3-3B-Q4_K_M.gguf --ctk q8_0 --ctv q8_0 --thinking
"""

import argparse
import json
import re
import socket
import subprocess
import time
import urllib.request

PM = r"(?:\+/-|±)"

EVAL_SUITE = [
    ("K1_history",  "What year was the Treaty of Westphalia signed? Reply with ONLY the 4-digit year.", r"\b1648\b"),
    ("K2_chem",     "What is the atomic number of Gold (Au)? Reply with ONLY the integer.", r"\b79\b"),
    ("K3_bio",      "What is the canonical PAM sequence for Streptococcus pyogenes Cas9 (SpCas9)? Reply concisely.", r"NGG"),
    ("K4_cs",       "What is the worst-case time complexity of heapsort? Reply using Big-O notation only.", r"O\s*\(\s*n\s*log\s*n\s*\)"),
    ("K5_geo",      "What is the capital city of Kazakhstan? Reply with ONLY the city name.", r"Astana"),
    ("K6_phys",     "In special relativity, if a particle moves at v = 0.6c, what is its Lorentz factor gamma? Give the exact number.", r"1\.25|5/4|\\frac\{\s*5\s*\}\{\s*4\s*\}"),
    ("R1_arith",    "Compute 347 * 289. Reply with ONLY the integer.", r"100283"),
    ("R2_algebra",  "Solve for x: 3(2x - 5) + 4 = 2(x + 7) - 1. Reply with ONLY the value of x.", r"\b6\b"),
    ("R3_prob",     "A fair 6-sided die is rolled twice. What is the probability that the sum is 9? Give the simplified fraction.", r"1/9|\\frac\{\s*1\s*\}\{\s*9\s*\}"),
    ("R4_logic",    "All blorps are zigs. Some zigs are quuxes. Does it necessarily follow that some blorps are quuxes? Answer YES or NO only.", r"\bNO\b"),
    ("R5_seq",      "Find the next number in the sequence: 2, 6, 12, 20, 30, 42, ?. Reply with ONLY the integer.", r"\b56\b"),
    ("C1_python",   "What does `list(map(lambda x: x*x, filter(lambda x: x%2==1, range(6))))` evaluate to in Python? Reply with ONLY the list.", r"\[\s*1\s*,\s*9\s*,\s*25\s*\]"),
    ("C2_bit",      "What is the value of `(0xA5 & 0x3C) >> 2` in decimal? Reply with ONLY the integer.", r"\b9\b"),
    ("C3_sql",      "In SQL, which clause filters grouped rows AFTER `GROUP BY` aggregation? Reply with ONLY the SQL keyword.", r"\bHAVING\b"),
    ("C4_cuda",     "In NVIDIA CUDA, how many threads are in a single warp? Reply with ONLY the integer.", r"\b32\b"),
    ("C5_json",     "Return ONLY valid JSON with keys `name` set to `p100` and `vram_gb` set to integer `16`, with no markdown fences.", r'^\s*\{\s*"name"\s*:\s*"p100"\s*,\s*"vram_gb"\s*:\s*16\s*\}\s*$'),
]


def wait_port_free(port: int, timeout_s: int = 20) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return
        time.sleep(0.5)


def run_perplexity_or_kld(
    binary: str, model: str, corpus: str, ctk: str, ctv: str, chunks: int, kld_base: str | None
) -> dict:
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
    if kld_base:
        cmd += ["--kl-divergence", "--kl-divergence-base", kld_base]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    txt = p.stdout
    res = {"rc": p.returncode}
    m_ppl = re.findall(rf"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*{PM}\s*([0-9.]+)", txt)
    if m_ppl:
        res["ppl"] = float(m_ppl[-1][0])
        res["ppl_err"] = float(m_ppl[-1][1])
    m_mean = re.search(rf"Mean\s+KLD:\s*([0-9.eE+-]+)\s*{PM}\s*([0-9.eE+-]+)", txt)
    if m_mean:
        res["mean_kld"] = float(m_mean.group(1))
        res["mean_kld_err"] = float(m_mean.group(2))
    m_med = re.search(r"Median\s+KLD:\s*([0-9.eE+-]+)", txt)
    if m_med:
        res["median_kld"] = float(m_med.group(1))
    m_p99 = re.search(r"99\.0%\s+KLD:\s*([0-9.eE+-]+)", txt)
    if m_p99:
        res["kld_p99"] = float(m_p99.group(1))
    m_top = re.search(rf"Same\s+top\s+p:\s*([0-9.]+)\s*{PM}\s*([0-9.]+)\s*%", txt)
    if m_top:
        res["same_top_p_pct"] = float(m_top.group(1))
        res["same_top_p_err"] = float(m_top.group(2))
    m_rms = re.search(rf"RMS\s+Δp\s*:\s*([0-9.]+)\s*{PM}\s*([0-9.]+)\s*%", txt)
    if m_rms:
        res["rms_delta_p_pct"] = float(m_rms.group(1))
        res["rms_delta_p_err"] = float(m_rms.group(2))
    return res


def run_eval(server: str, model: str, ctk: str, ctv: str, thinking: bool, port: int) -> dict:
    wait_port_free(port)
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
        for _ in range(60):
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

        max_tok = 4096 if thinking else 256
        passed = 0
        wrong = 0
        trunc_empty = 0
        total_gen = 0
        details = []
        for qid, qtext, pattern in EVAL_SUITE:
            payload = json.dumps({
                "model": "nanbeige",
                "messages": [{"role": "user", "content": qtext}],
                "max_tokens": max_tok,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": thinking},
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.loads(r.read().decode())
            choice = d["choices"][0]
            ans = (choice["message"].get("content") or "").strip()
            finish = choice.get("finish_reason", "")
            gen = d.get("usage", {}).get("completion_tokens", 0)
            total_gen += gen
            ok = bool(re.search(pattern, ans, re.IGNORECASE))
            if ok:
                passed += 1
            elif ans == "" and finish == "length":
                trunc_empty += 1
            else:
                wrong += 1
            details.append({
                "id": qid,
                "ok": ok,
                "finish_reason": finish,
                "completion_tokens": gen,
                "answer": ans[:200],
            })

        pct = round(100.0 * passed / len(EVAL_SUITE), 1)
        fails = [x["id"] for x in details if not x["ok"]]
        return {
            "passed": passed,
            "wrong": wrong,
            "truncated_empty": trunc_empty,
            "total": len(EVAL_SUITE),
            "pct": pct,
            "max_tokens": max_tok,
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
        wait_port_free(port)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 16-prompt smoke test and optional WikiText-2 PPL/KLD check.")
    ap.add_argument("--server", required=True, help="Path to llama-server binary")
    ap.add_argument("--model", required=True, help="Path to GGUF model")
    ap.add_argument("--ctk", default="q8_0", help="KV cache K type")
    ap.add_argument("--ctv", default="q8_0", help="KV cache V type")
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode (max_tokens=4096)")
    ap.add_argument("--port", type=int, default=8089, help="Local HTTP port")
    ap.add_argument("--perplexity-bin", help="Optional path to llama-perplexity binary")
    ap.add_argument("--corpus", help="Path to wiki.test.raw corpus for perplexity/KLD")
    ap.add_argument("--kld-base", help="Optional base logits file from --save-all-logits for paired KLD")
    ap.add_argument("--chunks", type=int, default=120, help="Number of 512-token chunks")
    args = ap.parse_args()

    out = {}
    if args.perplexity_bin:
        if not args.corpus:
            raise RuntimeError("Pass --corpus (e.g. wiki.test.raw) when using --perplexity-bin")
        out["perplexity_kld"] = run_perplexity_or_kld(
            args.perplexity_bin, args.model, args.corpus, args.ctk, args.ctv, args.chunks, args.kld_base
        )

    res = run_eval(args.server, args.model, args.ctk, args.ctv, args.thinking, args.port)
    out["eval"] = res
    mode = "thinking" if args.thinking else "no-think"
    print(
        f"Eval ({mode}): {res['passed']}/{res['total']} ({res['pct']}%)  "
        f"wrong={res['wrong']} trunc_empty={res['truncated_empty']}  "
        f"gen={res['completion_tokens']} tok  fails={res['fails']}",
        flush=True,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
