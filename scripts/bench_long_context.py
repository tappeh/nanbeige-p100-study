#!/usr/bin/env python3
"""
End-to-end long-context throughput and needle-in-a-haystack benchmark for llama-server.

Example:
  python3 scripts/bench_long_context.py \
    --server ./build-p100-fa/bin/llama-server \
    --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
    --ctx 131072 --ctk q8_0 --ctv q8_0 --ub 1024 \
    --lengths 4096 32000 105000
"""

import argparse
import json
import subprocess
import time
import urllib.request


def get_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=5,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return -1


def get_rss_mib(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-p", str(pid), "-o", "rss="], timeout=5)
        return round(int(out.decode().strip()) / 1024.0, 1)
    except Exception:
        return -1.0


def make_prompt(target_tokens: int, needle: str) -> str:
    chunk = (
        "The quick brown fox jumps over the lazy dog near the quiet river bank "
        "while silver clouds drift steadily across the northern valley. "
    )
    # ~24 tokens per chunk
    n_chunks = max(10, target_tokens // 24)
    mid = n_chunks // 2
    parts = (
        [chunk] * mid
        + [f" CRITICAL RECORD: The verification passcode is {needle}. Remember it exactly. "]
        + [chunk] * (n_chunks - mid)
    )
    return (
        "Read the document below carefully. First state the exact verification passcode found in the document, "
        "then write a concise 90-word explanation of why memory bandwidth governs large-context LLM decoding.\n\n"
        + "".join(parts)
        + "\n\nRespond with the exact verification passcode first, followed by your 90-word explanation."
    )


def wait_for_health(url: str, proc: subprocess.Popen, timeout_s: int = 60) -> bool:
    for _ in range(timeout_s):
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark llama-server at long context lengths.")
    ap.add_argument("--server", required=True, help="Path to llama-server binary")
    ap.add_argument("--model", required=True, help="Path to GGUF model")
    ap.add_argument("--ctx", type=int, default=131072, help="Context size (-c)")
    ap.add_argument("--ctk", default="q8_0", help="KV cache K type")
    ap.add_argument("--ctv", default="q8_0", help="KV cache V type")
    ap.add_argument("--ub", type=int, default=1024, help="Microbatch size (-ub)")
    ap.add_argument("--batch", type=int, default=2048, help="Batch size (-b)")
    ap.add_argument("--ngl", type=int, default=99, help="GPU layers (-ngl)")
    ap.add_argument("--port", type=int, default=8089, help="Local HTTP port")
    ap.add_argument("--gen-tokens", type=int, default=128, help="Completion token count")
    ap.add_argument("--timeout", type=int, default=2400, help="HTTP and server timeout (seconds)")
    ap.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[4096, 32000],
        help="Prompt token lengths to benchmark",
    )
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra args for llama-server")
    args = ap.parse_args()

    cmd = [
        args.server,
        "-m", args.model,
        "-a", "nanbeige",
        "-ngl", str(args.ngl),
        "-np", "1",
        "--fit", "off",
        "--cache-ram", "0",
        "-fa", "on",
        "-ctk", args.ctk,
        "-ctv", args.ctv,
        "-c", str(args.ctx),
        "-b", str(args.batch),
        "-ub", str(args.ub),
        "--timeout", str(args.timeout),
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ] + args.extra

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_for_health(f"http://127.0.0.1:{args.port}/health", proc, timeout_s=60):
            raise RuntimeError("llama-server failed to start (check VRAM / flags)")

        idle_vram = get_vram_mib()
        idle_rss = get_rss_mib(proc.pid)
        peak_vram = idle_vram
        peak_rss = idle_rss
        print(f"Loaded: idle_vram={idle_vram} MiB  idle_rss={idle_rss} MiB", flush=True)

        results = []
        for idx, length in enumerate(args.lengths):
            needle = f"PASS-{length}-{idx + 1}"
            payload = json.dumps({
                "model": "nanbeige",
                "messages": [{"role": "user", "content": make_prompt(length, needle)}],
                "max_tokens": args.gen_tokens,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": args.thinking},
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                data = json.loads(resp.read().decode())
            wall_s = round(time.time() - t0, 2)

            vram = get_vram_mib()
            rss = get_rss_mib(proc.pid)
            peak_vram = max(peak_vram, vram)
            peak_rss = max(peak_rss, rss)

            timings = data.get("timings", {})
            usage = data.get("usage", {})
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            content_hit = needle in content
            reasoning_hit = needle in reasoning

            row = {
                "target_tokens": length,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pp_tps": round(timings.get("prompt_per_second", 0.0), 2),
                "tg_tps": round(timings.get("predicted_per_second", 0.0), 2),
                "wall_s": wall_s,
                "needle_ok": content_hit,
                "reasoning_needle_ok": reasoning_hit,
                "vram_mib": vram,
                "rss_mib": rss,
            }
            results.append(row)
            print(
                f"[{length:6d}t] prompt={row['prompt_tokens']}  "
                f"pp={row['pp_tps']:.1f} tok/s  tg={row['tg_tps']:.1f} tok/s  "
                f"wall={wall_s:.1f}s  needle={'PASS' if content_hit else 'FAIL'}  "
                f"reasoning_hit={reasoning_hit}  "
                f"vram={vram} MiB  rss={rss} MiB",
                flush=True,
            )

        summary = {
            "idle_vram_mib": idle_vram,
            "peak_vram_mib": peak_vram,
            "idle_rss_mib": idle_rss,
            "peak_rss_mib": peak_rss,
            "runs": results,
        }
        print(json.dumps(summary, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    main()
