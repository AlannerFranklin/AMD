"""tf_distill.py —— 用 Token Factory（免费 OpenAI 兼容 API）批量造蒸馏数据。

要点：
  * 断点续传：输出是 append-only 的 jsonl，重跑会跳过已完成的行
  * 429 退避：读 Retry-After，睡够再试；不会把额度撞爆
  * 限速：默认 20 rpm（账号级上限），并发默认 4（上限 8）
  * 记账：打印响应头里的剩余额度，随时知道还能造多少

用法：
    export RADEON_API_KEY=rc-...
    python tf_distill.py --prompts /workspace/data/prompts.jsonl \
        --out /workspace/data/teacher.jsonl --model DeepSeek-V4-Flash --limit 2000

prompts.jsonl 每行：{"id": "q1", "prompt": "..."} 或 {"id":"q1","messages":[...]}

注意：这是应用层工具，可在本机或实例里跑；**不消耗 GPU 积分**。
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

BASE = os.environ.get("TF_BASE_URL", "https://developer.amd.com.cn/radeon/api/v1")


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    continue
    return done


def remaining(headers):
    keys = ("X-RateLimit-Remaining-User-Daily-USD",
            "X-RateLimit-Remaining-User-RPM")
    return {k: headers.get(k) for k in keys if headers.get(k) is not None}


def one_call(key, model, item, max_tokens, timeout=120):
    msgs = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    for attempt in range(6):
        try:
            r = requests.post(
                f"{BASE}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": model, "messages": msgs, "max_tokens": max_tokens},
                timeout=timeout,
            )
        except requests.RequestException as e:
            print(f"  [网络] {item['id']} {e}，5 秒后重试", flush=True)
            time.sleep(5)
            continue

        if r.status_code == 200:
            data = r.json()
            return {
                "id": item["id"],
                "model": model,
                "prompt": msgs,
                "response": data["choices"][0]["message"]["content"],
                "usage": data.get("usage"),
                "quota_left": remaining(r.headers),
            }
        if r.status_code == 429:
            wait = r.headers.get("Retry-After")
            wait = float(wait) if wait else min(60, 2 ** attempt)
            print(f"  [429] {item['id']} 等 {wait:.0f}s", flush=True)
            time.sleep(wait)
            continue
        print(f"  [错误 {r.status_code}] {item['id']} {r.text[:200]}", flush=True)
        return {"id": item["id"], "model": model, "prompt": msgs,
                "error": f"{r.status_code}: {r.text[:200]}"}

    return {"id": item["id"], "model": model, "prompt": msgs, "error": "retries exhausted"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", default="/workspace/data/teacher.jsonl")
    ap.add_argument("--model", default="DeepSeek-V4-Flash")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全部")
    ap.add_argument("--concurrency", type=int, default=4, help="并发上限 8")
    ap.add_argument("--rpm", type=int, default=20, help="每分钟请求数上限（账号级 20）")
    ap.add_argument("--max_tokens", type=int, default=800)
    args = ap.parse_args()

    key = os.environ.get("RADEON_API_KEY")
    if not key:
        sys.exit("先导出 RADEON_API_KEY（Token Factory 页面里的 rc- 开头密钥）")

    items = []
    with open(args.prompts, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if args.limit:
        items = items[: args.limit]

    done = load_done(args.out)
    todo = [x for x in items if x["id"] not in done]
    print(f"共 {len(items)} 条，已完成 {len(done)}，本次待跑 {len(todo)}", flush=True)
    if not todo:
        return

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    lock = threading.Lock()
    interval = 60.0 / max(args.rpm, 1)     # 客户端侧限速
    next_slot = [time.time()]
    t0 = time.time()
    count = [0]

    def worker(item):
        with lock:
            now = time.time()
            if next_slot[0] < now:
                next_slot[0] = now
            wait = next_slot[0] - now
            next_slot[0] += interval
        if wait > 0:
            time.sleep(wait)

        rec = one_call(key, args.model, item, args.max_tokens)
        with lock:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count[0] += 1
            if count[0] % 25 == 0:
                el = time.time() - t0
                rate = count[0] / el * 60
                left = (len(todo) - count[0]) / max(rate, 0.1)
                print(f"  {count[0]}/{len(todo)}  {rate:.1f} 条/分  剩余约 {left:.0f} 分钟", flush=True)
                if rec.get("quota_left"):
                    print(f"  额度剩余: {rec['quota_left']}", flush=True)

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker, todo))

    ok = sum(1 for _ in open(args.out, encoding="utf-8"))
    print(f"\n完成 {count[0]} 条，累计文件行数 {ok}，输出 {args.out}")
    print("重跑同一命令可继续（已完成的会被跳过）。")


if __name__ == "__main__":
    main()
