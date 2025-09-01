#!/usr/bin/env python
import os, json, random, argparse
from datetime import datetime, timezone

def now_utc_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def main():
    ap = argparse.ArgumentParser(description="Split essays chat JSONL into train/valid JSONL.")
    ap.add_argument("--in-jsonl", default="data/essays-g0.chat.jsonl")
    ap.add_argument("--out-dir",  default="data/sft")
    ap.add_argument("--valid-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = []
    with open(args.in_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))

    random.Random(args.seed).shuffle(data)
    n = len(data)
    n_valid = max(1, int(n * args.valid_frac))
    valid = data[:n_valid]
    train = data[n_valid:]

    for name, split in [("train", train), ("valid", valid)]:
        path = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for rec in split:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {name}: {len(split)} -> {path}")

    meta = {
        "ts": now_utc_iso(),
        "source": args.in_jsonl,
        "seed": args.seed,
        "valid_frac": args.valid_frac,
        "counts": {"train": len(train), "valid": len(valid)}
    }
    with open(os.path.join(args.out_dir, "SPLIT.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("OK")

if __name__ == "__main__":
    main()
