"""Summarise results/<model>/episodes.jsonl into tables (printed and saved as results/summary.md).

    python scripts/summarize.py
"""
import glob
import json
import os
from collections import defaultdict

ROOT = "results"
VARIANT_ORDER = ["none", "recent", "full", "viewpoint", "notes"]
TASK_ORDER = ["fetch", "hidden", "collect", "stale"]


def load():
    rows = {}
    for path in glob.glob(os.path.join(ROOT, "*", "episodes.jsonl")):
        with open(path) as f:
            for line in f:
                m = json.loads(line)
                rows[(m["model"], m["variant"], m["task"], m["seed"])] = m  # last write wins
    return list(rows.values())


def pct(xs):
    return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"


def mean(xs):
    return f"{sum(xs) / len(xs):.1f}" if xs else "-"


def main():
    rows = load()
    if not rows:
        print("No results yet.")
        return
    out = []
    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model]
        variants = [v for v in VARIANT_ORDER if any(r["variant"] == v for r in mr)]
        tasks = [t for t in TASK_ORDER if any(r["task"] == t for r in mr)]
        cell = defaultdict(list)
        for r in mr:
            cell[(r["variant"], r["task"])].append(r)
        out.append(f"\n## {model}\n\nSuccess rate (episodes per cell in brackets)\n")
        out.append("| memory | " + " | ".join(tasks) + " | all |")
        out.append("|---" * (len(tasks) + 2) + "|")
        for v in variants:
            cells = [f"{pct([r['success'] for r in cell[(v, t)]])} ({len(cell[(v, t)])})" for t in tasks]
            allr = [r["success"] for t in tasks for r in cell[(v, t)]]
            out.append(f"| {v} | " + " | ".join(cells) + f" | {pct(allr)} |")
        out.append("\nBehaviour (averages per episode)\n")
        out.append("| memory | steps | looks | invalid actions | looks at old spot (stale) | wrong objects placed | seconds |")
        out.append("|---|---|---|---|---|---|---|")
        for v in variants:
            vr = [r for r in mr if r["variant"] == v]
            st = [r for r in vr if r["task"] == "stale"]
            out.append(f"| {v} | {mean([r['steps'] for r in vr])} | {mean([r['look'] for r in vr])} | "
                       f"{mean([r['invalid'] for r in vr])} | {mean([r['stale_revisit'] for r in st])} | "
                       f"{mean([r['wrong_placed'] for r in vr])} | {mean([r['seconds'] for r in vr])} |")
        out.append("\nHow failed episodes ended\n")
        for v in variants:
            reasons = defaultdict(int)
            for r in mr:
                if r["variant"] == v and not r["success"]:
                    reasons[r["reason"]] += 1
            out.append(f"- {v}: " + (", ".join(f"{k} {n}" for k, n in sorted(reasons.items())) or "no failures"))
    text = "\n".join(out)
    print(text)
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write("# Results\n" + text + "\n")
    print(f"\nSaved {os.path.join(ROOT, 'summary.md')}")


if __name__ == "__main__":
    main()
