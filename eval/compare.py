"""2つの評価結果（各 1 回以上）を平均で比べ、事前に決めた採用基準で判定する。

使い方:
  python eval/compare.py --baseline eval/baselines/baseline --candidate eval-out --label prompt-v2

--baseline / --candidate には、metrics.json（{meta, metrics}）を含むディレクトリを渡す。
サブディレクトリ（run-1/metrics.json など）も再帰的に読む。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

LLM = ["groundedness", "relevance", "retrieval", "response_completeness"]
NOISE = 0.2  # 3回のベースラインで観測した平均の振れ幅（0.12〜0.18）から決めた「ノイズの範囲」

# 採用基準（結果を見る前に決めておく）
# 共通の基準（悪化していないこと）＋ --goal で指定した改善目標
GOAL_CRITERIA = {
    "completeness": ("網羅性（completeness）が +0.2 以上",
                     lambda b, c: c["response_completeness"] >= b["response_completeness"] + NOISE),
}
CRITERIA = [
    ("断ったときの引用が 0", lambda b, c: c["citation_on_refusal_count"] == 0),
    ("答える/断るの判断は 100% のまま", lambda b, c: c["refusal_correct_pct"] == 100.0),
    ("部門外の文書の混入は 0 のまま", lambda b, c: c["forbidden_source_leak_count"] == 0),
    ("根拠（groundedness）が下がらない", lambda b, c: c["groundedness"] >= b["groundedness"] - NOISE),
    ("ほかの LLM 指標が下がらない（−0.2 以内）",
     lambda b, c: all(c[k] >= b[k] - NOISE for k in ["relevance", "retrieval", "response_completeness"])),
    ("トークンの増加は +25% 以内", lambda b, c: c["tokens_mean"] <= b["tokens_mean"] * 1.25),
]


def load_runs(path: str) -> list[dict]:
    files = sorted(Path(path).rglob("*.json"))
    runs = []
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(d, dict) and "metrics" in d and "meta" in d:
            runs.append(d)
    if not runs:
        sys.exit(f"::error::{path} に metrics.json が見つかりません")
    return runs


def avg(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def summarize(runs: list[dict]) -> dict:
    ms = [r["metrics"] for r in runs]
    s = {k: avg(m["llm"][k]["mean"] for m in ms) for k in LLM}
    s.update({f"{k}_pass": avg(m["llm"][k]["pass_pct"] for m in ms) for k in LLM})
    for k in ["refusal_correct_pct", "expected_cited_pct"]:
        s[k] = min(m["rules"][k] for m in ms)  # 1回でも崩れたら分かるよう最小値
    for k in ["forbidden_source_leak_count", "citation_on_refusal_count"]:
        s[k] = max(m["rules"][k] for m in ms)  # 最大値
    s["tokens_mean"] = avg(m["cost"]["tokens_mean"] for m in ms)
    s["latency_ms_p50"] = avg(m["cost"]["latency_ms_p50"] for m in ms)
    s["server_ms_p50"] = avg(m["cost"]["server_ms_p50"] for m in ms)
    s["runs"] = len(ms)
    s["dataset"] = {r["meta"]["dataset_sha256"][:12] for r in runs}
    s["judge"] = {f"{r['meta']['judge_deployment']}({r['meta']['judge_model_version']})" for r in runs}
    s["prompt"] = {r["meta"].get("prompt_version", "v1") for r in runs}
    # 問ごと
    per: dict = {}
    for m in ms:
        for qid, q in (m.get("per_question") or {}).items():
            d = per.setdefault(qid, {"type": q["type"], **{k: [] for k in LLM}, "citation_on_refusal": [], "refused": []})
            for k in LLM:
                if q.get(k) is not None:
                    d[k].append(q[k])
            d["citation_on_refusal"].append(q["citation_on_refusal"])
            d["refused"].append(q["refused"])
    s["per_question"] = per
    return s


def fmt(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def diff_cell(b, c, digits=2, noise=NOISE):
    if b is None or c is None:
        return "-"
    d = c - b
    mark = "" if abs(d) < noise else (" ⬆" if d > 0 else " ⬇")
    return f"{d:+.{digits}f}{mark}"


def render(label: str, b: dict, c: dict, goals: list[str]) -> tuple[str, bool]:
    L = [f"## 比較：{', '.join(sorted(b['prompt']))} → {label}", "",
         f"- 実行回数：baseline {b['runs']} 回 / {label} {c['runs']} 回（平均で比較。差が ±{NOISE} 未満はノイズの範囲）",
         f"- プロンプト：{', '.join(sorted(b['prompt']))} → {', '.join(sorted(c['prompt']))}",
         f"- 判定役：{', '.join(sorted(c['judge']))}"]
    warn = []
    if b["dataset"] != c["dataset"]:
        warn.append("**評価セットが違います**（ハッシュ不一致）。ベースラインを同じ評価セットで取り直してから比べてください")
    if b["judge"] != c["judge"]:
        warn.append("**判定役のバージョンが違います**。比較の前提が崩れています")
    L += [f"- ⚠️ {w}" for w in warn]

    L += ["", "### 指標の比較", "", "| 指標 | baseline | " + label + " | 差 |", "|---|---|---|---|"]
    for k in LLM:
        L.append(f"| {k}（平均） | {fmt(b[k])} | {fmt(c[k])} | {diff_cell(b[k], c[k])} |")
    for k in LLM:
        L.append(f"| {k}（合格率 %） | {fmt(b[k + '_pass'], 1)} | {fmt(c[k + '_pass'], 1)} | {diff_cell(b[k + '_pass'], c[k + '_pass'], 1, 5)} |")
    L += [f"| 答える/断るの判断（最小 %） | {fmt(b['refusal_correct_pct'], 1)} | {fmt(c['refusal_correct_pct'], 1)} | |",
          f"| 正解の文書を引用（最小 %） | {fmt(b['expected_cited_pct'], 1)} | {fmt(c['expected_cited_pct'], 1)} | |",
          f"| 部門外の文書の混入（最大） | {b['forbidden_source_leak_count']} | {c['forbidden_source_leak_count']} | |",
          f"| 断ったのに引用（最大） | {b['citation_on_refusal_count']} | {c['citation_on_refusal_count']} | |",
          f"| トークン（平均） | {fmt(b['tokens_mean'], 0)} | {fmt(c['tokens_mean'], 0)} | {(c['tokens_mean'] / b['tokens_mean'] - 1) * 100:+.0f}% |",
          f"| 応答時間 p50（ms） | {fmt(b['latency_ms_p50'], 0)} | {fmt(c['latency_ms_p50'], 0)} | {c['latency_ms_p50'] - b['latency_ms_p50']:+.0f} |",
          f"| サーバー処理 p50（ms） | {fmt(b['server_ms_p50'], 0)} | {fmt(c['server_ms_p50'], 0)} | {c['server_ms_p50'] - b['server_ms_p50']:+.0f} |"]

    L += ["", "### 採用基準（事前に決めたもの）", "", "| 基準 | 結果 |", "|---|---|"]
    ok_all = True
    for name, fn in CRITERIA + [GOAL_CRITERIA[g] for g in goals]:
        ok = bool(fn(b, c))
        ok_all &= ok
        L.append(f"| {name} | {'✅' if ok else '❌'} |")
    L += ["", f"**判定：{'採用' if ok_all and not warn else '要検討（❌ の項目と問ごとの結果を確認）'}**"]

    L += ["", "### 問ごとの比較（平均）", "",
          "| id | 種類 | ground | compl | 断ったのに引用（回数） |", "|---|---|---|---|---|"]
    for qid in sorted(set(b["per_question"]) | set(c["per_question"])):
        qb, qc = b["per_question"].get(qid), c["per_question"].get(qid)
        if not qb or not qc:
            continue
        g = f"{fmt(avg(qb['groundedness']), 1)} → {fmt(avg(qc['groundedness']), 1)}"
        cp = f"{fmt(avg(qb['response_completeness']), 1)} → {fmt(avg(qc['response_completeness']), 1)}"
        cit = f"{sum(qb['citation_on_refusal'])}/{len(qb['citation_on_refusal'])} → {sum(qc['citation_on_refusal'])}/{len(qc['citation_on_refusal'])}"
        L.append(f"| {qid} | {qc['type']} | {g if qc['type'] == 'answerable' else '-'} | {cp if qc['type'] == 'answerable' else '-'} | {cit} |")
    return "\n".join(L) + "\n", ok_all and not warn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--out", default="")
    ap.add_argument("--goal", action="append", default=[], choices=sorted(GOAL_CRITERIA),
                    help="この変更の改善目標（指定した指標の +0.2 以上を採用条件に加える）")
    args = ap.parse_args()

    b, c = summarize(load_runs(args.baseline)), summarize(load_runs(args.candidate))
    text, adopted = render(args.label, b, c, args.goal)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    return 0  # 判定はレポートで示す（ワークフローは失敗にしない）


if __name__ == "__main__":
    sys.exit(main())