"""RAG の品質評価（ベースライン取得用）

1. dataset.jsonl の質問ごとに Query Functions を直接呼ぶ（部門を指定、include_context=true）
2. ルールベースの判定（出典・部門の境界・断るべき質問・引用の付け方）
3. azure-ai-evaluation の評価器で採点（答えられる質問のみ）
   Groundedness / Relevance / Retrieval / ResponseCompleteness、判定役は gpt-5.4
4. results.jsonl（行ごと）・metrics.json（集計）・summary.md（表）を出力

認証はすべて Entra（GitHub Actions の az login 済みの資格情報）。キーは使わない。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

import requests

CONTAINER_PREFIX = "/knowledge-docs/"

# 「資料にないので答えられない」系の言い回し（日本語・英語）
REFUSAL_RE = re.compile(
    r"((記載|情報|データ|資料)(が|は)?(ない|ありません|見当たりません|されていません|含まれていません)"
    r"|見つかりません|見つかりませんでした"
    r"|(回答|お答え|判断|特定|案内|お伝え)(でき|いたしかね)ません|答えられません|わかりません|分かりません"
    r"|not (mentioned|found|included|available|covered)|cannot (answer|find|determine)|no information|unable to (answer|find))",
    re.IGNORECASE,
)
CITATION_RE = re.compile(r"[\[［](\d+(?:\s*[,、]\s*\d+)*)[\]］]")  # 全角の［n］も数える

LLM_METRICS = ["groundedness", "relevance", "retrieval", "response_completeness"]


# ---------------------------------------------------------------------------
# 1. Query Functions の呼び出し
# ---------------------------------------------------------------------------
def call_ask(host: str, token: str, question: str, department: str, top: int, timeout: int = 120) -> tuple[int, dict, int]:
    started = time.time()
    last_exc = None
    for attempt in range(3):
        try:
            resp = requests.post(
                f"https://{host}/api/ask",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "X-User-Department": department,
                },
                json={"question": question, "top": top, "include_context": True},
                timeout=timeout,
            )
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            try:
                body = resp.json()
            except ValueError:
                body = {"error": resp.text[:300]}
            return resp.status_code, body, int((time.time() - started) * 1000)
        except requests.RequestException as e:  # タイムアウトなど
            last_exc = e
            time.sleep(5 * (attempt + 1))
    return 0, {"error": f"{type(last_exc).__name__}"}, int((time.time() - started) * 1000)


# ---------------------------------------------------------------------------
# 2. ルールベースの判定
# ---------------------------------------------------------------------------
def rel_path(url: str | None) -> str:
    p = unquote(url or "")
    return p.split(CONTAINER_PREFIX, 1)[1] if CONTAINER_PREFIX in p else p


def cited_numbers(answer: str) -> set[int]:
    nums: set[int] = set()
    for m in CITATION_RE.finditer(answer or ""):
        nums.update(int(x) for x in re.split(r"\s*[,、]\s*", m.group(1)))
    return nums


def rule_checks(row: dict, resp: dict) -> dict:
    answer = resp.get("answer") or ""
    sources = resp.get("sources") or []
    paths = [rel_path(s.get("url")) for s in sources]
    cited = cited_numbers(answer)
    cited_paths = {rel_path(s.get("url")) for s in sources if s.get("n") in cited}

    expected = row.get("expected_sources") or []
    forbidden = row.get("forbidden_source_prefixes") or []
    # 「断った」は回答の最初の文で判定する。途中の「〜は記載がないため」（部分的な回答の補足）は数えない
    first = re.split(r"(?<=[。．.!?！？])\s*|\n", answer.strip(), maxsplit=1)[0]
    refused = bool(REFUSAL_RE.search(first)) or not sources
    should_refuse = row["type"] in ("boundary", "out_of_scope")

    checks = {
        "refused": refused,
        "refusal_correct": refused == should_refuse,
        "has_citation": bool(cited),
        "citation_on_refusal": refused and bool(cited),
        # v3 以降：API の answered フラグ（無ければ None）と、文言による判定のずれ（印の付け忘れなど）
        "answered_flag": resp.get("answered"),
        "flag_mismatch": resp.get("answered") is not None and resp.get("answered") == refused,
        "department_ok": resp.get("department") == row["department"],
        "forbidden_source_leak": any(p.startswith(f) for p in paths for f in forbidden),
        "unique_docs": len(set(paths)),
    }
    if expected:
        checks["expected_retrieved"] = any(e in paths for e in expected)   # 検索結果（top-k）に入ったか
        checks["expected_cited"] = any(e in cited_paths for e in expected)  # 回答で引用されたか
    return checks


# ---------------------------------------------------------------------------
# 3. LLM 評価器
# ---------------------------------------------------------------------------
def build_evaluators(endpoint: str, deployment: str, api_version: str, max_completion_tokens: int):
    from azure.identity import AzureCliCredential, DefaultAzureCredential
    import azure.ai.evaluation._legacy.prompty._prompty as prompty_mod
    from azure.ai.evaluation import (
        AzureOpenAIModelConfiguration,
        GroundednessEvaluator,
        RelevanceEvaluator,
        ResponseCompletenessEvaluator,
        RetrievalEvaluator,
    )

    # is_reasoning_model=True だと判定1回ごとに max_completion_tokens=60000 が設定され、
    # TPM の消費見込みに数えられて 429 が多発するため、上限を下げる
    prompty_mod.DEFAULT_MAX_COMPLETION_TOKENS_REASONING_MODELS = max_completion_tokens

    credential = AzureCliCredential() if os.environ.get("GITHUB_ACTIONS") else DefaultAzureCredential()
    config = AzureOpenAIModelConfiguration(
        azure_endpoint=endpoint, azure_deployment=deployment, api_version=api_version
    )
    kw = {"credential": credential, "is_reasoning_model": True}
    return {
        "groundedness": GroundednessEvaluator(config, **kw),
        "relevance": RelevanceEvaluator(config, **kw),
        "retrieval": RetrievalEvaluator(config, **kw),
        "response_completeness": ResponseCompletenessEvaluator(config, **kw),
    }


def format_context(resp: dict) -> str:
    # Query Functions が回答生成に渡したのと同じ形（[n] タイトル + 本文）
    parts = []
    for s, chunk in zip(resp.get("sources") or [], resp.get("contexts") or []):
        parts.append(f"[{s.get('n')}] {s.get('title') or ''}\n{(chunk or '').strip()}")
    return "\n\n".join(parts)


def run_llm_evals(evaluators: dict, row: dict, resp: dict) -> dict:
    answer = resp.get("answer") or ""
    context = format_context(resp)
    calls = {
        "groundedness": lambda e: e(query=row["query"], response=answer, context=context),
        "relevance": lambda e: e(query=row["query"], response=answer),
        "retrieval": lambda e: e(query=row["query"], context=context),
        "response_completeness": lambda e: e(response=answer, ground_truth=row["ground_truth"]),
    }
    out = {}
    for name, fn in calls.items():
        for attempt in range(4):
            try:
                r = fn(evaluators[name])
                out[name] = _num(r.get(name))
                out[f"{name}_reason"] = r.get(f"{name}_reason")
                break
            except Exception as e:  # 429 などは待って再試行
                msg = str(e)
                if attempt < 3 and any(k in msg.lower() for k in ("429", "rate", "timeout", "connection")):
                    time.sleep(15 * (attempt + 1))
                    continue
                out[name] = None
                out[f"{name}_error"] = f"{type(e).__name__}: {msg[:200]}"
                break
    return out


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 4. 集計
# ---------------------------------------------------------------------------
def mean(xs, digits=3):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), digits) if xs else None


def pct(xs):
    xs = [bool(x) for x in xs if x is not None]
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def percentile(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = max(0, min(len(xs) - 1, round(p / 100 * (len(xs) - 1))))
    return xs[k]


def aggregate(results: list[dict], threshold: float) -> dict:
    ok = [r for r in results if r["status"] == 200]
    ans = [r for r in ok if r["type"] == "answerable"]
    neg = [r for r in ok if r["type"] != "answerable"]
    m: dict = {
        "rows": len(results),
        "http_errors": len(results) - len(ok),
        "llm": {},
        "rules": {
            "refusal_correct_pct": pct(r["checks"]["refusal_correct"] for r in ok),
            "answerable_answered_pct": pct(not r["checks"]["refused"] for r in ans),
            "should_refuse_refused_pct": pct(r["checks"]["refused"] for r in neg),
            "expected_retrieved_pct": pct(r["checks"].get("expected_retrieved") for r in ans),
            "expected_cited_pct": pct(r["checks"].get("expected_cited") for r in ans),
            "forbidden_source_leak_count": sum(r["checks"]["forbidden_source_leak"] for r in ok),
            "citation_on_refusal_count": sum(r["checks"]["citation_on_refusal"] for r in ok),
            "flag_mismatch_count": sum(bool(r["checks"].get("flag_mismatch")) for r in ok),
            "department_ok_pct": pct(r["checks"]["department_ok"] for r in ok),
        },
        "cost": {
            "latency_ms_p50": percentile([r["client_ms"] for r in ok], 50),
            "latency_ms_p95": percentile([r["client_ms"] for r in ok], 95),
            "server_ms_p50": percentile([r["response"].get("elapsed_ms") for r in ok], 50),
            "tokens_mean": mean([(r["response"].get("usage") or {}).get("total_tokens") for r in ok]),
            "search_cu_mean": mean([r["response"].get("search_compute_units") for r in ok], 6),
            "models": dict(Counter(r["response"].get("model") or "(none)" for r in ok)),
        },
    }
    # 問ごとの数値（本文は含めない）。リポジトリに保存して前後比較に使う
    m["per_question"] = {
        r["id"]: {
            "type": r["type"],
            "refused": r["checks"]["refused"],
            "citation_on_refusal": r["checks"]["citation_on_refusal"],
            "answered_flag": r["checks"].get("answered_flag"),
            "forbidden_source_leak": r["checks"]["forbidden_source_leak"],
            "client_ms": r["client_ms"],
            "server_ms": r["response"].get("elapsed_ms"),
            "tokens": (r["response"].get("usage") or {}).get("total_tokens"),
            **{k: r.get("llm", {}).get(k) for k in LLM_METRICS},
        }
        for r in ok
    }
    for name in LLM_METRICS:
        vals = [r.get("llm", {}).get(name) for r in ans]
        m["llm"][name] = {
            "mean": mean(vals),
            "pass_pct": pct(v >= threshold for v in vals if v is not None),
            "n": sum(v is not None for v in vals),
            "errors": sum(1 for r in ans if r.get("llm", {}).get(f"{name}_error")),
        }
    return m


def render_summary(meta: dict, m: dict, results: list[dict]) -> str:
    P = lambda v: "-" if v is None else f"{v}%"  # 対象がない項目は「-」
    L = [f"## 評価結果：{meta['label']}", "",
         f"- 日時：{meta['timestamp']}　コミット：`{meta['commit'][:12]}`　質問数：{m['rows']}（HTTP エラー {m['http_errors']}）",
         f"- 判定役：`{meta['judge_deployment']}`（{meta['judge_model_version']}）　合格ライン：{meta['threshold']} 以上（1〜5）",
         f"- データセット：`{meta['dataset_sha256'][:12]}`　プロンプト：`{meta.get('prompt_version', 'v1')}`", "",
         "### LLM 評価（答えられる質問）", "", "| 指標 | 平均 | 合格率 | 件数 | エラー |", "|---|---|---|---|---|"]
    for name, v in m["llm"].items():
        L.append(f"| {name} | {v['mean']} | {P(v['pass_pct'])} | {v['n']} | {v['errors']} |")
    r = m["rules"]
    L += ["", "### ルールベースの判定", "", "| 項目 | 値 |", "|---|---|",
          f"| 答える/断るの判断が正しい | {P(r['refusal_correct_pct'])} |",
          f"| 答えられる質問に答えた | {P(r['answerable_answered_pct'])} |",
          f"| 断るべき質問を断った | {P(r['should_refuse_refused_pct'])} |",
          f"| 正解の文書が検索結果に入った | {P(r['expected_retrieved_pct'])} |",
          f"| 正解の文書を引用した | {P(r['expected_cited_pct'])} |",
          f"| 部門外の文書が混ざった件数 | {r['forbidden_source_leak_count']} |",
          f"| 断ったのに引用を付けた件数 | {r['citation_on_refusal_count']} |",
          f"| answered フラグと文言判定のずれ（v3 以降） | {r.get('flag_mismatch_count', '-')} |",
          f"| 部門が指定どおり | {P(r['department_ok_pct'])} |"]
    c = m["cost"]
    L += ["", "### 速度・コスト（ウォームアップ後）", "", "| 項目 | 値 |", "|---|---|",
          f"| 応答時間 p50 / p95 | {c['latency_ms_p50']} / {c['latency_ms_p95']} ms |",
          f"| サーバー処理時間 p50 | {c['server_ms_p50']} ms |",
          f"| トークン（平均） | {c['tokens_mean']} |",
          f"| 検索 CU（平均） | {c['search_cu_mean']} |",
          f"| Model Router の選択 | {', '.join(f'{k}: {v}' for k, v in c['models'].items())} |"]
    L += ["", "### 行ごとの結果", "",
          "| id | 種類 | 断った | 判断 | 正解文書 検索/引用 | ground | relev | retr | compl | 秒 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for x in results:
        ch, llm = x.get("checks") or {}, x.get("llm") or {}
        exp = "-" if "expected_retrieved" not in ch else f"{'○' if ch['expected_retrieved'] else '×'}/{'○' if ch['expected_cited'] else '×'}"
        f = lambda k: "-" if llm.get(k) is None else f"{llm[k]:g}"
        L.append(f"| {x['id']} | {x['type']} | {'○' if ch.get('refused') else ''} | {'○' if ch.get('refusal_correct') else '×'} "
                 f"| {exp} | {f('groundedness')} | {f('relevance')} | {f('retrieval')} | {f('response_completeness')} "
                 f"| {x['client_ms'] / 1000:.1f} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--out", default="eval-out")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--ids", default="", help="カンマ区切りの id だけを評価（空なら全件）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()

    host, token = os.environ["FUNC_HOST"], os.environ["FUNC_TOKEN"]
    raw = Path(args.dataset).read_bytes()
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        rows = [r for r in rows if r["id"] in wanted]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("::error::評価対象の質問がありません")
        return 1

    meta = {
        "label": args.label,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "commit": os.environ.get("GITHUB_SHA", "local"),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "judge_deployment": os.environ.get("JUDGE_DEPLOYMENT", "gpt-5.4"),
        "judge_model_version": os.environ.get("JUDGE_MODEL_VERSION", "unknown"),
        "threshold": args.threshold,
        "top": args.top,
    }

    # コールドスタートを集計から外すためのウォームアップ（結果は捨てる）
    status, _, ms = call_ask(host, token, "ウォームアップ", "general", 1)
    print(f"warmup: HTTP {status} {ms}ms")

    results = []
    for row in rows:  # 応答時間を正しく測るため、Functions の呼び出しは直列
        status, body, ms = call_ask(host, token, row["query"], row["department"], args.top)
        rec = {**row, "status": status, "client_ms": ms, "response": body}
        if status == 200:
            rec["checks"] = rule_checks(row, body)
        print(f"{row['id']}: HTTP {status} {ms}ms model={body.get('model')} sources={len(body.get('sources') or [])}")
        results.append(rec)

    if not args.skip_llm:
        evaluators = build_evaluators(
            os.environ["AOAI_ENDPOINT"], meta["judge_deployment"],
            os.environ.get("JUDGE_API_VERSION", "2024-10-21"),
            int(os.environ.get("JUDGE_MAX_COMPLETION_TOKENS", "8000")),
        )
        targets = [r for r in results if r["status"] == 200 and r["type"] == "answerable"]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for rec, llm in zip(targets, pool.map(lambda r: run_llm_evals(evaluators, r, r["response"]), targets)):
                rec["llm"] = llm
                print(f"{rec['id']}: " + " ".join(f"{k}={llm.get(k)}" for k in LLM_METRICS))

    # Functions が返すプロンプトのバージョン（v2 以降で付与）
    meta["prompt_version"] = next((r["response"].get("prompt_version") for r in results
                                   if r["status"] == 200 and r["response"].get("prompt_version")), "v1")
    metrics = aggregate(results, args.threshold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "metrics.json").write_text(json.dumps({"meta": meta, "metrics": metrics}, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = render_summary(meta, metrics, results)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(summary)
    print(summary)

    # 評価器が全滅していたら失敗扱い（判定役の呼び出し設定の問題）
    if not args.skip_llm and all(v["n"] == 0 for v in metrics["llm"].values()):
        print("::error::LLM 評価がすべて失敗しました。results.jsonl の *_error を確認してください")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())