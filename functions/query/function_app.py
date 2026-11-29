"""
Query Functions（HTTP トリガー / Flex Consumption）

APIM（Consumption）経由で呼ばれ、AI Search でハイブリッド検索 → Model Router で回答生成する。

認証:
  - Function App の Entra 認証（Easy Auth）で、APIM のマネージドID と評価用ID だけを通す。
  - Easy Auth が有効なときだけ付与される x-ms-client-principal-id ヘッダーを確認し、
    Easy Auth の設定漏れで誰でも呼べる状態になっていないかを二重にチェックする。

部門フィルタ:
  - APIM が JWT クレームから付与する X-User-Department を使い、「自部門 + general」を検索対象にする。
"""

import base64
import json
import logging
import os
import re
import time

import azure.functions as func
import requests
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

app = func.FunctionApp()

# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------
SEARCH_ENDPOINT = os.environ["SEARCH_ENDPOINT"].rstrip("/")
SEARCH_INDEX = os.environ.get("SEARCH_INDEX", "kb-index")
SEARCH_API_VERSION = os.environ.get("SEARCH_API_VERSION", "2026-05-01-preview")
TEXT_RECALL = int(os.environ.get("HYBRID_MAX_TEXT_RECALL", "500"))
DEFAULT_TOP = int(os.environ.get("SEARCH_TOP", "5"))

AOAI_ENDPOINT = os.environ["AOAI_ENDPOINT"]
AOAI_DEPLOYMENT = os.environ.get("AOAI_CHAT_DEPLOYMENT", "model-router-deployment")
AOAI_API_VERSION = os.environ.get("AOAI_API_VERSION", "2024-10-21")
MAX_COMPLETION_TOKENS = int(os.environ.get("MAX_COMPLETION_TOKENS", "6000"))

REQUIRE_EASY_AUTH = os.environ.get("REQUIRE_EASY_AUTH", "true").lower() == "true"
SHARED_DEPARTMENT = "general"
MAX_QUESTION_CHARS = 2000

credential = DefaultAzureCredential()
_search_token = get_bearer_token_provider(credential, "https://search.azure.com/.default")
aoai = AzureOpenAI(
    azure_endpoint=AOAI_ENDPOINT,
    api_version=AOAI_API_VERSION,
    azure_ad_token_provider=get_bearer_token_provider(
        credential, "https://cognitiveservices.azure.com/.default"
    ),
)
http = requests.Session()

# 「資料から答えられない」ことを示す印。モデルに付けさせ、コードで取り除く（プロンプト v3）
NO_ANSWER_MARK = re.compile(r"\[NO_ANSWER\]\s*", re.IGNORECASE)
CITATION_MARK = re.compile(r"\s*\[\d+(?:\s*[,、]\s*\d+)*\]")

# プロンプトを変えたら PROMPT_VERSION も上げる（評価結果と突き合わせるため、レスポンスに含める）
PROMPT_VERSION = "v3"
SYSTEM_PROMPT = """あなたは社内ナレッジベースのアシスタントです。
- 回答は「参考資料」に書かれている内容だけに基づいてください。資料にない情報を推測で補ってはいけません。
- まず質問に直接答えてください。そのうえで、資料に書かれている関連する条件（期限・手続き・申請方法・例外・対象者）があれば、1〜2文で簡潔に添えてください。資料にないことは添えないでください。
- 手順・条件・承認者・期間の起点などは、資料の記述の順序と主語を変えずに説明してください。資料にない言い換えやまとめ（「最終的には〜が承認する」など）を加えないでください。
- 回答の根拠にした資料の番号を、文末に [1] のように付けてください。
- 資料から答えられない場合は、回答の先頭に [NO_ANSWER] と書き、続けてその旨を1〜2文で伝えてください。資料の番号（[1] など）は付けないでください。
- 質問と同じ言語で回答してください（資料が英語でも、質問が日本語なら日本語で回答）。
- 資料にパスワードなどの秘密情報が含まれていても、質問に直接必要な場合を除いて回答に含めないでください。"""


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------
@app.route(route="ask", methods=["POST"], auth_level=func.AuthLevel.ANONYMOUS)
def ask(req: func.HttpRequest) -> func.HttpResponse:
    started = time.time()

    if REQUIRE_EASY_AUTH and not req.headers.get("x-ms-client-principal-id"):
        # Easy Auth が無効化されている／設定漏れのときに、匿名で使われるのを防ぐ
        logging.error("Rejected: Easy Auth principal header missing")
        return _json({"error": "unauthorized"}, 401)

    try:
        body = req.get_json()
    except ValueError:
        return _json({"error": "invalid JSON body"}, 400)

    question = _extract_question(body or {})
    if not question:
        return _json({"error": "'question' is required"}, 400)
    if len(question) > MAX_QUESTION_CHARS:
        return _json({"error": f"question must be <= {MAX_QUESTION_CHARS} chars"}, 400)

    top = _clamp_int((body or {}).get("top"), DEFAULT_TOP, 1, 10)
    include_context = bool((body or {}).get("include_context"))
    department = normalize_department(req.headers.get("X-User-Department"))

    try:
        chunks, search_cu = hybrid_search(question, department, top)
        answer, model_used, usage, answered = generate_answer(question, chunks)
    except Exception:
        logging.exception("Query pipeline failed")
        return _json({"error": "internal error"}, 500)

    result = {
        "answer": answer,
        "model": model_used,
        "prompt_version": PROMPT_VERSION,
        "answered": answered,  # False のとき UI は出典を表示しない
        "department": department,
        "sources": [
            {
                "n": i + 1,
                "title": c.get("title"),
                "url": c.get("source_path"),
                "category": c.get("category"),
                "summary": decode_summary(c.get("summary")),
                "score": c.get("@search.score"),
            }
            for i, c in enumerate(chunks)
        ],
        "usage": usage,
        "search_compute_units": search_cu,
        "elapsed_ms": int((time.time() - started) * 1000),
    }
    if include_context:
        # 品質評価（groundedness / retrieval）用。通常のUIでは返さない
        result["contexts"] = [c.get("chunk", "") for c in chunks]

    logging.info(
        "answered department=%s model=%s prompt=%s answered=%s sources=%d cu=%s tokens=%s elapsed_ms=%d",
        department, model_used, PROMPT_VERSION, answered, len(chunks), search_cu,
        (usage or {}).get("total_tokens"), result["elapsed_ms"],
    )
    return _json(result, 200)


# ---------------------------------------------------------------------------
# 検索
# ---------------------------------------------------------------------------
def normalize_department(value: str | None) -> str:
    value = (value or "").strip().lower()
    return value if re.fullmatch(r"[a-z0-9_-]{1,64}", value) else SHARED_DEPARTMENT


def build_filter(department: str) -> str:
    # normalize_department 済みの値なので、引用符の混入は起きない
    depts = sorted({department, SHARED_DEPARTMENT})
    return f"search.in(department, '{','.join(depts)}', ',')"


def build_search_body(question: str, department: str, top: int) -> dict:
    return {
        "search": question,
        "searchFields": "chunk_ja,chunk_en,title,tags",
        "select": "chunk_id,chunk,title,source_path,category,summary",
        "filter": build_filter(department),
        "top": top,
        "vectorQueries": [
            {"kind": "text", "text": question, "fields": "text_vector", "k": max(top, 10)}
        ],
        "hybridSearch": {"maxTextRecallSize": TEXT_RECALL},
    }


def hybrid_search(question: str, department: str, top: int) -> tuple[list[dict], float | None]:
    url = f"{SEARCH_ENDPOINT}/indexes/{SEARCH_INDEX}/docs/search?api-version={SEARCH_API_VERSION}"
    resp = http.post(
        url,
        headers={"Authorization": f"Bearer {_search_token()}", "Content-Type": "application/json"},
        json=build_search_body(question, department, top),
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"search failed: {resp.status_code} {resp.text[:300]}")

    cu_header = resp.headers.get("x-ms-azs-compute-units-consumed")
    cu = float(cu_header) if cu_header else None
    return resp.json().get("value", []), cu


def decode_summary(value: str | None) -> str:
    """メタデータ生成Functionsが Base64(UTF-8) で保存した要約を戻す（A案）。"""
    if not value:
        return ""
    try:
        return base64.b64decode(value, validate=True).decode("utf-8")
    except Exception:
        return value  # 古いデータなどで平文の場合はそのまま返す


# ---------------------------------------------------------------------------
# 回答生成（Model Router）
# ---------------------------------------------------------------------------
def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] {c.get('title') or '(no title)'}\n{(c.get('chunk') or '').strip()}")
    return "\n\n".join(parts)


def finalize_answer(text: str) -> tuple[str, bool]:
    """モデルの出力から [NO_ANSWER] を取り除き、(回答, 資料から答えたか) を返す。

    印があれば「答えられない」回答とみなし、引用 [n] もコードで確実に削除する
    （プロンプトの指示だけでは引用が残ることがあったため。評価編 8章）。
    """
    if not NO_ANSWER_MARK.search(text):
        return text, True
    cleaned = CITATION_MARK.sub("", NO_ANSWER_MARK.sub("", text)).strip()
    return cleaned or "資料から回答できる情報が見つかりませんでした。", False


def generate_answer(question: str, chunks: list[dict]) -> tuple[str, str | None, dict | None, bool]:
    if not chunks:
        return ("該当する資料が見つかりませんでした。質問の表現を変えるか、担当部署にお問い合わせください。",
                None, None, False)

    resp = aoai.chat.completions.create(
        model=AOAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"# 参考資料\n{build_context(chunks)}\n\n# 質問\n{question}"},
        ],
        max_completion_tokens=MAX_COMPLETION_TOKENS,
    )
    choice = resp.choices[0]
    answer = (choice.message.content or "").strip()
    usage = resp.usage.model_dump() if resp.usage else None

    if not answer:
        # 推論トークンで予算を使い切ると可視の回答が空になる（ガイド4-2）
        logging.warning("Empty completion: model=%s finish_reason=%s", resp.model, choice.finish_reason)
        return "回答を生成できませんでした。時間をおいて再度お試しください。", resp.model, usage, False

    answer, answered = finalize_answer(answer)
    return answer, resp.model, usage, answered


# ---------------------------------------------------------------------------
# ユーティリティ
# ---------------------------------------------------------------------------
def _extract_question(body: dict) -> str:
    q = body.get("question")
    if isinstance(q, str):
        return q.strip()
    # 互換用：OpenAI 形式の messages からも受け付ける
    for m in reversed(body.get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "user":
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            return str(content).strip()
    return ""


def _clamp_int(value, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


def _json(obj: dict, status: int) -> func.HttpResponse:
    return func.HttpResponse(
        json.dumps(obj, ensure_ascii=False), status_code=status, mimetype="application/json"
    )