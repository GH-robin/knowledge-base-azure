"""
メタデータ生成 Functions（Event Grid トリガー / Flex Consumption）

knowledge-docs コンテナへの BlobCreated イベントを受け取り、
department / category / tags / summary を Blob メタデータとして書き戻す。

Blob メタデータは ASCII しか保存できないため（A案）:
  - department : フォルダ名（ASCII のみ。そうでなければ general）
  - category   : 英語の固定コード
  - tags       : 英語キーワード（カンマ区切り、ASCII のみ）
  - summary    : 日本語を UTF-8 → Base64 で保存（表示専用。Query Functions でデコード）
"""

import base64
import io
import json
import logging
import os
import re
from urllib.parse import unquote, urlparse

import azure.functions as func
from azure.core import MatchConditions
from azure.core.exceptions import ResourceModifiedError
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.storage.blob import BlobClient
from openai import AzureOpenAI

app = func.FunctionApp()

# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------
AOAI_ENDPOINT = os.environ["AOAI_ENDPOINT"]
AOAI_DEPLOYMENT = os.environ.get("AOAI_METADATA_DEPLOYMENT", "gpt-5.4-mini")
AOAI_API_VERSION = os.environ.get("AOAI_API_VERSION", "2024-10-21")
CONTAINER_NAME = os.environ.get("KNOWLEDGE_CONTAINER", "knowledge-docs")

MAX_INPUT_CHARS = 12000          # LLM に渡す本文の上限（コスト抑制）
MAX_COMPLETION_TOKENS = 4000     # 推論トークン込みの予算。小さいと回答が空になる（ガイド4-2）
MAX_TAGS = 6
MAX_SUMMARY_CHARS = 300

CATEGORIES = [
    "policy",        # 規程・ポリシー
    "procedure",     # 手順・申請方法
    "guideline",     # ガイドライン
    "manual",        # マニュアル・操作説明
    "form",          # 様式・テンプレート
    "faq",           # よくある質問
    "announcement",  # お知らせ・通達
    "report",        # 報告書・議事録
    "other",
]

credential = DefaultAzureCredential()
aoai = AzureOpenAI(
    azure_endpoint=AOAI_ENDPOINT,
    api_version=AOAI_API_VERSION,
    azure_ad_token_provider=get_bearer_token_provider(
        credential, "https://cognitiveservices.azure.com/.default"
    ),
)

# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------
@app.function_name(name="metadata_generator")
@app.event_grid_trigger(arg_name="event")
def metadata_generator(event: func.EventGridEvent) -> None:
    if event.event_type != "Microsoft.Storage.BlobCreated":
        logging.info("Ignored event type: %s", event.event_type)
        return

    data = event.get_json()
    blob_url = data.get("url", "")
    path_parts = [p for p in unquote(urlparse(blob_url).path).split("/") if p]
    # path_parts 例: ["knowledge-docs", "hr", "leave.pdf"]

    if not path_parts or path_parts[0] != CONTAINER_NAME:
        logging.info("Not in target container, skipped: %s", blob_url)
        return

    blob = BlobClient.from_blob_url(blob_url, credential=credential)
    props = blob.get_blob_properties()
    existing = dict(props.metadata or {})

    # ---- 冪等性・スキップ判定 ----
    if existing.get("AzureSearch_Skip", "").lower() == "true":
        logging.info("AzureSearch_Skip=true, skipped: %s", blob_url)
        return
    if existing.get("metadata_generated") == "true":
        logging.info("Already generated, skipped (delete 'metadata_generated' to regenerate): %s", blob_url)
        return

    file_name = path_parts[-1]
    department = existing.get("department") or department_from_path(path_parts)

    # ---- 本文抽出 → LLM ----
    text = extract_text(blob.download_blob().readall(), file_name)
    if text.strip():
        generated = generate_metadata(text, file_name)
        status = "ok" if generated else "llm_failed"
    else:
        generated = None
        status = "no_text"  # スキャンPDFなど。OCRは今回の対象外

    generated = generated or {"category": "other", "tags": [], "summary": ""}

    new_metadata = {
        **existing,
        "department": department,
        "category": generated["category"],
        "tags": ",".join(generated["tags"]),
        "summary": encode_summary(generated["summary"]),
        "summary_encoding": "base64-utf8",
        "metadata_status": status,
        "metadata_generated": "true",
    }

    # ---- 書き戻し（処理中に上書きアップロードされた場合は、新しいイベントに任せる）----
    try:
        blob.set_blob_metadata(new_metadata, etag=props.etag, match_condition=MatchConditions.IfNotModified)
    except ResourceModifiedError:
        logging.warning("Blob changed during processing; leaving it to the next event: %s", blob_url)
        return

    logging.info(
        "Metadata written: %s department=%s category=%s tags=%s status=%s",
        "/".join(path_parts), department, new_metadata["category"], new_metadata["tags"], status,
    )


# ---------------------------------------------------------------------------
# department：フォルダ名から決定（LLMには判断させない）
# ---------------------------------------------------------------------------
def department_from_path(path_parts: list[str]) -> str:
    # [コンテナ, 部門フォルダ, ..., ファイル名] の3階層以上のときだけ部門フォルダを採用
    # （前回の不具合：コンテナ直下のファイルでファイル名が department になった）
    if len(path_parts) >= 3:
        folder = path_parts[1].strip().lower()
        if re.fullmatch(r"[a-z0-9_-]+", folder):
            return folder
        logging.warning("Department folder must be ASCII [a-z0-9_-]: %r -> general", path_parts[1])
    return "general"


# ---------------------------------------------------------------------------
# 本文抽出
# ---------------------------------------------------------------------------
def extract_text(data: bytes, file_name: str) -> str:
    ext = os.path.splitext(file_name)[1].lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            return _join_until_limit(page.extract_text() or "" for page in reader.pages)
        if ext == ".docx":
            from docx import Document
            doc = Document(io.BytesIO(data))
            return _join_until_limit(p.text for p in doc.paragraphs)
        if ext == ".pptx":
            from pptx import Presentation
            prs = Presentation(io.BytesIO(data))
            return _join_until_limit(
                shape.text_frame.text
                for slide in prs.slides
                for shape in slide.shapes
                if shape.has_text_frame
            )
        if ext == ".xlsx":
            from openpyxl import load_workbook
            wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
            return _join_until_limit(
                " ".join(str(c) for c in row if c is not None)
                for ws in wb.worksheets
                for row in ws.iter_rows(values_only=True)
            )
        if ext in (".txt", ".md"):
            return data.decode("utf-8", errors="ignore")[:MAX_INPUT_CHARS]
    except Exception:
        logging.exception("Text extraction failed: %s", file_name)
        return ""
    logging.info("Unsupported extension, no text extracted: %s", file_name)
    return ""


def _join_until_limit(parts) -> str:
    buf, total = [], 0
    for part in parts:
        if not part:
            continue
        buf.append(part)
        total += len(part)
        if total >= MAX_INPUT_CHARS:
            break
    return "\n".join(buf)[:MAX_INPUT_CHARS]


# ---------------------------------------------------------------------------
# LLM によるメタデータ生成
# ---------------------------------------------------------------------------
SCHEMA = {
    "name": "document_metadata",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["category", "tags", "summary"],
        "properties": {
            "category": {"type": "string", "enum": CATEGORIES},
            "tags": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"},
        },
    },
}

SYSTEM_PROMPT = f"""You classify internal company documents (Japanese or English).
Return JSON with:
- category: one of {", ".join(CATEGORIES)}
- tags: 3 to {MAX_TAGS} short ENGLISH keywords (lowercase, ASCII letters/digits/spaces/hyphens only).
  Even if the document is Japanese, translate the keywords into English.
- summary: a summary in JAPANESE, at most 150 characters, describing what the document is about
  and who it is for. Do not invent facts that are not in the document."""


def generate_metadata(text: str, file_name: str) -> dict | None:
    try:
        resp = aoai.chat.completions.create(
            model=AOAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"File name: {file_name}\n\n---\n{text}"},
            ],
            response_format={"type": "json_schema", "json_schema": SCHEMA},
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
    except Exception:
        logging.exception("Azure OpenAI call failed")
        return None

    content = (resp.choices[0].message.content or "").strip()
    if not content:
        # 推論トークンで予算を使い切ると空になる（ガイド4-2）
        logging.warning("Empty completion (finish_reason=%s)", resp.choices[0].finish_reason)
        return None

    try:
        raw = json.loads(content)
    except json.JSONDecodeError:
        logging.warning("Invalid JSON from model: %.200s", content)
        return None

    category = raw.get("category") if raw.get("category") in CATEGORIES else "other"
    return {
        "category": category,
        "tags": sanitize_tags(raw.get("tags", [])),
        "summary": str(raw.get("summary", ""))[:MAX_SUMMARY_CHARS],
    }


def sanitize_tags(tags) -> list[str]:
    """Blob メタデータは ASCII のみ。カンマは区切り文字なので除去。"""
    result = []
    for t in tags if isinstance(tags, list) else []:
        t = re.sub(r"[^a-z0-9 \-]", "", str(t).lower()).strip()
        t = re.sub(r"\s+", " ", t)
        if t and t not in result:
            result.append(t)
    return result[:MAX_TAGS]


def encode_summary(summary: str) -> str:
    return base64.b64encode(summary.encode("utf-8")).decode("ascii")