"""社内ナレッジベース Streamlit UI

Entra ID でサインイン → knowledge-query-api のアクセストークンで APIM /query/ask を呼ぶ。
部門は APIM が JWT クレームから付与するので、UI からは送らない（偽装対策は APIM 側）。
"""
import base64
import json
import os
import re
import time
from urllib.parse import unquote

import requests
import streamlit as st

APIM_ENDPOINT = os.environ.get("APIM_ENDPOINT", "")
APIM_SUBSCRIPTION_KEY = os.environ.get("APIM_SUBSCRIPTION_KEY", "")
QUESTION_FIELD = "question"  # Query Functions のリクエストボディのキー
REQUEST_TIMEOUT_SEC = 90  # Functions のコールドスタート + 回答生成を見込む
MAX_QUESTION_CHARS = 1000
TOKEN_EXPIRY_MARGIN_SEC = 60
CONTAINER_PREFIX = "/knowledge-docs/"
CITATION_RE = re.compile(r"[\[［](\d+(?:\s*[,、]\s*\d+)*)[\]］]")  # 全角の［n］も引用として扱う

ERROR_MESSAGES = {
    401: "認証に失敗しました（トークンの期限切れなど）。サイドバーからサインアウトし、もう一度サインインしてください。",
    403: "この API を呼び出す権限がありません。",
    429: "短時間に質問が集中しています。1分ほど待ってから再度お試しください。",
}

st.set_page_config(page_title="社内ナレッジ検索", page_icon="📚")


# ---------- ヘルパー ----------
def md_escape(text):
    return re.sub(r"([\\`*_\[\]])", r"\\\1", text or "")


def user_claim(key):
    try:
        return st.user[key]
    except (KeyError, AttributeError):
        return None


def jwt_claims(token):
    """署名は検証しない（期限の判定用）。署名の検証は APIM の validate-jwt が行う。"""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return json.loads(base64.urlsafe_b64decode(payload))
    except Exception:
        return {}


def access_token():
    """(token, 残り秒数) を返す。取得できない・期限切れ間近なら token は None。"""
    try:
        token = st.user.tokens["access"]
    except Exception:
        return None, None
    if not token:
        return None, None
    exp = jwt_claims(token).get("exp")
    remaining = int(exp - time.time()) if exp else None
    if remaining is not None and remaining < TOKEN_EXPIRY_MARGIN_SEC:
        return None, remaining
    return token, remaining


def display_path(url):
    """Blob の URL からコンテナ内のパス（hr/xxx.pdf など）を取り出す。"""
    if not url:
        return ""
    path = unquote(url)
    if CONTAINER_PREFIX in path:
        path = path.split(CONTAINER_PREFIX, 1)[1]
    return path


def cited_numbers(answer):
    nums = set()
    for m in CITATION_RE.finditer(answer or ""):
        nums.update(int(x) for x in re.split(r"\s*[,、]\s*", m.group(1)))
    return nums


def group_sources(sources):
    """チャンク単位の sources をファイル単位にまとめる。[n] は回答本文と対応する元の番号を保持。"""
    groups = {}  # 挿入順 = 検索順位順
    for s in sources or []:
        key = s.get("url") or s.get("title") or f"#{s.get('n')}"
        g = groups.setdefault(key, {
            "title": s.get("title") or display_path(s.get("url")) or "（無題）",
            "path": display_path(s.get("url")),
            "category": s.get("category"),
            "summary": s.get("summary"),
            "refs": [],
        })
        if s.get("n") is not None:
            g["refs"].append(s["n"])
        if not g["summary"] and s.get("summary"):
            g["summary"] = s["summary"]
    return list(groups.values())


# ---------- 表示 ----------
def render_group(g):
    refs = "".join(f"\\[{n}\\]" for n in sorted(set(g["refs"])))
    category = f"　`{g['category']}`" if g.get("category") else ""
    st.markdown(f"{refs} **{md_escape(g['title'])}**{category}")
    if g["path"] and g["path"] != g["title"]:
        st.caption(g["path"])
    if g["summary"]:
        st.caption(g["summary"])


def render_sources(sources, answer, answered=True):
    if answered is False:
        # 資料から答えられなかった回答（API の answered=false）。出典は表示しない
        st.caption("参考資料に該当する記載は見つかりませんでした。")
        return
    groups = group_sources(sources)
    if not groups:
        return
    cited = cited_numbers(answer)
    used = [g for g in groups if cited & set(g["refs"])]
    others = [g for g in groups if not (cited & set(g["refs"]))]
    if used:
        st.markdown("**出典**")
        for g in used:
            render_group(g)
    if others:
        with st.expander(f"その他の検索結果（{len(others)}件）"):
            for g in others:
                render_group(g)


def render_meta(meta):
    if not meta:
        return
    parts = []
    if meta.get("model"):
        parts.append(f"モデル {meta['model']}")
    if meta.get("client_ms") is not None:
        text = f"応答 {meta['client_ms'] / 1000:.1f}秒"
        if meta.get("elapsed_ms") is not None:
            text += f"（うちサーバー {meta['elapsed_ms'] / 1000:.1f}秒）"
        parts.append(text)
    usage = meta.get("usage")
    if isinstance(usage, dict) and usage.get("total_tokens"):
        parts.append(f"{usage['total_tokens']:,} トークン")
    if meta.get("search_compute_units") is not None:
        parts.append(f"検索 CU {meta['search_compute_units']}")
    if parts:
        st.caption(" / ".join(parts))


# ---------- 未サインイン ----------
if not st.user.is_logged_in:
    st.title("📚 社内ナレッジ検索")
    st.write("社内文書を検索し、出典付きで回答します。利用するにはサインインしてください。")
    st.button("Microsoft アカウントでサインイン", type="primary", on_click=st.login)
    st.stop()

if not APIM_ENDPOINT or not APIM_SUBSCRIPTION_KEY:
    st.error("APIM の接続設定がありません（APIM_ENDPOINT / APIM_SUBSCRIPTION_KEY）。")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

token, remaining = access_token()

# ---------- サイドバー ----------
with st.sidebar:
    st.markdown(f"**{md_escape(user_claim('name'))}**")
    username = user_claim("preferred_username") or user_claim("email")
    if username:
        st.caption(username)
    dept = st.session_state.get("department")
    st.caption(f"部門: {dept or '（最初の質問で確定）'}")
    if remaining is not None:
        st.caption(f"サインインの有効期限: あと約{max(remaining, 0) // 60}分")
    st.divider()
    if st.button("会話をクリア"):
        st.session_state.messages = []
        st.rerun()
    st.button("サインアウト", on_click=st.logout)
    st.caption("質問ごとに独立して回答します（前の質問の文脈は引き継ぎません）。")

# ---------- 本体 ----------
st.title("📚 社内ナレッジ検索")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_sources(m.get("sources"), m["content"], m.get("answered", True))
            render_meta(m.get("meta"))

question = st.chat_input(
    "質問を入力してください（例：会議室は何時間まで予約できますか？）",
    max_chars=MAX_QUESTION_CHARS,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if token is None:
            st.warning("サインインの有効期限が切れたか、トークンを取得できませんでした。"
                       "サイドバーからサインアウトし、もう一度サインインしてください。")
            st.stop()

        started = time.time()
        try:
            with st.spinner("資料を検索して回答を作成しています…"):
                resp = requests.post(
                    APIM_ENDPOINT,
                    json={QUESTION_FIELD: question},
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Ocp-Apim-Subscription-Key": APIM_SUBSCRIPTION_KEY,
                    },
                    timeout=REQUEST_TIMEOUT_SEC,
                )
        except requests.Timeout:
            st.error("応答がタイムアウトしました。少し待ってから再度お試しください。")
            st.stop()
        except requests.RequestException as e:
            st.error(f"API に接続できませんでした（{type(e).__name__}）。")
            st.stop()

        client_ms = int((time.time() - started) * 1000)
        # 質問本文・トークンはログに出さない
        print(f"ask status={resp.status_code} client_ms={client_ms}", flush=True)

        if resp.status_code != 200:
            st.error(ERROR_MESSAGES.get(resp.status_code, f"エラーが発生しました（HTTP {resp.status_code}）。"))
            st.stop()
        try:
            data = resp.json()
        except ValueError:
            st.error("API の応答形式が想定と異なります。")
            st.stop()

        answer = data.get("answer") or "（回答が空でした）"
        sources = data.get("sources") or []
        answered = data.get("answered", True)  # v2 以前の API には無いので True 扱い
        meta = {k: data.get(k) for k in ("model", "elapsed_ms", "usage", "search_compute_units")}
        meta["client_ms"] = client_ms
        st.session_state.department = data.get("department")

        st.markdown(answer)
        render_sources(sources, answer, answered)
        render_meta(meta)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources, "meta": meta, "answered": answered}
        )