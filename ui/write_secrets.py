"""コンテナ起動時に環境変数から .streamlit/secrets.toml を生成する。

st.login() の設定は secrets.toml からしか読めないため、
Container Apps のシークレット（secretref）→ 環境変数 → このファイル、の順で受け渡す。
値はログに出さない（不足している変数名だけを出力）。
"""
import json
import os
import sys
from pathlib import Path

REQUIRED = [
    "TENANT_ID",
    "API_APP_ID",
    "AUTH_CLIENT_ID",
    "AUTH_CLIENT_SECRET",
    "AUTH_COOKIE_SECRET",
    "AUTH_REDIRECT_URI",
    "APIM_ENDPOINT",
    "APIM_SUBSCRIPTION_KEY",
]

missing = [k for k in REQUIRED if not os.environ.get(k)]
if missing:
    print("missing environment variables: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)


def q(value):
    # TOML の basic string は JSON の文字列表現と互換（ASCII の範囲）
    return json.dumps(value)


env = os.environ
scope = f"openid profile email api://{env['API_APP_ID']}/access_as_user"

content = f"""[auth]
redirect_uri = {q(env['AUTH_REDIRECT_URI'])}
cookie_secret = {q(env['AUTH_COOKIE_SECRET'])}
client_id = {q(env['AUTH_CLIENT_ID'])}
client_secret = {q(env['AUTH_CLIENT_SECRET'])}
server_metadata_url = {q(f"https://login.microsoftonline.com/{env['TENANT_ID']}/v2.0/.well-known/openid-configuration")}
expose_tokens = ["access"]
client_kwargs = {{ scope = {q(scope)} }}
"""

path = Path(__file__).resolve().parent / ".streamlit" / "secrets.toml"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(content, encoding="utf-8")
path.chmod(0o600)
print(f"secrets.toml written (redirect_uri={env['AUTH_REDIRECT_URI']})")