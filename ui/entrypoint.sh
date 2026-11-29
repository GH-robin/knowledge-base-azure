#!/bin/sh
set -eu
cd /app
python write_secrets.py
exec streamlit run app.py