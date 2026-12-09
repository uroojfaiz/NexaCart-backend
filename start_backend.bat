@echo off
cd /d %~dp0
if not exist .venv py -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
if not exist .env copy .env.example .env
echo Add your Gemini API key to backend\.env, then run this file again.
pause
uvicorn app:app --reload
