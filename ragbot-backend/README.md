# Install dependencies
uv pip install --python .venv/bin/python -r requirements.txt

# Run
uv run uvicorn ragbot_backend:app --app-dir src --reload