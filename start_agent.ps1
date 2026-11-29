# Start the Olist AI agent (Streamlit). Ollama must be running with gemma4:26b and bge-m3.
Set-Location $PSScriptRoot
& "$PSScriptRoot\.venv\Scripts\python.exe" -m streamlit run agent\app.py
