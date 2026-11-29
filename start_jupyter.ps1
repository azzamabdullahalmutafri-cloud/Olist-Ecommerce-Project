Set-Location -Path $PSScriptRoot
$env:JUPYTER_RUNTIME_DIR = "$PSScriptRoot\.jupyter_runtime"
& "$PSScriptRoot\.venv\Scripts\python.exe" -m jupyter notebook --no-browser --ServerApp.allow_origin="https://colab.research.google.com" --port=8888 --ServerApp.port_retries=0
