$ErrorActionPreference = "Stop"
$ModelDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$gguf = Get-ChildItem -Path $ModelDir -Filter "*.gguf" | Select-Object -First 1

if (-not $gguf) {
    Write-Host "Chua tim thay file .gguf nao trong $ModelDir" -ForegroundColor Yellow
    Write-Host "Hay copy file .gguf tai tu Colab vao thu muc nay roi chay lai script."
    exit 1
}

$modelfile = Join-Path $ModelDir "Modelfile"
@(
    "FROM ./$($gguf.Name)",
    'SYSTEM "Bạn là trợ lý chiến thuật chuyên sâu về game Reverse: 1999. Trả lời tiếng Việt rõ ràng, chính xác."',
    "PARAMETER temperature 0.6",
    "PARAMETER num_ctx 4096"
) | Set-Content -Path $modelfile -Encoding UTF8

Write-Host "Dang nap $($gguf.Name) vao Ollama voi ten 'r1999-bot'..." -ForegroundColor Cyan
ollama create r1999-bot -f $modelfile
if ($LASTEXITCODE -eq 0) {
    Write-Host "Xong! Mo Studio -> tab Gemini AI -> chon 'ollama:r1999-bot [Local Offline]'." -ForegroundColor Green
}
