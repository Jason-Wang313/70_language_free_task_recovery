$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $Root
try {
  python scripts\render_submission_assets.py
  Push-Location paper
  try {
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    bibtex main
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
  }
  finally {
    Pop-Location
  }
  $dest = "C:\Users\wangz\Downloads\70.pdf"
  Copy-Item -LiteralPath "paper\main.pdf" -Destination $dest -Force
  if (Test-Path -LiteralPath "C:\Users\wangz\Desktop\70.pdf") {
    throw "Desktop hygiene violation: C:\Users\wangz\Desktop\70.pdf exists"
  }
  Write-Host "Built $dest"
}
finally {
  Pop-Location
}
