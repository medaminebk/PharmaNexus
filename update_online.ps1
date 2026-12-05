# Publish local changes to GitHub -> Streamlit Cloud redeploys the website automatically.
# Usage (in this folder):   .\update_online.ps1 "what I changed"
param([string]$Message = "Update app")
$env:Path = "C:\Program Files\Git\cmd;" + $env:Path
git add -A
git commit -m $Message
git push
Write-Host "Pushed. The online app will update in about 1-2 minutes."
