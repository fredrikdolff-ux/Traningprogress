#!/bin/zsh
set -e
cd /Users/dolff/Documents/Python/Traning

/usr/bin/python3 normalize.py
/usr/bin/python3 build_dashboard.py

git add index.html
if ! git diff --cached --quiet; then
  git commit -m "Uppdatera dashboard $(date '+%Y-%m-%d %H:%M')"
fi

git pull --rebase --autostash origin main
git push origin main

echo ""
echo "Klart! Öppnar sidan..."
open "https://fredrikdolff-ux.github.io/Traningprogress/"
