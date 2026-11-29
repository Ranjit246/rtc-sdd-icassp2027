#!/usr/bin/env bash
# Fetch the official RTC-SDD baseline into baseline/ at the commit every experiment used.
# Upstream has no licence, so it is fetched rather than redistributed.
set -euo pipefail
URL=${BASELINE_URL:-https://github.com/JunXue-tech/RTC-SDD.git}
REV=${BASELINE_REV:-bb68fcb57672439180b791c43f4496e924efc3c1}
cd "$(dirname "$0")/.."
if [ -f baseline/xlsr_aasist/model/model.py ]; then
  echo "baseline/ already populated"; exit 0
fi
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git clone -q "$URL" "$tmp/rtcsdd"
git -C "$tmp/rtcsdd" checkout -q "$REV"
rm -rf "$tmp/rtcsdd/.git"
cp -R "$tmp/rtcsdd/." baseline/
echo "baseline/ <- $URL @ $REV"
