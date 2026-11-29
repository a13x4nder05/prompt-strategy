#!/bin/bash
# Download ANAC works-milestone datasets (full files) into data_raw/anac/. Resumable (curl -C -), retries 3x.
cd "$(dirname "$0")/../data_raw/anac" || exit 1
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"
for n in avvio-contratto fine-contratto collaudo sospensioni stati-avanzamento quadro-economico; do
  for i in 1 2 3; do
    curl -sS -L -C - -A "$UA" --retry 3 -o "${n}_csv.zip" "https://dati.anticorruzione.it/opendata/download/dataset/$n/filesystem/${n}_csv.zip" && break
    sleep 20
  done
  echo "$(date +%T) $n $(stat -c %s ${n}_csv.zip 2>/dev/null)"
done
echo "$(date +%T) ALL DONE"
