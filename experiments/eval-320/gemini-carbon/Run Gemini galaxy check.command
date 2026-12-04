#!/bin/zsh
# Run from Finder or Terminal. The API key is entered without echo.
set -eu
umask 077
launcher=${0:A}
cd -- "${0:A:h}"
python_bin=${PYTHON:-python3}

if [[ ${1:-} == --collect ]]; then
  "$python_bin" resume_billing.py
  "$python_bin" -u evaluate.py --go
  unset GEMINI_API_KEY
  completed=(replies/*.json(N))
  if (( ${#completed} == 320 )); then
    "$python_bin" evaluate.py --score
  fi
  exit 0
fi

print -r -- "Gemini 4 Carbon · 320 galaxy photos · US\$5 maximum API usage"
if [[ -f recovery/approved-image-202.txt && ! -f recovery/authorized-retry-202.json ]]; then
  print -r -- "201 replies are saved. Resuming at galaxy 202."
fi
print -r -- "Paste your Google AI Studio API key and press Return. The key stays hidden."
IFS= read -rs GEMINI_API_KEY
print
if [[ -z "$GEMINI_API_KEY" ]]; then
  print -r -- "No key entered. Nothing started."
  exit 1
fi
export GEMINI_API_KEY
mkdir -p logs
log_file=$(mktemp "$PWD/logs/carbon-run.XXXXXXXX")
/usr/bin/nohup /usr/bin/caffeinate -i /bin/zsh "$launcher" --collect < /dev/null > "$log_file" 2>&1 &!
unset GEMINI_API_KEY
print -r -- "Started the background launcher. You can close this Terminal window."
print -r -- "Progress log: $log_file"
