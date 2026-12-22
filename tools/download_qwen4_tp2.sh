#!/usr/bin/env bash
# Download either v4 Standard Mixed TP2 model and its shared runtime assets.
# Usage: tools/download_qwen4_tp2.sh q4|q6 [destination]
set -euo pipefail

quant="${1:-}"
dest="${2:-${MODEL_DIR:-$HOME/qwen4-tp2}}"
case "$quant" in
  q4)
    model='Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf'
    model_sha='e97d54bd1da0d1535c1e850645700a94e9617c5e87934e0ea0583a502503dbf4'
    ;;
  q6)
    model='Qwen4-35B-A3B-v4-Standard-Mixed-Q6_K.gguf'
    model_sha='1a71f2da70125ed03282faddd16d201f249bb767f875c765ddd559d932f84b9c'
    ;;
  *) echo "Usage: $0 q4|q6 [destination]" >&2; exit 2 ;;
esac

mkdir -p "$dest/dflash2" "$dest/tokenizer"
download() {
  local repo="$1" file="$2" out="$3" expected="${4:-}"
  local mirror="https://hf-mirror.com/$repo/resolve/main/$file"
  local origin="https://huggingface.co/$repo/resolve/main/$file"
  echo "Downloading $file -> $out"
  if ! curl --fail --location --retry 8 --retry-delay 2 --retry-all-errors --continue-at - \
      --output "$out" "$mirror"; then
    echo "Mirror failed; retrying Hugging Face origin"
    curl --fail --location --retry 8 --retry-delay 2 --retry-all-errors --continue-at - \
      --output "$out" "$origin"
  fi
  if [[ -n "$expected" ]]; then
    local actual
    actual="$(sha256sum "$out" | cut -d' ' -f1)"
    if [[ "$actual" != "$expected" ]]; then
      echo "SHA-256 mismatch for $out (expected $expected, got $actual)" >&2
      return 1
    fi
  fi
}

download 'Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF' "$model" "$dest/$model" "$model_sha"
download 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF' 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf' \
  "$dest/Qwen4-35B-A3B-ngram-BF16.gguf"
download 'RadixArk/Qwen4-35B-A3B-Dflash2' 'config.json' "$dest/dflash2/config.json"
download 'RadixArk/Qwen4-35B-A3B-Dflash2' 'model.safetensors' "$dest/dflash2/model.safetensors"
for file in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  download 'Qwen/Qwen4-35B-A3B' "$file" "$dest/tokenizer/$file"
done

if [[ "${WITH_MMPROJ:-0}" == 1 ]]; then
  download 'unsloth/Qwen4-35B-A3B-GGUF' 'mmproj-Qwen4-35B-A3B-Q8_0.gguf' \
    "$dest/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
fi

printf '\nDownloaded %s and shared assets into %s\n' "$quant" "$dest"
printf 'Main model SHA-256: %s\n' "$model_sha"
printf 'PLE is the BF16 n-gram file; do not substitute PLE-Q4. Set WITH_MMPROJ=1 to fetch mmproj.\n'
