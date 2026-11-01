#!/usr/bin/env bash
# Download the datasets for milestones 1-4 into data/ (about 121 GB), most needed first.
# Each file resumes after a dropped connection and gets a .done marker when complete, so the
# script is safe to rerun: it skips finished files and picks up where it stopped.
# Run: src/decision_omni/data/download_data.sh
set -u
cd "$(dirname "$0")/../../.."  # the repo root

fetch() {  # fetch URL DEST
  local url=$1 dest=$2 tries=0
  [[ -e "$dest.done" ]] && return 0
  mkdir -p "$(dirname "$dest")"
  until curl -fsSL -C - --connect-timeout 30 -o "$dest" "$url"; do
    if (( ++tries >= 50 )); then
      echo "$(date +%T) gave up on $dest"
      return 1
    fi
    echo "$(date +%T) dropped $dest, resuming in 30 s"
    sleep 30
  done
  touch "$dest.done"
  echo "$(date +%T) done $dest"
}

extract() {  # extract ARCHIVE DIR, once the archive is complete
  local archive=$1 dir=$2
  [[ -e "$archive.done" && ! -e "$archive.extracted" ]] || return 0
  mkdir -p "$dir"
  case $archive in
    *.tar.gz) tar -xzf "$archive" -C "$dir" ;;
    *.zip) unzip -q -n "$archive" -d "$dir" ;;
  esac && touch "$archive.extracted" && echo "$(date +%T) extracted $archive"
}

SLURP_TEXT=https://raw.githubusercontent.com/pswietojanski/slurp/master/dataset/slurp
SLURP_AUDIO=https://zenodo.org/api/records/4274930/files
SMART_TURN=https://huggingface.co/datasets/pipecat-ai
NISQA=https://zenodo.org/api/records/4728081/files

for name in train.jsonl devel.jsonl test.jsonl train_synthetic.jsonl metadata.json; do
  fetch "$SLURP_TEXT/$name" "data/slurp/text/$name"
done

fetch "$SLURP_AUDIO/slurp_real.tar.gz/content" data/slurp/slurp_real.tar.gz
extract data/slurp/slurp_real.tar.gz data/slurp/audio

for i in $(seq 0 9); do
  shard=$(printf "train-%05d-of-00010.parquet" "$i")
  fetch "$SMART_TURN/smart-turn-data-v3.2-test/resolve/main/data/$shard" "data/smart_turn/test/$shard"
done

fetch "$NISQA/NISQA_Corpus.zip/content" data/nisqa/NISQA_Corpus.zip
extract data/nisqa/NISQA_Corpus.zip data/nisqa

fetch "$SLURP_AUDIO/slurp_synth.tar.gz/content" data/slurp/slurp_synth.tar.gz
extract data/slurp/slurp_synth.tar.gz data/slurp/audio

for i in $(seq 0 82); do
  shard=$(printf "train-%05d-of-00083.parquet" "$i")
  fetch "$SMART_TURN/smart-turn-data-v3.2-train/resolve/main/data/$shard" "data/smart_turn/train/$shard"
done

# Milestone 4: speechocean762 for score questions (520 MB), STOP for choice questions (51 GB).
fetch https://www.openslr.org/resources/101/speechocean762.tar.gz data/speechocean762/speechocean762.tar.gz
extract data/speechocean762/speechocean762.tar.gz data/speechocean762

fetch https://dl.fbaipublicfiles.com/stop/stop.tar.gz data/stop/stop.tar.gz
extract data/stop/stop.tar.gz data/stop

echo "$(date +%T) all done"
