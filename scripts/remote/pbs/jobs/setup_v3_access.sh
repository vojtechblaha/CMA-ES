#!/bin/bash
# Run once in your MetaCentrum terminal. The token prompt is hidden.
set -euo pipefail
umask 077
dir=/storage/brno2/home/furdav/.config/cmaes-v3
install -d -m 700 -- "$dir"
if [[ ! -O "$dir" || -L "$dir" || $(stat -c '%a' "$dir") != 700 ]]; then
    echo "Expected a private user-owned directory: $dir" >&2
    exit 1
fi
read -rsp 'Prior Labs V3 token: ' token
printf '\n'
if [[ ! "$token" =~ ^tabpfn_sk_[[:alnum:]_-]+$ ]]; then
    echo "Expected a Prior Labs API token starting with tabpfn_sk_." >&2
    exit 1
fi
tmp=$(mktemp "$dir/.token.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
printf '%s\n' "$token" > "$tmp"
unset token
mv -fT -- "$tmp" "$dir/token"
echo 'Saved privately. Submit the pilot with qsub ~/run_v3_context_pilot.sh.'
