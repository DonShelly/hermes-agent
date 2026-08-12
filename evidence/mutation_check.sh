#!/usr/bin/env bash
# Mutation check: remove each ownership safeguard individually and prove it
# produces a DISTINCT behavioural failure. Run from the repo root.
#
#   evidence/mutation_check.sh <path-to-python>
#
# Each mutation is applied to a scratch copy of the tree, exercised with the
# focused suite plus the standalone reproduction, then reverted.
set -uo pipefail

PY="${1:-python3}"
SRC="$(pwd)"
ADAPTER="plugins/platforms/discord/adapter.py"
POLICY="plugins/platforms/discord/channel_policy.py"

run_case() {
  local name="$1"; shift
  local work
  work="$(mktemp -d)"
  tar -c --exclude=.git --exclude=__pycache__ --exclude='*.pyc' -C "$SRC" . \
    | tar -x -C "$work"
  ( cd "$work" && "$@" )
  echo "=============================================================="
  echo "MUTATION: $name"
  echo "--------------------------------------------------------------"
  ( cd "$work" && HERMES_HOME="$(mktemp -d)" PYTHONPATH=. "$PY" -m pytest \
      tests/gateway/test_discord_identity_isolation.py -q -p no:randomly 2>&1 \
      | tail -n 12 )
  echo "-- standalone reproduction --"
  ( cd "$work" && HERMES_HOME="$(mktemp -d)" PYTHONPATH=. "$PY" \
      evidence/discord_identity_race_repro.py 2>&1 | grep -E "^(FAIL|PASS)|^  - " | head -n 15 )
  rm -rf "$work"
  echo
}

echo "### CONTROL: unmutated tree"
run_case "none (control)" true

run_case "M1 — ingress admission gate removed" \
  perl -0pi -e 's/        if not self\._discord_message_channel_owned\(message\):\n            return False, False\n//' "$ADAPTER"

run_case "M2 — slash authorization gate removed" \
  perl -0pi -e 's/            if not self\._discord_channel_is_owned\(channel_keys\):\n                return \(False, "channel owned by another Discord credential"\)\n//' "$ADAPTER"

run_case "M3 — reaction gate removed" \
  perl -0pi -e 's/        if not self\._discord_message_channel_owned\(message\):\n            return False\n        try:\n            await message\.add_reaction/        try:\n            await message.add_reaction/' "$ADAPTER"

run_case "M4 — backfill scan restriction removed" \
  perl -0pi -e 's/    def _restrict_to_owned_channels\(self, channels: set\) -> set:/    def _restrict_to_owned_channels(self, channels: set) -> set:\n        return channels/' "$ADAPTER"

run_case "M5 — outbound send gate removed" \
  perl -0pi -e 's/            if not self\._discord_channel_owned\(channel\):\n(.|\n)*?                \)\n\n            # Forum channels/            # Forum channels/' "$ADAPTER"

run_case "M6 — per-adapter policy snapshot removed (env wins again)" \
  perl -0pi -e 's/    if snapshot is not None:\n        configured = snapshot\.get\(key\)\n        if configured is not None:\n            return configured\n//' "$POLICY"

run_case "M7 — registry exclusivity removed (both credentials own it)" \
  perl -0pi -e 's/                owner = self\._owners\.get\(channel\)\n                if owner is None or owner == fingerprint:/                owner = None\n                if owner is None or owner == fingerprint:/' "$POLICY"

run_case "M8 — backfill ledger-claim gate removed" \
  perl -0pi -e 's/                if not self\._discord_message_channel_owned\(message\):\n                    continue\n//' "$ADAPTER"

run_case "M9 — wildcard refusal in claim() removed (star granted again)" \
  perl -0pi -e 's/        if WILDCARD in declared:\n(.|\n)*?c != WILDCARD\)\n//' "$POLICY"
