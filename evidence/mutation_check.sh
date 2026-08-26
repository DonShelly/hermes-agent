#!/usr/bin/env bash
# Mutation check: remove each ownership safeguard individually and prove the
# suite notices. A safeguard that can be deleted with the suite still green is
# an untested safeguard, and this script exists to make that impossible to
# claim by accident. Run from the repo root.
#
#   evidence/mutation_check.sh <path-to-python>
#
# Each mutation is applied to a scratch copy of the tree, exercised with the
# focused suite plus the standalone reproduction, then thrown away. Every case
# prints CAUGHT or SURVIVED, and the run exits non-zero if any mutant survives
# or if any mutation failed to apply — a mutation whose anchor no longer
# matches is silently no coverage at all, which is how M8/M9/M10 below were
# missed the first time round (ELS-1064).
set -uo pipefail

# Absolute, and resolved before the first chdir: every case runs inside a
# scratch copy of the tree, so a relative interpreter path silently fails to
# execute there and turns every mutant into a bogus CAUGHT.
PY="$(command -v "${1:-python3}" || true)"
if [ -z "$PY" ]; then
  echo "usage: $0 <path-to-python>   (interpreter not found: ${1:-python3})" >&2
  exit 2
fi
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
SRC="$(pwd)"
ADAPTER="plugins/platforms/discord/adapter.py"
POLICY="plugins/platforms/discord/channel_policy.py"
SUITE="tests/gateway/test_discord_identity_isolation.py"
# The shared-channel exemption (ELS-1120) is a second suite, deliberately kept
# out of the exclusivity file so that file stays byte-identical proof that the
# exemption changed nothing about exclusive ownership. Both run for every
# mutant: an exemption mutant must not be able to hide behind the other suite.
SUITE_SHARED="tests/gateway/test_discord_shared_channels.py"
# The ELS-1121 reviewer's independent counterexamples, committed as written.
# They run for every mutant too: a net built without the author's fixtures is
# the one most likely to notice a safeguard the author's own tests assume.
SUITE_REVIEW="tests/gateway/test_zz_brunel_review.py"

survivors=()
unapplied=()

run_case() {
  local name="$1"; shift
  local target="$1"; shift
  local work rc suite_out repro_out before after
  work="$(mktemp -d)"
  tar -c --exclude=.git --exclude=__pycache__ --exclude='*.pyc' -C "$SRC" . \
    | tar -x -C "$work"

  echo "=============================================================="
  echo "MUTATION: $name"
  echo "--------------------------------------------------------------"

  if [ "$target" = "none" ]; then
    :
  else
    before="$(md5sum "$work/$target" | cut -d' ' -f1)"
    ( cd "$work" && "$@" )
    after="$(md5sum "$work/$target" | cut -d' ' -f1)"
    if [ "$before" = "$after" ]; then
      echo "!! MUTATION DID NOT APPLY — anchor no longer matches $target"
      unapplied+=("$name")
      rm -rf "$work"
      echo
      return
    fi
  fi

  suite_out="$( cd "$work" && HERMES_HOME="$(mktemp -d)" PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH=. "$PY" -m pytest "$SUITE" "$SUITE_SHARED" "$SUITE_REVIEW" \
      -q -p no:cacheprovider --no-header 2>&1 )"
  rc=$?
  echo "$suite_out" | tail -n 12
  echo "-- standalone reproduction --"
  repro_out="$( cd "$work" && HERMES_HOME="$(mktemp -d)" PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH=. "$PY" evidence/discord_identity_race_repro.py 2>&1 )"
  local repro_rc=$?
  echo "$repro_out" | grep -E "^(FAIL|PASS)|^  - " | head -n 15

  if [ "$target" = "none" ]; then
    if [ $rc -eq 0 ] && [ $repro_rc -eq 0 ]; then
      echo ">> CONTROL GREEN"
    else
      # Abort rather than continue: with a red control every mutant "fails"
      # for the same unrelated reason and the whole run reads as full
      # coverage while proving nothing.
      echo ">> CONTROL RED — aborting; a mutation run on a red tree proves nothing"
      echo "$suite_out" | tail -n 20
      rm -rf "$work"
      exit 2
    fi
  elif [ $rc -ne 0 ] || [ $repro_rc -ne 0 ]; then
    echo ">> CAUGHT"
  else
    echo ">> SURVIVED — this safeguard is not covered by any test"
    survivors+=("$name")
  fi
  rm -rf "$work"
  echo
}

echo "### CONTROL: unmutated tree"
run_case "none (control)" none true

run_case "M1 — ingress admission gate removed" "$ADAPTER" \
  perl -0pi -e 's/        if not self\._discord_message_channel_owned\(message\):\n            return False, False\n//' "$ADAPTER"

run_case "M2 — slash authorization gate removed" "$ADAPTER" \
  perl -0pi -e 's/            if not self\._discord_channel_is_owned\(channel_keys\):\n                return \(False, "channel owned by another Discord credential"\)\n//' "$ADAPTER"

run_case "M3 — reaction gate removed" "$ADAPTER" \
  perl -0pi -e 's/        if not self\._discord_message_channel_owned\(message\):\n            return False\n        try:\n            await message\.add_reaction/        try:\n            await message.add_reaction/' "$ADAPTER"

run_case "M4 — backfill scan restriction removed" "$ADAPTER" \
  perl -0pi -e 's/    def _restrict_to_owned_channels\(self, channels: set\) -> set:/    def _restrict_to_owned_channels(self, channels: set) -> set:\n        return channels/' "$ADAPTER"

run_case "M5 — outbound send gate removed" "$ADAPTER" \
  perl -0pi -e 's/            if not self\._discord_channel_owned\(channel\):\n(.|\n)*?                \)\n\n            # Forum channels/            # Forum channels/' "$ADAPTER"

run_case "M6 — per-adapter policy snapshot removed (env wins again)" "$POLICY" \
  perl -0pi -e 's/    if snapshot is not None:\n        configured = snapshot\.get\(key\)\n        if configured is not None:\n            return configured\n//' "$POLICY"

run_case "M7 — registry exclusivity removed (both credentials own it)" "$POLICY" \
  perl -0pi -e 's/                owner = self\._owners\.get\(channel\)\n                if owner is None or owner == fingerprint:/                owner = None\n                if owner is None or owner == fingerprint:/' "$POLICY"

# ── Added in ELS-1064 remediation: the three safeguards that previously had
# no mutant at all, and so could each have been deleted with the suite green.

run_case "M8 — backfill ledger-claim gate removed" "$ADAPTER" \
  perl -0pi -e 's/                if not self\._discord_message_channel_owned\(message\):\n                    continue\n                scanned \+= 1/                scanned += 1/' "$ADAPTER"

run_case "M9 — wildcard ownership refusal removed" "$POLICY" \
  perl -0pi -e 's/        if WILDCARD in declared:\n(.|\n)*?            declared = frozenset\(declared - \{WILDCARD\}\)\n//' "$POLICY"

# Target the ADAPTER half deliberately: if the policy half fails to apply the
# wildcard never reaches the granted set, the restored short-circuit is dead
# code, and the mutant is reported as SURVIVED rather than quietly passing.
run_case "M9b — full cc97a52 wildcard behaviour restored (refusal + short-circuit)" "$ADAPTER" \
  bash -c "perl -0pi -e 's/        if WILDCARD in declared:\n(.|\n)*?            declared = frozenset\(declared - \{WILDCARD\}\)\n//' '$POLICY' && \
           perl -0pi -e 's/        owned = self\._discord_owned_channels\(\)\n        if owned is None:\n            return True\n        return bool\(set\(channel_keys\) & owned\)/        owned = self._discord_owned_channels()\n        if owned is None:\n            return True\n        if _CHANNEL_WILDCARD in owned:\n            return True\n        return bool(set(channel_keys) & owned)/' '$ADAPTER'"

run_case "M10 — typing-indicator identity gate removed" "$ADAPTER" \
  perl -0pi -e 's/        if not self\._discord_cached_chat_id_owned\(chat_id\):\n(.|\n)*?            return\n        # Don.t start a duplicate loop/        # Do not start a duplicate loop/' "$ADAPTER"

# ── Added in ELS-1120: every safeguard the shared-channel exemption adds.
# M9 already covers the wildcard refusal for BOTH keys — owned_channels and
# shared_channels share one `_strip_wildcard`, so there is deliberately no
# separate wildcard mutant here; deleting that block breaks both.

run_case "M11 — shared grant survives an exclusive claim (revocation removed)" "$POLICY" \
  perl -0pi -e 's/        self\._sharers\.pop\(channel, None\)\n        self\._grants = \[\n            record for record in self\._grants if record\.revoke\(channel\)\n        \]\n/        self._sharers.pop(channel, None)\n/' "$POLICY"

run_case "M12 — shared claim on an exclusively owned channel accepted" "$POLICY" \
  perl -0pi -e 's/                owner = self\._owners\.get\(channel\)\n                if owner is not None:\n(.|\n)*?                    continue\n                self\._sharers\.setdefault/                self._sharers.setdefault/' "$POLICY"

run_case "M13 — backfill scan widened to shared channels" "$ADAPTER" \
  perl -0pi -e 's/        owned = self\._discord_exclusive_channels\(\)/        owned = self._discord_owned_channels()/' "$ADAPTER"

run_case "M14 — a shared-only profile left ungated" "$ADAPTER" \
  perl -0pi -e 's/        if owned is None and shared is None:\n            return None/        if owned is None:\n            return None/' "$ADAPTER"

run_case "M15 — shared grants dropped at ingress (exemption inert)" "$ADAPTER" \
  perl -0pi -e 's/        return getattr\(self, "_actionable_channels", None\)/        return getattr(self, "_owned_channels", None)/' "$ADAPTER"

run_case "M17 — shared claim grants every shared room, not the declared one" "$POLICY" \
  perl -0pi -e 's/                self\._sharers\.setdefault\(channel, set\(\)\)\.add\(fingerprint\)\n                granted\.add\(channel\)/                self._sharers.setdefault(channel, set()).add(fingerprint)\n                granted.update(self._sharers)/' "$POLICY"

# Per-credential dedupe is what makes a shared channel produce one reply per
# persona rather than one reply total. It is not code this change wrote, so it
# is mutated where the adapter binds it: one cache shared by every credential.
run_case "M16 — message dedupe made process-global (one reply, not two)" "$ADAPTER" \
  bash -c "perl -0pi -e 's/        self\._dedup = MessageDeduplicator\(\)/        self._dedup = _MUTANT_SHARED_DEDUP/' '$ADAPTER' && \
           perl -0pi -e 's/^(from gateway\.platforms\.helpers import MessageDeduplicator.*)\$/\$1\n_MUTANT_SHARED_DEDUP = MessageDeduplicator()/m' '$ADAPTER'"

# ── Added in the ELS-1121 remediation: the scan scope of a profile that
# declares shared_channels and no owned_channels. `None` from the exclusive
# grant used to mean two different things — "ownership unconfigured" and
# "owns nothing exclusively" — and the second one silently skipped narrowing.

run_case "M18 — exclusive grant conflates unconfigured with owns-nothing (ELS-1121 defect restored)" "$ADAPTER" \
  perl -0pi -e 's/        if not self\._discord_ownership_configured\(\):\n            return None\n        owned = getattr\(self, "_owned_channels", None\)\n        return frozenset\(\) if owned is None else owned/        return getattr(self, "_owned_channels", None)/' "$ADAPTER"

# Same safeguard, the other edit that breaks it: keep the configured check but
# hand the caller a bare None again, which every gate reads as unrestricted.
run_case "M18b — configured credential with no exclusive grant returns None" "$ADAPTER" \
  perl -0pi -e 's/        owned = getattr\(self, "_owned_channels", None\)\n        return frozenset\(\) if owned is None else owned/        return getattr(self, "_owned_channels", None)/' "$ADAPTER"

echo "=============================================================="
if [ ${#unapplied[@]} -gt 0 ]; then
  echo "MUTATIONS THAT FAILED TO APPLY (no coverage proved):"
  printf '  - %s\n' "${unapplied[@]}"
fi
if [ ${#survivors[@]} -gt 0 ]; then
  echo "SURVIVING MUTANTS (untested safeguards):"
  printf '  - %s\n' "${survivors[@]}"
  exit 1
fi
if [ ${#unapplied[@]} -gt 0 ]; then
  exit 1
fi
echo "ALL MUTANTS CAUGHT — every ownership safeguard is covered."
