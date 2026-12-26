#!/usr/bin/env bash
# Build the Steward DSH plugins and create isolated DeepSeek Harness homes:
#   var/dsh/rsi profile "rsi"  (RSI native decisions)
#   var/dsh/robot-1  profile "ego"   (RSI programmatic tools, from the shipped headless template by default)
#   var/dsh/world    profile "world" (World Harness, from the shipped web template)
# Everything goes through upstream launcher commands; no upstream file is modified.
set -euo pipefail

STEWARD="$(cd "$(dirname "$0")/.." && pwd)"
DSH="$STEWARD/dsh/node_modules/.bin/dsh"
VAR="${STEWARD_DSH_VAR:-$STEWARD/var/dsh}"
ROBOT_TEMPLATE="${ROBOT_TEMPLATE:-headless}"

(cd "$STEWARD/dsh" && pnpm install && pnpm run build)

setup_profile() {
  local home="$1" profile="$2" template="$3" bundle="$4"
  mkdir -p "$home"
  if [ ! -f "$home/profiles/$profile/package.json" ]; then
    DSH_HOME="$home" "$DSH" --profile "$profile" --from-default-profile "$template" --dump-default-config >/dev/null
  fi
  if [[ "$profile" == ego ]] && grep -q '"@steward/dsh-bundle-ego"' "$home/profiles/$profile/package.json"; then
    # Reinstall the two managed add-ons after RSI, in the same order as a fresh profile.
    local -a retired=(@steward/dsh-bundle-ego)
    local extra
    for extra in @steward/dsh-bundle-rgbd-video-gen @steward/dsh-bundle-novelanything; do
      if grep -q "\"$extra\"" "$home/profiles/$profile/package.json"; then retired+=("$extra"); fi
    done
    DSH_HOME="$home" "$DSH" plugin --profile "$profile" remove "${retired[@]}"
  fi
  DSH_HOME="$home" "$DSH" plugin --profile "$profile" add "$STEWARD/dsh/packages/$bundle"
  echo "profile $profile ready in $home"
}

setup_profile "$VAR/rsi" rsi headless dsh-bundle-rsi
setup_profile "$VAR/robot-1" ego "$ROBOT_TEMPLATE" dsh-bundle-rsi
DSH_HOME="$VAR/robot-1" "$DSH" plugin --profile ego add "$STEWARD/dsh/packages/dsh-bundle-rgbd-video-gen"
DSH_HOME="$VAR/robot-1" "$DSH" plugin --profile ego add "$STEWARD/dsh/packages/dsh-bundle-novelanything"
setup_profile "$VAR/world" world web dsh-bundle-world
setup_profile "$VAR/world" world-task headless dsh-bundle-world
