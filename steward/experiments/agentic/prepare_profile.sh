#!/usr/bin/env bash
# Create the three local templates expected by the trial launchers. No account or network.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
# The per-episode profile manifest supplies the headless and Steward bundles.
# Use empty user layers instead of copying a developer's private DSH profile.
mkdir profile
printf '[]\n' > profile/cordis.yml
printf '[]\n' > profile/cordis.patch.yml
cat > profile/tools.yml <<'YAML'
- id: steward-ego-runtime
  config:
    endpoint: 'http://127.0.0.1:20723'
- id: tools
  config:
    mode: native
YAML
# Restrict model access to the sensor and actuation tools for this experiment.
for plugin in steward-ego-reflection steward-tool-ego-capabilities \
    steward-tool-novelanything steward-tool-rgbd-video-gen tool-skill \
    tool-subagent tool-subagent-control tool-subagent-fork tool-subagent-list-agents \
    tool-goal tool-todo plan-mode tool-workflow tool-plugin-manager tool-jobs \
    tool-fs tool-fs-search tool-web tool-working-directory tool-bash tool-pwsh; do
    printf -- '- id: %s\n  disabled: true\n' "$plugin" >> profile/tools.yml
done
