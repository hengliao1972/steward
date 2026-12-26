#!/bin/sh
# Offline preparation for the robot-1 Ego Harness in the disposable PR workspace.
set -eu
cd /tmp/steward/dsh
sha256sum --check --quiet /opt/dsh.sha256 || exit 78
tar xf /opt/dsh.tar
node_modules/.bin/tsc -b
export DSH_HOME=/tmp/steward/var/dsh/robot-1
mkdir -p "$DSH_HOME"
node_modules/.bin/dsh --profile ego --from-default-profile headless --dump-default-config >/dev/null
node_modules/.bin/dsh plugin --profile ego add "link:$PWD/packages/dsh-bundle-ego"
cat > "$DSH_HOME/cordis.patch.yml" <<'YAML'
- id: agent-default-model
  config: {provider: deepseek-official, model: deepseek-flash, reasoningEffort: low}
- id: session-title-llm
  disabled: true
# Use the robot tools directly. The unprivileged container cannot spawn a PTC sandbox.
- id: tools
  config: {mode: native}
YAML
cd /tmp/steward
