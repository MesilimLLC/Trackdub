#!/usr/bin/env bash
# Check optional setup without touching EC2 metadata or starting the actual agent.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source <(sed -n '/^setup_cloudwatch_agent() {$/,/^}$/p' "$here/../run-batch.sh")

curl() { echo unexpected-metadata >&2; exit 97; }
wget() { echo unexpected-download >&2; exit 98; }
timeout() {
    [[ "$1 $2 $3 $4" == '--kill-after=5s 90s bash -c' ]] || { echo invalid-deadline >&2; return 99; }
    [[ "$5" == *wget* && "$5" == *dpkg* && "$5" == *amazon-cloudwatch-agent-ctl* && "$5" == *curl* ]]
    [[ "$7" == "$CW_AGENT_PARAM" ]]
    echo DEADLINE >&2
    if [[ "$times_out" == yes ]]; then
        return 124
    fi
    printf 'g6.xlarge'
}

export CW_AGENT_PARAM="" CW_LOG_GROUP="" INSTANCE_TYPE_NAME=unknown
disabled="$(setup_cloudwatch_agent 2>&1)"
[[ "$disabled" == *'monitoring is off'* && "$disabled" != *DEADLINE* && "$disabled" != *unexpected* ]]

CW_AGENT_PARAM=/stub/agent CW_LOG_GROUP=/stub/logs times_out=no
setup_cloudwatch_agent
[[ "$INSTANCE_TYPE_NAME" == g6.xlarge && "$CW_AGENT_PARAM" == /stub/agent ]]

times_out=yes
setup_cloudwatch_agent
[[ -z "$CW_AGENT_PARAM" ]]
echo 'run-batch optional setup tests passed'
