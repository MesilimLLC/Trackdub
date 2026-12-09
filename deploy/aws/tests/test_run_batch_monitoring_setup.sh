#!/usr/bin/env bash
# Check optional setup without touching EC2 metadata, installing packages or starting the agent.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
script="${1:-$here/../run-batch.sh}"
# shellcheck source=/dev/null
source <(sed -n '/^setup_cloudwatch_agent() {$/,/^}$/p' "$script")

curl() { echo unexpected-metadata >&2; return 97; }
wget() { echo unbounded-download >&2; return 98; }
dpkg() {
    [[ "$*" == '-i -E /tmp/cwagent.deb' && "$downloaded" == yes ]] || return 99
    installed=yes
    return "$install_status"
}
timeout() {
    case "$1 $2 $3" in
        '--kill-after=5s 30s wget')
            echo DOWNLOAD >&2
            [[ "$#" == 7 && "$4 $5 $6" == '-q -O /tmp/cwagent.deb' ]] || return 99
            [[ "$7" == */amazon-cloudwatch-agent.deb ]] || return 99
            downloaded=yes
            return "$download_status"
            ;;
        '--kill-after=5s 60s bash')
            echo ACTIVATE >&2
            [[ "$#" == 7 && "$4" == -c && "$6" == _ && "$7" == "$CW_AGENT_PARAM" ]] || return 99
            [[ "$installed" == yes && "$5" != *dpkg* && "$5" != *wget* ]] || return 99
            [[ "$5" == *'amazon-cloudwatch-agent-ctl -a fetch-config -m ec2 -s -c "ssm:$1"'* && "$5" == *curl* ]] || return 99
            [[ "$activation_status" == 0 ]] || return "$activation_status"
            printf 'g6.xlarge'
            ;;
        *) echo unexpected-timeout >&2; return 99 ;;
    esac
}

export CW_AGENT_PARAM="" CW_LOG_GROUP="" INSTANCE_TYPE_NAME=unknown
downloaded=no installed=no download_status=0 install_status=0 activation_status=0
assert_disabled() {
    local output
    output="$(setup_cloudwatch_agent 2>&1)"
    [[ "$output" == 'CloudWatch worker monitoring is off.' ]]
}
assert_disabled
CW_AGENT_PARAM=/stub/agent
assert_disabled
CW_AGENT_PARAM="" CW_LOG_GROUP=/stub/logs
assert_disabled

CW_AGENT_PARAM=/stub/agent
setup_cloudwatch_agent
[[ "$INSTANCE_TYPE_NAME" == g6.xlarge && "$CW_AGENT_PARAM" == /stub/agent && "$installed" == yes ]]

assert_failure() {
    local download_status="$1" install_status="$2" activation_status="$3" expected_installed="$4"
    local downloaded=no installed=no CW_AGENT_PARAM=/stub/agent INSTANCE_TYPE_NAME=unknown
    setup_cloudwatch_agent
    [[ -z "$CW_AGENT_PARAM" && "$INSTANCE_TYPE_NAME" == unknown && "$installed" == "$expected_installed" ]]
}
assert_failure 124 0 0 no
assert_failure 0 1 0 yes
assert_failure 0 0 124 yes
echo 'run-batch optional setup tests passed'
