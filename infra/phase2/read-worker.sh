#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec ssh -T -F /dev/null -o UserKnownHostsFile=./known_hosts -o StrictHostKeyChecking=yes \
  -o IdentitiesOnly=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -i worker-key "ec2-user@$(cat ip)" "$@"
