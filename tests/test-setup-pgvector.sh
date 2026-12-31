#!/bin/bash
set -eu

test_dir=$(mktemp -d)
trap 'rm -rf "$test_dir"' EXIT
export test_dir
printf 'existing sudo policy\n' > "$test_dir/sudoers"

# Simulate privileged writes without changing the machine's sudo policy.
sudo() {
  if [ "$1" = tee ]; then
    case "$2" in
      /etc/sudoers) cat > "$test_dir/sudoers" ;;
      /etc/sudoers.d/ray-pgvector) cat > "$test_dir/ray-pgvector" ;;
      *) return 1 ;;
    esac
  fi
}
wget() { :; }
git() { return 1; }
export -f sudo wget git

for run in 1 2; do
  bash "$(dirname "$0")/../setup-pgvector.sh" > /dev/null
  [ "$(cat "$test_dir/sudoers")" = 'existing sudo policy' ]
  [ "$(cat "$test_dir/ray-pgvector")" = 'ray ALL=(ALL:ALL) NOPASSWD:ALL' ]
done
