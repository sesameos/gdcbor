#!/bin/bash
set -eu

usage() {
    cat << 'EOF'
Usage: ./tools/review-staged.sh [-U3] [--evidence]
  Default      Omit unchanged context and generated accounting evidence.
  -U3          Include three lines of unchanged context.
  --evidence   Show only the generated accounting evidence.
  -h, --help   Show this help.
EOF
}

context=-U0
scope=exclude
for arg in "$@"; do
    case "$arg" in
        -U3) context=-U3 ;;
        --evidence) scope= ;;
        -h | --help)
            usage; exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$arg" >&2
            usage >&2; exit 2
            ;;
    esac
done

evidence=(
    'tests/data/admission-traces*.txt'
    'tests/data/budgets/*.txt'
    'tests/data/tightness/*.txt'
)
paths=()
for pattern in "${evidence[@]}"; do
    paths+=(":(top,glob${scope:+,$scope})$pattern")
done

exec git -C "$(dirname "${BASH_SOURCE[0]}")/.." --no-pager diff --staged "$context" -- "${paths[@]}"
