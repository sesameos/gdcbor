#!/bin/bash

set -e
# Run from the workspace root wherever the script is invoked from.
cd "$(dirname "${BASH_SOURCE[0]}")"

# The standard library this shell builds against (flake.nix,
# DCBOR_CONFIGURATION), decided before any build: the custom-std shell's
# library from usrbinkat/rust, which custom-std-collections requires (the
# B-tree construction, the hash map bucket enumeration and the stepped tree
# cursor), or the stable shell's stock library. Any other configuration is
# refused, so no run omits those features silently. Sets STANDARD_LIBRARY and
# COLLECTIONS, the feature the custom library adds to every selection.
standard_library() {
    case "${DCBOR_CONFIGURATION:-}" in
        *"library usrbinkat/rust@"*)
            STANDARD_LIBRARY=custom
            COLLECTIONS=",custom-std-collections"
            ;;
        *"library rust-src-"*)
            STANDARD_LIBRARY=stock
            COLLECTIONS=""
            ;;
        *)
            echo "DCBOR_CONFIGURATION names no standard library: run in a shell of flake.nix" >&2
            exit 2
            ;;
    esac
}

# The categories, exactly one per run, never one from inside another. No
# argument runs nothing: the long tests take hours and start only by name.
#
# Each category states its expected time and the run it was measured on. A time
# is a whole passing run's, summed over its shells, never an estimate: every
# run prints its own (`time_run`, tests/gate-common.sh), and a category no
# whole run has been timed on says so.
# Whoever runs one whole replaces its line with what that run printed.
usage() {
    cat >&2 <<'USAGE'
usage: ./run_tests.sh CATEGORY

  --short   one feature selection, in both shells: every unit test of the
            library, the governed, admission, reclamation, resumption and
            unsafe-census targets, the CDDL correspondence and every
            doctest;
            a no_std build of the library and its unit tests; and the lints
            of the narrowest and the widest feature sets
            time: 12m38s (2026-12-28): stable 2m52s, custom-std 9m46s, their
            dependencies already built
  --long    the whole feature matrix, sweeps, latency, workspace and lints
            time: UNMEASURED at either layer (DCBOR_RIGOR=fast, the default,
            or exhaustive), in both shells
  --red     test adequacy: planted defects each test must refuse
            --red {nightly|stable|kani} [RUNNER...] [--only NAME...]
            time: UNMEASURED for every channel; each control rebuilds and
            runs its test at least twice, planted and restored
  --format  format the sources; tests nothing
            time: 15s (2026-12-27)

Run it from any shell: it enters the development shells it needs, --short and
--long the stable one, then the custom-std one. Inside one, it stays there.
USAGE
    exit 2
}

category="${1:-}"
case "$category" in
    --short | --long | --format) (($# == 1)) || usage ;;
    --red) (($# >= 2)) || usage ;;
    *) usage ;;
esac

# Outside a shell of flake.nix, run the category in each shell it needs, the
# first failure ending the run. A red channel's shell is the one holding its
# compiler (tests/controls.sh); every shell holds Kani.
if [[ -z "${DCBOR_CONFIGURATION:-}" ]]; then
    case "$category ${2:-}" in
        "--short " | "--long ") shells=(stable custom-std) ;;
        "--format " | "--red stable") shells=(stable) ;;
        "--red nightly" | "--red kani") shells=(custom-std) ;;
        *) usage ;;
    esac
    for shell in "${shells[@]}"; do
        echo "=== $category: $shell shell ==="
        nix develop "$PWD#$shell" --command ./run_tests.sh "$@"
    done
    exit
fi

# What this run takes in this shell, printed when it ends.
# shellcheck source=tests/gate-common.sh
source tests/gate-common.sh
time_run "$*, rigor ${DCBOR_RIGOR:-fast}, $DCBOR_CONFIGURATION"

if [[ "$category" == --format ]]; then
    cargo fmt --all
    exit
fi

# ============================== SHORT ==============================
# Build every selected target before executing any test; use the same feature
# selection for both steps so execution observes the compiled source. Under
# the custom library the selection includes custom-std-collections, so the
# B-tree binding is qualified with the others. Always the fast layer
# (tests/support/rigor.rs), whatever the environment asks: an exhaustive run
# is a long one.
if [[ "$category" == --short ]]; then
    export DCBOR_RIGOR=fast
    standard_library
    echo "standard library: $STANDARD_LIBRARY"
    short_features="derive$COLLECTIONS"
    short_tests=(
        --test governed_borrow
        --test governed_codec
        --test governed_destination
        --test governed_inspection
        --test governed_protected
        --test held_credit
        --test optional_admission
        --test owned_pipeline_matrix
        --test reclamation_owner
        --test resumable_contract
        --test unsafe_census
        --test uuid_bytes
    )
    # The library and its unit tests without std, whose prelude supplies names
    # a std build never sees missing; --long runs those tests.
    cargo test --no-run --no-default-features --features no_std --lib
    cargo test --no-run --features "$short_features" --lib "${short_tests[@]}"
    # Every target runs, so one run names every failing one.
    cargo test --no-fail-fast --features "$short_features" --lib "${short_tests[@]}"
    cargo test -p dcbor-cddl-check --test correspondence
    cargo test --doc --features "$short_features"
    # The lints --long refuses, over the narrowest and the widest build.
    cargo clippy --all-targets --no-default-features --features no_std -- -D warnings
    cargo clippy --workspace --all-targets \
        --features "derive,hashbrown,multithreaded,num-bigint$COLLECTIONS" -- -D warnings
    exit
fi

# =============================== RED ===============================
# Tests that must fail: the evidence tooling's own tests, then each planted
# control seen refused by its rule. Their one implementation is
# tests/red-green.sh; the short and long tests neither run nor read them.
if [[ "$category" == --red ]]; then
    shift
    # Not exec'd: this shell outlives it to print what the run took.
    bash tests/red-green.sh "$@"
    exit
fi

# =============================== LONG ==============================
TERM_PURPLE='\033[0;35m'
TERM_BOLD='\033[1m'
TERM_RESET='\033[0m'

section() {
    echo -e "${TERM_PURPLE}${TERM_BOLD}=== $1 ===${TERM_RESET}"
}

# The verification layer every matrix in every leg runs: fast, the default,
# or exhaustive (tests/support/rigor.rs). The tests read it themselves; it is
# exported so every leg runs the same layer, and printed so a log names it.
# Exhaustive runs every target in every leg. Fast omits only targets whose
# compiled implementation is independent of the added features below.
export DCBOR_RIGOR="${DCBOR_RIGOR:-fast}"
case "$DCBOR_RIGOR" in
    fast | exhaustive) ;;
    *)
        echo "DCBOR_RIGOR must be fast or exhaustive" >&2
        exit 2
        ;;
esac
section "rigor: $DCBOR_RIGOR"

standard_library
section "standard library: $STANDARD_LIBRARY"

# The exhaustive layer's numeric sweeps (src/float.rs: every binary32
# pattern through the reduction, and the full spread of binary32 and
# binary64 patterns through both encoders) run once, optimized, with debug
# assertions and overflow checks kept on, not in each unoptimized leg below,
# which skips them; the fast layer runs their edges and a sample in every
# leg.
EXHAUSTIVE_SWEEPS=(
    float::tests::every_f32_reduces_as_its_reference_and_decodes_only_if_canonical
    float::tests::f32_and_f64_symbolic_and_bounded_agree
)
skips=()
if [[ "$DCBOR_RIGOR" == exhaustive ]]; then
    for sweep in "${EXHAUSTIVE_SWEEPS[@]}"; do
        skips+=(--skip "$sweep")
    done
    section "Exhaustive numeric sweeps"
    for sweep in "${EXHAUSTIVE_SWEEPS[@]}"; do
        CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true \
            cargo test --quiet --release --lib -- --exact "$sweep"
    done
fi

# The evidence tooling's packages (the record format, the model-bounds and
# census rows, the gate tool) are tested by the red category alone.
TOOLING=(dcbor-record dcbor-model-bounds dcbor-census dcbor-gate)
tooling_excludes=()
for package in "${TOOLING[@]}"; do
    tooling_excludes+=(--exclude "$package")
done

select_targets() {
    local features="$1" path target
    targets=(--lib --bins --benches)
    if [[ "$DCBOR_RIGOR" == exhaustive || "$features" == *no_std* || "$features" == *multithreaded* ]]; then
        # no_std changes collection/error infrastructure; multithreaded changes
        # CBOR's shared ownership representation. Both affect arbitrary users.
        targets+=(--tests)
        return
    fi
    for path in tests/*.rs; do
        target="${path##*/}"
        target="${target%.rs}"
        case "$target" in
            normalization | version-numbers)
                # Unicode normalization and package version synchronization
                # contain no derive, hashbrown or bigint-dependent behavior.
                # The full default/workspace runs cover them; exhaustive
                # checks this independence assumption in every feature leg.
                ;;
            *) targets+=(--test "$target") ;;
        esac
    done
}

# Each feature set is tested and linted: code compiled only under some
# features, and the single admission route (clippy.toml), are checked in every
# build that compiles them. Tests run quietly, never silenced: a failure
# prints its test, its message and its location.
# argument: "feature1,feature2,..."
test_only_features() {
    local features="$1"
    section "no default + $features"
    select_targets "$features"
    cargo test --quiet "${targets[@]}" --no-default-features --features "$features" -- "${skips[@]}"
    cargo clippy --all-targets --no-default-features --features "$features" -- -D warnings
}

test_additional_features() {
    local features="$1"
    section "default + $features"
    select_targets "$features"
    cargo test --quiet "${targets[@]}" --features "$features" -- "${skips[@]}"
    cargo clippy --all-targets --features "$features" -- -D warnings
}

test_only_features "no_std"
test_only_features "no_std,multithreaded"
test_only_features "no_std,num-bigint"
test_only_features "no_std,multithreaded,num-bigint"

test_additional_features "multithreaded"
test_additional_features "num-bigint"
test_additional_features "multithreaded,num-bigint"
# Bounded map encoding over the hashbrown fork.
test_additional_features "hashbrown"
test_additional_features "derive,hashbrown"
test_additional_features "derive,hashbrown,multithreaded,num-bigint"

# custom-std-collections, under the custom library alone (standard_library).
if [[ "$STANDARD_LIBRARY" == custom ]]; then
    test_additional_features "custom-std-collections"
    test_additional_features "derive,custom-std-collections"
    test_additional_features "derive,hashbrown,custom-std-collections,multithreaded,num-bigint"
fi

section "All Default Features and doctests"
cargo test --quiet -- "${skips[@]}"
cargo clippy --all-targets -- -D warnings

# The step-latency ceiling is a property of this qualification host, not of
# the code, so the latency tests assert it only when asked; every other run,
# mutation layers included, checks their deterministic assertions alone.
section "Host step-latency qualification"
DCBOR_LATENCY_QUALIFICATION=1 cargo test --quiet --test resumable_contract latency::

# The legs above select the root package; every other member's own targets,
# the derive crate's included, are tested and linted here against this
# shell's library, with its collections under the custom one, the evidence
# tooling (TOOLING) excepted.
section "Workspace: every member's targets but the evidence tooling"
workspace_features="derive,hashbrown,multithreaded,num-bigint$COLLECTIONS"
cargo test --quiet --workspace "${tooling_excludes[@]}" --features "$workspace_features" -- "${skips[@]}"
cargo clippy --workspace "${tooling_excludes[@]}" --all-targets --features "$workspace_features" -- -D warnings

cargo fmt --all -- --check
