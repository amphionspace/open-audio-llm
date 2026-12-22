#!/usr/bin/env bash
set -euo pipefail
original_umask=$(umask)
umask 077

wait_all() {
    local pid status=0
    for pid in "$@"; do wait "$pid" || status=$?; done
    return "$status"
}

pack() (
    local source archive destination version packages item index
    source=$(realpath "$1")
    [[ ! -e "$2" && ! -L "$2" ]]
    destination=$(realpath -m -- "$2")
    archive=$(mktemp -d -- "$destination.tmp.XXXXXXXX")
    trap 'rm -rf -- "$archive"' EXIT
    cd "$source"
    version=$(bin/python -IS -c 'import sys; print("python%d.%d" % sys.version_info[:2])')
    packages=lib/$version/site-packages
    test -d "$packages/torch"
    shopt -s nullglob dotglob
    printf '%s\0' bin/python bin/python3 "bin/$version" lib/*.so* > "$archive/0.files"
    if [[ -d include/$version ]]; then printf '%s\0' "include/$version" >> "$archive/0.files"; fi
    if [[ -f bin/ninja ]]; then printf '%s\0' bin/ninja >> "$archive/0.files"; fi
    index=0
    for item in lib/"$version"/* "$packages"/* "$packages"/nvidia/*; do
        [[ "$item" != "$packages" && "$item" != "$packages/nvidia" ]] || continue
        printf '%s\0' "$item" >> "$archive/$((index % 12)).files"
        index=$((index + 1))
    done
    local jobs=()
    for index in {0..11}; do
        touch "$archive/$index.files"
        (tar --null --files-from="$archive/$index.files" -cf - | zstd -q -1 -T2 -o "$archive/$index.tar.zst") &
        jobs+=("$!")
    done
    wait_all "${jobs[@]}"
    cd "$archive"
    sha256sum -- *.tar.zst > SHA256SUMS
    mv -Tn -- "$archive" "$destination"
    [[ ! -e "$archive" ]]
)

stage() (
    local archive destination digest part index
    archive=$(realpath "$1")
    destination=$(realpath -m -- "$2")
    [[ ! -e "$2" && ! -L "$2" ]]
    cd "$archive"
    local -A digests=()
    while read -r digest part; do
        [[ "$part" =~ ^([0-9]|1[01])\.tar\.zst$ && "$digest" =~ ^[a-f0-9]{64}$ ]]
        [[ -z ${digests[$part]+present} ]]
        digests[$part]=$digest
    done < SHA256SUMS
    [[ ${#digests[@]} == 12 ]]
    local temporary jobs=()
    temporary=$(mktemp -d -- "$destination.tmp.XXXXXXXX")
    trap 'rm -rf -- "$temporary"' EXIT
    for index in {0..11}; do
        part=$index.tar.zst
        (
            cp -- "$part" "$temporary/$part"
            cd "$temporary"
            printf '%s  %s\n' "${digests[$part]}" "$part" | sha256sum --check --quiet -
            zstd -qd -c "$part" | tar --no-same-owner -xf -
            rm -- "$part"
        ) &
        jobs+=("$!")
    done
    wait_all "${jobs[@]}"
    test -x "$temporary/bin/python"
    mv -Tn -- "$temporary" "$destination"
    [[ ! -e "$temporary" ]]
)

model_manifest() (
    cd "$1"
    find -L . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum --
)

run() (
    local archive=$1 checksums=$3 root model_job status=0
    export OAL_STAGE_SOURCE
    OAL_STAGE_SOURCE=$(realpath "$2")
    shift 3
    test -d "$OAL_STAGE_SOURCE" && test -s "$checksums" || exit 1
    root=$(mktemp -d "${TMPDIR:-/tmp}/oal-train.XXXXXXXX")
    export OAL_STAGE_DIR="$root"
    trap 'if [[ -n ${model_job:-} ]]; then wait "$model_job" || true; fi; rm -rf -- "$root"' EXIT
    (
        trap 'touch "$root/failed"' ERR
        cp -aL -- "$OAL_STAGE_SOURCE" "$root/incoming"
        model_manifest "$root/incoming" | cmp -- "$checksums" -
        mv -- "$root/incoming" "$root/model"
    ) & model_job=$!
    stage "$archive" "$root/env"
    export PATH="$root/env/bin:$PATH"
    umask "$original_umask"
    python "$@" || status=$?
    wait "$model_job"
    model_job=
    exit "$status"
)

case ${1:-} in
    pack) pack "$2" "$3" ;;
    stage) stage "$2" "$3" ;;
    manifest) model_manifest "$2" ;;
    run) shift; run "$@" ;;
    *) echo 'usage: stage_training_env.sh pack CONDA_PREFIX NEW_ARCHIVE | stage TRUSTED_ARCHIVE NEW_LOCAL_PREFIX | manifest MODEL | run ARCHIVE MODEL CHECKSUMS PYTHON_ARGS...' >&2; exit 2 ;;
esac
