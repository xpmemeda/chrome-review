#!/bin/bash

TRAE_DIR="$HOME/.trae"

# Seed a local copy instead of a symlink: tools such as devbox-snapshot add
# hooks to ~/.trae/traecli.yaml, and through a symlink they would edit the repo.
# An existing regular file is left alone so those local edits survive.
CopyFileOnce() {
    local source_path="$1"
    local target_path="$2"

    if [ -f "$target_path" ] && [ ! -L "$target_path" ]; then
        return
    fi

    # An old symlink is replaced by a copy of what it pointed to.
    if [ -L "$target_path" ] && [ -f "$target_path" ]; then
        cp --remove-destination "$(readlink -f "$target_path")" "$target_path"
    else
        cp --remove-destination "$source_path" "$target_path"
    fi
}

mkdir -p "$TRAE_DIR"
CopyFileOnce "$SCRIPT_DIR/traecli.yaml" "$TRAE_DIR/traecli.yaml"
