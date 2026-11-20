#!/bin/bash

REMOTE_USER="jonas"
REMOTE_HOST="77.235.243.6"
REMOTE_DIR="/volume1/BSP_data/Acoustics/SLU_Sailor1/Raw_data/2023"
LOCAL_DIR="data/temp"
FILE_LIST="data/temp/baltic_files.txt"
SSH_KEY="${SSH_KEY-$HOME/.ssh/id_ed25519}"
SSH_CONTROL_PATH="/tmp/ft-%C"
SSH_COMMAND="ssh -o ControlMaster=auto -o ControlPersist=10m -o ControlPath='$SSH_CONTROL_PATH'"

mkdir -p "$LOCAL_DIR"

if ! command -v rsync >/dev/null 2>&1; then
    echo "ERROR: rsync is required but was not found in PATH" >&2
    exit 1
fi

if [[ -n "$SSH_KEY" ]]; then
    if [[ ! -f "$SSH_KEY" ]]; then
        echo "ERROR: SSH key not found: $SSH_KEY" >&2
        echo "Set SSH_KEY to an existing private key or set it to an empty value to use ssh-agent." >&2
        exit 1
    fi
    SSH_COMMAND="ssh -i '$SSH_KEY' -o ControlMaster=auto -o ControlPersist=10m -o ControlPath='$SSH_CONTROL_PATH'"
fi

while IFS= read -r filename || [[ -n "$filename" ]]; do
    # Strip a trailing carriage return from CRLF-formatted file lists.
    filename=${filename%$'\r'}

    # Skip empty lines
    [[ -z "$filename" ]] && continue

    echo "Copying: $filename"

    rsync --archive --partial --progress \
        -e "$SSH_COMMAND" \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/${filename}" \
        "$LOCAL_DIR/"

    if [[ $? -ne 0 ]]; then
        echo "ERROR: Failed to copy $filename" >&2
    fi
done < "$FILE_LIST"