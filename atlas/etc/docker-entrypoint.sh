#!/bin/sh
set -eu

if [ ! -d /data/model ]; then
    if [ -z "${ATLAS_MODEL_URL:-}" ]; then
        echo "There's no trained model in /data/model. Set ATLAS_MODEL_URL to download one." >&2
        exit 1
    fi

    rm -rf /data/model.download
    mkdir -p /data/model.download
    curl -fsSL "$ATLAS_MODEL_URL" | tar -xz -C /data/model.download
    mv /data/model.download /data/model
fi

exec atlas --log-dir /data/logs serve \
    --data-dir /data \
    --model /data/model \
    --text-model /models/text \
    --image-model /models/image \
    --hostname "$ATLAS_HOSTNAME" \
    --publisher "$ATLAS_PUBLISHER" \
    --listen 0.0.0.0:3000 \
    --max-capture-gib "${ATLAS_MAX_CAPTURE_GIB:-4}" \
    --max-feedback-gib "${ATLAS_MAX_FEEDBACK_GIB:-10}"
