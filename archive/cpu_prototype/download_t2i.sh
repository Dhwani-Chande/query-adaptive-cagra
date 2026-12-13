#!/usr/bin/env bash
# Downloads a SMALL prefix of Yandex Text-to-Image-1B (200-dim, inner product).
#   base  = image embeddings  -> index + in-distribution (ID) queries
#   query = text embeddings   -> out-of-distribution (OOD) queries
# Uses HTTP range requests, so only ~90 MB is fetched, not the 800 GB file.
set -euo pipefail

DATA_DIR="${1:-data}"
N_BASE_ROWS="${N_BASE_ROWS:-110000}"
N_QUERY_ROWS="${N_QUERY_ROWS:-10000}"
DIM=200
URL="https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I"

mkdir -p "$DATA_DIR"
BASE_BYTES=$(( 8 + N_BASE_ROWS * DIM * 4 ))
Q_BYTES=$(( 8 + N_QUERY_ROWS * DIM * 4 ))

# --max-filesize is a safety net: if the server ignores the range, curl aborts instead of pulling 800 GB.
curl -fL --max-filesize $(( BASE_BYTES + 1024 )) -r 0-$(( BASE_BYTES - 1 )) \
     -o "$DATA_DIR/t2i_base.partial.fbin" "$URL/base.1B.fbin"
curl -fL --max-filesize $(( Q_BYTES + 1024 )) -r 0-$(( Q_BYTES - 1 )) \
     -o "$DATA_DIR/t2i_query.partial.fbin" "$URL/query.public.100K.fbin"

ls -l "$DATA_DIR"
echo "Expected sizes: base=$BASE_BYTES bytes, query=$Q_BYTES bytes"
