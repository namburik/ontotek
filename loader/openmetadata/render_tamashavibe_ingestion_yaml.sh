#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

: "${TAMASHAVIBE_READER_PASSWORD:?set in .env}"
: "${OPENMETADATA_JWT_TOKEN:?set in .env}"

sed \
  -e "s|__READER_PW__|${TAMASHAVIBE_READER_PASSWORD}|" \
  -e "s|__OM_JWT__|${OPENMETADATA_JWT_TOKEN}|" \
  tamashavibe_ingestion.yaml.tmpl > tamashavibe_ingestion.rendered.yaml

echo "Wrote $(pwd)/tamashavibe_ingestion.rendered.yaml"
