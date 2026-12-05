#!/bin/sh
# Check configuration, bring the knowledge indexes up to date, then start the server.
set -e

if [ -z "$DASHSCOPE_API_KEY" ]; then
    echo "DASHSCOPE_API_KEY is not set. Copy .env.example to .env and add your key." >&2
    exit 1
fi

# Embeds only documents that are new or changed, and verifies existing indexes are complete,
# so restarts with an up-to-date index make no embedding calls. The first start builds both
# indexes, which takes a few minutes and uses DashScope embedding quota.
echo "Checking knowledge indexes..."
python -m rag.vector_store --language all

exec "$@"
