#!/usr/bin/env bash
# Print a new, safe release tag. Check the event, since a manual run can
# itself target a tag. Never turn a manual run into a stable release.
set -euo pipefail

case "$GITHUB_EVENT_NAME" in
    push)
        [[ "$GITHUB_REF_TYPE" == tag && "$GITHUB_REF_NAME" == v* ]] || exit 1
        tag=$GITHUB_REF_NAME
        ;;
    workflow_dispatch)
        tag=${REQUESTED_TAG:-runtime-r$GITHUB_RUN_NUMBER.$GITHUB_RUN_ATTEMPT-${GITHUB_SHA:0:7}}
        if [[ -n "${REQUESTED_TAG:-}" && "$tag" =~ ^runtime-r[0-9]+\.[0-9]+-[0-9a-f]{7}$ ]]; then
            echo "Reserved automatic runtime tag: $tag" >&2
            exit 1
        fi
        ;;
    *) exit 1 ;;
esac

if [[ "$tag" == -* ]] || ! git check-ref-format "refs/tags/$tag"; then
    echo "Invalid release tag." >&2
    exit 1
fi

# Collect first, so a failed/partial API call cannot look like an unused name.
repo="repos/$GITHUB_REPOSITORY"
releases=$(gh api --paginate "$repo/releases?per_page=100" --jq '.[].tag_name')
if grep -Fxq -- "$tag" <<< "$releases"; then
    echo "Refusing to replace existing release $tag" >&2
    exit 1
fi
if [[ "$GITHUB_EVENT_NAME" == workflow_dispatch ]]; then
    tags=$(gh api --paginate "$repo/tags?per_page=100" --jq '.[].name')
    if grep -Fxq -- "$tag" <<< "$tags"; then
        echo "Refusing to reuse existing tag $tag" >&2
        exit 1
    fi
fi
printf '%s\n' "$tag"
