#!/bin/sh
# make hooks: point this clone's core.hooksPath at tools/hooks so git push runs make test first.
# core.hooksPath replaces .git/hooks and any global hooks directory, so refuse rather than silently
# disable hooks that already exist. Undo with: git config --unset core.hooksPath
set -eu
cd "$(git rev-parse --show-toplevel)"
want=tools/hooks
current=$(git config --get core.hooksPath || true)
if [ "$current" = "$want" ]; then
	exit 0
fi
if [ -n "$current" ]; then
	origin=$(git config --show-origin --get core.hooksPath | cut -f1)
	echo "make hooks: core.hooksPath is already $current ($origin); replacing it would stop those hooks." >&2
	echo "  fix: call 'make -s test' from the pre-push hook in $current, or unset core.hooksPath and rerun make hooks" >&2
	exit 1
fi
common=$(git rev-parse --git-common-dir)
active=
for hook in "$common"/hooks/*; do
	case $hook in *.sample) continue ;; esac
	if [ -f "$hook" ] && [ -x "$hook" ]; then
		active="$active ${hook##*/}"
	fi
done
if [ -n "$active" ]; then
	echo "make hooks: $common/hooks has active hooks:$active. core.hooksPath would stop git running them." >&2
	echo "  fix: add 'make -s test' to $common/hooks/pre-push yourself, or move those hooks aside and rerun make hooks" >&2
	exit 1
fi
git config core.hooksPath "$want"
echo "git push now runs make test in every worktree of this clone. Undo: git config --unset core.hooksPath"
