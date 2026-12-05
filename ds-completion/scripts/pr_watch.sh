# Wait for something new on a pull request, print it and exit (no sudo; needs gh):
#   scripts/pr_watch.sh NUMBER [SECONDS]
# New: a comment, a review, a comment on a line, or the pull request merged or closed. What is
# there at the start is not new. It asks every SECONDS (60); a request that fails is asked again.
# Meant to run in the background beside a check: it ends when there is something to read.
N=${1:?the pull request number}; S=${2:-60}
R=$(gh repo view --json nameWithOwner --jq .nameWithOwner) || exit 1
list() {
  gh api "repos/$R/issues/$N/comments" --paginate --jq '.[] | "comment \(.id) \(.updated_at)\t\(.user.login): \(.body)"' &&
  gh api "repos/$R/pulls/$N/comments" --paginate --jq '.[] | "line \(.id) \(.updated_at)\t\(.user.login) at \(.path):\(.line // .original_line): \(.body)"' &&
  gh api "repos/$R/pulls/$N/reviews" --paginate --jq '.[] | "review \(.id) \(.submitted_at)\t\(.user.login) \(.state): \(.body)"' &&
  gh api "repos/$R/pulls/$N" --jq '"state \(.state) merged=\(.merged)\t"'
}
keys() { cut -f1 | sort; }
OLD=$(list) || { echo "pr_watch: cannot read pull request $N of $R" >&2; exit 1; }
echo "watching $R#$N every $S s from $(date +%H:%M:%S): $(printf '%s\n' "$OLD" | grep -c -v '^state') comments and reviews there, $(printf '%s\n' "$OLD" | grep '^state' | cut -f1)"
while :; do
  sleep "$S"
  NEW=$(list) || continue
  if [ "$(printf '%s\n' "$NEW" | keys)" != "$(printf '%s\n' "$OLD" | keys)" ]; then
    echo "new at $(date +%H:%M:%S):"
    printf '%s\n' "$NEW" | while IFS= read -r l; do
      k=$(printf '%s\n' "$l" | cut -f1)
      printf '%s\n' "$OLD" | cut -f1 | grep -q -x -F -- "$k" || printf '%s\n' "$l"
    done
    exit 0
  fi
done
