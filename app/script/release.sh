#!/usr/bin/env bash
# Releases a version in one step, as in Pistachio: sets the version, dates the changelog section,
# runs fmt and clippy, commits, pushes, opens a pull request into main and merges it once its
# checks pass (auto-merge when the repository allows it, otherwise this script waits for them).
# GitHub does the rest: tag-release.yml tags the merge, release.yml builds the macOS and Linux
# downloads, publishes the release with its CHANGELOG section and updates the Homebrew cask.
#
#   app/script/release.sh 0.2.0              # from the branch with the changes
#   app/script/release.sh 0.2.0 --dry-run    # check everything, change and push nothing
#
# Before it: describe the changes under "## [Unreleased]" in CHANGELOG.md. The app's update
# dialog shows that text. --skip-checks leaves out fmt and clippy (the tests run in the pull
# request's CI). Running it again after a failure goes on where it stopped.
set -euo pipefail

usage="usage: app/script/release.sh <version> [--dry-run] [--skip-checks]"
die() { echo "release.sh: $*" >&2; exit 1; }
step() { echo "==> $*"; }

version="" dry_run="" skip_checks=""
while (($#)); do
  case $1 in
    --dry-run) dry_run=1 ;;
    --skip-checks) skip_checks=1 ;;
    -*) die "$usage" ;;
    *) [[ -z "$version" ]] || die "$usage"; version=$1 ;;
  esac
  shift
done
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "$usage"
tag="v$version"
cd "$(dirname "$0")/../.."

step "Checking that $version can be released"
for tool in git gh cargo python3; do
  command -v "$tool" >/dev/null || die "$tool is not installed"
done
[[ -z "$(git status --porcelain)" ]] || die "there are uncommitted changes: commit them first"
branch="$(git symbolic-ref --short -q HEAD)" || die "not on a branch"
gh auth status >/dev/null 2>&1 || die "gh is not signed in (gh auth login)"
git fetch -q --tags origin main
[[ -z "$(git tag --list "$tag")" ]] || die "$tag is already released"
git merge-base --is-ancestor origin/main HEAD ||
  die "$branch is behind main: merge origin/main first"

# Anything that fails before the commit leaves the files as they were.
files=(CHANGELOG.md app/Cargo.toml app/Cargo.lock README.md)
restore() { git checkout -q -- "${files[@]}"; }
trap restore EXIT

step "Setting the version and dating the changelog section"
app/script/set-version.sh "$version" >/dev/null
python3 - "$version" <<'PY'
import datetime, re, sys

version = sys.argv[1]
text = open("CHANGELOG.md", encoding="utf-8").read()


def die(message):
    sys.exit(f"release.sh: CHANGELOG.md: {message}")


unreleased = re.search(r"^## \[Unreleased\]\n(.*?)(?=^## \[)", text, re.M | re.S)
if not unreleased:
    die("there is no Unreleased section before a released one")
changes = unreleased.group(1).strip()
if re.search(rf"^## \[{re.escape(version)}\]", text, re.M):
    if changes:
        die(f"move what is under Unreleased to the {version} section")
else:
    if not changes:
        die("nothing is under Unreleased: describe what changed first")
    link = re.search(r"^\[Unreleased\]: (\S+/compare/)(v\S+)\.\.\.HEAD$", text, re.M)
    if not link:
        die("there is no [Unreleased] compare link")
    base, last = link.groups()
    tag = f"v{version}"
    text = text.replace(
        link.group(0),
        f"[Unreleased]: {base}{tag}...HEAD\n[{version}]: {base}{last}...{tag}",
    )
    heading = f"## [Unreleased]\n\n## [{version}] - {datetime.date.today().isoformat()}\n"
    text = text.replace("## [Unreleased]\n", heading, 1)
    open("CHANGELOG.md", "w", encoding="utf-8").write(text)
PY
[[ "$(app/script/release-tag.sh)" == "$tag" ]] || die "tag-release.yml would not release $tag"
changes="$(app/script/release-notes.sh "$version" | sed '/^## Install$/,$d')"

if [[ -z "$skip_checks" ]]; then
  step "Running fmt and clippy (the tests run in the pull request's CI)"
  (cd app && cargo fmt --all --check && cargo clippy --all-targets --locked --quiet -- -D warnings)
fi

if [[ -n "$dry_run" ]]; then
  git --no-pager diff --stat -- "${files[@]}"
  echo "$changes"
  step "$version can be released from $branch (dry run: nothing was changed or pushed)"
  exit 0
fi

if [[ "$branch" == main ]]; then
  git switch -q -c "$version"
  branch=$version
fi
if ! git diff --quiet -- "${files[@]}"; then
  step "Committing"
  git commit -q -m "Release $version" -- "${files[@]}"
fi
trap - EXIT

step "Pushing $branch"
git push -q -u origin "$branch"

body="**Merging this PR publishes $version** (\`tag-release.yml\`, then \`release.yml\`).

$changes"
url="$(gh pr list --head "$branch" --base main --state open --json url --jq '.[0].url // ""')"
if [[ -z "$url" ]]; then
  step "Opening a pull request"
  url="$(gh pr create --base main --head "$branch" --title "Release $version" --body "$body" | tail -n 1)"
else
  step "Updating the pull request's description"
  gh pr edit "$url" --body "$body" >/dev/null
fi
if [[ "$(gh pr view "$url" --json isDraft --jq .isDraft)" == true ]]; then
  gh pr ready "$url" >/dev/null
fi

if [[ "$(gh api "repos/{owner}/{repo}" --jq .allow_auto_merge 2>/dev/null)" == true ]] &&
  gh pr merge "$url" --auto --merge 2>/dev/null; then
  cat <<DONE

$url
merges by itself once the required checks pass. Then GitHub tags $tag, builds the downloads,
publishes the release and updates the Homebrew cask. Nothing else needs to be run. If a check
fails, nothing is released: push a fix to $branch and run this again.
DONE
  exit 0
fi

step "Waiting for the pull request's checks (auto-merge is off in this repository)"
sleep 20
gh pr checks "$url" --watch --fail-fast --interval 30 >/dev/null ||
  die "a check failed on $url: nothing was released. Push a fix to $branch and run this again"
step "Merging"
gh pr merge "$url" --merge
cat <<DONE

$url is merged. GitHub now tags $tag, builds the downloads, publishes the release and updates
the Homebrew cask (Actions: "Tag release", then "Release"). Nothing else needs to be run.
DONE
