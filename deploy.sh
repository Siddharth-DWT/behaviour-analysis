#!/usr/bin/env bash
# ============================================================================
# Bring this server up to date: code, images, database, containers.
#
#   bash deploy.sh           latest code of the branch that is checked out
#   bash deploy.sh --yes     don't ask, even if recordings are being analysed
#
# Stops at the first problem and says what to do. The database is backed up
# before it is changed, and the running version keeps serving until the new one
# is built and the database is ready. Only this project's containers are touched.
#
# Settings (optional): BACKUP_DIR (default ~/nexus-backups), KEEP_BACKUPS (7).
# ============================================================================
set -Eeuo pipefail

PG=behaviour-analysis-postgres
BACKEND=behaviour-analysis-backend
MCP=behaviour-analysis-mcp
BACKUP_DIR="${BACKUP_DIR:-$HOME/nexus-backups}"
KEEP_BACKUPS="${KEEP_BACKUPS:-7}"
MIN_FREE_GB=12          # the backend image alone is about 8 GB
ASSUME_YES=false
STEP="starting"; OLD_COMMIT=""; BACKUP=""

step() { STEP="$1"; printf '\n\033[1m== %s\033[0m\n' "$1"; }
die()  { printf '\n\033[31mSTOPPED while: %s\n%s\033[0m\n' "$STEP" "$1" >&2; help_after_failure; trap - ERR; exit 1; }

help_after_failure() {
  [ -n "$OLD_COMMIT" ] && echo "Version before this run: $OLD_COMMIT" >&2
  [ -n "$BACKUP" ] && echo "Database backup:         $BACKUP" >&2
  return 0
}
trap 'die "A command failed (line $LINENO). See the message above."' ERR

setting() {   # value of NAME in .env, without quotes or a trailing comment
  { grep -E "^$1=" .env || true; } | tail -1 | cut -d= -f2- | sed -E 's/[[:space:]]+#.*$//; s/[[:space:]]+$//; s/^"(.*)"$/\1/; s/^'"'"'(.*)'"'"'$/\1/'
}
sql() { docker exec "$PG" psql -U nexus -d nexus -tAc "$1"; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = "true" ]; }

check_mcp_settings() {
  local name value missing=()
  for name in MCP_SERVICE_TOKEN MCP_OAUTH_ISSUER MCP_OAUTH_AUDIENCE MCP_EMAIL_CLAIM; do
    [ -n "$(setting "$name")" ] || missing+=("$name")
  done
  [ ${#missing[@]} -eq 0 ] || die "The Claude connection is switched on, but .env is missing: ${missing[*]}
Add them (mcp_server/HOSTING.md, step 2), or remove COMPOSE_PROFILES=mcp to deploy without it."
  value="$(setting MCP_SERVICE_TOKEN)"
  { [[ "$value" == nxm_* ]] && [ ${#value} -ge 40 ]; } || die "MCP_SERVICE_TOKEN must start with nxm_ and be at least 40 characters long."
}

preflight() {
  step "Checking this server"
  for tool in git docker curl flock; do command -v "$tool" >/dev/null || die "$tool is not installed."; done
  docker info >/dev/null 2>&1 || die "Docker isn't running, or this user may not use it."
  docker compose version >/dev/null 2>&1 || die "The docker compose plugin is missing."
  [ -f .env ] || die "There is no .env file in $PWD. Copy .env.example to .env and fill it in."
  local free; free=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
  [ "$free" -ge "$MIN_FREE_GB" ] || die "Only ${free} GB free; building needs about ${MIN_FREE_GB} GB."
  echo "OK, ${free} GB free"
}

update_code() {
  step "Getting the latest code"
  local branch; branch=$(git symbolic-ref --short -q HEAD) || die "No branch is checked out. Run: git checkout dev"
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    git status --short --untracked-files=no
    die "These files were edited on the server. Commit them, or undo them with: git checkout -- <file>"
  fi
  git fetch --quiet origin "$branch"
  git merge --ff-only --quiet "origin/$branch" || die "The server's copy of '$branch' has commits GitHub doesn't. Sort that out first."
  echo "$branch: $(git log -1 --format='%h %s')"
}

confirm_no_running_analysis() {
  step "Checking for recordings being analysed"
  running "$PG" || { echo "First install: nothing is running yet"; return; }
  local busy; busy=$(sql "SELECT count(*) FROM sessions WHERE status = 'processing' AND created_at > now() - interval '3 hours'" 2>/dev/null || echo 0)
  [ "$busy" -gt 0 ] || { echo "None"; return; }
  echo "$busy recording(s) are being analysed. Deploying now interrupts them, and they would have to be uploaded again."
  $ASSUME_YES && { echo "Continuing because of --yes"; return; }
  [ -t 0 ] || die "Try again when they have finished, or use --yes."
  local answer; read -r -p "Continue anyway? [y/N] " answer
  [[ "$answer" =~ ^[Yy] ]] || die "Cancelled. Nothing was changed on the running version."
}

start_infrastructure() {
  step "Starting the database, cache and graph"
  docker compose up -d --wait postgres redis neo4j
}

backup_database() {
  step "Backing up the database"
  [ -n "$(sql "SELECT to_regclass('public.sessions')")" ] || { echo "Empty database, nothing to back up"; return; }
  mkdir -p "$BACKUP_DIR"; chmod 700 "$BACKUP_DIR"
  local file; file="$BACKUP_DIR/nexus-$(date +%Y%m%d-%H%M%S).dump"
  (umask 077; docker exec "$PG" pg_dump -U nexus -d nexus -Fc > "$file.partial")
  # A backup nobody can read back is no backup.
  docker exec -i "$PG" pg_restore --list < "$file.partial" > /dev/null || die "The backup can't be read back: $file.partial"
  mv "$file.partial" "$file"; BACKUP="$file"
  echo "$BACKUP ($(du -h "$BACKUP" | cut -f1))"
  { ls -1t "$BACKUP_DIR"/nexus-*.dump | tail -n "+$((KEEP_BACKUPS + 1))"; } | while read -r old; do rm -f -- "$old"; echo "Removed old backup $(basename "$old")"; done
}

wait_for() {   # wait_for "name" container seconds command...
  local name="$1" container="$2" limit="$3"; shift 3
  local waited=0
  until "$@" >/dev/null 2>&1; do
    sleep 3; waited=$((waited + 3))
    if [ "$waited" -ge "$limit" ]; then
      docker logs --tail 40 "$container" 2>&1 || true
      die "$name didn't come up within ${limit}s. Its last log lines are above."
    fi
  done
  echo "$name is up"
}
mcp_healthy() { [ "$(docker inspect -f '{{.State.Health.Status}}' "$MCP")" = healthy ]; }

main() {
  cd "$(dirname "${BASH_SOURCE[0]}")"
  local arg; for arg in "$@"; do
    case "$arg" in
      --yes|-y) ASSUME_YES=true ;;
      --updated-from=*) OLD_COMMIT="${arg#*=}" ;;       # internal, see below
      *) die "Unknown option $arg. Use: bash deploy.sh [--yes]" ;;
    esac
  done

  # One deploy at a time; the lock passes on when the script restarts itself.
  if [ -z "${NEXUS_DEPLOY_LOCKED:-}" ]; then
    exec 9>"${TMPDIR:-/tmp}/nexus-deploy.lock"
    flock -n 9 || die "Another deploy is already running."
    export NEXUS_DEPLOY_LOCKED=1
  fi

  if [ -z "$OLD_COMMIT" ]; then
    preflight
    local before; before=$(git rev-parse --short HEAD)
    update_code
    # The update may have changed this script: carry on with the new version.
    local again=(--updated-from="$before"); $ASSUME_YES && again+=(--yes)
    exec bash deploy.sh "${again[@]}"
  fi

  step "Checking the settings"
  docker compose config --quiet
  local services; services=$(docker compose config --services)
  local with_mcp=false; grep -qx mcp <<<"$services" && with_mcp=true
  $with_mcp && check_mcp_settings
  echo "OK ($(tr '\n' ' ' <<<"$services"))"

  local old_images; old_images=$(docker compose images -q 2>/dev/null | sort -u || true)
  step "Building (the current version keeps running)"
  docker compose build

  confirm_no_running_analysis
  start_infrastructure
  backup_database

  step "Updating the database"
  POSTGRES_CONTAINER="$PG" bash backend/scripts/run_migrations.sh

  step "Starting the new version"
  docker compose up -d
  wait_for "Backend" "$BACKEND" 180 curl -fsS -m 5 http://localhost:8000/health
  wait_for "Dashboard" behaviour-analysis-dashboard 60 curl -fsS -m 5 http://localhost:3006
  if $with_mcp; then wait_for "Claude connection" "$MCP" 90 mcp_healthy; fi

  step "Cleaning up"
  # Only images this project used before that the new build replaced (no name
  # left). Docker itself refuses to remove one that is still in use.
  local image; for image in $old_images; do
    [ "$(docker image inspect -f '{{len .RepoTags}}' "$image" 2>/dev/null)" = 0 ] || continue
    docker image rm "$image" >/dev/null 2>&1 || true
  done
  echo "Done"

  printf '\n\033[32mDeployed %s (was %s)\033[0m\n' "$(git log -1 --format='%h %s')" "$OLD_COMMIT"
  echo "Database version: $(sql "SELECT max(version) FROM schema_version")"
  [ -z "$BACKUP" ] || echo "Backup: $BACKUP"
  $with_mcp && echo "Claude connection: $(setting MCP_OAUTH_AUDIENCE)" || echo "Claude connection: off (COMPOSE_PROFILES=mcp in .env turns it on)"
}

main "$@"; exit
