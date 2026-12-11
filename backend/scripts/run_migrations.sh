#!/usr/bin/env bash
# ============================================================================
# Apply the database updates this database doesn't have yet, and only those.
#
# The database itself keeps the list (schema_version, one row per update), so
# running this again changes nothing. Each update and its row are saved together
# or not at all. If the list can't be read, nothing is run.
#
#   bash backend/scripts/run_migrations.sh            apply what is missing
#   bash backend/scripts/run_migrations.sh --status   only show the list
#
# New updates: infrastructure/postgres/init/NN-name.sql with the next number.
# Never edit or renumber one that has been released; add another instead.
# ============================================================================
set -euo pipefail

CONTAINER="${POSTGRES_CONTAINER:-behaviour-analysis-postgres}"
DB_USER="${POSTGRES_USER:-nexus}"
DB_NAME="${POSTGRES_DB:-nexus}"
INIT_DIR="/docker-entrypoint-initdb.d"

fail() { echo "ERROR: $1" >&2; exit 1; }
db()   { docker exec "$CONTAINER" psql -X -q -v ON_ERROR_STOP=1 -U "$DB_USER" -d "$DB_NAME" "$@"; }

STATUS_ONLY=false
case "${1:-}" in
  "") ;; --status) STATUS_ONLY=true ;; *) fail "Unknown option $1" ;;
esac

# Over TCP on purpose: while Postgres sets up a new database it answers only on
# its local socket, and it is running these same files itself.
ready=false
for _ in $(seq 1 60); do
  if docker exec "$CONTAINER" pg_isready -q -h 127.0.0.1 -U "$DB_USER" -d "$DB_NAME" 2>/dev/null; then ready=true; break; fi
  sleep 1
done
$ready || fail "The database isn't answering."

# Which updates are in? "Can't tell" must never be taken for "none": that would
# run everything again on a database full of data.
has_list=$(db -tAc "SELECT to_regclass('public.schema_version') IS NOT NULL") || fail "Can't read the database."
if [ "$has_list" = t ]; then
  applied=$(db -tAc "SELECT version FROM schema_version ORDER BY version") || fail "Can't read the list of applied updates."
  [ -n "$applied" ] || fail "The list of applied updates is empty, so it isn't clear what this database has. Nothing was run."
else
  tables=$(db -tAc "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public'") || fail "Can't read the database."
  [ "$tables" = 0 ] || fail "This database has tables but no list of applied updates. Nothing was run."
  applied=""
fi

files=$(docker exec "$CONTAINER" sh -c "cd $INIT_DIR && ls [0-9]*.sql") || fail "Can't find the update files in the container."

# Two files with one number: the second would look applied and never run.
twice=$(sed -E 's/^0*([0-9]+).*/\1/' <<<"$files" | sort | uniq -d)
[ -z "$twice" ] || fail "More than one update file has number: $(tr '\n' ' ' <<<"$twice")"

done_count=0; new_count=0
for file in $(sort -n <<<"$files"); do
  number=$(sed -E 's/^0*([0-9]+).*/\1/' <<<"$file")
  if grep -qx "$number" <<<"$applied"; then
    done_count=$((done_count + 1))
    if $STATUS_ONLY; then echo "  applied  $file"; fi
    continue
  fi
  new_count=$((new_count + 1))
  if $STATUS_ONLY; then echo "  MISSING  $file"; continue; fi

  echo "  Applying $file"
  # One transaction: the update and its entry in the list.
  db --single-transaction -f "$INIT_DIR/$file" \
     -c "INSERT INTO schema_version (version, description) VALUES ($number, '${file%.sql}') ON CONFLICT (version) DO NOTHING" \
    || fail "$file failed and was undone completely. Updates after it were not run."
done

if $STATUS_ONLY; then
  echo "$done_count applied, $new_count missing"
elif [ "$new_count" = 0 ]; then
  echo "Nothing to do: all $done_count updates are already in this database"
else
  echo "Applied $new_count new update(s); $done_count were already there"
fi
