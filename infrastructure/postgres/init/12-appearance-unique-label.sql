-- 12-appearance-unique-label.sql
-- One registry identity per (session, speaker label).
--
-- The original unique key (registry_id, session_id, speaker_label) allowed a
-- re-analysed session to keep two rows for one label (old + new identity), and
-- every join on (session_id, speaker_label) — /video-signals, /video-speakers —
-- then returned each signal twice / picked an arbitrary identity.
--
-- Step 1 removes duplicates, keeping per label: a manual identification first,
-- then the highest match_confidence, then the newest row.
-- Step 2 enforces the invariant. The original constraint is kept so existing
-- ON CONFLICT (registry_id, session_id, speaker_label) clauses still match.

DELETE FROM speaker_appearances sa
USING (
    SELECT id,
           ROW_NUMBER() OVER (
               PARTITION BY session_id, speaker_label
               ORDER BY (match_method = 'manual') DESC,
                        match_confidence DESC NULLS LAST,
                        created_at DESC NULLS LAST,
                        id
           ) AS rn
    FROM speaker_appearances
) ranked
WHERE sa.id = ranked.id
  AND ranked.rn > 1;

CREATE UNIQUE INDEX IF NOT EXISTS uq_sa_session_label
    ON speaker_appearances(session_id, speaker_label);

INSERT INTO schema_version (version, description) VALUES
    (12, 'speaker_appearances: unique (session_id, speaker_label)')
ON CONFLICT (version) DO NOTHING;
