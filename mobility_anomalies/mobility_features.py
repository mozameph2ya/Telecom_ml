"""Build point-in-time transition features from two fixed history snapshots."""

from pathlib import Path


RULE_DISTANCE_KM = 5
RULE_SECONDS = 600

TRAIN_COUNTS_SQL = """
CREATE OR REPLACE TEMP TABLE global_edges AS
SELECT origin, destination, count(*) AS n, min(distance_km) AS distance_km
FROM {reference} GROUP BY origin, destination;

CREATE OR REPLACE TEMP TABLE global_origins AS
SELECT origin, sum(n) AS n FROM global_edges GROUP BY origin;

CREATE OR REPLACE TEMP TABLE destinations AS
SELECT destination AS site, sum(n) AS n FROM global_edges GROUP BY destination;

CREATE OR REPLACE TEMP TABLE prior_size AS
SELECT sum(n) + count(*) + 1 AS denominator FROM destinations;

CREATE OR REPLACE TEMP TABLE personal_edges AS
SELECT user_id, origin, destination, count(*) AS n FROM {reference} GROUP BY user_id, origin, destination;

CREATE OR REPLACE TEMP TABLE personal_origins AS
SELECT user_id, origin, sum(n) AS n FROM personal_edges GROUP BY user_id, origin;
"""

FEATURES_SQL = """
SELECT samples.*,
    coalesce(global_edges.n, 0) AS global_edge_count,
    coalesce(global_origins.n, 0) AS global_origin_count,
    coalesce(personal_edges.n, 0) AS personal_edge_count,
    coalesce(personal_origins.n, 0) AS personal_origin_count,
    destinations.n IS NULL AS unseen_destination,
    (coalesce(destinations.n, 0) + 1.0) / (
        prior_size.denominator - coalesce(origin_as_destination.n + 1, 0)
    ) AS destination_prior
FROM {samples} AS samples
CROSS JOIN prior_size
LEFT JOIN global_edges USING (origin, destination)
LEFT JOIN global_origins USING (origin)
LEFT JOIN destinations ON destinations.site = samples.destination
LEFT JOIN destinations AS origin_as_destination ON origin_as_destination.site = samples.origin
LEFT JOIN personal_edges USING (user_id, origin, destination)
LEFT JOIN personal_origins USING (user_id, origin)
"""

GLOBAL_PROBABILITY = "(global_edge_count + beta * destination_prior) / (global_origin_count + beta)"
PERSONAL_PROBABILITY = "(personal_edge_count + alpha * p_global) / (personal_origin_count + alpha)"

SCORE_SQL = f"""
WITH parameters AS (SELECT ?::DOUBLE AS beta, ?::DOUBLE AS alpha),
pooled AS (
    SELECT features.*, alpha, {GLOBAL_PROBABILITY} AS p_global
    FROM {{features}} AS features CROSS JOIN parameters
), personal AS (
    SELECT *, {PERSONAL_PROBABILITY} AS p_personal FROM pooled
)
SELECT * EXCLUDE (alpha),
    -ln(p_global) AS global_score,
    -ln(p_personal) AS personal_score,
    ln(p_global / p_personal) AS relative_score,
    least(distance_km / {RULE_DISTANCE_KM}, {RULE_SECONDS} / elapsed_seconds) AS rule_score
FROM personal
"""


GEOMETRY = ("log_distance", "log_elapsed", "log_gap", "log_speed", "log_gap_speed", "rule_score", "gap_share")
SEQUENCE = ("log_previous_duration", "rapid_return", "return_5m", "return_15m", "bounce_15m",
            "log_return_time", "switches_2m", "switches_15m", "switches_60m", "log_previous_move_age")
HISTORY = ("global_score", "personal_score", "relative_score", "log_origin_history", "log_profile_history",
           "distance_deviation", "elapsed_deviation", "log_destination_visits", "log_area_visits", "log_personal_edge")
CALENDAR = ("hour_sin", "hour_cos", "weekend", "personal_hour_surprise")
FEATURE_SETS = {
    "G": GEOMETRY,
    "S": SEQUENCE,
    "H": HISTORY,
    "G+S": GEOMETRY + SEQUENCE,
    "G+H": GEOMETRY + HISTORY,
    "G+H+C": GEOMETRY + HISTORY + CALENDAR,
    "G+S+H": GEOMETRY + SEQUENCE + HISTORY,
    "G+S+H+C": GEOMETRY + SEQUENCE + HISTORY + CALENDAR,
}

MOVE_COLUMNS = """
    user_id, from_row, to_row, from_start, to_start, from_end, distance_km, elapsed_seconds,
    seconds_after_previous_end,
    struct_pack(latitude := from_latitude, longitude := from_longitude) AS origin,
    struct_pack(latitude := to_latitude, longitude := to_longitude) AS destination,
    struct_pack(lat_bin := floor(to_latitude * 50)::INTEGER, lon_bin := floor(to_longitude * 50)::INTEGER) AS region,
    floor(extract(hour from to_start) / 3)::INTEGER AS hour_bin
"""

SEQUENCE_SQL = """
SELECT to_row,
    lag(to_start) OVER ordered AS previous_change,
    lag(from_start) OVER ordered AS previous_origin_time,
    lag(origin) OVER ordered AS previous_origin,
    lag(destination) OVER ordered AS previous_destination,
    lag(distance_km) OVER ordered AS previous_distance,
    lag(origin, 2) OVER ordered AS second_origin,
    lag(destination, 2) OVER ordered AS second_destination,
    lag(from_start, 2) OVER ordered AS second_origin_time,
    count(*) OVER (PARTITION BY user_id ORDER BY to_start RANGE BETWEEN INTERVAL 2 MINUTE PRECEDING AND CURRENT ROW) AS switches_2m,
    count(*) OVER (PARTITION BY user_id ORDER BY to_start RANGE BETWEEN INTERVAL 15 MINUTE PRECEDING AND CURRENT ROW) AS switches_15m,
    count(*) OVER (PARTITION BY user_id ORDER BY to_start RANGE BETWEEN INTERVAL 60 MINUTE PRECEDING AND CURRENT ROW) AS switches_60m
FROM moves
WINDOW ordered AS (PARTITION BY user_id ORDER BY to_start, to_row)
"""

PROFILE_SQL = """
SELECT {user}, count(*) AS profile_count,
    median(ln(1 + distance_km)) AS distance_median,
    quantile_cont(ln(1 + distance_km), .9) AS distance_high,
    median(ln(1 + elapsed_seconds)) AS elapsed_median,
    quantile_cont(ln(1 + elapsed_seconds), .9) AS elapsed_high
FROM history
WHERE distance_km <= 100 AND elapsed_seconds < 86400
{group}
"""

FINAL_SQL = """
WITH joined AS (
    SELECT scored.*, recent.* EXCLUDE(to_row),
           CASE WHEN scored.destination = recent.previous_origin AND scored.origin = recent.previous_destination
                     AND greatest(scored.distance_km, recent.previous_distance) <= 4
                THEN epoch(scored.to_start - recent.previous_origin_time) ELSE NULL END AS return_span
    FROM scored JOIN recent USING (to_row)
)
SELECT scored.user_id, scored.to_row, scored.to_start, scored.distance_km, scored.elapsed_seconds,
    scored.seconds_after_previous_end AS gap_seconds,
    CASE WHEN scored.to_start < DATE '2014-10-01' THEN 'fit'
         WHEN scored.to_start < DATE '2014-11-01' THEN 'october' ELSE 'november' END AS period,
    ln(1 + scored.distance_km) AS log_distance,
    ln(1 + scored.elapsed_seconds) AS log_elapsed,
    ln(1 + greatest(0, scored.seconds_after_previous_end)) AS log_gap,
    ln(1 + 3600 * scored.distance_km / greatest(scored.elapsed_seconds, 3)) AS log_speed,
    ln(1 + 3600 * scored.distance_km / greatest(scored.seconds_after_previous_end, 3)) AS log_gap_speed,
    scored.seconds_after_previous_end / greatest(scored.elapsed_seconds, 1) AS gap_share,
    ln(1 + greatest(0, epoch(scored.from_end - scored.from_start))) AS log_previous_duration,
    coalesce(scored.destination = before.origin AND scored.origin = before.destination
      AND greatest(scored.distance_km, before.distance_km) <= 2.5
      AND epoch(scored.to_start - before.from_start) BETWEEN 0 AND 120, false)::INTEGER AS rapid_return,
    coalesce(scored.return_span BETWEEN 0 AND 300, false)::INTEGER AS return_5m,
    coalesce(scored.return_span BETWEEN 0 AND 900, false)::INTEGER AS return_15m,
    coalesce(scored.second_origin = scored.origin AND scored.second_destination = scored.destination
      AND scored.previous_origin = scored.destination AND scored.previous_destination = scored.origin
      AND scored.distance_km <= 4 AND epoch(scored.to_start - scored.second_origin_time) BETWEEN 0 AND 900,
      false)::INTEGER AS bounce_15m,
    ln(1 + least(coalesce(scored.return_span, 86400), 86400)) AS log_return_time,
    scored.switches_2m, scored.switches_15m, scored.switches_60m,
    ln(1 + least(coalesce(epoch(scored.to_start - scored.previous_change), 86400), 86400)) AS log_previous_move_age,
    scored.global_score, scored.personal_score, scored.relative_score, scored.rule_score,
    ln(1 + scored.personal_origin_count) AS log_origin_history,
    ln(1 + coalesce(profile.profile_count, 0)) AS log_profile_history,
    greatest(log_distance - coalesce(profile.distance_median, fallback.distance_median), 0)
      / greatest(coalesce(profile.distance_high - profile.distance_median,
                          fallback.distance_high - fallback.distance_median), 0.25) AS distance_deviation,
    abs(log_elapsed - coalesce(profile.elapsed_median, fallback.elapsed_median))
      / greatest(coalesce(profile.elapsed_high - profile.elapsed_median,
                         fallback.elapsed_high - fallback.elapsed_median), 0.25) AS elapsed_deviation,
    ln(1 + coalesce(visited.n, 0)) AS log_destination_visits,
    ln(1 + coalesce(area.n, 0)) AS log_area_visits,
    ln(1 + scored.personal_edge_count) AS log_personal_edge,
    sin(2 * pi() * extract(hour from scored.to_start) / 24) AS hour_sin,
    cos(2 * pi() * extract(hour from scored.to_start) / 24) AS hour_cos,
    (extract(isodow from scored.to_start) >= 6)::INTEGER AS weekend,
    -ln((coalesce(active_hour.n, 0) + 1.0) / (coalesce(active_total.n, 0) + 8.0)) AS personal_hour_surprise
FROM joined AS scored
LEFT JOIN profile ON scored.user_id = profile.user_id
LEFT JOIN moves AS before ON scored.from_row = before.to_row
LEFT JOIN visited ON scored.user_id = visited.user_id AND scored.destination = visited.destination
LEFT JOIN area ON scored.user_id = area.user_id AND scored.region = area.region
LEFT JOIN active_hour ON scored.user_id = active_hour.user_id AND scored.hour_bin = active_hour.hour_bin
LEFT JOIN active_total ON scored.user_id = active_total.user_id
CROSS JOIN fallback
"""


def build_features(connection, transitions, output):
    """Write September fit features and October/November scored features to Parquet."""
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE moves AS SELECT {MOVE_COLUMNS}
        FROM read_parquet(?) WHERE usable_for_initial_baseline AND to_start >= DATE '2014-06-01'
            AND to_start < DATE '2014-12-01'
    """, [str(transitions)])
    connection.execute("CREATE OR REPLACE TEMP TABLE recent AS " + SEQUENCE_SQL)
    connection.execute("DROP TABLE IF EXISTS all_features")
    for start, end in (("2014-09-01", "2014-10-01"), ("2014-10-01", "2014-12-01")):
        connection.execute("CREATE OR REPLACE TEMP TABLE history AS SELECT * FROM moves WHERE to_start < ?::DATE", [start])
        connection.execute("""
            CREATE OR REPLACE TEMP TABLE samples AS SELECT * FROM moves WHERE to_start >= ?::DATE AND to_start < ?::DATE
        """, [start, end])
        connection.execute(TRAIN_COUNTS_SQL.format(reference="history"))
        connection.execute("""
            CREATE OR REPLACE TEMP TABLE visited AS SELECT user_id, destination, count(*) AS n FROM history GROUP BY ALL;
            CREATE OR REPLACE TEMP TABLE area AS SELECT user_id, region, count(*) AS n FROM history GROUP BY ALL;
            CREATE OR REPLACE TEMP TABLE active_hour AS SELECT user_id, hour_bin, count(*) AS n FROM history GROUP BY ALL;
            CREATE OR REPLACE TEMP TABLE active_total AS SELECT user_id, count(*) AS n FROM history GROUP BY ALL;
        """)
        connection.execute("CREATE OR REPLACE TEMP TABLE profile AS " + PROFILE_SQL.format(user="user_id", group="GROUP BY user_id"))
        connection.execute("CREATE OR REPLACE TEMP TABLE fallback AS " + PROFILE_SQL.format(user="'network' AS scope", group=""))
        connection.execute("CREATE OR REPLACE TEMP TABLE inputs AS " + FEATURES_SQL.format(samples="samples"))
        connection.execute("CREATE OR REPLACE TEMP TABLE scored AS " + SCORE_SQL.format(features="inputs"), [100, 10])
        if start == "2014-09-01":
            connection.execute("CREATE TEMP TABLE all_features AS " + FINAL_SQL)
        else:
            connection.execute("INSERT INTO all_features " + FINAL_SQL)
    count, distinct = connection.execute("SELECT count(*), count(DISTINCT to_row) FROM all_features").fetchone()
    if not count or count != distinct:
        raise ValueError("Feature generation returned empty or duplicate transition IDs")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    connection.sql("SELECT * FROM all_features ORDER BY period, to_row").write_parquet(str(output), compression="zstd")
