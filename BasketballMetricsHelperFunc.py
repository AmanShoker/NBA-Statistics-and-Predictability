def teamsOrtgDrtg(team_name, season, stats_df=None, _include_components=False):
    """Return player GP, ORtg, DRtg, and NetRtg for one team's regular season."""
    import pandas as pd

    if not isinstance(team_name, str) or not team_name.strip():
        raise ValueError("team_name must be a non-empty team name.")
    if not isinstance(season, str):
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")

    season_parts = season.strip().split("-")
    if len(season_parts) != 2:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")
    try:
        start_year, end_year = (int(part) for part in season_parts)
    except ValueError as exc:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.") from exc
    if end_year != start_year + 1:
        raise ValueError("season must contain consecutive years, such as '2026-2027'.")
    if stats_df is None:
        stats_df = globals().get("player_stats_df")
    if stats_df is None:
        import kagglehub
        from kagglehub import KaggleDatasetAdapter

        stats_df = kagglehub.dataset_load(
            KaggleDatasetAdapter.PANDAS,
            "eoinamoore/historical-nba-data-and-player-box-scores",
            "PlayerStatistics.csv",
        )

    cols = [
        "numMinutes", "points", "assists", "blocks", "steals",
        "fieldGoalsAttempted", "fieldGoalsMade", "threePointersMade",
        "freeThrowsAttempted", "freeThrowsMade", "reboundsDefensive",
        "reboundsOffensive", "reboundsTotal", "foulsPersonal", "turnovers",
    ]
    required_cols = {
        "gameDate", "gameType", "gameId", "personId", "firstName", "lastName",
        "playerteamName", "opponentteamName", *cols,
    }
    missing_cols = required_cols.difference(stats_df.columns)
    if missing_cols:
        raise ValueError(f"Player statistics are missing columns: {sorted(missing_cols)}")

    season_dates = pd.to_datetime(stats_df["gameDate"], errors="coerce")
    team_key = team_name.strip().casefold()
    season_rows = stats_df.loc[
        (stats_df["gameType"] == "Regular Season")
        & (season_dates >= f"{start_year}-10-01")
        & (season_dates < f"{end_year}-07-01")
        & (
            stats_df["playerteamName"].astype("string").str.casefold().eq(team_key)
            | stats_df["opponentteamName"].astype("string").str.casefold().eq(team_key)
        )
    ].copy()

    for col in cols:
        season_rows[col] = pd.to_numeric(season_rows[col], errors="coerce")

    team_rows = season_rows.loc[
        season_rows["playerteamName"].astype("string").str.casefold().eq(team_key)
    ]
    opp_rows = season_rows.loc[
        season_rows["opponentteamName"].astype("string").str.casefold().eq(team_key)
    ]
    if team_rows.empty or opp_rows.empty:
        raise ValueError(f"No {team_name} regular-season data found for {season}.")

    T = team_rows[cols].sum()
    O = opp_rows[cols].sum()
    played_rows = team_rows.loc[team_rows["numMinutes"].gt(0)]
    players = (
        played_rows.groupby(
            ["personId", "firstName", "lastName"], as_index=False
        )
        .agg({**{col: "sum" for col in cols}, "gameId": "nunique"})
        .rename(columns={"gameId": "GP"})
    )

    def div(n, d):
        return n / d if pd.notna(d) and d != 0 else 0.0

    team_orb_pct = div(
        T["reboundsOffensive"],
        T["reboundsOffensive"] + O["reboundsTotal"] - O["reboundsOffensive"],
    )
    team_scoring_poss = (
        T["fieldGoalsMade"]
        + (1 - (1 - div(T["freeThrowsMade"], T["freeThrowsAttempted"])) ** 2)
        * 0.4 * T["freeThrowsAttempted"]
    )
    team_play_pct = div(
        team_scoring_poss,
        T["fieldGoalsAttempted"] + 0.4 * T["freeThrowsAttempted"] + T["turnovers"],
    )
    team_orb_weight = div(
        (1 - team_orb_pct) * team_play_pct,
        (1 - team_orb_pct) * team_play_pct
        + team_orb_pct * (1 - team_play_pct),
    )

    # Estimate possessions from team scoring, missed-shot, and turnover terms.
    team_possessions = (
        team_scoring_poss
        + (T["fieldGoalsAttempted"] - T["fieldGoalsMade"]) * (1 - 1.07 * team_orb_pct)
        + (1 - div(T["freeThrowsMade"], T["freeThrowsAttempted"])) ** 2
        * 0.4 * T["freeThrowsAttempted"]
        + T["turnovers"]
    )
    team_def_rating = div(100 * O["points"], team_possessions)
    opp_scoring_poss = (
        O["fieldGoalsMade"]
        + (1 - (1 - div(O["freeThrowsMade"], O["freeThrowsAttempted"])) ** 2)
        * 0.4 * O["freeThrowsAttempted"]
    )
    d_pts_per_sc_poss = div(O["points"], opp_scoring_poss)
    dor_pct = div(
        O["reboundsOffensive"],
        O["reboundsOffensive"] + T["reboundsDefensive"],
    )
    dfg_pct = div(O["fieldGoalsMade"], O["fieldGoalsAttempted"])
    fmwt = div(
        dfg_pct * (1 - dor_pct),
        dfg_pct * (1 - dor_pct) + (1 - dfg_pct) * dor_pct,
    )

    team_mp = T["numMinutes"]
    opp_mp = O["numMinutes"]
    ratings = []

    for p in players.to_dict("records"):
        MP = p["numMinutes"]
        PTS, FTM = p["points"], p["freeThrowsMade"]
        FGM, FGA = p["fieldGoalsMade"], p["fieldGoalsAttempted"]
        AST, ORB, TOV = p["assists"], p["reboundsOffensive"], p["turnovers"]
        TPM, FTA = p["threePointersMade"], p["freeThrowsAttempted"]

        qast = (
            div(MP, team_mp / 5) * 1.14 * div(T["assists"] - AST, T["fieldGoalsMade"])
            + div(
                div(T["assists"], team_mp) * MP * 5 - AST,
                div(T["fieldGoalsMade"], team_mp) * MP * 5 - FGM,
            ) * (1 - div(MP, team_mp / 5))
        )
        fg_factor = 1 - 0.5 * div(PTS - FTM, 2 * FGA) * qast
        ast_part = (
            0.5
            * div(
                (T["points"] - T["freeThrowsMade"]) - (PTS - FTM),
                2 * (T["fieldGoalsAttempted"] - FGA),
            )
            * AST
        )
        ft_part = (
            1 - (1 - div(FTM, FTA)) ** 2
        ) * 0.4 * FTA
        orb_factor = (
            div(T["reboundsOffensive"], team_scoring_poss)
            * team_orb_weight * team_play_pct
        )
        sc_poss = (
            FGM * fg_factor + ast_part + ft_part
        ) * (1 - orb_factor) + ORB * team_orb_weight * team_play_pct
        total_poss = (
            sc_poss
            + (FGA - FGM) * (1 - 1.07 * team_orb_pct)
            + (1 - div(FTM, FTA)) ** 2 * 0.4 * FTA
            + TOV
        )

        pprod_fg = 2 * (FGM + 0.5 * TPM) * fg_factor
        pprod_ast = (
            2
            * div(
                T["fieldGoalsMade"] - FGM
                + 0.5 * (T["threePointersMade"] - TPM),
                T["fieldGoalsMade"] - FGM,
            )
            * ast_part
        )
        pprod_orb = (
            ORB * team_orb_weight * team_play_pct
            * div(T["points"], team_scoring_poss)
        )
        points_produced = (
            (pprod_fg + pprod_ast + FTM) * (1 - orb_factor) + pprod_orb
        )
        ortg = 100 * div(points_produced, total_poss)

        stops1 = (
            p["steals"]
            + p["blocks"] * fmwt * (1 - 1.07 * dor_pct)
            + p["reboundsDefensive"] * (1 - fmwt)
        )
        stops2 = (
            (
                div(O["fieldGoalsAttempted"] - O["fieldGoalsMade"] - T["blocks"], team_mp)
                * fmwt * (1 - 1.07 * dor_pct)
                + div(O["turnovers"] - T["steals"], team_mp)
            ) * MP
            + div(p["foulsPersonal"], T["foulsPersonal"])
            * 0.4 * O["freeThrowsAttempted"]
            * (1 - div(O["freeThrowsMade"], O["freeThrowsAttempted"])) ** 2
        )
        stop_pct = div((stops1 + stops2) * opp_mp, team_possessions * MP)
        drtg = team_def_rating + 0.2 * (
            100 * d_pts_per_sc_poss * (1 - stop_pct) - team_def_rating
        )

        ratings.append({
            "personId": p["personId"],
            "player": f'{p["firstName"]} {p["lastName"]}',
            "GP": int(p["GP"]),
            "MP": MP,
            "ORtg": ortg,
            "DRtg": drtg,
            "NetRtg": ortg - drtg,
            "PointsProduced": points_produced,
            "OffPoss": total_poss,
        })

    ratings_df = pd.DataFrame(ratings).sort_values(
        "MP", ascending=False
    ).reset_index(drop=True)
    ratings_df[["MP", "ORtg", "DRtg", "NetRtg"]] = ratings_df[
        ["MP", "ORtg", "DRtg", "NetRtg"]
    ].round(2)
    if _include_components:
        return ratings_df[
            [
                "personId", "player", "GP", "MP", "ORtg", "DRtg", "NetRtg",
                "PointsProduced", "OffPoss",
            ]
        ]
    return ratings_df[["player", "GP", "MP", "ORtg", "DRtg", "NetRtg"]]



def OrtgDrtgTeams(season, stats_df=None):
    """Return team GP, ORtg, DRtg, and NetRtg for one regular season."""
    import pandas as pd

    if not isinstance(season, str):
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")

    season_parts = season.strip().split("-")
    if len(season_parts) != 2:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")
    try:
        start_year, end_year = (int(part) for part in season_parts)
    except ValueError as exc:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.") from exc
    if end_year != start_year + 1:
        raise ValueError("season must contain consecutive years, such as '2026-2027'.")

    if stats_df is None:
        stats_df = globals().get("player_stats_df")
    if stats_df is None:
        import kagglehub
        from kagglehub import KaggleDatasetAdapter

        stats_df = kagglehub.dataset_load(
            KaggleDatasetAdapter.PANDAS,
            "eoinamoore/historical-nba-data-and-player-box-scores",
            "PlayerStatistics.csv",
        )

    required_cols = {
        "gameDate", "gameType", "gameId", "playerteamName", "opponentteamName",
        "points", "fieldGoalsAttempted", "freeThrowsAttempted",
        "reboundsOffensive", "turnovers",
    }
    missing_cols = required_cols.difference(stats_df.columns)
    if missing_cols:
        raise ValueError(f"Player statistics are missing columns: {sorted(missing_cols)}")

    season_dates = pd.to_datetime(stats_df["gameDate"], errors="coerce")
    season_rows = stats_df.loc[
        (stats_df["gameType"] == "Regular Season")
        & (season_dates >= f"{start_year}-10-01")
        & (season_dates < f"{end_year}-07-01")
    ].copy()
    stat_cols = [
        "points", "fieldGoalsAttempted", "freeThrowsAttempted",
        "reboundsOffensive", "turnovers",
    ]
    for col in stat_cols:
        season_rows[col] = pd.to_numeric(season_rows[col], errors="coerce")

    teams = sorted(season_rows["playerteamName"].dropna().unique())
    if not teams:
        raise ValueError(f"No regular-season player data found for {season}.")

    ratings = []
    for team_name in teams:
        team_rows = season_rows.loc[season_rows["playerteamName"].eq(team_name)]
        opp_rows = season_rows.loc[season_rows["opponentteamName"].eq(team_name)]
        if opp_rows.empty:
            raise ValueError(f"Opponent statistics are missing for {team_name} in {season}.")

        team_totals = team_rows[stat_cols].sum()
        opp_totals = opp_rows[stat_cols].sum()
        team_poss = 0.5 * (
            team_totals["fieldGoalsAttempted"]
            + 0.475 * team_totals["freeThrowsAttempted"]
            - team_totals["reboundsOffensive"]
            + team_totals["turnovers"]
        )
        opp_poss = 0.5 * (
            opp_totals["fieldGoalsAttempted"]
            + 0.475 * opp_totals["freeThrowsAttempted"]
            - opp_totals["reboundsOffensive"]
            + opp_totals["turnovers"]
        )
        total_poss = team_poss + opp_poss
        if total_poss <= 0:
            raise ValueError(f"Possessions must be positive for {team_name} in {season}.")

        ratings.append({
            "team": team_name,
            "GP": team_rows["gameId"].nunique(),
            "ORtg": 100 * team_totals["points"] / total_poss,
            "DRtg": 100 * opp_totals["points"] / total_poss,
            "NetRtg": 100 * (team_totals["points"] - opp_totals["points"]) / total_poss,
        })

    return (
        pd.DataFrame(ratings)
        .round({"ORtg": 2, "DRtg": 2, "NetRtg": 2})
        .sort_values("ORtg", ascending=False)
        .reset_index(drop=True)
    )



def _prepare_bpm_data(team_name, season, stats_df=None):
    import pandas as pd

    if not isinstance(team_name, str) or not team_name.strip():
        raise ValueError("team_name must be a non-empty team name.")
    if not isinstance(season, str):
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")

    season_parts = season.strip().split("-")
    if len(season_parts) != 2:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")
    try:
        start_year, end_year = (int(part) for part in season_parts)
    except ValueError as exc:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.") from exc
    if end_year != start_year + 1:
        raise ValueError("season must contain consecutive years, such as '2026-2027'.")
    if start_year < 1974:
        raise ValueError("This BPM estimate supports seasons starting in 1974 or later.")

    if stats_df is None:
        stats_df = globals().get("player_stats_df")
    if stats_df is None:
        import kagglehub
        from kagglehub import KaggleDatasetAdapter

        stats_df = kagglehub.dataset_load(
            KaggleDatasetAdapter.PANDAS,
            "eoinamoore/historical-nba-data-and-player-box-scores",
            "PlayerStatistics.csv",
        )

    stat_cols = [
        "numMinutes", "points", "assists", "blocks", "steals",
        "fieldGoalsAttempted", "fieldGoalsMade", "threePointersMade",
        "freeThrowsAttempted", "reboundsDefensive", "reboundsOffensive",
        "reboundsTotal", "foulsPersonal", "turnovers",
    ]
    required_cols = {
        "gameDate", "gameType", "gameId", "personId", "firstName", "lastName",
        "playerteamName", "opponentteamName", *stat_cols,
    }
    missing_cols = required_cols.difference(stats_df.columns)
    if missing_cols:
        raise ValueError(f"Player statistics are missing columns: {sorted(missing_cols)}")

    season_dates = pd.to_datetime(stats_df["gameDate"], errors="coerce")
    season_rows = stats_df.loc[
        (stats_df["gameType"] == "Regular Season")
        & (season_dates >= f"{start_year}-10-01")
        & (season_dates < f"{end_year}-07-01")
    ].copy()
    for col in stat_cols:
        season_rows[col] = pd.to_numeric(season_rows[col], errors="coerce")

    played_rows = season_rows.loc[season_rows["numMinutes"].gt(0)]
    missing_stats = [
        col for col in stat_cols
        if col != "numMinutes" and played_rows[col].isna().any()
    ]
    if missing_stats:
        raise ValueError(
            f"BPM requires recorded box-score values for played rows; "
            f"missing values in: {sorted(missing_stats)}"
        )
    season_rows[stat_cols] = season_rows[stat_cols].fillna(0)

    team_key = team_name.strip().casefold()
    team_mask = season_rows["playerteamName"].astype("string").str.casefold().eq(team_key)
    opponent_mask = (
        season_rows["opponentteamName"].astype("string").str.casefold().eq(team_key)
    )
    team_rows = season_rows.loc[team_mask]
    opponent_rows = season_rows.loc[opponent_mask]
    if team_rows.empty or opponent_rows.empty:
        raise ValueError(f"No {team_name} regular-season data found for {season}.")

    played_rows = team_rows.loc[team_rows["numMinutes"].gt(0)]
    players = (
        played_rows.groupby(
            ["personId", "firstName", "lastName"], as_index=False
        )
        .agg({**{col: "sum" for col in stat_cols}, "gameId": "nunique"})
        .rename(columns={"gameId": "GP"})
    )
    if players.empty:
        raise ValueError(f"No players with recorded minutes found for {team_name} in {season}.")
    players["player"] = players["firstName"].astype(str) + " " + players["lastName"].astype(str)
    players = players.sort_values(
        "numMinutes", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    return {
        "season_rows": season_rows,
        "team_rows": team_rows,
        "opponent_rows": opponent_rows,
        "players": players,
        "team_totals": team_rows[stat_cols].sum(),
        "opponent_totals": opponent_rows[stat_cols].sum(),
        "stat_cols": stat_cols,
    }


def _bpm_div(numerator, denominator):
    return numerator / denominator if denominator and denominator != 0 else 0.0


def _center_bpm_estimates(values, weights, lower, upper, target):
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("Player minutes must be positive to estimate BPM positions and roles.")

    low, high = -100.0, 100.0
    for _ in range(80):
        offset = (low + high) / 2
        weighted_average = sum(
            weight * min(upper, max(lower, value + offset))
            for value, weight in zip(values, weights)
        ) / total_weight
        if weighted_average < target:
            low = offset
        else:
            high = offset

    offset = (low + high) / 2
    return [min(upper, max(lower, value + offset)) for value in values]


def _bpm_team_offset(values, weights, team_target):
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("Player minutes must be positive to calculate the team adjustment.")
    return (
        team_target - sum(value * weight for value, weight in zip(values, weights))
    ) / total_weight


def _bpm_interpolate(position, position_one, position_five):
    return position_one + (position_five - position_one) * (position - 1) / 4


def BPM(team_name, season, stats_df=None):
    """Estimate season BPM 2.0, OBPM, and DBPM for a team's players.

    Uses the published BPM 2.0 box-score coefficients and position/role
    regressions. Pass league-wide stats for a league-wide shooting baseline.
    The source data lacks average in-game lead, so the team adjustment uses
    unadjusted box-score team efficiency; this is an estimate, not a
    Basketball-Reference reproduction.
    """
    import pandas as pd

    data = _prepare_bpm_data(team_name, season, stats_df)
    team = data["team_totals"]
    opponent = data["opponent_totals"]
    players = data["players"].copy()
    stat_cols = data["stat_cols"]

    team_possessions = 0.5 * (
        team["fieldGoalsAttempted"] + 0.44 * team["freeThrowsAttempted"]
        - team["reboundsOffensive"] + team["turnovers"]
        + opponent["fieldGoalsAttempted"] + 0.44 * opponent["freeThrowsAttempted"]
        - opponent["reboundsOffensive"] + opponent["turnovers"]
    )
    if team_possessions <= 0:
        raise ValueError(f"Possessions must be positive for {team_name} in {season}.")

    league = data["season_rows"][stat_cols].sum()
    league_possessions = (
        league["fieldGoalsAttempted"] + 0.44 * league["freeThrowsAttempted"]
        - league["reboundsOffensive"] + league["turnovers"]
    )
    team_shot_attempts = (
        team["fieldGoalsAttempted"] + 0.44 * team["freeThrowsAttempted"]
    )
    league_shot_attempts = (
        league["fieldGoalsAttempted"] + 0.44 * league["freeThrowsAttempted"]
    )
    if league_possessions <= 0 or team_shot_attempts <= 0 or league_shot_attempts <= 0:
        raise ValueError(f"Shot attempts and possessions must be positive for {season}.")

    team_ortg = 100 * team["points"] / team_possessions
    team_drtg = 100 * opponent["points"] / team_possessions
    team_net_rating = team_ortg - team_drtg
    league_ortg = 100 * league["points"] / league_possessions
    team_points_per_shot = team["points"] / team_shot_attempts
    league_points_per_shot = league["points"] / league_shot_attempts
    shot_context_delta = team_points_per_shot - league_points_per_shot

    team_minutes = team["numMinutes"]
    if team_minutes <= 0:
        raise ValueError(f"Team minutes must be positive for {team_name} in {season}.")
    weights = (players["numMinutes"] / (team_minutes / 5)).tolist()

    raw_positions = []
    team_threshold_points = team["points"] - (
        team_points_per_shot - 0.33
    ) * team_shot_attempts
    team_assists = team["assists"]
    raw_roles = []
    for player in players.to_dict("records"):
        raw_positions.append(
            2.130
            + 8.668 * _bpm_div(player["reboundsTotal"], team["reboundsTotal"])
            - 2.486 * _bpm_div(player["steals"], team["steals"])
            + 0.992 * _bpm_div(player["foulsPersonal"], team["foulsPersonal"])
            - 3.536 * _bpm_div(player["assists"], team_assists)
            + 1.667 * _bpm_div(player["blocks"], team["blocks"])
        )
        player_shot_attempts = (
            player["fieldGoalsAttempted"] + 0.44 * player["freeThrowsAttempted"]
        )
        player_threshold_points = player["points"] - (
            team_points_per_shot - 0.33
        ) * player_shot_attempts
        raw_roles.append(
            6.0
            - 6.642 * _bpm_div(player["assists"], team_assists)
            - 8.544 * _bpm_div(player_threshold_points, team_threshold_points)
        )

    positions = _center_bpm_estimates(raw_positions, weights, 1.0, 5.0, 3.0)
    roles = _center_bpm_estimates(raw_roles, weights, 1.0, 5.0, 3.0)
    raw_bpm = []
    raw_obpm = []

    for player, position, role in zip(players.to_dict("records"), positions, roles):
        per_100 = {
            col: player[col] * 100 / team_possessions
            for col in stat_cols
            if col != "numMinutes"
        }
        adjusted_points = per_100["points"] - shot_context_delta * (
            per_100["fieldGoalsAttempted"] + 0.44 * per_100["freeThrowsAttempted"]
        )
        position_constant = min(0.0, (position - 3.0) * 0.409)
        role_constant = (role - 3.0) * 1.387
        full_bpm = (
            0.860 * adjusted_points
            + 0.389 * per_100["threePointersMade"]
            + _bpm_interpolate(position, 0.580, 1.034) * per_100["assists"]
            - 0.964 * per_100["turnovers"]
            + _bpm_interpolate(position, 0.613, 0.181) * per_100["reboundsOffensive"]
            + _bpm_interpolate(position, 0.116, 0.181) * per_100["reboundsDefensive"]
            + _bpm_interpolate(position, 1.369, 1.008) * per_100["steals"]
            + _bpm_interpolate(position, 1.327, 0.703) * per_100["blocks"]
            - 0.367 * per_100["foulsPersonal"]
            - _bpm_interpolate(role, 0.560, 0.780) * per_100["fieldGoalsAttempted"]
            - _bpm_interpolate(role, 0.246, 0.343) * per_100["freeThrowsAttempted"]
            + position_constant
            + role_constant
        )
        offensive_bpm = (
            0.605 * adjusted_points
            + 0.477 * per_100["threePointersMade"]
            + 0.476 * per_100["assists"]
            + _bpm_interpolate(position, -0.579, -0.882) * per_100["turnovers"]
            + _bpm_interpolate(position, 0.606, 0.422) * per_100["reboundsOffensive"]
            + _bpm_interpolate(position, -0.112, 0.103) * per_100["reboundsDefensive"]
            + _bpm_interpolate(position, 0.177, 0.294) * per_100["steals"]
            + _bpm_interpolate(position, 0.725, 0.097) * per_100["blocks"]
            - 0.439 * per_100["foulsPersonal"]
            - _bpm_interpolate(role, 0.330, 0.472) * per_100["fieldGoalsAttempted"]
            - _bpm_interpolate(role, 0.145, 0.208) * per_100["freeThrowsAttempted"]
            + min(0.0, (position - 3.0) * 0.849)
            + (role - 3.0) * 0.430
        )
        raw_bpm.append(full_bpm)
        raw_obpm.append(offensive_bpm)

    team_offset = _bpm_team_offset(raw_bpm, weights, team_net_rating)
    offense_offset = _bpm_team_offset(raw_obpm, weights, team_ortg - league_ortg)
    adjusted_bpm = [value + team_offset for value in raw_bpm]
    adjusted_obpm = [value + offense_offset for value in raw_obpm]
    results = pd.DataFrame({
        "player": players["player"],
        "BPM": adjusted_bpm,
        "OBPM": adjusted_obpm,
        "DBPM": [
            total - offense
            for total, offense in zip(adjusted_bpm, adjusted_obpm)
        ],
    })
    return results.round({"BPM": 2, "OBPM": 2, "DBPM": 2})



def VORP(team_name, season, stats_df=None):
    """Estimate player VORP using BPM(team_name, season, stats_df).

    Returns player VORP, total minutes, and the BPM value from BPM().
    """
    import pandas as pd

    data = _prepare_bpm_data(team_name, season, stats_df)
    bpm_ratings = BPM(team_name, season, stats_df=data["season_rows"])
    players = data["players"]
    if len(players) != len(bpm_ratings) or not players["player"].equals(
        bpm_ratings["player"]
    ):
        raise RuntimeError("Player rows from BPM do not match the team season statistics.")

    team_games = data["team_rows"]["gameId"].nunique()
    team_minutes_available = data["team_totals"]["numMinutes"] / 5
    if team_games <= 0 or team_minutes_available <= 0:
        raise ValueError(f"Team games and minutes must be positive for {team_name} in {season}.")

    minutes = players["numMinutes"]
    vorp_values = (
        (bpm_ratings["BPM"] + 2.0)
        * (minutes / team_minutes_available)
        * (team_games / 82)
    )
    results = pd.DataFrame({
        "player": players["player"],
        "VORP": vorp_values,
        "Minutes": minutes,
        "BPM": bpm_ratings["BPM"],
    })
    return results.round({"VORP": 2, "Minutes": 1, "BPM": 2})


def _load_win_shares_csv(file_name):
    import kagglehub
    from kagglehub import KaggleDatasetAdapter

    return kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "eoinamoore/historical-nba-data-and-player-box-scores",
        file_name,
    )


def _prepare_win_shares_data(
    team_name, season, stats_df=None, team_stats_df=None
):
    import pandas as pd

    if not isinstance(team_name, str) or not team_name.strip():
        raise ValueError("team_name must be a non-empty team name.")
    if not isinstance(season, str):
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")
    season_parts = season.strip().split("-")
    if len(season_parts) != 2:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")
    try:
        start_year, end_year = (int(part) for part in season_parts)
    except ValueError as exc:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.") from exc
    if end_year != start_year + 1:
        raise ValueError("season must contain consecutive years, such as '2026-2027'.")

    if stats_df is None:
        stats_df = _load_win_shares_csv("PlayerStatistics.csv")
    if team_stats_df is None:
        team_stats_df = _load_win_shares_csv("TeamStatistics.csv")

    player_required = {
        "gameDate", "gameType", "gameId", "personId", "firstName", "lastName",
        "playerteamName", "opponentteamName", "numMinutes", "points", "assists",
        "fieldGoalsAttempted", "fieldGoalsMade", "freeThrowsAttempted",
        "freeThrowsMade",
    }
    missing_cols = player_required.difference(stats_df.columns)
    if missing_cols:
        raise ValueError(f"Player statistics are missing columns: {sorted(missing_cols)}")

    team_required = {
        "gameDate", "gameType", "gameId", "teamName", "opponentTeamName",
        "teamScore", "opponentScore", "fieldGoalsAttempted",
        "freeThrowsAttempted", "fieldGoalsMade", "freeThrowsMade", "assists",
        "reboundsOffensive", "reboundsTotal", "foulsPersonal", "turnovers",
    }
    missing_cols = team_required.difference(team_stats_df.columns)
    if missing_cols:
        raise ValueError(f"Team statistics are missing columns: {sorted(missing_cols)}")

    player_stat_cols = [
        "numMinutes", "points", "assists", "blocks", "steals",
        "fieldGoalsAttempted", "fieldGoalsMade", "threePointersMade",
        "freeThrowsAttempted", "freeThrowsMade", "reboundsDefensive",
        "reboundsOffensive", "reboundsTotal", "foulsPersonal", "turnovers",
    ]
    player_rows = stats_df.copy()
    for col in player_stat_cols:
        if col not in player_rows.columns:
            player_rows[col] = 0
        player_rows[col] = pd.to_numeric(player_rows[col], errors="coerce")

    team_stat_cols = [
        "teamScore", "opponentScore", "fieldGoalsAttempted", "freeThrowsAttempted",
        "fieldGoalsMade", "freeThrowsMade", "assists", "reboundsOffensive",
        "reboundsTotal", "foulsPersonal", "turnovers",
    ]
    team_rows_all = team_stats_df.copy()
    if "turnoversTeam" not in team_rows_all.columns:
        team_rows_all["turnoversTeam"] = 0
    for col in team_stat_cols + ["turnoversTeam"]:
        team_rows_all[col] = pd.to_numeric(team_rows_all[col], errors="coerce").fillna(0)

    player_dates = pd.to_datetime(player_rows["gameDate"], errors="coerce")
    player_rows = player_rows.loc[
        (player_rows["gameType"] == "Regular Season")
        & (player_dates >= f"{start_year}-10-01")
        & (player_dates < f"{end_year}-07-01")
    ].copy()
    player_rows[player_stat_cols] = player_rows[player_stat_cols].fillna(0)

    team_dates = pd.to_datetime(team_rows_all["gameDate"], errors="coerce")
    team_rows_all = team_rows_all.loc[
        (team_rows_all["gameType"] == "Regular Season")
        & (team_dates >= f"{start_year}-10-01")
        & (team_dates < f"{end_year}-07-01")
    ].copy()

    team_key = team_name.strip().casefold()
    player_team_mask = (
        player_rows["playerteamName"].astype("string").str.casefold().eq(team_key)
    )
    team_name_mask = (
        team_rows_all["teamName"].astype("string").str.casefold().eq(team_key)
    )
    opponent_name_mask = (
        team_rows_all["opponentTeamName"].astype("string").str.casefold().eq(team_key)
    )
    player_team_rows = player_rows.loc[player_team_mask]
    team_game_rows = team_rows_all.loc[team_name_mask]
    opponent_game_rows = team_rows_all.loc[opponent_name_mask]
    if player_team_rows.empty or team_game_rows.empty or opponent_game_rows.empty:
        raise ValueError(f"No {team_name} regular-season data found for {season}.")

    active_rows = player_team_rows.loc[
        player_team_rows["numMinutes"].gt(0)
        | player_team_rows["points"].gt(0)
        | player_team_rows["fieldGoalsAttempted"].gt(0)
        | player_team_rows["freeThrowsAttempted"].gt(0)
        | player_team_rows["assists"].gt(0)
    ]
    group_cols = ["personId", "firstName", "lastName"]
    players = (
        active_rows.groupby(group_cols, as_index=False)
        .agg({**{col: "sum" for col in player_stat_cols}, "gameId": "nunique"})
        .rename(columns={"gameId": "GP"})
    )
    if players.empty:
        raise ValueError(f"No player box-score data found for {team_name} in {season}.")
    players["player"] = (
        players["firstName"].astype(str) + " " + players["lastName"].astype(str)
    )
    players = players.sort_values(
        "numMinutes", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    team_totals = team_game_rows[team_stat_cols + ["turnoversTeam"]].sum()
    opponent_totals = opponent_game_rows[team_stat_cols + ["turnoversTeam"]].sum()
    return {
        "start_year": start_year,
        "end_year": end_year,
        "season": season,
        "team_name": team_name.strip(),
        "season_player_rows": player_rows,
        "season_team_rows": team_rows_all,
        "player_team_rows": player_team_rows,
        "team_game_rows": team_game_rows,
        "opponent_game_rows": opponent_game_rows,
        "players": players,
        "team_totals": team_totals,
        "opponent_totals": opponent_totals,
        "team_stat_cols": team_stat_cols,
    }


def _win_shares_possessions(team_rows):
    return (
        team_rows["fieldGoalsAttempted"].sum()
        + 0.44 * team_rows["freeThrowsAttempted"].sum()
        - team_rows["reboundsOffensive"].sum()
        + team_rows["turnovers"].sum()
        + team_rows["turnoversTeam"].sum()
    )


def _estimate_win_shares_turnovers(data, players_df=None):
    import math
    import pandas as pd

    if players_df is None:
        players_df = _load_win_shares_csv("Players.csv")
    required_cols = {"personId", "birthDate"}
    missing_cols = required_cols.difference(players_df.columns)
    if missing_cols:
        raise ValueError(f"Player biographical data are missing columns: {sorted(missing_cols)}")

    season_players = data["season_player_rows"].copy()
    team_name_key = season_players["playerteamName"].astype("string").str.casefold()
    relevant_names = set(
        data["team_game_rows"]["teamName"].astype("string").str.casefold().dropna()
    )
    relevant_names.update(
        data["opponent_game_rows"]["teamName"].astype("string").str.casefold().dropna()
    )
    season_players = season_players.loc[team_name_key.isin(relevant_names)].copy()
    season_players["_team_key"] = (
        season_players["playerteamName"].astype("string").str.casefold()
    )
    season_players["_person_key"] = pd.to_numeric(
        season_players["personId"], errors="coerce"
    ).astype("Int64")
    season_players = season_players.loc[season_players["_person_key"].notna()]

    bio = players_df[["personId", "birthDate"]].copy()
    bio["_person_key"] = pd.to_numeric(bio["personId"], errors="coerce").astype("Int64")
    bio["birthDate"] = pd.to_datetime(bio["birthDate"], errors="coerce")
    bio = bio.dropna(subset=["_person_key", "birthDate"]).drop_duplicates(
        "_person_key", keep="last"
    )
    age_date = pd.Timestamp(year=data["end_year"], month=2, day=1)
    bio["age"] = (
        age_date.year - bio["birthDate"].dt.year
        - (
            (bio["birthDate"].dt.month > age_date.month)
            | (
                (bio["birthDate"].dt.month == age_date.month)
                & (bio["birthDate"].dt.day > age_date.day)
            )
        ).astype(int)
    )
    age_by_person = bio.set_index("_person_key")["age"]

    group_cols = ["_team_key", "_person_key", "firstName", "lastName"]
    stat_cols = [
        "numMinutes", "fieldGoalsMade", "fieldGoalsAttempted",
        "freeThrowsAttempted", "reboundsTotal", "assists", "foulsPersonal",
    ]
    player_totals = (
        season_players.groupby(group_cols, as_index=False)[stat_cols].sum()
    )
    player_totals["age"] = player_totals["_person_key"].map(age_by_person)
    if player_totals["age"].isna().any():
        missing_ids = player_totals.loc[
            player_totals["age"].isna(), "_person_key"
        ].astype(int).unique().tolist()
        raise ValueError(
            f"Birth dates are missing for players needed to estimate turnovers: {missing_ids}"
        )

    team_rows = data["season_team_rows"].copy()
    team_rows["_team_key"] = team_rows["teamName"].astype("string").str.casefold()
    official_turnovers = (
        team_rows.groupby("_team_key")["turnovers"].sum()
        + team_rows.groupby("_team_key")["turnoversTeam"].sum()
    )
    player_totals["estimated_turnovers"] = (
        -0.0005075172 * player_totals["numMinutes"] * player_totals["age"]
        - 0.0873982755 * player_totals["fieldGoalsMade"]
        + 0.0925506598 * player_totals["fieldGoalsAttempted"]
        + 0.1566322510 * player_totals["freeThrowsAttempted"]
        + 0.0449241773 * player_totals["reboundsTotal"]
        + 0.2321637159 * player_totals["assists"]
        + 0.2040169400 * player_totals["foulsPersonal"]
    ).clip(lower=0)

    turnover_map = {}
    for team_key, team_players in player_totals.groupby("_team_key"):
        estimated_total = team_players["estimated_turnovers"].sum()
        team_turnovers = official_turnovers.get(team_key, 0)
        if estimated_total <= 0 and team_turnovers > 0:
            raise ValueError(
                f"Cannot allocate team turnovers to players for {team_key}."
            )
        for player in team_players.to_dict("records"):
            share = (
                player["estimated_turnovers"] / estimated_total
                if estimated_total > 0 else 0
            )
            turnover_map[(team_key, int(player["_person_key"]))] = math.ceil(
                team_turnovers * 0.985 * share
            )

    season_players["turnovers"] = 0.0
    for (team_key, person_key), rows in season_players.groupby(
        ["_team_key", "_person_key"]
    ):
        estimated_turnovers = turnover_map.get((team_key, int(person_key)))
        if estimated_turnovers is None:
            continue
        weights = rows["fieldGoalsAttempted"]
        if weights.sum() <= 0:
            weights = rows["numMinutes"]
        if weights.sum() <= 0:
            weights = pd.Series(1.0, index=rows.index)
        season_players.loc[rows.index, "turnovers"] = (
            estimated_turnovers * weights / weights.sum()
        )

    return season_players.drop(columns=["_team_key", "_person_key"])


def _calculate_win_shares(
    team_name, season, stats_df=None, team_stats_df=None, players_df=None
):
    """Calculate era-specific Win Shares from player and team box scores.

    Modern points-produced, possession, and defensive-rating components reuse
    this module's rating estimates, so results may differ from Basketball-Reference.
    """
    import pandas as pd

    data = _prepare_win_shares_data(team_name, season, stats_df, team_stats_df)
    start_year = data["start_year"]
    players = data["players"]
    team = data["team_totals"]
    opponent = data["opponent_totals"]
    team_games = data["team_game_rows"]["gameId"].nunique()
    team_points = team["teamScore"]
    opponent_points = team["opponentScore"]
    if team_games <= 0:
        raise ValueError(f"No team games found for {team_name} in {season}.")

    if start_year >= 1973:
        rating_stats = data["season_player_rows"]
        if 1973 <= start_year <= 1976:
            rating_stats = _estimate_win_shares_turnovers(data, players_df)
        player_components = teamsOrtgDrtg(
            team_name,
            season,
            stats_df=rating_stats,
            _include_components=True,
        )
        players = players.merge(
            player_components[
                ["personId", "PointsProduced", "OffPoss", "DRtg"]
            ],
            on="personId",
            how="left",
            validate="one_to_one",
        )
        if players[["PointsProduced", "OffPoss", "DRtg"]].isna().any().any():
            raise ValueError("Player rating components are incomplete for Win Shares.")

        league_rows = data["season_team_rows"]
        league_points = league_rows["teamScore"].sum()
        league_possessions = _win_shares_possessions(league_rows)
        league_team_games = league_rows[["teamName", "gameId"]].drop_duplicates().shape[0]
        if league_possessions <= 0 or league_team_games <= 0:
            raise ValueError(f"League pace data are incomplete for {season}.")
        league_ppp = league_points / league_possessions
        league_points_per_game = league_points / league_team_games
        league_pace = league_possessions / league_team_games

        team_possessions = _win_shares_possessions(data["team_game_rows"])
        team_pace = team_possessions / team_games
        marginal_points_per_win = (
            0.32 * league_points_per_game * team_pace / league_pace
        )
        team_minutes = players["numMinutes"].sum()
        team_defensive_possessions = _win_shares_possessions(
            data["opponent_game_rows"]
        )
        if (
            marginal_points_per_win <= 0
            or team_minutes <= 0
            or team_defensive_possessions <= 0
        ):
            raise ValueError(f"Win Shares inputs must be positive for {team_name} in {season}.")

        offensive = (
            players["PointsProduced"]
            - 0.92 * league_ppp * players["OffPoss"]
        ) / marginal_points_per_win
        defensive = (
            (players["numMinutes"] / team_minutes)
            * team_defensive_possessions
            * (1.08 * league_ppp - players["DRtg"] / 100)
        ) / marginal_points_per_win
    else:
        league_rows = data["season_team_rows"]
        league_points = league_rows["teamScore"].sum()
        league_shot_attempts = (
            league_rows["fieldGoalsAttempted"].sum()
            + 0.44 * league_rows["freeThrowsAttempted"].sum()
        )
        if league_shot_attempts <= 0:
            raise ValueError(f"League shot attempts must be positive for {season}.")
        league_points_per_shot = league_points / league_shot_attempts

        team_field_goals = team["fieldGoalsMade"]
        team_assists = team["assists"]
        team_fgm_assist_share = (
            team_assists / team_field_goals if team_field_goals else 0.0
        )
        modified_points = (
            2.0 * players["fieldGoalsMade"] * (1 - team_fgm_assist_share)
            + 1.5 * players["fieldGoalsMade"] * team_fgm_assist_share
            + players["freeThrowsMade"]
            + 0.5 * players["assists"]
        )
        modified_attempts = (
            players["fieldGoalsMade"] * (1 - team_fgm_assist_share)
            + 0.5 * players["fieldGoalsMade"] * team_fgm_assist_share
            + players["fieldGoalsAttempted"] - players["fieldGoalsMade"]
            + 0.44 * players["freeThrowsAttempted"]
            + 0.5 * players["assists"]
        )
        marginal_points_per_win = 0.16 * (
            team_points / team_games + opponent_points / team_games
        )
        if marginal_points_per_win <= 0:
            raise ValueError(f"Marginal points per win must be positive for {season}.")
        offensive = (
            modified_points - 0.92 * league_points_per_shot * modified_attempts
        ) / marginal_points_per_win

        if start_year >= 1951:
            team_minutes = players["numMinutes"].sum()
            if start_year < 1964:
                team_minutes = 5 * 48 * team_games + 125
            elif team_minutes <= 0:
                raise ValueError(f"Team minutes must be positive for {team_name} in {season}.")

            team_rebounds = team["reboundsTotal"]
            if start_year < 1967:
                team_rebounds *= 0.875
            if team_rebounds <= 0:
                raise ValueError(f"Team rebounds must be positive for {season}.")
            defensive_share = (
                0.25 * players["numMinutes"] / team_minutes
                + 0.5 * players["reboundsTotal"] / team_rebounds
                + 0.25 * players["assists"] / team_assists
            )
        elif start_year == 1950:
            team_rebounds = 0.875 * team["reboundsTotal"]
            if team_rebounds <= 0:
                raise ValueError(f"Team rebounds must be positive for {season}.")
            defensive_share = (
                0.25 * players["fieldGoalsAttempted"] / team["fieldGoalsAttempted"]
                + 0.5 * players["reboundsTotal"] / team_rebounds
                + 0.25 * players["assists"] / team_assists
            )
        else:
            defensive_share = (
                0.25 * players["fieldGoalsAttempted"] / team["fieldGoalsAttempted"]
                + 0.5 * players["foulsPersonal"] / team["foulsPersonal"]
                + 0.25 * players["assists"] / team_assists
            )

        team_marginal_defense = (
            1.08 * league_points_per_shot
            * (
                team["fieldGoalsAttempted"]
                + 0.44 * team["freeThrowsAttempted"]
            )
            - opponent_points
        )
        defensive = (
            team_marginal_defense * defensive_share / marginal_points_per_win
        )

    results = pd.DataFrame({
        "personId": players["personId"],
        "player": players["player"],
        "OWS": offensive,
        "DWS": defensive,
    })
    results["WS"] = results["OWS"] + results["DWS"]
    return results.round({"OWS": 2, "DWS": 2, "WS": 2})


def OffensiveWinShares(
    team_name, season, stats_df=None, team_stats_df=None, players_df=None
):
    """Return per-player OWS for a YYYY-YYYY team season.

    Missing dataframes are loaded from the historical NBA Kaggle dataset.
    Players.csv is needed only for the 1973-74 through 1976-77 turnover estimate.
    """
    ratings = _calculate_win_shares(
        team_name, season, stats_df, team_stats_df, players_df
    )
    return ratings[["player", "OWS"]]


def DefensiveWinShares(
    team_name, season, stats_df=None, team_stats_df=None, players_df=None
):
    """Return per-player DWS for a YYYY-YYYY team season.

    Missing dataframes are loaded from the historical NBA Kaggle dataset.
    Players.csv is needed only for the 1973-74 through 1976-77 turnover estimate.
    """
    ratings = _calculate_win_shares(
        team_name, season, stats_df, team_stats_df, players_df
    )
    return ratings[["player", "DWS"]]


def WinShares(team_name, season, stats_df=None, team_stats_df=None, players_df=None):
    """Return per-player OWS, DWS, and WS for a YYYY-YYYY team season.

    Total WS is OWS + DWS; it is not adjusted to force the player totals to the
    team's actual wins.
    """
    ratings = _calculate_win_shares(
        team_name, season, stats_df, team_stats_df, players_df
    )
    return ratings[["player", "OWS", "DWS", "WS"]]



def PER(team_name, season, stats_df=None, team_stats_df=None):
    """Return per-player PER for a YYYY-YYYY team season.

    League-wide player and team data are used to calculate PER's averages.
    Supplied dataframes must therefore contain the full league season.
    """
    import math
    import pandas as pd

    data = _prepare_win_shares_data(team_name, season, stats_df, team_stats_df)
    start_year = data["start_year"]
    if start_year < 1951:
        raise ValueError("PER requires seasons starting in 1951 or later.")

    team_stat_rows = data["season_team_rows"]
    league = team_stat_rows[
        [
            "teamScore", "fieldGoalsAttempted", "fieldGoalsMade",
            "freeThrowsAttempted", "freeThrowsMade", "assists",
            "reboundsOffensive", "reboundsTotal", "foulsPersonal",
            "turnovers", "turnoversTeam",
        ]
    ].sum()
    league_team_games = (
        team_stat_rows[["teamName", "gameId"]].drop_duplicates().shape[0]
    )
    if league_team_games <= 0:
        raise ValueError(f"League team-game data are missing for {season}.")

    league_field_goals = league["fieldGoalsMade"]
    league_free_throws = league["freeThrowsMade"]
    league_free_throw_attempts = league["freeThrowsAttempted"]
    league_assists = league["assists"]
    league_personal_fouls = league["foulsPersonal"]
    if (
        league_field_goals <= 0
        or league_free_throws <= 0
        or league_personal_fouls <= 0
    ):
        raise ValueError(
            f"League PER denominator statistics must be positive for {season}."
        )

    factor = (
        (2 / 3)
        - (0.5 * (league_assists / league_field_goals))
        / (2 * (league_field_goals / league_free_throws))
    )
    if start_year >= 1977:
        league_possessions = (
            league["fieldGoalsAttempted"] - league["reboundsOffensive"]
            + league["turnovers"] + league["turnoversTeam"]
            + 0.44 * league_free_throw_attempts
        )
        if league_possessions <= 0:
            raise ValueError(f"League possessions must be positive for {season}.")
        value_of_possession = league["teamScore"] / league_possessions
    else:
        value_of_possession = 1.0

    if start_year >= 1973:
        league_rebounds = league["reboundsTotal"]
        if league_rebounds <= 0:
            raise ValueError(f"League rebounds must be positive for {season}.")
        defensive_rebound_pct = (
            league_rebounds - league["reboundsOffensive"]
        ) / league_rebounds
    else:
        defensive_rebound_pct = 0.7

    team_rows = team_stat_rows.copy()
    team_rows["_team_key"] = team_rows["teamName"].astype("string").str.casefold()
    team_summary = {}
    for team_key, rows in team_rows.groupby("_team_key"):
        team_summary[team_key] = {
            "assists": rows["assists"].sum(),
            "fieldGoalsMade": rows["fieldGoalsMade"].sum(),
            "points": rows["teamScore"].sum(),
            "opponentPoints": rows["opponentScore"].sum(),
            "games": rows["gameId"].nunique(),
            "possessions": _win_shares_possessions(rows),
        }

    league_points_per_game = league["teamScore"] / league_team_games
    league_pace = (
        _win_shares_possessions(team_stat_rows) / league_team_games
        if start_year >= 1973 else 0.0
    )
    player_stat_cols = [
        "numMinutes", "points", "assists", "blocks", "steals",
        "fieldGoalsAttempted", "fieldGoalsMade", "threePointersMade",
        "freeThrowsAttempted", "freeThrowsMade", "reboundsDefensive",
        "reboundsOffensive", "reboundsTotal", "foulsPersonal", "turnovers",
    ]
    league_player_rows = data["season_player_rows"]
    active_rows = league_player_rows.loc[league_player_rows["numMinutes"].gt(0)]
    players = (
        active_rows.groupby(
            ["playerteamName", "personId", "firstName", "lastName"],
            as_index=False,
        )[player_stat_cols].sum()
    )
    if players.empty:
        raise ValueError(f"No players with recorded minutes found for {season}.")

    league_aper_weighted_sum = 0.0
    league_minutes = 0.0
    team_aper = {}
    for player in players.to_dict("records"):
        team_key = str(player["playerteamName"]).casefold()
        team = team_summary.get(team_key)
        if team is None or team["fieldGoalsMade"] <= 0 or team["games"] <= 0:
            raise ValueError(
                f"Team PER inputs are incomplete for {player['playerteamName']}."
            )

        team_assist_fg_ratio = team["assists"] / team["fieldGoalsMade"]
        three_pointers = player["threePointersMade"] if start_year >= 1979 else 0.0
        turnovers = player["turnovers"] if start_year >= 1977 else 0.0
        steals = player["steals"] if start_year >= 1973 else 0.0
        blocks = player["blocks"] if start_year >= 1973 else 0.0
        offensive_rebounds = (
            player["reboundsOffensive"]
            if start_year >= 1973
            else 0.3 * player["reboundsTotal"]
        )

        unadjusted_per = (
            three_pointers
            + (2 / 3) * player["assists"]
            + (2 - factor * team_assist_fg_ratio) * player["fieldGoalsMade"]
            + player["freeThrowsMade"] * 0.5 * (
                1 + (1 - team_assist_fg_ratio) + (2 / 3) * team_assist_fg_ratio
            )
            - value_of_possession * turnovers
            - value_of_possession * defensive_rebound_pct
            * (player["fieldGoalsAttempted"] - player["fieldGoalsMade"])
            - value_of_possession * 0.44
            * (0.44 + 0.56 * defensive_rebound_pct)
            * (player["freeThrowsAttempted"] - player["freeThrowsMade"])
            + value_of_possession * (1 - defensive_rebound_pct)
            * (player["reboundsTotal"] - offensive_rebounds)
            + value_of_possession * defensive_rebound_pct * offensive_rebounds
            + value_of_possession * steals
            + value_of_possession * defensive_rebound_pct * blocks
            - player["foulsPersonal"] * (
                league_free_throws / league_personal_fouls
                - 0.44 * (league_free_throw_attempts / league_personal_fouls)
                * value_of_possession
            )
        ) / player["numMinutes"]

        if start_year >= 1973:
            if team["possessions"] <= 0 or league_pace <= 0:
                raise ValueError(
                    f"Team pace must be positive for {player['playerteamName']}."
                )
            pace_adjustment = league_pace / (
                team["possessions"] / team["games"]
            )
        else:
            team_points_per_game = team["points"] / team["games"]
            opponent_points_per_game = team["opponentPoints"] / team["games"]
            pace_denominator = team_points_per_game + opponent_points_per_game
            if pace_denominator <= 0:
                raise ValueError(
                    f"Team scoring must be positive for {player['playerteamName']}."
                )
            pace_adjustment = (
                2 * league_points_per_game / pace_denominator
            )

        adjusted_per = pace_adjustment * unadjusted_per
        player_key = (
            team_key,
            player["personId"],
            player["firstName"],
            player["lastName"],
        )
        team_aper[player_key] = adjusted_per
        league_aper_weighted_sum += adjusted_per * player["numMinutes"]
        league_minutes += player["numMinutes"]

    if league_minutes <= 0:
        raise ValueError(f"League player minutes must be positive for {season}.")
    league_adjusted_per = league_aper_weighted_sum / league_minutes
    if not math.isfinite(league_adjusted_per) or league_adjusted_per == 0:
        raise ValueError(f"League average adjusted PER must be nonzero for {season}.")

    team_key = team_name.strip().casefold()
    team_players = data["players"]
    per_values = []
    for player in team_players.to_dict("records"):
        player_key = (
            team_key,
            player["personId"],
            player["firstName"],
            player["lastName"],
        )
        adjusted_per = team_aper[player_key]
        per_values.append(adjusted_per * (15 / league_adjusted_per))

    results = pd.DataFrame({
        "player": team_players["player"].tolist(),
        "PER": per_values,
        "_minutes": team_players["numMinutes"].tolist(),
    })
    return results.sort_values(
        "_minutes", ascending=False, kind="mergesort"
    ).drop(columns="_minutes").reset_index(drop=True).round({"PER": 2})


def GameScore(team_name, season, stats_df=None):
    """Return each player's average per-game Game Score for a team season."""
    import pandas as pd

    if not isinstance(team_name, str) or not team_name.strip():
        raise ValueError("team_name must be a non-empty team name.")
    if not isinstance(season, str):
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")
    season_parts = season.strip().split("-")
    if len(season_parts) != 2:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.")
    try:
        start_year, end_year = (int(part) for part in season_parts)
    except ValueError as exc:
        raise ValueError("season must be formatted as 'YYYY-YYYY'.") from exc
    if end_year != start_year + 1:
        raise ValueError("season must contain consecutive years, such as '2026-2027'.")

    if stats_df is None:
        stats_df = globals().get("player_stats_df")
    if stats_df is None:
        stats_df = _load_win_shares_csv("PlayerStatistics.csv")

    identity_cols = {
        "gameDate", "gameType", "gameId", "personId", "firstName",
        "lastName", "playerteamName", "numMinutes",
    }
    required_stats = {
        "points", "fieldGoalsMade", "fieldGoalsAttempted",
        "freeThrowsAttempted", "freeThrowsMade", "assists", "foulsPersonal",
    }
    missing_cols = (identity_cols | required_stats).difference(stats_df.columns)
    if missing_cols:
        raise ValueError(
            f"Player statistics are missing columns: {sorted(missing_cols)}"
        )

    rows = stats_df.copy()
    stat_cols = [
        "points", "fieldGoalsMade", "fieldGoalsAttempted",
        "freeThrowsAttempted", "freeThrowsMade", "reboundsOffensive",
        "reboundsDefensive", "reboundsTotal", "steals", "assists",
        "blocks", "foulsPersonal", "turnovers", "numMinutes",
    ]
    for col in stat_cols:
        if col not in rows.columns:
            rows[col] = 0
        rows[col] = pd.to_numeric(rows[col], errors="coerce")

    if "reboundsDefensive" not in stats_df.columns:
        rows["reboundsDefensive"] = (
            rows["reboundsTotal"] - rows["reboundsOffensive"]
        ).clip(lower=0)
    else:
        rows["reboundsDefensive"] = rows["reboundsDefensive"].fillna(
            (rows["reboundsTotal"] - rows["reboundsOffensive"]).clip(lower=0)
        )
    rows[stat_cols] = rows[stat_cols].fillna(0)

    game_dates = pd.to_datetime(rows["gameDate"], errors="coerce")
    rows = rows.loc[
        (rows["gameType"] == "Regular Season")
        & (game_dates >= f"{start_year}-10-01")
        & (game_dates < f"{end_year}-07-01")
        & rows["playerteamName"].astype("string").str.casefold().eq(
            team_name.strip().casefold()
        )
        & rows["numMinutes"].gt(0)
    ].copy()
    if rows.empty:
        raise ValueError(f"No {team_name} played box-score data found for {season}.")

    rows["GameScore"] = (
        rows["points"]
        + 0.4 * rows["fieldGoalsMade"]
        - 0.7 * rows["fieldGoalsAttempted"]
        - 0.4 * (rows["freeThrowsAttempted"] - rows["freeThrowsMade"])
        + 0.7 * rows["reboundsOffensive"]
        + 0.3 * rows["reboundsDefensive"]
        + rows["steals"]
        + 0.7 * rows["assists"]
        + 0.7 * rows["blocks"]
        - 0.4 * rows["foulsPersonal"]
        - rows["turnovers"]
    )
    players = (
        rows.groupby(
            ["personId", "firstName", "lastName"], as_index=False
        )
        .agg(GameScore=("GameScore", "mean"))
    )
    players["player"] = (
        players["firstName"].astype(str) + " " + players["lastName"].astype(str)
    )
    return (
        players[["player", "GameScore"]]
        .sort_values("GameScore", ascending=False, kind="mergesort")
        .reset_index(drop=True)
        .round({"GameScore": 2})
    )


def Pace(team_name, season, stats_df=None, team_stats_df=None):
    """Return the team's season Pace Factor for seasons from 1973-74 onward."""
    data = _prepare_win_shares_data(team_name, season, stats_df, team_stats_df)
    if data["start_year"] < 1973:
        raise ValueError("Pace Factor is available starting in the 1973-74 season.")

    team_games = data["team_game_rows"]["gameId"].nunique()
    opponent_games = data["opponent_game_rows"]["gameId"].nunique()
    if team_games <= 0 or team_games != opponent_games:
        raise ValueError(
            f"Team and opponent game data are incomplete for {team_name} in {season}."
        )

    team_minutes = data["player_team_rows"]["numMinutes"].sum()
    if team_minutes <= 0:
        raise ValueError(
            f"Team player minutes must be positive for {team_name} in {season}."
        )

    team_possessions = _win_shares_possessions(data["team_game_rows"])
    opponent_possessions = _win_shares_possessions(data["opponent_game_rows"])
    return round(
        48 * ((team_possessions + opponent_possessions) / (2 * (team_minutes / 5))),
        2,
    )


def _calculate_player_efficiency_metrics(
    team_name, season, stats_df=None, team_stats_df=None
):
    """Calculate per-player season rates as fractions; unavailable rates are NaN."""
    import math
    import pandas as pd

    if stats_df is None:
        stats_df = globals().get("player_stats_df")
    if stats_df is None:
        stats_df = _load_win_shares_csv("PlayerStatistics.csv")
    if team_stats_df is None:
        team_stats_df = _load_win_shares_csv("TeamStatistics.csv")

    player_source_cols = set(stats_df.columns)
    team_source_cols = set(team_stats_df.columns)
    data = _prepare_win_shares_data(
        team_name, season, stats_df, team_stats_df
    )
    start_year = data["start_year"]

    def require_columns(columns, available, source_name):
        missing = columns.difference(available)
        if missing:
            raise ValueError(
                f"{source_name} are missing columns required for {season}: "
                f"{sorted(missing)}"
            )

    if start_year >= 1973:
        require_columns(
            {"reboundsOffensive", "reboundsTotal", "steals", "blocks"},
            player_source_cols,
            "Player statistics",
        )
        require_columns({"turnoversTeam"}, team_source_cols, "Team statistics")
    if start_year >= 1977:
        require_columns({"turnovers"}, player_source_cols, "Player statistics")
    if start_year >= 1979:
        require_columns({"threePointersMade"}, player_source_cols, "Player statistics")
        require_columns(
            {"threePointersAttempted"}, team_source_cols, "Team statistics"
        )

    team_rows = data["team_game_rows"]
    opponent_rows = data["opponent_game_rows"]
    team_game_ids = set(team_rows["gameId"])
    opponent_game_ids = set(opponent_rows["gameId"])
    if not team_game_ids or team_game_ids != opponent_game_ids:
        raise ValueError(
            f"Team and opponent game data are incomplete for {team_name} in {season}."
        )

    team_minutes = data["player_team_rows"]["numMinutes"].sum()
    if team_minutes <= 0:
        raise ValueError(
            f"Team player minutes must be positive for {team_name} in {season}."
        )
    team_minutes_per_five = team_minutes / 5

    team_totals = data["team_totals"]
    opponent_totals = data["opponent_totals"]
    team_possessions = _win_shares_possessions(team_rows)
    opponent_possessions = _win_shares_possessions(opponent_rows)
    if start_year >= 1973 and (
        team_possessions <= 0 or opponent_possessions <= 0
    ):
        raise ValueError(
            f"Team and opponent possessions must be positive for {season}."
        )

    def sum_team_stat(rows, column):
        values = pd.to_numeric(rows[column], errors="coerce")
        if values.isna().any():
            raise ValueError(
                f"Team statistic '{column}' has missing values for {season}."
            )
        return values.sum()

    def team_defensive_rebounds(rows, totals):
        if "reboundsDefensive" in rows.columns:
            values = pd.to_numeric(rows["reboundsDefensive"], errors="coerce")
            fallback = rows["reboundsTotal"] - rows["reboundsOffensive"]
            values = values.fillna(fallback)
            if values.isna().any():
                raise ValueError(
                    f"Team defensive rebounds are incomplete for {season}."
                )
            return values.sum()
        return totals["reboundsTotal"] - totals["reboundsOffensive"]

    opponent_three_point_attempts = (
        sum_team_stat(opponent_rows, "threePointersAttempted")
        if start_year >= 1979
        else 0.0
    )
    team_field_goals = team_totals["fieldGoalsMade"]
    team_offensive_rebounds = team_totals["reboundsOffensive"]
    opponent_offensive_rebounds = opponent_totals["reboundsOffensive"]
    team_defensive_rebounds_total = team_defensive_rebounds(
        team_rows, team_totals
    )
    opponent_defensive_rebounds_total = team_defensive_rebounds(
        opponent_rows, opponent_totals
    )
    opponent_field_goal_attempts = opponent_totals["fieldGoalsAttempted"]
    team_rebounds = team_totals["reboundsTotal"]
    opponent_rebounds = opponent_totals["reboundsTotal"]
    rebound_stats_available = start_year >= 1973
    possession_stats_available = start_year >= 1973
    turnover_stats_available = start_year >= 1977
    three_point_stats_available = start_year >= 1979

    def ratio(numerator, denominator):
        if denominator == 0 or not math.isfinite(denominator):
            return float("nan")
        return numerator / denominator

    players = data["players"]
    results = []
    for player in players.to_dict("records"):
        minutes = player["numMinutes"]
        minutes_share = minutes / team_minutes_per_five
        field_goals = player["fieldGoalsMade"]
        field_goal_attempts = player["fieldGoalsAttempted"]
        three_pointers = (
            player["threePointersMade"] if three_point_stats_available else 0
        )
        free_throws = player["freeThrowsMade"]
        free_throw_attempts = player["freeThrowsAttempted"]
        assists = player["assists"]
        turnovers = player["turnovers"] if turnover_stats_available else 0
        offensive_rebounds = player["reboundsOffensive"]
        total_rebounds = player["reboundsTotal"]
        if "reboundsDefensive" in player_source_cols:
            defensive_rebounds = player["reboundsDefensive"]
        else:
            defensive_rebounds = max(total_rebounds - offensive_rebounds, 0)

        efficiency_attempts = (
            field_goal_attempts + 0.475 * free_throw_attempts
        )
        assist_turnover_opportunities = (
            efficiency_attempts + assists + turnovers
        )
        teammate_field_goals = (
            minutes_share * team_field_goals - field_goals
        )
        team_possessions_for_player = minutes_share * team_possessions
        opponent_possessions_for_player = minutes_share * opponent_possessions
        opponent_shot_attempts_for_player = minutes_share * (
            opponent_field_goal_attempts - opponent_three_point_attempts
        )

        results.append({
            "player": player["player"],
            "eFG%": ratio(
                field_goals + 0.5 * three_pointers, field_goal_attempts
            ),
            "TS%": ratio(
                player["points"], 2 * efficiency_attempts
            ),
            "FTR": ratio(free_throws, field_goal_attempts),
            "ORB%": (
                ratio(
                    offensive_rebounds / minutes,
                    team_offensive_rebounds + opponent_defensive_rebounds_total,
                ) * team_minutes_per_five
                if rebound_stats_available else float("nan")
            ),
            "DRB%": (
                ratio(
                    defensive_rebounds / minutes,
                    team_defensive_rebounds_total + opponent_offensive_rebounds,
                ) * team_minutes_per_five
                if rebound_stats_available else float("nan")
            ),
            "TRB%": (
                ratio(
                    total_rebounds / minutes,
                    team_rebounds + opponent_rebounds,
                ) * team_minutes_per_five
                if rebound_stats_available else float("nan")
            ),
            "hAST%": (
                ratio(assists, assist_turnover_opportunities)
                if turnover_stats_available else float("nan")
            ),
            "pAST%": ratio(assists, teammate_field_goals),
            "AST/p%": (
                ratio(assists, team_possessions_for_player)
                if possession_stats_available else float("nan")
            ),
            "STL%": (
                ratio(player["steals"], opponent_possessions_for_player)
                if possession_stats_available else float("nan")
            ),
            "BLK%": (
                ratio(player["blocks"], opponent_shot_attempts_for_player)
                if rebound_stats_available else float("nan")
            ),
            "TOV%": (
                ratio(turnovers, assist_turnover_opportunities)
                if turnover_stats_available else float("nan")
            ),
        })

    return pd.DataFrame(results).round(4)


def EffectiveFieldGoalPercentage(
    team_name, season, stats_df=None, team_stats_df=None
):
    """Return each player's season eFG% as a fraction."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "eFG%"]]


def TrueShootingPercentage(team_name, season, stats_df=None, team_stats_df=None):
    """Return each player's season TS% as a fraction."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "TS%"]]


def FreeThrowRate(team_name, season, stats_df=None, team_stats_df=None):
    """Return each player's season free-throw rate."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "FTR"]]


def OffensiveReboundingPercentage(
    team_name, season, stats_df=None, team_stats_df=None
):
    """Return each player's season ORB% as a fraction."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "ORB%"]]


def DefensiveReboundingPercentage(
    team_name, season, stats_df=None, team_stats_df=None
):
    """Return each player's season DRB% as a fraction."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "DRB%"]]


def TotalReboundingPercentage(
    team_name, season, stats_df=None, team_stats_df=None
):
    """Return each player's season TRB% as a fraction."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "TRB%"]]


def HollingerAssistRatio(team_name, season, stats_df=None, team_stats_df=None):
    """Return each player's Hollinger assist ratio."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "hAST%"]]


def PomeroyAssistRatio(team_name, season, stats_df=None, team_stats_df=None):
    """Return each player's Pomeroy assist ratio."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "pAST%"]]


def AssistsPerTeamPossession(
    team_name, season, stats_df=None, team_stats_df=None
):
    """Return each player's assists per team possession."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "AST/p%"]]


def StealPercentage(team_name, season, stats_df=None, team_stats_df=None):
    """Return each player's season STL% as a fraction."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "STL%"]]


def BlockPercentage(team_name, season, stats_df=None, team_stats_df=None):
    """Return each player's season BLK% as a fraction."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "BLK%"]]


def TurnoverPercentage(team_name, season, stats_df=None, team_stats_df=None):
    """Return each player's season TOV% as a fraction."""
    return _calculate_player_efficiency_metrics(
        team_name, season, stats_df, team_stats_df
    )[["player", "TOV%"]]
