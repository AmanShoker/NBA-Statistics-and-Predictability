def teamsOrtgDrtg(team_name, season, stats_df=None):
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
        ortg = 100 * div(
            (pprod_fg + pprod_ast + FTM) * (1 - orb_factor) + pprod_orb,
            total_poss,
        )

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
            "player": f'{p["firstName"]} {p["lastName"]}',
            "GP": int(p["GP"]),
            "MP": MP,
            "ORtg": ortg,
            "DRtg": drtg,
            "NetRtg": ortg - drtg,
        })

    ratings_df = pd.DataFrame(ratings).sort_values(
        "MP", ascending=False
    ).reset_index(drop=True)
    ratings_df[["MP", "ORtg", "DRtg", "NetRtg"]] = ratings_df[
        ["MP", "ORtg", "DRtg", "NetRtg"]
    ].round(2)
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
