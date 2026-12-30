"""NBA season metrics based on Basketball-Reference / Dean Oliver methods.

Season-wide entry points: get_season_per, get_season_win_shares,
get_season_game_score, get_season_bpm, get_season_vorp and
get_season_efficiency_metrics. Pass a YYYY-YYYY season and full-league
PlayerStatisticsExtended and TeamStatisticsExtended DataFrames.
Regular season is the default; traded players have separate team stints.
Efficiency rates are fractions (0.55 means 55%). Win Shares are not forced
to match team wins; use win_shares_team_check to inspect the differences.
BPM is an approximation: possession exposure and position data are used when
available, but the source does not supply average lead or the exact regression
baseline. Definitions and method notes are documented in each function.
"""
import pandas as pd
import numpy as np
import warnings

# Win Shares uses Dean Oliver's individual USED possessions, not the
# Extended CSV's team possessions while a player is on court.
def _season_rows(df, season, game_type="Regular Season"):
    start, end = map(int, season.split("-"))
    if end != start + 1:
        raise ValueError("Use consecutive years, e.g. 2026-2027.")
    date_col = "gameDate" if "gameDate" in df else "gameDateTimeEst"
    dates = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    # Mixed date formats occur across exports and pandas versions.
    missing = dates.isna() & df[date_col].notna()
    if missing.any():
        dates.loc[missing] = df.loc[missing,date_col].map(
            lambda value: pd.to_datetime(value,errors="coerce",utc=True))
    dates = dates.dt.tz_localize(None)
    # The 2019-20 regular season resumed in the summer bubble.
    upper = f"{end}-10-01" if start == 2019 else f"{end}-07-01"
    mask = dates.ge(f"{start}-10-01") & dates.lt(upper)
    if game_type is not None:
        mask &= df["gameType"].astype("string").str.strip().str.casefold().eq(game_type.casefold())
    rows = df.loc[mask].copy()
    rows["gameDate"] = dates.loc[mask]
    if game_type is not None:
        rows["gameType"] = game_type
    if "numMinutes" in rows:
        rows["numMinutes"] = convert_minutes(rows["numMinutes"])
    return rows

def _source(df, global_name, filename):
    if df is None:
        df = globals().get(global_name)
    return _load_win_shares_csv(filename) if df is None else df

def _key(values):
    return values.astype("string").str.strip().str.casefold()

def _normalized_id(values):
    """Match IDs represented as integers, floats, or zero-padded strings."""
    ids = values.astype("string").str.strip()
    digits = ids.str.fullmatch(r"[0-9]+(?:\.0+)?",na=False)
    canonical = (ids.str.replace(r"\.0+$","",regex=True)
                 .str.lstrip("0").replace("","0"))
    return ids.where(~digits,canonical)


def prepare_season_games(year, player_stats_df, team_stats_df, strict=False):
    """Return aligned player rows, team rows, and a game-coverage report.

    Keep only reciprocal, scored team games with positive player minutes for
    both teams. Exclude the entire game from BOTH dataframes when one side
    is missing, so league rates, player totals, team GP, BPM and VORP all use
    identical games. Unplayed schedule rows are simply ignored. A warning
    identifies incomplete recorded games; strict=True raises instead.
    """
    p = _season_rows(player_stats_df,year)
    t = _season_rows(team_stats_df,year)
    required_p = {"gameId","playerteamName","opponentteamName","numMinutes"}
    required_t = {"gameId","teamName","opponentTeamName","teamScore","opponentScore"}
    for label, cols, frame in (("Player",required_p,p),("Team",required_t,t)):
        missing = cols.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} statistics are missing: {sorted(missing)}")

    p["gameId"] = _normalized_id(p["gameId"])
    t["gameId"] = _normalized_id(t["gameId"])
    p = p.loc[p["gameId"].notna()].copy()
    t = t.loc[t["gameId"].notna()].copy()
    for frame, columns in ((p,("playerteamName","opponentteamName")),
                           (t,("teamName","opponentTeamName"))):
        for col in columns:
            frame[col] = frame[col].astype("string").str.strip()

    # Use game/team IDs to reconcile name variations across the two files.
    if "teamId" in t:
        names = t[["gameId","teamId","teamName"]].copy()
        names["teamId"] = _normalized_id(names["teamId"])
        names = names.dropna().drop_duplicates()
        if not names.duplicated(["gameId","teamId"]).any():
            lookup = names.set_index(["gameId","teamId"])["teamName"]
            for frame, id_col, name_col in (
                (p,"playerteamId","playerteamName"),
                (p,"opponentteamId","opponentteamName"),
                (t,"opponentTeamId","opponentTeamName"),
            ):
                if id_col in frame:
                    index = pd.MultiIndex.from_arrays(
                        [frame["gameId"],_normalized_id(frame[id_col])])
                    resolved = pd.Series(lookup.reindex(index).to_numpy(),index=frame.index,dtype="string")
                    frame[name_col] = resolved.fillna(frame[name_col])

    t["_match_team"] = _key(t["teamName"])
    t["_match_opp"] = _key(t["opponentTeamName"])
    if t.duplicated(["gameId","_match_team"]).any():
        duplicates = t.loc[t.duplicated(["gameId","_match_team"],keep=False),"gameId"].unique()
        raise ValueError(f"Duplicate team-game rows: {list(duplicates[:10])}. Deduplicate the team CSV.")
    t["_score"] = pd.to_numeric(t["teamScore"],errors="coerce")
    t["_opp_score"] = pd.to_numeric(t["opponentScore"],errors="coerce")
    p["_match_team"] = _key(p["playerteamName"])
    played = p.loc[p["numMinutes"].gt(0)]
    mins = played.groupby(["gameId","_match_team"])["numMinutes"].sum()
    team_index = pd.MultiIndex.from_arrays([t["gameId"],t["_match_team"]])
    t["_player_minutes"] = mins.reindex(team_index).to_numpy()
    # Each game must have precisely two reciprocal rows and consistent scores.
    other = t[["gameId","_match_team","_match_opp","_score","_opp_score"]].rename(
        columns={"_match_team":"_match_opp","_match_opp":"_back_team",
                 "_score":"_back_score","_opp_score":"_back_opp_score"})
    paired = t.merge(other,on=["gameId","_match_opp"],how="left",validate="many_to_one")
    paired["_valid"] = (
        paired["_match_team"].notna() & paired["_match_opp"].notna()
        & paired["_match_team"].eq(paired["_back_team"])
        & paired["_match_team"].ne(paired["_match_opp"])
        & paired["_score"].gt(0) & paired["_opp_score"].gt(0)
        & paired["_score"].ne(paired["_opp_score"])
        & paired["_score"].eq(paired["_back_opp_score"])
        & paired["_opp_score"].eq(paired["_back_score"])
        & paired["_player_minutes"].gt(0)
    ).fillna(False)
    checks = paired.groupby("gameId")["_valid"].agg(["size","all"])
    candidate = set(checks.index[checks["size"].eq(2)&checks["all"]])
    # Reject games containing an active third player team / wrong team names.
    pkeys = played[["gameId","_match_team"]].drop_duplicates()
    tkeys = t[["gameId","_match_team"]]
    unmatched = pkeys.merge(tkeys,on=["gameId","_match_team"],how="left",indicator=True)
    candidate -= set(unmatched.loc[unmatched["_merge"].eq("left_only"),"gameId"])
    all_games = set(p["gameId"]) | set(t["gameId"])
    recorded = (set(played["gameId"]) | set(t.loc[
        t["_score"].gt(0)|t["_opp_score"].gt(0),"gameId"]))
    excluded = sorted(recorded - candidate)
    unplayed = sorted(all_games - recorded)
    report = {
        "games_used":len(candidate),
        "excluded_incomplete_games":len(excluded),
        "excluded_game_ids":excluded,
        "ignored_unplayed_games":len(unplayed),
    }
    if excluded:
        message = (f"{year}: excluded {len(excluded)} incomplete recorded game(s) "
                   f"from both player and team data; using {len(candidate)} matched game(s). "
                   f"Example game IDs: {excluded[:10]}.")
        if strict:
            raise ValueError(message)
        warnings.warn(message+" See result.attrs['game_coverage'] for season BPM, VORP and efficiency.",RuntimeWarning,stacklevel=2)
    if not candidate:
        raise ValueError(f"No matched completed games with recorded player minutes for {year}. "
                         f"Coverage: {report}. Check gameId, team names/IDs and numMinutes.")
    p = p.loc[p["gameId"].isin(candidate)].drop(columns="_match_team")
    t = t.loc[t["gameId"].isin(candidate)].drop(columns=[
        "_match_team","_match_opp","_score","_opp_score","_player_minutes"])
    return p,t,report


def _ratio(n, d):
    return n / d if pd.notna(d) and d > 0 else np.nan

def _box_possessions(t, o):
    # Basketball-Reference's symmetric team possession estimate.
    def side(a, b):
        orb = a["reboundsOffensive"]
        drb = b["reboundsDefensive"]
        share = orb / (orb + drb) if orb + drb > 0 else 0
        return (a["fieldGoalsAttempted"] + .4*a["freeThrowsAttempted"]
                - 1.07*share*(a["fieldGoalsAttempted"]-a["fieldGoalsMade"])
                + a["turnovers"])
    return .5*(side(t,o)+side(o,t))

def _official_team_rows(teams, players):
    rows = teams.copy()
    # Some exports include team turnovers in turnovers, others separate them.
    if "turnoversTeam" in rows:
        p = players.assign(_team=_key(players["playerteamName"]))
        p["turnovers"] = pd.to_numeric(p["turnovers"], errors="coerce")
        pt = p.groupby(["gameId","_team"])["turnovers"].sum(min_count=1)
        ix = pd.MultiIndex.from_arrays([rows["gameId"],_key(rows["teamName"])])
        individual = pd.Series(pt.reindex(ix).to_numpy(), index=rows.index)
        tov = pd.to_numeric(rows["turnovers"], errors="coerce")
        extra = pd.to_numeric(rows["turnoversTeam"], errors="coerce").fillna(0)
        # Add the extra only when the player sum confirms it is not included.
        rows["turnovers"] = tov + extra.where(np.isclose(tov.astype(float), individual.astype(float), equal_nan=False),0)
    return rows

def _team_box_totals(rows):
    result = rows.select_dtypes(include="number").sum().to_dict()
    result["points"] = pd.to_numeric(rows["teamScore"], errors="raise").sum()
    if "reboundsDefensive" in rows:
        drb = pd.to_numeric(rows["reboundsDefensive"], errors="coerce")
        result["reboundsDefensive"] = drb.fillna(rows["reboundsTotal"] - rows["reboundsOffensive"]).sum()
    else:
        result["reboundsDefensive"] = result["reboundsTotal"] - result["reboundsOffensive"]
    return result

def _team_game_context(players, teams):
    """Paired team games with real on-court exposure when supplied."""
    t = teams.copy()
    t["_team"] = _key(t["teamName"])
    t["_opp"] = _key(t["opponentTeamName"])
    if t.duplicated(["gameId","_team"]).any():
        raise ValueError("Duplicate team-game rows; deduplicate your team CSV.")
    p = players.assign(_team=_key(players["playerteamName"]))
    mins = p.groupby(["gameId","_team"])["numMinutes"].sum()/5
    t = t.merge(mins.rename("_game_minutes"),on=["gameId","_team"],how="left",validate="one_to_one")
    if t["_game_minutes"].isna().any() or t["_game_minutes"].le(0).any():
        raise ValueError("Missing player minutes for one or more team games.")
    rows = t.merge(t,left_on=["gameId","_opp"],right_on=["gameId","_team"],suffixes=("","_o"),validate="one_to_one")
    if len(rows)!=len(t):
        raise ValueError("Team CSV must include both sides of every game.")
    boxcols = ["fieldGoalsAttempted","freeThrowsAttempted","fieldGoalsMade",
               "reboundsOffensive","reboundsDefensive","reboundsTotal","turnovers"]
    for c in boxcols:
        for suffix in ("","_o"):
            k=c+suffix
            if k not in rows and c=="reboundsDefensive":
                rows[k]=rows["reboundsTotal"+suffix]-rows["reboundsOffensive"+suffix]
            rows[k]=pd.to_numeric(rows[k],errors="coerce")
    def estimate(suf, other):
        orb=rows["reboundsOffensive"+suf]
        drb=rows["reboundsDefensive"+other]
        pct=orb.div((orb+drb).replace(0,np.nan)).fillna(0)
        return rows["fieldGoalsAttempted"+suf]+.4*rows["freeThrowsAttempted"+suf]-1.07*pct*(rows["fieldGoalsAttempted"+suf]-rows["fieldGoalsMade"+suf])+rows["turnovers"+suf]
    rows["_boxposs"]=(estimate("","_o")+estimate("_o",""))/2
    if "possessions" in rows:
        r=pd.to_numeric(rows["possessions"],errors="coerce")
        o=pd.to_numeric(rows["possessions_o"],errors="coerce")
        rows["_poss"] = ((r+o)/2).where(r.gt(0)&o.gt(0),rows["_boxposs"])
    else:
        rows["_poss"]=rows["_boxposs"]
    if rows["_poss"].isna().any() or rows["_poss"].le(0).any():
        raise ValueError("Missing or nonpositive team possessions.")
    return rows

def _player_game_exposure(played, context):
    p=played.copy()
    p["_team"]=_key(p["playerteamName"])
    c=context[["gameId","_team","_game_minutes","_poss"]]
    p=p.merge(c,on=["gameId","_team"],how="left",validate="many_to_one")
    if p["_poss"].isna().any():
        raise ValueError("Player games are missing from the team CSV.")
    fallback=p["_poss"]*p["numMinutes"]/p["_game_minutes"]
    if "possessions" in p:
        actual=pd.to_numeric(p["possessions"],errors="coerce")
        p["_onposs"]=actual.where(actual.gt(0)&actual.le(p["_poss"]*1.1),fallback)
    else:
        p["_onposs"]=fallback
    return p

def teamsOrtgDrtg(team_name, season, stats_df=None, _include_components=False, team_stats_df=None, use_recorded=False):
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
            "PlayerStatisticsExtended.csv",
        )

    stats_df = _season_rows(stats_df, season)
    if start_year < 1979:
        stats_df["threePointersMade"] = 0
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

        & (
            stats_df["playerteamName"].astype("string").str.casefold().eq(team_key)
            | stats_df["opponentteamName"].astype("string").str.casefold().eq(team_key)
        )
    ].copy()

    for col in cols:
        season_rows[col] = pd.to_numeric(season_rows[col], errors="coerce")
    optional_rating_cols = [
        "possessions",
        "offensiveRating",
        "estimatedOffensiveRating",
        "defensiveRating",
        "estimatedDefensiveRating",
    ]
    for col in optional_rating_cols:
        if col in season_rows.columns:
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
    if team_stats_df is not None:
        ts = _official_team_rows(_season_rows(team_stats_df, season), stats_df)
        tr = ts.loc[_key(ts["teamName"]).eq(team_key)]
        op = ts.loc[_key(ts["opponentTeamName"]).eq(team_key)]
        if set(tr["gameId"]) != set(op["gameId"]) or set(tr["gameId"]) != set(team_rows["gameId"]):
            raise ValueError("Incomplete or mismatched team/player game records.")
        for target, rows in ((T,tr),(O,op)):
            for col in cols:
                if col == "numMinutes":
                    continue
                source = "teamScore" if col == "points" else col
                if source in rows:
                    values = pd.to_numeric(rows[source],errors="coerce")
                    if values.notna().all():
                        target[col] = values.sum()

    played_rows = team_rows.loc[team_rows["numMinutes"].gt(0)]
    players = (
        played_rows.groupby(
            ["personId", "firstName", "lastName"], as_index=False
        )
        .agg({**{col: "sum" for col in cols}, "gameId": "nunique"})
        .rename(columns={"gameId": "GP"})
    )
    player_keys = ["personId", "firstName", "lastName"]
    if use_recorded and not _include_components and "possessions" in played_rows.columns:
        direct_possessions = (
            played_rows.groupby(player_keys)["possessions"]
            .sum(min_count=1)
            .rename("_directOffPoss")
        )
        players = players.merge(
            direct_possessions, on=player_keys, how="left", validate="one_to_one"
        )

        for source_col, output_col, weight_col in (
            ("offensiveRating", "_directORtg", "possessions"),
            ("estimatedOffensiveRating", "_estimatedORtg", "possessions"),
            ("defensiveRating", "_directDRtg", "numMinutes"),
            ("estimatedDefensiveRating", "_estimatedDRtg", "numMinutes"),
        ):
            if source_col not in played_rows.columns:
                continue
            valid_rows = played_rows.loc[
                played_rows[source_col].notna()
                & played_rows[weight_col].notna()
                & played_rows[weight_col].gt(0)
            ].copy()
            valid_rows["_weighted_rating"] = (
                valid_rows[source_col] * valid_rows[weight_col]
            )
            weighted = valid_rows.groupby(player_keys).agg(
                _weighted_rating=("_weighted_rating", "sum"),
                _rating_weight=(weight_col, "sum"),
            )
            weighted[output_col] = (
                weighted["_weighted_rating"] / weighted["_rating_weight"]
            )
            players = players.merge(
                weighted[[output_col]],
                left_on=player_keys,
                right_index=True,
                how="left",
                validate="one_to_one",
            )

    def div(n, d):
        return n / d if pd.notna(d) and d != 0 else 0.0

    team_orb_pct = div(
        T["reboundsOffensive"],
        T["reboundsOffensive"] + O["reboundsDefensive"],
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

    team_possessions = _box_possessions(T, O)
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
        direct_off_possessions = p.get("_directOffPoss")
        direct_ortg = p.get("_directORtg")
        estimated_ortg = p.get("_estimatedORtg")
        if (
            pd.notna(direct_off_possessions)
            and direct_off_possessions > 0
            and pd.notna(direct_ortg)
            and direct_ortg >= 0
        ):
            total_poss = direct_off_possessions
            ortg = direct_ortg
            points_produced = ortg * total_poss / 100
        elif (
            pd.notna(direct_off_possessions)
            and direct_off_possessions > 0
            and pd.notna(estimated_ortg)
            and estimated_ortg >= 0
        ):
            total_poss = direct_off_possessions
            ortg = estimated_ortg
            points_produced = ortg * total_poss / 100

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
        direct_drtg = p.get("_directDRtg")
        estimated_drtg = p.get("_estimatedDRtg")
        if pd.notna(direct_drtg) and direct_drtg >= 0:
            drtg = direct_drtg
        elif pd.notna(estimated_drtg) and estimated_drtg >= 0:
            drtg = estimated_drtg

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
    if _include_components:
        return ratings_df[
            [
                "personId", "player", "GP", "MP", "ORtg", "DRtg", "NetRtg",
                "PointsProduced", "OffPoss",
            ]
        ]
    return ratings_df[["player", "GP", "MP", "ORtg", "DRtg", "NetRtg"]].round(2)



def OrtgDrtgTeams(season, stats_df=None, team_stats_df=None):
    """Season team ratings per 100 symmetric box-score possessions.

    Supply the team Extended CSV for official box totals, including team
    turnovers; otherwise the player box scores are aggregated as a fallback.
    """
    p = _season_rows(_source(stats_df,"player_stats_df","PlayerStatisticsExtended.csv"),season)
    if p.empty:
        raise ValueError(f"No regular-season player statistics found for {season}.")
    if team_stats_df is None:
        team_stats_df = globals().get("team_stats_df")
    if team_stats_df is not None:
        t = _official_team_rows(_season_rows(team_stats_df,season),p)
    else:
        stats = ["points","fieldGoalsMade","fieldGoalsAttempted","freeThrowsAttempted",
                 "reboundsOffensive","reboundsDefensive","reboundsTotal","turnovers"]
        p[stats] = p[stats].apply(pd.to_numeric,errors="coerce")
        t = (p.groupby(["gameId","playerteamName","opponentteamName"],as_index=False)[stats]
             .sum().rename(columns={"playerteamName":"teamName","opponentteamName":"opponentTeamName","points":"teamScore"}))
    results = []
    for name, rows in t.groupby("teamName"):
        opp = t.loc[_key(t["opponentTeamName"]).eq(str(name).strip().casefold())]
        if set(rows["gameId"]) != set(opp["gameId"]):
            raise ValueError(f"Incomplete opponent data for {name}.")
        needed = ["teamScore","fieldGoalsMade","fieldGoalsAttempted","freeThrowsAttempted",
                  "reboundsOffensive","reboundsDefensive","reboundsTotal","turnovers"]
        rows = rows.copy()
        opp = opp.copy()
        rows[needed] = rows[needed].apply(pd.to_numeric,errors="raise")
        opp[needed] = opp[needed].apply(pd.to_numeric,errors="raise")
        T,O = _team_box_totals(rows),_team_box_totals(opp)
        poss = _box_possessions(T,O)
        if poss<=0:
            raise ValueError(f"Nonpositive team possessions for {name}.")
        offense,defense = 100*T["points"]/poss,100*O["points"]/poss
        results.append({"team":name,"GP":rows["gameId"].nunique(),"ORtg":offense,
                        "DRtg":defense,"NetRtg":offense-defense})
    return pd.DataFrame(results).round(2).sort_values("ORtg",ascending=False).reset_index(drop=True)


def _bpm_possessions(rows):
    import pandas as pd

    if "possessions" in rows.columns:
        possessions = pd.to_numeric(rows["possessions"], errors="coerce")
        if (
            not possessions.empty
            and possessions.notna().all()
            and possessions.ge(0).all()
            and possessions.sum() > 0
        ):
            return possessions.sum()

    required = {
        "fieldGoalsAttempted", "freeThrowsAttempted",
        "reboundsOffensive", "turnovers",
    }
    if not required.issubset(rows.columns):
        return None
    totals = rows[list(required)].apply(pd.to_numeric, errors="coerce")
    if totals.isna().any().any():
        return None
    team_turnovers = (
        pd.to_numeric(rows["turnoversTeam"], errors="coerce").fillna(0)
        if "turnoversTeam" in rows.columns
        else 0
    )
    possessions = (
        totals["fieldGoalsAttempted"]
        + 0.44 * totals["freeThrowsAttempted"]
        - totals["reboundsOffensive"]
        + totals["turnovers"]
        + team_turnovers
    ).sum()
    return possessions if possessions > 0 else None


def _prepare_bpm_data(
    team_name, season, stats_df=None, team_stats_df=None, players_df=None,
    _games_prepared=False
):
    import pandas as pd
    load_default_team_stats = team_stats_df is None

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
            "PlayerStatisticsExtended.csv",
        )
    if team_stats_df is None:
        team_stats_df = globals().get("team_stats_df")
    if team_stats_df is None and load_default_team_stats:
        team_stats_df = _load_win_shares_csv("TeamStatisticsExtended.csv")

    if _games_prepared:
        stats_df,team_stats_df = stats_df.copy(),team_stats_df.copy()
    elif team_stats_df is not None:
        stats_df,team_stats_df,_ = prepare_season_games(season,stats_df,team_stats_df)
    else:
        stats_df = _season_rows(stats_df, season)
    if start_year < 1979:
        stats_df["threePointersMade"] = 0
    if start_year < 1977 and "turnovers" not in stats_df:
        stats_df["turnovers"] = 0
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

    ].copy()
    for col in stat_cols:
        season_rows[col] = pd.to_numeric(season_rows[col], errors="coerce")

    played_rows = season_rows.loc[season_rows["numMinutes"].gt(0)]
    historical_turnover_season = 1974 <= start_year <= 1976
    target_played_rows = played_rows.loc[
        played_rows["playerteamName"].astype("string").str.casefold().eq(
            team_name.strip().casefold()
        )
    ]
    estimate_turnovers = historical_turnover_season and (
        target_played_rows["turnovers"].isna().any()
        or target_played_rows["turnovers"].fillna(0).eq(0).all()
    )
    missing_stats = [
        col for col in stat_cols
        if col != "numMinutes"
        and played_rows[col].isna().any()
        and not (col == "turnovers" and historical_turnover_season)
    ]
    if missing_stats:
        raise ValueError(
            f"BPM requires recorded box-score values for played rows; "
            f"missing values in: {sorted(missing_stats)}"
        )
    season_rows[stat_cols] = season_rows[stat_cols].fillna(0)
    if "startingPosition" in season_rows.columns:
        season_rows["startingPosition"] = (
            season_rows["startingPosition"].astype("string").str.strip().str.upper()
        )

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

    season_team_rows = None
    if estimate_turnovers and team_stats_df is None:
        team_stats_df = _load_win_shares_csv("TeamStatisticsExtended.csv")
    if team_stats_df is not None:
        required_team_cols = {"gameDate", "gameType", "gameId", "teamName"}
        missing_team_cols = required_team_cols.difference(team_stats_df.columns)
        if missing_team_cols:
            raise ValueError(
                f"Team statistics are missing columns: {sorted(missing_team_cols)}"
            )
        team_dates = pd.to_datetime(team_stats_df["gameDate"], errors="coerce")
        season_team_rows = team_stats_df.loc[
            (team_stats_df["gameType"] == "Regular Season")

        ].copy()
        for col in (
            "possessions", "fieldGoalsAttempted", "freeThrowsAttempted",
            "reboundsOffensive", "turnovers", "turnoversTeam",
            "offensiveRating", "estimatedOffensiveRating",
            "defensiveRating", "estimatedDefensiveRating",
            "netRating", "estimatedNetRating",
        ):
            if col in season_team_rows.columns:
                season_team_rows[col] = pd.to_numeric(
                    season_team_rows[col], errors="coerce"
                )
        team_advanced_rows = season_team_rows.loc[
            season_team_rows["teamName"].astype("string").str.casefold().eq(team_key)
        ]
        if team_advanced_rows.empty:
            raise ValueError(
                f"No {team_name} team statistics found for {season}."
            )

    if estimate_turnovers:
        if season_team_rows is None:
            raise ValueError(
                "Team statistics are required to estimate 1974-77 BPM turnovers."
            )
        team_advanced_rows = season_team_rows.loc[
            season_team_rows["teamName"].astype("string").str.casefold().eq(team_key)
        ]
        team_possessions = _bpm_possessions(team_advanced_rows)
        if team_possessions is None:
            raise ValueError(
                f"Team possessions are unavailable to estimate BPM turnovers "
                f"for {team_name} in {season}."
            )
        if players_df is None:
            players_df = _load_win_shares_csv("Players.csv")
        required_bio_cols = {"personId", "birthDate"}
        missing_bio_cols = required_bio_cols.difference(players_df.columns)
        if missing_bio_cols:
            raise ValueError(
                f"Player biographical data are missing columns: "
                f"{sorted(missing_bio_cols)}"
            )
        bio = players_df[["personId", "birthDate"]].copy()
        bio["_person_key"] = pd.to_numeric(
            bio["personId"], errors="coerce"
        ).astype("Int64")
        bio["birthDate"] = pd.to_datetime(bio["birthDate"], errors="coerce")
        age_date = pd.Timestamp(year=end_year, month=2, day=1)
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
        age_by_person = (
            bio.dropna(subset=["_person_key", "birthDate"])
            .drop_duplicates("_person_key", keep="last")
            .set_index("_person_key")["age"]
        )
        player_keys = pd.to_numeric(players["personId"], errors="coerce").astype(
            "Int64"
        )
        ages = player_keys.map(age_by_person)
        if ages.isna().any():
            missing_ids = player_keys.loc[ages.isna()].dropna().astype(int).tolist()
            raise ValueError(
                f"Birth dates are missing for players needed to estimate BPM "
                f"turnovers: {missing_ids}"
            )
        player_possessions = team_possessions * players["numMinutes"] / (team_rows["numMinutes"].sum()/5)
        per_100 = {
            col: players[col] * 100 / player_possessions
            for col in (
                "points", "reboundsTotal", "fieldGoalsAttempted",
                "freeThrowsAttempted", "assists", "foulsPersonal",
            )
        }
        estimated_turnovers_per_100 = (
            4.1119
            - 0.0191 * ages
            - 0.0519 * (start_year % 100)
            - 0.0494 * per_100["points"]
            + 0.0442 * per_100["reboundsTotal"]
            + 0.0957 * per_100["fieldGoalsAttempted"]
            + 0.2056 * per_100["freeThrowsAttempted"]
            + 0.2216 * per_100["assists"]
            + 0.1972 * per_100["foulsPersonal"]
        ).clip(lower=0)
        players["turnovers"] = estimated_turnovers_per_100 * (
            player_possessions / 100
        )

    return {
        "season_rows": season_rows,
        "season_team_rows": season_team_rows,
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
        team_target
        - sum(value * weight for value, weight in zip(values, weights))
    ) / total_weight


def _bpm_interpolate(position, position_one, position_five):
    return position_one + (position_five - position_one) * (position - 1) / 4


def BPM(
    team_name, season, stats_df=None, team_stats_df=None, players_df=None,
    _include_components=False, _games_prepared=False
):
    """Estimate season BPM 2.0, OBPM, and DBPM for a team's players.

    Uses the published BPM 2.0 box-score coefficients and position/role
    regressions, including a 50-minute prior for role and recorded starting
    position when available. Pass full-league extended player/team data to use
    recorded possession exposure and possession-based team ratings; base box
    scores remain supported.
    Missing 1974-77 turnovers use the published regression and require player
    birth dates. The source data lacks average in-game lead, so the team
    adjustment cannot make Basketball-Reference's lead correction.
    """
    import pandas as pd

    data = _prepare_bpm_data(
        team_name, season, stats_df, team_stats_df, players_df,
        _games_prepared=_games_prepared
    )
    team = data["team_totals"]
    opponent = data["opponent_totals"]
    played_rows = data["team_rows"].loc[data["team_rows"]["numMinutes"].gt(0)]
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

    advanced_rows = data["season_team_rows"]
    if advanced_rows is not None:
        advanced_rows = _official_team_rows(advanced_rows, data["season_rows"])
        context = _team_game_context(data["season_rows"], advanced_rows)
        team_context = context.loc[context["_team"].eq(team_name.strip().casefold())]
        team_possessions = team_context["_poss"].sum()
        league_possessions = context["_poss"].sum()
        team_ortg = 100*team_context["teamScore"].astype(float).sum()/team_possessions
        team_drtg = 100*team_context["opponentScore"].astype(float).sum()/team_possessions
        team_net_rating = team_ortg-team_drtg
        league_ortg = 100*context["teamScore"].astype(float).sum()/league_possessions
        played_rows = _player_game_exposure(played_rows,context)
        exposure = played_rows.groupby("personId")["_onposs"].sum()
        players["_onposs"] = players["personId"].map(exposure)
    else:
        players["_onposs"] = team_possessions * players["numMinutes"]/(team["numMinutes"]/5)
    if players["_onposs"].isna().any() or players["_onposs"].le(0).any():
        raise ValueError("Cannot estimate player on-court possessions.")
    team_points_per_shot = team["points"] / team_shot_attempts
    league_points_per_shot = league["points"] / league_shot_attempts
    # League-season shot efficiency is a proxy for the published regression baseline.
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
    position_by_person = {}
    if "startingPosition" in played_rows.columns:
        position_values = {
            "PG": 1.0, "POINT GUARD": 1.0,
            "SG": 2.0, "SHOOTING GUARD": 2.0,
            "SF": 3.0, "SMALL FORWARD": 3.0,
            "PF": 4.0, "POWER FORWARD": 4.0,
            "C": 5.0, "CENTER": 5.0,
        }
        for person_id, rows in played_rows.groupby("personId"):
            listed_positions = rows["startingPosition"].dropna()
            if not listed_positions.empty:
                most_common = listed_positions.value_counts().index[0]
                if most_common in position_values:
                    position_by_person[person_id] = position_values[most_common]
    for player in players.to_dict("records"):
        minutes = player["numMinutes"]
        share = minutes / (team_minutes/5)
        estimated_position = (
            2.130
            + 8.668 * _bpm_div(player["reboundsTotal"], team["reboundsTotal"] * share)
            - 2.486 * _bpm_div(player["steals"], team["steals"] * share)
            + 0.992 * _bpm_div(player["foulsPersonal"], team["foulsPersonal"] * share)
            - 3.536 * _bpm_div(player["assists"], team_assists * share)
            + 1.667 * _bpm_div(player["blocks"], team["blocks"] * share)
        )
        listed_position = position_by_person.get(player["personId"], 3.0)
        raw_positions.append(
            (estimated_position * minutes + listed_position * 50)
            / (minutes + 50)
        )
        player_shot_attempts = (
            player["fieldGoalsAttempted"] + 0.44 * player["freeThrowsAttempted"]
        )
        player_threshold_points = player["points"] - (
            team_points_per_shot - 0.33
        ) * player_shot_attempts
        estimated_role = (
            6.0
            - 6.642 * _bpm_div(player["assists"], team_assists * share)
            - 8.544 * _bpm_div(player_threshold_points, team_threshold_points * share)
        )
        raw_roles.append(
            (estimated_role * minutes + 4.0 * 50) / (minutes + 50)
        )

    positions = _center_bpm_estimates(raw_positions, weights, 1.0, 5.0, 3.0)
    roles = _center_bpm_estimates(raw_roles, weights, 1.0, 5.0, 3.0)
    raw_bpm = []
    raw_obpm = []

    for player, position, role in zip(players.to_dict("records"), positions, roles):
        per_100 = {
            col: player[col] * 100 / player["_onposs"]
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

    weights = (5*players["_onposs"]/players["_onposs"].sum()).tolist()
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
    if _include_components:
        results["personId"] = players["personId"]
        results["Minutes"] = players["numMinutes"]
        results["GP"] = players["GP"]
        results["PossessionShare"] = weights
        results["TeamGames"] = data["team_rows"]["gameId"].nunique()
        return results
    return results.round({"BPM": 2, "OBPM": 2, "DBPM": 2})



def VORP(team_name, season, stats_df=None, team_stats_df=None, players_df=None):
    """Estimate VORP from the unrounded BPM and share of on-court possessions."""
    b = BPM(team_name,season,stats_df,team_stats_df,players_df,_include_components=True)
    b["VORP"] = (b["BPM"]+2)*b["PossessionShare"]*b["TeamGames"]/82
    return b[["player","VORP","Minutes","BPM"]].round({"VORP":2,"Minutes":1,"BPM":2})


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
        stats_df = _source(None,"player_stats_df","PlayerStatisticsExtended.csv")
    if team_stats_df is None:
        team_stats_df = _source(None,"team_stats_df","TeamStatisticsExtended.csv")

    stats_df = _season_rows(stats_df, season)
    team_stats_df = _season_rows(team_stats_df, season)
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
    for col in ("possessions", "pace", "estimatedPace"):
        if col in team_rows_all.columns:
            team_rows_all[col] = pd.to_numeric(
                team_rows_all[col], errors="coerce"
            )

    if start_year >= 1979:
        required = set(player_stat_cols)
    elif start_year >= 1977:
        required = set(player_stat_cols)-{"threePointersMade"}
    else:
        required = set()
    played = player_rows["numMinutes"].gt(0)
    missing = [c for c in required if c not in stats_df or player_rows.loc[played,c].isna().any()]
    if missing:
        raise ValueError(f"Missing recorded player box-score statistics: {missing}")
    if start_year < 1979:
        player_rows["threePointersMade"] = 0
    player_rows[player_stat_cols] = player_rows[player_stat_cols].fillna(0)
    if start_year >= 1977:
        team_rows_all = _official_team_rows(team_rows_all, player_rows)
        # Already normalized above; avoid adding them a second time.
        team_rows_all["turnoversTeam"] = 0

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
    if start_year >= 1951:
        active_rows = active_rows.loc[active_rows["numMinutes"].gt(0)]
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
    import pandas as pd

    if "possessions" in team_rows.columns:
        recorded = pd.to_numeric(team_rows["possessions"], errors="coerce")
        if (
            not recorded.empty
            and recorded.notna().all()
            and recorded.ge(0).all()
            and recorded.sum() > 0
        ):
            return recorded.sum()
    return (
        team_rows["fieldGoalsAttempted"].sum()
        + 0.44 * team_rows["freeThrowsAttempted"].sum()
        - team_rows["reboundsOffensive"].sum()
        + team_rows["turnovers"].sum()
        + team_rows["turnoversTeam"].sum()
    )


def _win_shares_pace(team_rows, fallback):
    import pandas as pd

    for col in ("pace", "estimatedPace"):
        if col not in team_rows.columns:
            continue
        recorded = pd.to_numeric(team_rows[col], errors="coerce")
        if (
            not recorded.empty
            and recorded.notna().all()
            and recorded.gt(0).all()
        ):
            return recorded.mean()
    return fallback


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
    team_name, season, stats_df=None, team_stats_df=None, players_df=None, _include_details=False
):
    """Calculate era-specific Win Shares from player and team box scores.

    Use Oliver ratings and individual possessions, never on-court ratings.
    """
    import pandas as pd

    data = _prepare_win_shares_data(team_name, season, stats_df, team_stats_df)
    start_year = data["start_year"]
    players = data["players"]
    team = data["team_totals"]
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
            team_stats_df=data["season_team_rows"],
            use_recorded=False,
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
        # Use matching possession definitions for league pace, team DRtg and DWS.
        contexts = []
        for _, tr in league_rows.groupby("teamName"):
            op = league_rows.loc[_key(league_rows["opponentTeamName"]).eq(str(tr["teamName"].iloc[0]).strip().casefold())]
            if set(tr["gameId"]) != set(op["gameId"]):
                raise ValueError("Incomplete team/opponent games.")
            poss = _box_possessions(_team_box_totals(tr), _team_box_totals(op))
            key = str(tr["teamName"].iloc[0]).strip().casefold()
            minutes = data["season_player_rows"].loc[_key(data["season_player_rows"]["playerteamName"]).eq(key),"numMinutes"].sum()
            if poss <= 0 or minutes <= 0:
                raise ValueError("Missing season possessions or minutes.")
            contexts.append((key,poss,minutes,len(tr),tr["teamScore"].sum()))
        lg_poss = sum(c[1] for c in contexts)
        lg_minutes = sum(c[2] for c in contexts)
        lg_games = sum(c[3] for c in contexts)
        lg_points = sum(c[4] for c in contexts)
        league_ppp = lg_points/lg_poss
        league_points_per_game = lg_points/lg_games
        league_pace = 240*lg_poss/lg_minutes
        key = team_name.strip().casefold()
        _, team_defensive_possessions, team_minutes, _, _ = next(c for c in contexts if c[0]==key)
        team_pace = 240*team_defensive_possessions/team_minutes
        marginal_points_per_win = .32*league_points_per_game*team_pace/league_pace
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
    if _include_details:
        results["GP"] = players["GP"]
        results["MP"] = players["numMinutes"]
        if start_year >= 1973:
            results["PointsProduced"] = players["PointsProduced"]
            results["OffPoss"] = players["OffPoss"]
            results["DRtg"] = players["DRtg"]
            results["ORtg"] = 100*players["PointsProduced"].div(players["OffPoss"].replace(0,np.nan))
        return results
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



def PER(team_name, season, stats_df=None, team_stats_df=None, _include_season=False):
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
        league_player_turnovers = data["season_player_rows"]["turnovers"].sum()
        league_possessions = (
            league["fieldGoalsAttempted"] - league["reboundsOffensive"]
            + league_player_turnovers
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
            "pace": _win_shares_pace(
                rows,
                _win_shares_possessions(rows) / rows["gameId"].nunique(),
            ),
        }

    league_points_per_game = league["teamScore"] / league_team_games
    league_pace = (
        _win_shares_pace(
            team_stat_rows,
            _win_shares_possessions(team_stat_rows) / league_team_games,
        )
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
            pace_adjustment = league_pace / team["pace"]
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

    if _include_season:
        all_players = players.copy()
        all_players["PER"] = [
            team_aper[(str(row.playerteamName).casefold(), row.personId, row.firstName, row.lastName)]
            * (15 / league_adjusted_per) for row in all_players.itertuples(index=False)
        ]
        gp = (active_rows.groupby(["playerteamName","personId","firstName","lastName"])["gameId"]
              .nunique().rename("Games Played").reset_index())
        all_players = all_players.merge(gp, on=["playerteamName","personId","firstName","lastName"], validate="one_to_one")
        all_players["Player"] = all_players["firstName"].astype(str) + " " + all_players["lastName"].astype(str)
        return (all_players.rename(columns={"playerteamName":"Team","numMinutes":"Minutes"})
                [["personId","Player","Team","Games Played","Minutes","PER"]]
                .sort_values("PER",ascending=False).reset_index(drop=True))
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


def GameScore(team_name, season, stats_df=None, _include_details=False):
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
        stats_df = _load_win_shares_csv("PlayerStatisticsExtended.csv")

    stats_df = _season_rows(stats_df, season)
    identity_cols = {
        "gameDate", "gameType", "gameId", "personId", "firstName",
        "lastName", "playerteamName", "numMinutes",
    }
    required_stats = {
        "points", "fieldGoalsMade", "fieldGoalsAttempted",
        "freeThrowsAttempted", "freeThrowsMade", "assists", "foulsPersonal",
        "reboundsOffensive", "reboundsDefensive", "steals", "blocks", "turnovers",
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
    if start_year < 1977:
        raise ValueError("Full Game Score requires recorded player turnovers (1977-78 onward).")

    rows = rows.loc[_key(rows["playerteamName"]).eq(team_name.strip().casefold()) & rows["numMinutes"].gt(0)].copy()
    if rows[list(required_stats)].isna().any().any():
        raise ValueError("Missing Game Score box-score values in played games.")
    if rows.duplicated(["personId","gameId"]).any():
        raise ValueError("Duplicate player-game records.")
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
        .agg(GameScore=("GameScore", "mean"), **{"Games Played":("gameId","nunique"),"Minutes":("numMinutes","sum")})
    )
    players["player"] = (
        players["firstName"].astype(str) + " " + players["lastName"].astype(str)
    )
    columns = ["personId","player","Games Played","Minutes","GameScore"] if _include_details else ["player","GameScore"]
    return (
        players[columns]
        .sort_values("GameScore", ascending=False, kind="mergesort")
        .reset_index(drop=True)
        .round({} if _include_details else {"GameScore": 2})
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
    team_name, season, stats_df=None, team_stats_df=None, _include_details=False,
    strict=False, _games_prepared=False
):
    """Calculate per-player season rates using matched games; unavailable rates are NaN."""
    import math
    import pandas as pd

    if stats_df is None:
        stats_df = globals().get("player_stats_df")
    if stats_df is None:
        stats_df = _load_win_shares_csv("PlayerStatisticsExtended.csv")
    if team_stats_df is None:
        team_stats_df = globals().get("team_stats_df")
    if team_stats_df is None:
        team_stats_df = _load_win_shares_csv("TeamStatisticsExtended.csv")

    coverage = None
    if not _games_prepared:
        stats_df,team_stats_df,coverage = prepare_season_games(
            season,stats_df,team_stats_df,strict=strict
        )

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
        if denominator <= 0 or not math.isfinite(denominator):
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
            field_goal_attempts + 0.44 * free_throw_attempts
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
            "FTA/FGA": ratio(free_throw_attempts, field_goal_attempts),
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
                ratio(turnovers, efficiency_attempts + turnovers)
                if turnover_stats_available else float("nan")
            ),
        })

    result = pd.DataFrame(results)
    # Use existing player-game advanced rates for on-court rebound and assist
    # percentages; weight by estimated opportunities, not games or equal averages.
    # Keep eFG/TS/FTR/TOV as ratios of season totals, since their exact
    # denominators are known and NBA advanced TOV% has a different definition.
    if start_year >= 1977:
        ctx = _team_game_context(data["season_player_rows"], data["season_team_rows"])
        active = data["player_team_rows"].loc[data["player_team_rows"]["numMinutes"].gt(0)]
        exp = _player_game_exposure(active, ctx)
        cols = ["gameId","_team","_game_minutes","reboundsOffensive","reboundsDefensive","reboundsTotal",
                "reboundsOffensive_o","reboundsDefensive_o","reboundsTotal_o",
                "fieldGoalsMade","fieldGoalsAttempted_o"]
        c = ctx[cols].rename(columns={col:"_tm_"+col for col in cols if col not in ("gameId","_team")})
        exp = exp.merge(c,on=["gameId","_team"],validate="many_to_one")
        share = exp["numMinutes"]/exp["_tm__game_minutes"]
        weights = {
            "ORB%":share*(exp["_tm_reboundsOffensive"]+exp["_tm_reboundsDefensive_o"]),
            "DRB%":share*(exp["_tm_reboundsDefensive"]+exp["_tm_reboundsOffensive_o"]),
            "TRB%":share*(exp["_tm_reboundsTotal"]+exp["_tm_reboundsTotal_o"]),
            "pAST%":(share*exp["_tm_fieldGoalsMade"]-exp["fieldGoalsMade"]).clip(lower=0),
        }
        for output, source, numerator in (
            ("ORB%","offensiveReboundPercentage","reboundsOffensive"),
            ("DRB%","defensiveReboundPercentage","reboundsDefensive"),
            ("TRB%","reboundPercentage","reboundsTotal"),
            ("pAST%","assistPercentage","assists"),
        ):
            w=weights[output]
            actual = pd.to_numeric(exp[source],errors="coerce") if source in exp else pd.Series(np.nan,index=exp.index)
            # Extended NBA rate fields are fractions; tolerate percentage points
            # when a column contains values above 1.
            if actual.gt(1).any():
                actual=actual/100
            actual=actual.where(actual.between(0,1))
            # Recover the exact opportunity denominator where possible.
            n=pd.to_numeric(exp[numerator],errors="coerce").astype(float)
            actual=actual.where(~((n.gt(0)&actual.eq(0))|(n.eq(0)&actual.gt(0))))
            w=(n/actual.replace(0,np.nan)).where(actual.gt(0)&n.gt(0),w)
            num=n.where(actual.isna(),actual*w)
            agg=pd.DataFrame({"id":exp["personId"],"n":num,"d":w}).groupby("id").sum()
            rate=agg["n"].div(agg["d"].replace(0,np.nan))
            result[output]=players["personId"].map(rate)
        summed=exp.groupby("personId").agg(ast=("assists","sum"),stl=("steals","sum"),poss=("_onposs","sum"))
        result["AST/p%"]=players["personId"].map(summed["ast"]/summed["poss"])
        result["STL%"]=players["personId"].map(summed["stl"]/summed["poss"])
    if start_year >= 1977:
        result["USG%"] = [
            ratio(p["fieldGoalsAttempted"]+.44*p["freeThrowsAttempted"]+p["turnovers"],
                  p["numMinutes"]/team_minutes_per_five*(team_totals["fieldGoalsAttempted"]+.44*team_totals["freeThrowsAttempted"]+team_totals["turnovers"]))
            for p in players.to_dict("records")]
    else:
        result["USG%"]=np.nan
    # Preserve existing fraction-valued public outputs. Season output is raw.
    if _include_details:
        result.insert(0,"personId",players["personId"])
        result.insert(2,"Games Played",players["GP"])
        result.insert(3,"Minutes",players["numMinutes"])
    else:
        result = result.round(4)
    if coverage is not None:
        result.attrs["game_coverage"] = coverage
    return result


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








import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. GENERAL HELPER FUNCTIONS
# --------------------------------------------------

def filter_season(df, year):
    """Filter to calendar season, including postseason; regular-season metrics use _season_rows."""
    return _season_rows(df,year,game_type=None)


def safe_divide(numerator, denominator, default=0):
    """Prevents division-by-zero errors."""
    if denominator == 0 or pd.isna(denominator):
        return default

    return numerator / denominator


def sum_stats(df, columns):
    """Returns totals for the requested statistical columns."""
    return {
        col: pd.to_numeric(df[col], errors="coerce").fillna(0).sum()
        for col in columns
    }


def get_player_totals(player_df):
    """Aggregates individual player statistics for a season."""

    columns = [
        "points",
        "assists",
        "reboundsTotal",
        "reboundsOffensive",
        "reboundsDefensive",
        "fieldGoalsMade",
        "fieldGoalsAttempted",
        "threePointersMade",
        "freeThrowsMade",
        "freeThrowsAttempted",
        "steals",
        "blocks",
        "turnovers",
        "foulsPersonal",
        "numMinutes"
    ]

    totals = sum_stats(player_df, columns)

    totals["gamesPlayed"] = player_df["gameId"].nunique()

    totals["playerName"] = (
        player_df["firstName"].iloc[0]
        + " "
        + player_df["lastName"].iloc[0]
    )

    return totals


# --------------------------------------------------
# 2. CALCULATE LEAGUE ADVANCED VALUES
# --------------------------------------------------

def calculate_league_values(league_stats, season_start):

    columns = [
        "teamScore",
        "assists",
        "fieldGoalsMade",
        "fieldGoalsAttempted",
        "freeThrowsMade",
        "freeThrowsAttempted",
        "reboundsTotal",
        "reboundsOffensive",
        "turnovers",
        "foulsPersonal"
    ]

    lg = sum_stats(league_stats, columns)

    # Historical adjustments
    if season_start < 1973:
        lg["reboundsOffensive"] = 0

    if season_start < 1977:
        lg["turnovers"] = 0

    # VOP
    if season_start < 1973:
        vop = 1
        drb_percent = 0.7

    else:
        vop = safe_divide(
            lg["teamScore"],
            (
                lg["fieldGoalsAttempted"]
                - lg["reboundsOffensive"]
                + lg["turnovers"]
                + 0.44 * lg["freeThrowsAttempted"]
            )
        )

        drb_percent = safe_divide(
            lg["reboundsTotal"] - lg["reboundsOffensive"],
            lg["reboundsTotal"]
        )

    # Factor
    factor = (
        (2 / 3)
        - safe_divide(
            0.5 * safe_divide(
                lg["assists"],
                lg["fieldGoalsMade"]
            ),
            2 * safe_divide(
                lg["fieldGoalsMade"],
                lg["freeThrowsMade"]
            )
        )
    )

    return {
        "VOP": vop,
        "DRB_percent": drb_percent,
        "factor": factor,
        "lg_FT": lg["freeThrowsMade"],
        "lg_FTA": lg["freeThrowsAttempted"],
        "lg_PF": lg["foulsPersonal"]
    }


# --------------------------------------------------
# 3. CALCULATE PLAYER UNADJUSTED PER
# --------------------------------------------------

def calculate_uper(player, team, league, season_start):

    # Player statistics
    FG = player["fieldGoalsMade"]
    FGA = player["fieldGoalsAttempted"]
    THREE_P = player["threePointersMade"]

    AST = player["assists"]
    FT = player["freeThrowsMade"]
    FTA = player["freeThrowsAttempted"]

    TOV = player["turnovers"]
    DRB = player["reboundsDefensive"]
    TRB = player["reboundsTotal"]
    ORB = player["reboundsOffensive"]

    STL = player["steals"]
    BLK = player["blocks"]
    PF = player["foulsPersonal"]

    MP = player["numMinutes"]

    # Team statistics
    team_AST = team["assists"]
    team_FG = team["fieldGoalsMade"]

    # League statistics
    VOP = league["VOP"]
    DRB_percent = league["DRB_percent"]
    factor = league["factor"]

    lg_FT = league["lg_FT"]
    lg_FTA = league["lg_FTA"]
    lg_PF = league["lg_PF"]

    # Historical missing-stat adjustments
    if season_start < 1979:
        THREE_P = 0

    if season_start < 1977:
        TOV = 0

    if season_start < 1973:
        STL = 0
        BLK = 0
        ORB = 0.3 * TRB

    if MP <= 0:
        return 0

    # PER formula
    uper = (
        THREE_P

        + (2 / 3) * AST

        + (
            2 - factor * safe_divide(team_AST, team_FG)
        ) * FG

        + (
            FT * 0.5 * (
                1
                + (1 - safe_divide(team_AST, team_FG))
                + (2 / 3) * safe_divide(team_AST, team_FG)
            )
        )

        - VOP * TOV

        - VOP * DRB_percent * (FGA - FG)

        - (
            VOP * 0.44
            * (0.44 + (0.56 * DRB_percent))
            * (FTA - FT)
        )

        + VOP * (1 - DRB_percent) * (TRB - ORB)

        + VOP * DRB_percent * ORB

        + VOP * STL

        + VOP * DRB_percent * BLK

        - PF * (
            safe_divide(lg_FT, lg_PF)
            - 0.44 * safe_divide(lg_FTA, lg_PF) * VOP
        )
    )

    return uper / MP


# --------------------------------------------------
# 4. CALCULATE TEAM AND LEAGUE PACE ADJUSTMENTS
# --------------------------------------------------

def calculate_pace_adjustment(team_stats, league_stats, season_start):

    # Estimate pace before 1973-74
    if season_start < 1973:

        team_ppg = team_stats["teamScore"]
        opponent_ppg = team_stats["opponentScore"]

        league_ppg = league_stats["teamScore"].mean()

        return safe_divide(
            2 * league_ppg,
            team_ppg + opponent_ppg,
            default=1
        )

    # Actual pace adjustment
    league_pace = league_stats["pace"].mean()
    team_pace = team_stats["pace"]

    return safe_divide(
        league_pace,
        team_pace,
        default=1
    )



def get_season_per(year, player_stats_df, team_stats_df, game_type=None):
    """All player-team PER stints; minutes-weighted league PER equals 15."""
    if game_type not in (None, "Regular Season"):
        raise ValueError("Use Regular Season for comparable PER.")
    p = _season_rows(player_stats_df,year)
    t = _season_rows(team_stats_df,year)
    if p.empty or t.empty:
        raise ValueError(f"No regular-season statistics found for {year}.")
    return PER(t["teamName"].dropna().iloc[0],year,p,t,_include_season=True)


def convert_minutes(series):
    """Parse decimal minutes, MM:SS, HH:MM:SS and NBA ISO durations."""
    import re
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series,errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(0).clip(lower=0)

    def parse(value):
        if pd.isna(value):
            return 0.0
        value = str(value).strip()
        try:
            if value.upper().startswith("PT"):
                match = re.fullmatch(
                    r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?",
                    value.upper())
                if match is None:
                    return 0.0
                h,m,sec = [float(v or 0) for v in match.groups()]
                minutes = h*60+m+sec/60
            elif ":" in value:
                parts = [float(part) for part in value.split(":")]
                if len(parts)==2:
                    minutes = parts[0]+parts[1]/60
                elif len(parts)==3:
                    minutes = parts[0]*60+parts[1]+parts[2]/60
                else:
                    return 0.0
            else:
                minutes = float(value)
            return max(minutes,0.0) if np.isfinite(minutes) else 0.0
        except (ValueError,TypeError):
            return 0.0

    return series.map(parse).astype(float)


# --------------------------------------------------
# 2. HELPER: CALCULATE TEAM POSSESSIONS
# --------------------------------------------------

def get_team_possessions(team_df):
    """
    Uses the provided possessions column.
    Falls back to estimating possessions from box scores.
    """

    if "possessions" in team_df.columns:
        possessions = pd.to_numeric(
            team_df["possessions"], errors="coerce"
        )

        if possessions.notna().any():
            return possessions.fillna(0)

    return (
        pd.to_numeric(team_df["fieldGoalsAttempted"], errors="coerce").fillna(0)
        + 0.44 * pd.to_numeric(team_df["freeThrowsAttempted"], errors="coerce").fillna(0)
        - pd.to_numeric(team_df["reboundsOffensive"], errors="coerce").fillna(0)
        + pd.to_numeric(team_df["turnovers"], errors="coerce").fillna(0)
    )


# --------------------------------------------------
# 3. MAIN WIN SHARES FUNCTION
# --------------------------------------------------

def get_season_win_shares(year, player_stats_df, team_stats_df, game_type=None, players_df=None):
    """All regular-season player-team stints, with Games Played and raw WS."""
    if game_type not in (None,"Regular Season"):
        raise ValueError("Use Regular Season for comparable Win Shares.")
    p=_season_rows(player_stats_df,year)
    t=_season_rows(team_stats_df,year)
    if p.empty or t.empty:
        raise ValueError(f"No regular-season data for {year}.")
    out=[]
    for name in t["teamName"].dropna().unique():
        r=_calculate_win_shares(name,year,p,t,players_df,_include_details=True)
        r["Team"]=name
        out.append(r)
    r=pd.concat(out,ignore_index=True).rename(columns={"player":"Player","GP":"Games Played","WS":"Win Shares","MP":"Minutes"})
    r["WS/48"] = 48*r["Win Shares"].div(r["Minutes"].replace(0,np.nan))
    front = ["personId","Player","Team","Games Played","Minutes","OWS","DWS","Win Shares","WS/48"]
    return r[front+[c for c in r if c not in front]].sort_values("Win Shares",ascending=False).reset_index(drop=True)

def win_shares_team_check(year, player_stats_df, team_stats_df, players_df=None):
    """Compare summed unrounded player WS against actual wins (not forced equal)."""
    ws=get_season_win_shares(year,player_stats_df,team_stats_df,players_df=players_df)
    t=_season_rows(team_stats_df,year)
    t["_win"]=pd.to_numeric(t["teamScore"],errors="raise")>pd.to_numeric(t["opponentScore"],errors="raise")
    wins=t.groupby("teamName")["_win"].sum().rename("Team Wins")
    sums=ws.groupby("Team")[["OWS","DWS","Win Shares"]].sum()
    result=sums.join(wins,how="left")
    result["WS - Wins"]=result["Win Shares"]-result["Team Wins"]
    return result.reset_index().round(2)

def PlayerEfficiencyMetrics(team_name, season, stats_df=None, team_stats_df=None, strict=False):
    """All efficiency rates as fractions (0.55 = 55%) over matched games.

    FTR is FTM/FGA; FTA/FGA is the attempt rate. Recorded opportunity rates
    are used when valid. Pass strict=True to reject incomplete recorded games.
    """
    return _calculate_player_efficiency_metrics(team_name,season,stats_df,team_stats_df,strict=strict)

def UsagePercentage(team_name, season, stats_df=None, team_stats_df=None):
    return PlayerEfficiencyMetrics(team_name,season,stats_df,team_stats_df)[["player","USG%"]]

def get_season_game_score(year, player_stats_df):
    """Mean per-game Hollinger Game Score for each player-team stint."""
    p=_season_rows(player_stats_df,year)
    out=[]
    if p.empty:
        raise ValueError(f"No regular-season player data for {year}.")
    for team in p["playerteamName"].dropna().unique():
        r=GameScore(team,year,p,_include_details=True)
        r["Team"]=team
        out.append(r)
    return pd.concat(out,ignore_index=True).rename(columns={"player":"Player"})[["personId","Player","Team","Games Played","Minutes","GameScore"]].sort_values("GameScore",ascending=False).reset_index(drop=True)

def get_season_bpm(year, player_stats_df, team_stats_df, players_df=None, strict=False):
    """All player-team BPM, OBPM, DBPM and VORP stints using matched games.

    Excludes unfinished/unmatched games from both sources. Inspect
    result.attrs["game_coverage"], or pass strict=True to reject incomplete
    recorded games instead of returning partial-season estimates.
    """
    p,t,coverage = prepare_season_games(year,player_stats_df,team_stats_df,strict=strict)
    out=[]
    for team in p.loc[p["numMinutes"].gt(0),"playerteamName"].dropna().unique():
        r=BPM(team,year,p,t,players_df,_include_components=True,_games_prepared=True)
        r["VORP"]=(r["BPM"]+2)*r["PossessionShare"]*r["TeamGames"]/82
        r["Team"]=team
        out.append(r)
    r = pd.concat(out,ignore_index=True).rename(columns={"player":"Player","GP":"Games Played"})
    result = r[["personId","Player","Team","Games Played","Minutes","OBPM","DBPM","BPM","VORP"]].sort_values("BPM",ascending=False).reset_index(drop=True)
    result.attrs["game_coverage"] = coverage
    return result


def get_season_vorp(year, player_stats_df, team_stats_df, players_df=None, strict=False):
    """All player-team VORP stints. Shares BPM's completed-game coverage."""
    bpm = get_season_bpm(year,player_stats_df,team_stats_df,players_df,strict=strict)
    result = bpm.sort_values("VORP",ascending=False).reset_index(drop=True)
    result.attrs["game_coverage"] = bpm.attrs["game_coverage"]
    return result


def get_season_efficiency_metrics(year, player_stats_df, team_stats_df, strict=False):
    """All player-team efficiency rates over matched games, as fractions.

    Like BPM/VORP, excludes unfinished and incomplete games from both inputs.
    Inspect result.attrs["game_coverage"] for counts and omitted game IDs,
    or pass strict=True to reject incomplete recorded games instead.
    """
    p,t,coverage = prepare_season_games(year,player_stats_df,team_stats_df,strict=strict)
    out=[]
    for team in p.loc[p["numMinutes"].gt(0),"playerteamName"].dropna().unique():
        r=_calculate_player_efficiency_metrics(team,year,p,t,_include_details=True,_games_prepared=True)
        r["Team"]=team
        out.append(r)
    r = pd.concat(out,ignore_index=True).rename(columns={"player":"Player"})
    r["AST%"] = r["pAST%"]
    r["FTr"] = r["FTA/FGA"]
    front = ["personId","Player","Team","Games Played","Minutes"]
    result = r[front+[c for c in r if c not in front]]
    result.attrs["game_coverage"] = coverage
    return result


def get_season_ratings(year, player_stats_df, team_stats_df):
    """All player-team Oliver offensive, defensive and net rating stints.

    This deliberately does not use NBA's lineup-based player ratings, which
    measure a different quantity. The calculated ratings are used by WS.
    """
    p = _season_rows(player_stats_df,year)
    t = _season_rows(team_stats_df,year)
    if p.empty or t.empty:
        raise ValueError(f"No regular-season statistics found for {year}.")
    if int(year.split("-")[0])<1977:
        raise ValueError("Full player ratings require recorded turnovers (1977-78 onward).")
    out=[]
    for team in p["playerteamName"].dropna().unique():
        r=teamsOrtgDrtg(team,year,p,_include_components=True,team_stats_df=t)
        r["Team"]=team
        out.append(r)
    return (pd.concat(out,ignore_index=True).rename(columns={"player":"Player","GP":"Games Played","MP":"Minutes"})
            [["personId","Player","Team","Games Played","Minutes","ORtg","DRtg","NetRtg","PointsProduced","OffPoss"]]
            .sort_values("ORtg",ascending=False).reset_index(drop=True))


def get_season_team_ratings(year, team_stats_df, player_stats_df=None,
                            use_recorded=False, strict=False,
                            separate_team_turnovers=False):
    """All NBA teams' ORtg, DRtg and NetRtg for the regular season.

    TeamStatisticsExtended.csv is sufficient. By default possessions use
    the Basketball-Reference symmetric estimate on season box-score totals.
    Set use_recorded=True to use the CSV's recorded possessions where
    available (paired-team average; game-level box estimate otherwise).

    If player_stats_df is provided, use the same completed-game selection
    as BPM/VORP/efficiency and reconcile individually charged turnovers.
    Without player data, assume 'turnovers' is the complete team total;
    set separate_team_turnovers=True only when it excludes 'turnoversTeam'.
    Incomplete team games are excluded with a coverage report; strict=True
    rejects incomplete recorded games. Scheduled games never count as GP.
    """
    if separate_team_turnovers and player_stats_df is not None:
        raise ValueError("Specify separate_team_turnovers only without player_stats_df; otherwise turnovers are reconciled automatically.")
    prior = None
    if player_stats_df is not None:
        p,t,prior = prepare_season_games(year,player_stats_df,team_stats_df,strict=strict)
        t = _official_team_rows(t,p)
    else:
        t = _season_rows(team_stats_df,year)
    required = {"gameId","teamName","opponentTeamName","teamScore","opponentScore"}
    missing = required.difference(t.columns)
    if missing:
        raise ValueError(f"Team statistics are missing columns: {sorted(missing)}")
    t = t.copy()
    t["gameId"] = _normalized_id(t["gameId"])
    t = t.loc[t["gameId"].notna()].copy()
    for col in ("teamName","opponentTeamName"):
        t[col] = t[col].astype("string").str.strip()
    t["_team"] = _key(t["teamName"])
    t["_opp"] = _key(t["opponentTeamName"])
    # Prefer stable franchise IDs if both team and opponent IDs are available
    # for every row. Otherwise match normalized team names.
    if {"teamId","opponentTeamId"}.issubset(t.columns):
        ids = _normalized_id(t["teamId"])
        opponents = _normalized_id(t["opponentTeamId"])
        if ids.notna().all() and opponents.notna().all():
            t["_team"],t["_opp"] = ids,opponents
    if t.duplicated(["gameId","_team"]).any():
        raise ValueError("Duplicate team-game rows; deduplicate TeamStatisticsExtended.csv.")
    box_cols = ["fieldGoalsMade","fieldGoalsAttempted","freeThrowsAttempted",
                "reboundsOffensive","reboundsDefensive","turnovers"]
    for col in ["teamScore","opponentScore","possessions","reboundsTotal",
                "turnoversTeam"]+box_cols:
        t[col] = pd.to_numeric(t[col],errors="coerce") if col in t else np.nan
    t["reboundsDefensive"] = t["reboundsDefensive"].fillna(
        t["reboundsTotal"]-t["reboundsOffensive"])
    if separate_team_turnovers:
        t["turnovers"] = t["turnovers"]+t["turnoversTeam"].fillna(0)
    fields = ["gameId","_team","_opp","teamScore","opponentScore","possessions"]+box_cols
    other = t[fields].rename(columns={col:col+"_o" for col in fields if col!="gameId"})
    paired = t.merge(other,left_on=["gameId","_opp"],right_on=["gameId","_team_o"],
                     how="left",validate="many_to_one")
    scored = (
        paired["teamScore"].gt(0)&paired["opponentScore"].gt(0)
        &paired["teamScore"].ne(paired["opponentScore"])
        &paired["teamScore"].eq(paired["opponentScore_o"])
        &paired["opponentScore"].eq(paired["teamScore_o"])
        &paired["_team"].eq(paired["_opp_o"])
        &paired["_team"].ne(paired["_opp"])
    ).fillna(False)
    def side(suffix,opposite):
        orb = paired["reboundsOffensive"+suffix]
        drb = paired["reboundsDefensive"+opposite]
        orb_share = orb.div((orb+drb).replace(0,np.nan)).fillna(0)
        return (paired["fieldGoalsAttempted"+suffix]
                +.4*paired["freeThrowsAttempted"+suffix]
                -1.07*orb_share*(paired["fieldGoalsAttempted"+suffix]-paired["fieldGoalsMade"+suffix])
                +paired["turnovers"+suffix])
    box_valid = paired[box_cols+[c+"_o" for c in box_cols]].notna().all(axis=1)
    box = ((side("","_o")+side("_o",""))/2).where(box_valid)
    if int(year.split("-")[0]) < 1973:
        # Before team ORB/TOV recording, a full Oliver box estimate is not available.
        box = pd.Series(np.nan,index=paired.index)
    recorded = ((paired["possessions"]+paired["possessions_o"])/2).where(
        paired["possessions"].gt(0)&paired["possessions_o"].gt(0))
    paired["_game_poss"] = recorded.fillna(box) if use_recorded else box
    valid = scored & paired["_game_poss"].gt(0) & np.isfinite(paired["_game_poss"])
    checks = paired.assign(_valid=valid).groupby("gameId")["_valid"].agg(["size","all"])
    included = set(checks.index[checks["size"].eq(2)&checks["all"]])
    present = set(t["gameId"])
    scored_ids = set(t.loc[t["teamScore"].gt(0)|t["opponentScore"].gt(0),"gameId"])
    excluded = sorted(scored_ids-included)
    unplayed = len(present-scored_ids)
    if excluded:
        message = (f"{year}: excluded {len(excluded)} scored team game(s) with "
                   f"incomplete opponent scores/possessions. Example IDs: {excluded[:10]}.")
        if strict:
            raise ValueError(message)
        warnings.warn(message,RuntimeWarning,stacklevel=2)
    if not included:
        raise ValueError(f"No completed team games with usable possession data for {year}.")
    paired = paired.loc[paired["gameId"].isin(included)]
    results = []
    for _,rows in paired.groupby("_team"):
        if use_recorded:
            poss = rows["_game_poss"].sum()
        else:
            own = rows[box_cols].sum().to_dict()
            opp = {c:rows[c+"_o"].sum() for c in box_cols}
            poss = _box_possessions(own,opp)
        if not np.isfinite(poss) or poss<=0:
            raise ValueError(f"Nonpositive season possessions for {rows['teamName'].iloc[0]}.")
        points = rows["teamScore"].sum()
        allowed = rows["opponentScore"].sum()
        ortg,drtg = 100*points/poss,100*allowed/poss
        results.append({"Team":rows["teamName"].iloc[-1],
                        "Games Played":rows["gameId"].nunique(),
                        "ORtg":ortg,"DRtg":drtg,"NetRtg":ortg-drtg,
                        "Possessions":poss,"Points":points,"Opponent Points":allowed})
    result = pd.DataFrame(results).sort_values("ORtg",ascending=False).reset_index(drop=True)
    if prior:
        excluded = sorted(set(excluded)|set(prior["excluded_game_ids"]))
        unplayed += prior["ignored_unplayed_games"]
    result.attrs["game_coverage"] = {"games_used":len(included),
                                     "excluded_incomplete_games":len(excluded),
                                     "excluded_game_ids":excluded,
                                     "ignored_unplayed_games":unplayed}
    return result

def _position_group(value):
    """Use the broad position reported in the game log."""
    if pd.isna(value):
        return None
    value = str(value).strip().upper().replace("-", " ").replace("/", " ")
    value = " ".join(value.split())
    groups = {
        "G": "Guard", "PG": "Guard", "SG": "Guard", "G G": "Guard",
        "GUARD": "Guard", "POINT GUARD": "Guard", "SHOOTING GUARD": "Guard",
        "F": "Forward", "SF": "Forward", "PF": "Forward", "F F": "Forward",
        "FORWARD": "Forward", "SMALL FORWARD": "Forward", "POWER FORWARD": "Forward",
        "C": "Center", "CENTER": "Center", "CENTRE": "Center",
        "G F": "Guard / Forward", "F G": "Guard / Forward",
        "F C": "Forward / Center", "C F": "Forward / Center",
        "G C": "Guard / Center", "C G": "Guard / Center",
        "GUARD FORWARD": "Guard / Forward", "FORWARD GUARD": "Guard / Forward",
        "FORWARD CENTER": "Forward / Center", "CENTER FORWARD": "Forward / Center",
    }
    return groups.get(value)


def _bio_positions(players_df):
    """Read Guard/Forward/Center flags without guessing a primary position."""
    if players_df is None:
        return {}
    required = {"personId", "guard", "forward", "center"}
    missing = required.difference(players_df.columns)
    if missing:
        raise ValueError(f"Players.csv is missing columns: {sorted(missing)}")

    bio = players_df[["personId", "guard", "forward", "center"]].copy()
    bio["personId"] = _normalized_id(bio["personId"])
    for column in ("guard", "forward", "center"):
        values = bio[column].astype("string").str.strip().str.casefold()
        bio[column] = (
            values.isin(["true", "t", "yes", "y"])
            | pd.to_numeric(values, errors="coerce").gt(0).fillna(False)
        )
    flags = bio.dropna(subset=["personId"]).groupby("personId")[
        ["guard", "forward", "center"]
    ].any()
    result = {}
    for person_id, row in flags.iterrows():
        labels = [
            label for column, label in (
                ("guard", "Guard"), ("forward", "Forward"), ("center", "Center")
            ) if row[column]
        ]
        if labels:
            result[person_id] = " / ".join(labels)
    return result

def get_season_defensive_box_stats(
    year, player_stats_df, players_df=None, team_stats_df=None, min_mpg=20
):
    """Return regular-season steals/blocks per game, MPG and player position.

    One row per player/team stint. Position is the most frequently recorded
    starting position (ties broken by recorded starting minutes, then name),
    grouped into guard, forward, center or a recorded hybrid. Players without
    a usable starting position fall back to the flags in Players.csv.

    Supply team_stats_df to use the same matched games as BPM/VORP. Without
    team data, all regular-season player rows with positive minutes are used.
    Players missing a steal or block count for a played game are excluded
    from the plotting dataset rather than treating the missing count as zero.
    """
    if not np.isfinite(min_mpg) or min_mpg < 0:
        raise ValueError("min_mpg must be finite and nonnegative.")
    if team_stats_df is not None:
        rows, _, coverage = prepare_season_games(
            year, player_stats_df, team_stats_df
        )
    else:
        rows = _season_rows(player_stats_df, year)
        coverage = None

    required = {
        "personId", "gameId", "playerteamName", "firstName", "lastName",
        "numMinutes", "steals", "blocks",
    }
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"Player statistics are missing columns: {sorted(missing)}")
    rows = rows.copy()
    rows["personId"] = _normalized_id(rows["personId"])
    rows["gameId"] = _normalized_id(rows["gameId"])
    rows = rows.loc[rows["numMinutes"].gt(0)].dropna(
        subset=["personId", "gameId", "playerteamName"]
    ).copy()
    rows["playerteamName"] = rows["playerteamName"].astype("string").str.strip()
    rows["Player"] = (
        rows["firstName"].astype("string").fillna("") + " "
        + rows["lastName"].astype("string").fillna("")
    ).str.strip()
    if rows.duplicated(["personId", "gameId"]).any():
        raise ValueError("Duplicate played player-game rows; deduplicate the player CSV.")
    for col in ("steals", "blocks"):
        n = pd.to_numeric(rows[col], errors="coerce")
        rows[col] = n.where(n.ge(0) & np.isfinite(n))

    keys = ["personId", "playerteamName"]
    result = rows.groupby(keys, as_index=False).agg(
        Player=("Player", "last"),
        GP=("gameId", "nunique"),
        Minutes=("numMinutes", "sum"),
        Steals=("steals", "sum"),
        Blocks=("blocks", "sum"),
        _steal_count=("steals", "count"),
        _block_count=("blocks", "count"),
    )
    result["MPG"] = result["Minutes"] / result["GP"]
    result = result.loc[result["MPG"].ge(min_mpg)].copy()
    incomplete = ~(
        result["_steal_count"].eq(result["GP"])
        & result["_block_count"].eq(result["GP"])
    )
    missing_stints = result.loc[incomplete, ["personId", "Player", "playerteamName"]].to_dict("records")
    if missing_stints:
        warnings.warn(
            f"Excluded {len(missing_stints)} player-team stints with missing steals or blocks.",
            RuntimeWarning, stacklevel=2,
        )
    result = result.loc[~incomplete].copy()

    if "startingPosition" in rows:
        rows["_position"] = rows["startingPosition"].map(_position_group)
        starts = (
            rows.dropna(subset=["_position"])
            .groupby(keys + ["_position"], as_index=False)
            .agg(Starts=("gameId", "nunique"), StartingMinutes=("numMinutes", "sum"))
            .sort_values(["Starts", "StartingMinutes", "_position"], ascending=[False, False, True])
            .drop_duplicates(keys)
        )
        result = result.merge(starts[keys + ["_position"]], on=keys, how="left")
    else:
        result["_position"] = pd.NA
    bio = _bio_positions(players_df)
    result["Position"] = result["_position"].fillna(
        result["personId"].map(bio)
    ).fillna("Unknown")
    result["Position Source"] = np.where(
        result["_position"].notna(), "Starting positions",
        np.where(result["Position"].eq("Unknown"), "Unknown", "Players.csv flags"),
    )
    result["SPG"] = result["Steals"] / result["GP"]
    result["BPG"] = result["Blocks"] / result["GP"]
    result["STOCKPG"] = result["BPG"] + result["SPG"]
    result = result.rename(columns={
        "playerteamName": "Team", "GP": "Games Played"
    })
    result = result[[
        "personId", "Player", "Team", "Position", "Position Source",
        "Games Played", "Minutes", "MPG", "Steals", "Blocks", "SPG", "BPG", "STOCKPG"
    ]].sort_values(["SPG", "BPG"], ascending=False).reset_index(drop=True)
    result.attrs["game_coverage"] = coverage
    result.attrs["excluded_missing_stats"] = missing_stints
    return result