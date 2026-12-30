"""Build one regular-season feature row per MVP finalist and season.

Uses the user's loaded DataFrames and existing BasketballMetricsHelperFunc
module. No downloads or external data are needed.
"""
import re
import warnings
import numpy as np
import pandas as pd

# Counting stats: season totals and per-game columns are both returned.
BOX_COLUMNS = {
    "points": ("PTS", "PPG"), "assists": ("AST", "APG"),
    "reboundsTotal": ("TRB", "RPG"), "reboundsOffensive": ("ORB", "ORPG"),
    "reboundsDefensive": ("DRB", "DRPG"), "steals": ("STL", "SPG"),
    "blocks": ("BLK", "BPG"), "turnovers": ("TOV", "TOVPG"),
    "foulsPersonal": ("PF", "PFPG"), "fieldGoalsMade": ("FG", "FGPG"),
    "fieldGoalsAttempted": ("FGA", "FGAPG"), "threePointersMade": ("3P", "3PPG"),
    "threePointersAttempted": ("3PA", "3PAPG"), "freeThrowsMade": ("FT", "FTPG"),
    "freeThrowsAttempted": ("FTA", "FTAPG"), "plusMinusPoints": ("+/-", "+/-PG"),
    "blocksAgainst": ("Blocks Against", "Blocks Against PG"),
    "foulsAgainst": ("Fouls Drawn", "Fouls Drawn PG"),
    "pointsOffTurnovers": ("Points Off Turnovers", "Points Off Turnovers PG"),
    "pointsSecondChance": ("Second Chance Points", "Second Chance Points PG"),
    "pointsFastBreak": ("Fast Break Points", "Fast Break Points PG"),
    "pointsInPaint": ("Paint Points", "Paint Points PG"),
    "opponentPointsOffTurnovers": ("Opponent Points Off Turnovers", "Opponent Points Off Turnovers PG"),
    "opponentPointsSecondChance": ("Opponent Second Chance Points", "Opponent Second Chance Points PG"),
    "opponentPointsFastBreak": ("Opponent Fast Break Points", "Opponent Fast Break Points PG"),
    "opponentPointsInPaint": ("Opponent Paint Points", "Opponent Paint Points PG"),
    "doubleDouble": ("Double Doubles", "Double Doubles PG"),
    "tripleDouble": ("Triple Doubles", "Triple Doubles PG"),
}

EFFICIENCY = ["eFG%", "TS%", "FTR", "FTA/FGA", "FTr", "ORB%", "DRB%", "TRB%",
              "hAST%", "pAST%", "AST%", "AST/p%", "STL%", "BLK%", "TOV%", "USG%"]
ADVANCED = ["GameScore", "PER", "BPM", "OBPM", "DBPM", "VORP",
            "OWS", "DWS", "WS", "Win Shares", "WS/48",
            "ORtg", "DRtg", "NetRtg", "PointsProduced", "OffPoss"] + EFFICIENCY


def _id(values):
    s = values.astype("string").str.strip()
    mask = s.str.fullmatch(r"[0-9]+(?:\.0+)?", na=False)
    digit = s.str.replace(r"\.0+$", "", regex=True).str.lstrip("0").replace("", "0")
    return s.where(~mask, digit)


def _name(values):
    return values.astype("string").str.strip().str.casefold()


def _season(value, numeric_season_is_end_year=True):
    if pd.isna(value):
        return None
    s = str(value).strip().replace("–", "-").replace("—", "-")
    m = re.fullmatch(r"(\d{4})\s*[-/]\s*(\d{2}|\d{4})", s)
    if m:
        start, end = int(m[1]), int(m[2])
        if len(m[2]) == 2:
            end = start // 100 * 100 + end
            if end <= start:
                end += 100
        return f"{start}-{end}" if end == start + 1 else None
    m = re.fullmatch(r"(\d{4})(?:\.0+)?", s)
    if m:
        start = int(m[1]) - int(numeric_season_is_end_year)
        return f"{start}-{start+1}"
    return None


def _num(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    s = series.astype("string").str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(s.replace({"True": "1", "False": "0", "true": "1", "false": "0"}), errors="coerce")


def _rank(series):
    s = series.astype("string").str.strip()
    n = s.str.extract(r"(?i)^(?:T[-= ]*|#\s*)?(\d+)(?:\.0+|st|nd|rd|th|\s*\(tie\)|T)?$", expand=False)
    return pd.to_numeric(n, errors="coerce").where(lambda x: x.gt(0))


def _ratio(n, d):
    return n / d if pd.notna(n) and pd.notna(d) and d > 0 else np.nan


def _weight(group, column, weight):
    if column not in group or weight not in group:
        return np.nan
    x, w = _num(group[column]), _num(group[weight])
    # Missing a stint makes the full-season metric unavailable.
    valid = w.gt(0) & w.notna()
    if w.isna().any() or not valid.any() or x.loc[valid].isna().any():
        return np.nan
    return float(np.average(x.loc[valid], weights=w.loc[valid]))


def _sum(group, col):
    if col not in group:
        return np.nan
    return _num(group[col]).sum(min_count=len(group))


def _season_slices(df):
    """Partition once, then hand just one season of the data to each metric."""
    date_col = "gameDate" if "gameDate" in df else "gameDateTimeEst"
    dates = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    missing = dates.isna() & df[date_col].notna()
    if missing.any():
        dates.loc[missing] = df.loc[missing, date_col].map(
            lambda v: pd.to_datetime(v, errors="coerce", utc=True))
    starts = dates.dt.year - dates.dt.month.lt(10).astype(int)
    regular = _name(df["gameType"]).eq("regular season").fillna(False)
    # Same season boundaries as the supplied helper; include the 2020 bubble.
    valid = regular & dates.notna() & (
        dates.dt.month.le(6) | dates.dt.month.ge(10) | starts.eq(2019))
    positions = pd.DataFrame({"start": starts, "valid": valid}).reset_index(drop=True)
    return {int(start): indices.index.to_numpy() for start, indices in
            positions.loc[positions["valid"]].groupby("start")}


def _top_mvp_votes(awards, start_season, end_season, top_n,
                   numeric_season_is_end_year, award_name):
    required = {"season", "award", "personId"}
    if missing := required.difference(awards.columns):
        raise ValueError(f"PlayerAwards.csv is missing: {sorted(missing)}")
    a = awards.copy()
    a["Season"] = a["season"].map(lambda v: _season(v, numeric_season_is_end_year))
    normalized_awards = _name(a["award"]).str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    if award_name is not None:
        wanted = re.sub(r"[^a-z0-9]+", " ", award_name.casefold()).strip()
        pick = normalized_awards.eq(wanted)
    else:
        # Regular-season NBA MVP only. Finals, All-Star and other awards are excluded.
        pick = normalized_awards.str.fullmatch(
            r"(?:(?:nba|national basketball association) )?(?:regular season )?(?:most valuable player(?: mvp)?|mvp(?: most valuable player)?)(?: nba)?(?: regular season)?(?: award)?(?: voting)?",
            na=False)
    a = a.loc[pick & a["Season"].notna()].copy()
    if a.empty:
        raise ValueError("No regular-season MVP rows matched. Check player_awards_df['award'].unique(); pass award_name='...' if needed.")
    a["personId"] = _id(a["personId"])
    a = a.loc[a["personId"].notna() & a["Season"].ge(start_season)]
    if end_season is not None:
        a = a.loc[a["Season"].le(end_season)]
    if a.empty:
        raise ValueError("No MVP voting rows in the requested date range.")
    a["_rank"] = _rank(a["rank"]) if "rank" in a else np.nan
    if "result" in a:
        # Some award exports encode a placement (e.g. "2nd") in result.
        a["_rank"] = a["_rank"].fillna(_rank(a["result"]))
    a["_points"] = np.nan
    for c in ("pointsPublished", "pointsComputed"):
        if c in a:
            a["_points"] = a["_points"].fillna(_num(a[c]))
    a["_first"] = _num(a["firstPlaceVotes"]) if "firstPlaceVotes" in a else np.nan
    # Rank takes priority; points and first-place votes break ties consistently.
    a = a.sort_values(["Season", "_rank", "_points", "_first", "personId"],
                      ascending=[True, True, False, False, True], na_position="last")
    a = a.drop_duplicates(["Season", "personId"], keep="first")
    selections = []
    for year, group in a.groupby("Season", sort=True):
        group = group.copy()
        if group["_rank"].isna().any() and group["_points"].notna().all():
            # Recover missing ranks from voting points, but preserve published ranks.
            group["_rank"] = group["_rank"].fillna(group["_points"].rank(method="min", ascending=False))
        group = group.loc[group["_rank"].notna()].sort_values(
            ["_rank", "_points", "_first", "personId"], ascending=[True, False, False, True])
        selections.append(group.head(top_n))
    if not selections or all(g.empty for g in selections):
        raise ValueError("MVP rows exist but no vote rank or sufficient voting points were available.")
    result = pd.concat(selections, ignore_index=True)
    return result, sorted(a["Season"].unique())


def _regular_stints(p, ids):
    p = p.loc[p["numMinutes"].gt(0)].copy()
    p["personId"] = _id(p["personId"])
    p = p.loc[p["personId"].isin(ids)].copy()
    p["_team"] = _name(p["playerteamName"])
    if "playerteamId" in p:
        p["_teamId"] = _id(p["playerteamId"])
    else:
        p["_teamId"] = pd.NA
    p["Player"] = (p["firstName"].astype("string").fillna("") + " "
                   + p["lastName"].astype("string").fillna("")).str.strip()
    p["gameId"] = _id(p["gameId"])
    if p.duplicated(["personId", "gameId"]).any():
        raise ValueError("Duplicate player-game records among MVP candidates.")
    for col in BOX_COLUMNS:
        p[col] = _num(p[col]) if col in p else np.nan
    if "startingPosition" in p:
        pos = _name(p["startingPosition"])
        recorded = pos.notna() & ~pos.isin(["", "none", "nan", "na", "n/a", "bench", "0"])
        p["_started"] = recorded.astype(int) if recorded.any() else np.nan
    else:
        p["_started"] = np.nan
    def complete_sum(values):
        return values.sum(min_count=len(values))
    aggregations = {total: (col, complete_sum) for col, (total, _) in BOX_COLUMNS.items()}
    return p.groupby(["personId", "_team"], as_index=False).agg(
        Player=("Player", "last"), Team=("playerteamName", "last"),
        teamId=("_teamId", "last"),
        **{"Games Played": ("gameId", "nunique"), "Games Started": ("_started", complete_sum),
           "Minutes": ("numMinutes", "sum")}, **aggregations)


def _team_records(t):
    t = t.copy()
    t["_team"] = _name(t["teamName"])
    t["gameId"] = _id(t["gameId"])
    t["_score"], t["_opp"] = _num(t["teamScore"]), _num(t["opponentScore"])
    t = t.loc[t["_score"].gt(0) & t["_opp"].gt(0) & t["_score"].ne(t["_opp"])].copy()
    if t.duplicated(["gameId", "_team"]).any():
        raise ValueError("Duplicate completed team-game rows.")
    t["_win"] = t["_score"].gt(t["_opp"])
    t["_loss"] = t["_score"].lt(t["_opp"])
    return t.groupby("_team").agg(
        **{"Team Wins": ("_win", "sum"), "Team Losses": ("_loss", "sum")}
    )


def _combine_stints(group):
    out = {}
    for column in ["Games Played", "Games Started", "Minutes"] + [x[0] for x in BOX_COLUMNS.values()]:
        out[column] = _sum(group, column)
    if group.empty:
        out["Games Played"] = np.nan
    out["MPG"] = _ratio(out["Minutes"], out["Games Played"])
    for total, per_game in BOX_COLUMNS.values():
        out[per_game] = _ratio(out[total], out["Games Played"])
    out["2P"] = out["FG"] - out["3P"]
    out["2PA"] = out["FGA"] - out["3PA"]
    out["2PPG"] = _ratio(out["2P"], out["Games Played"])
    out["2PAPG"] = _ratio(out["2PA"], out["Games Played"])
    for key, made, attempts in (("FG%", "FG", "FGA"), ("3P%", "3P", "3PA"),
                                ("FT%", "FT", "FTA"), ("2P%", "2P", "2PA")):
        out[key] = _ratio(out[made], out[attempts])
    for col in ("OWS", "DWS", "VORP", "PointsProduced", "OffPoss"):
        out[col] = _sum(group, col)
    out["WS"] = out["OWS"] + out["DWS"]
    out["Win Shares"] = out["WS"]
    out["WS/48"] = _ratio(48*out["WS"], out["Minutes"])
    out["GameScore"] = _weight(group, "GameScore", "Games Played")
    out["PER"] = _weight(group, "PER", "Minutes")
    for col in ("BPM", "OBPM", "DBPM"):
        out[col] = _weight(group, col, "_bpm_weight")
    out["ORtg"] = _ratio(100*out["PointsProduced"], out["OffPoss"])
    out["DRtg"] = _weight(group, "DRtg", "Minutes")
    out["NetRtg"] = out["ORtg"] - out["DRtg"]
    for col in EFFICIENCY:
        out[col] = _weight(group, col, "Minutes")
    # Use exact season-total formulas for shooting/turnover ratios in traded seasons.
    # On-court opportunity denominators are not exposed by the existing helper;
    # the other traded-player efficiency rates remain minutes-weighted estimates.
    if len(group) > 1:
        tsa = out["FGA"] + .44*out["FTA"]
        out.update({"eFG%":_ratio(out["FG"]+.5*out["3P"],out["FGA"]),
                    "TS%":_ratio(out["PTS"],2*tsa),
                    "FTR":_ratio(out["FT"],out["FGA"]),
                    "FTA/FGA":_ratio(out["FTA"],out["FGA"]),
                    "FTr":_ratio(out["FTA"],out["FGA"]),
                    "TOV%":_ratio(out["TOV"],tsa+out["TOV"]),
                    "hAST%":_ratio(out["AST"],tsa+out["AST"]+out["TOV"])})
    return out


def get_mvp_top5_dataset(player_awards_df, player_stats_df, team_stats_df,
                         players_df, *, metrics, start_season="2004-2005",
                         end_season=None, top_n=5, strict=False,
                         numeric_season_is_end_year=True, award_name=None,
                         verbose=True):
    """One row per MVP finalist/season, from the user's supplied DataFrames.

    'metrics' is the imported BasketballMetricsHelperFunc module (e.g. mhf).
    Seasons and ranks are driven by PlayerAwards.csv, not by any player metric.
    Use strict=True to fail on incomplete data; otherwise missing metric
    calculations are reported and retained as NaN. Team wins/losses count
    completed games in the full regular-season team CSV. Player advanced and
    regular statistics use the same matched-game subset. Traded players'
    stints are combined; the voting-listed team (or most minutes) determines
    which team record is attached. Numeric award seasons use end-year labels
    by default; set numeric_season_is_end_year=False for start-year labels.
    """
    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    start = _season(start_season, numeric_season_is_end_year)
    end = _season(end_season, numeric_season_is_end_year) if end_season is not None else None
    if start is None or (end_season is not None and end is None):
        raise ValueError("Use season strings such as '2004-2005'.")
    if end is not None and end < start:
        raise ValueError("end_season must not precede start_season.")
    votes, all_award_years = _top_mvp_votes(
        player_awards_df, start, end, top_n, numeric_season_is_end_year, award_name)
    pslices = _season_slices(player_stats_df)
    tslices = _season_slices(team_stats_df)
    output, issues, coverages = [], [], {}

    def problem(year, label, error):
        message = str(error)
        issues.append({"Season":year, "Metric":label, "Error":message})
        if strict:
            if isinstance(error, Exception):
                raise ValueError(f"{year} {label}: {message}") from error
            raise ValueError(f"{year} {label}: {message}")
        warnings.warn(f"{year} {label}: {message}", RuntimeWarning, stacklevel=2)

    last_year = int((end or all_award_years[-1])[:4])
    expected = {f"{y}-{y+1}" for y in range(int(start[:4]),last_year+1)}
    for absent in sorted(expected-set(all_award_years)):
        problem(absent,"MVP Voting","No award voting records in the supplied DataFrame.")

    for year in all_award_years:
        selected = votes.loc[votes["Season"].eq(year)]
        if len(selected) < top_n:
            problem(year, "MVP Voting", f"Only {len(selected)} ranked candidates available; requested {top_n}.")
        if selected.empty:
            continue
        if verbose:
            print(f"{year}: calculating stats for {len(selected)} MVP candidates")
        ids = set(selected["personId"])
        yr = int(year[:4])
        p0 = player_stats_df.iloc[pslices.get(yr, [])].copy()
        t0 = team_stats_df.iloc[tslices.get(yr, [])].copy()
        records, team_ratings, stints = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        team_names = {}
        if not t0.empty:
            if "teamId" in t0:
                team_names = (t0.assign(_id=_id(t0["teamId"]))
                              .dropna(subset=["_id"]).drop_duplicates("_id", keep="last")
                              .set_index("_id")["teamName"].to_dict())
            try:
                records = _team_records(t0)
            except (ValueError, KeyError) as e:
                problem(year, "Team Record", e)
        try:
            p, t, coverage = metrics.prepare_season_games(year, p0, t0, strict=strict)
            coverages[year] = coverage
            # Canonical player IDs are used throughout the existing calculations.
            p["personId"] = _id(p["personId"])
            stints = _regular_stints(p, ids)
        except (ValueError, KeyError) as e:
            problem(year, "Game Coverage", e)
            p, t = None, None

        if p is not None and not stints.empty:
            # One full-league PER pass is required for league normalization.
            # For the remaining metrics only finalists' teams are calculated.
            # All calls still receive the complete matched league season.
            stints["_bpm_weight"] = np.nan
            for col in ADVANCED:
                stints[col] = np.nan

            def attach(frame, team, names):
                if frame.empty:
                    return
                frame = frame.copy()
                frame["personId"] = _id(frame["personId"])
                frame["_team"] = (_name(frame["Team"]) if team is None
                                  else str(team).strip().casefold())
                frame = frame.loc[frame["personId"].isin(ids)]
                if frame.duplicated(["personId", "_team"]).any():
                    raise ValueError("Metric returned duplicate candidate-team rows.")
                idx = pd.MultiIndex.from_frame(stints[["personId", "_team"]])
                frame = frame.set_index(["personId", "_team"])
                for target, source in names.items():
                    if source in frame:
                        values = pd.Series(frame[source].reindex(idx).to_numpy(), index=stints.index)
                        use = values.notna()
                        stints.loc[use, target] = values.loc[use]

            def calculate(label, callback, team, columns):
                try:
                    f = callback()
                    attach(f, team, columns)
                    return f
                except (ValueError, KeyError, MergeError) as e:
                    problem(year, label, e)
                    return None

            from pandas.errors import MergeError
            calculate("PER", lambda:metrics.get_season_per(year,p,t),None,{"PER":"PER"})
            try:
                tr = metrics.get_season_team_ratings(year,t,player_stats_df=p,strict=strict)
                team_ratings = tr.assign(_team=_name(tr["Team"])).set_index("_team")
                for metric, ascending in (("ORtg",False),("DRtg",True),("NetRtg",False)):
                    team_ratings[metric+"Rank"] = team_ratings[metric].rank(ascending=ascending,method="min")
            except (ValueError,KeyError) as e:
                problem(year,"Team Ratings",e)

            pace_by_team = {}
            for team in stints["Team"].dropna().unique():
                calculate(f"{team} GameScore",
                          lambda:metrics.GameScore(team,year,p,_include_details=True),
                          team,{"GameScore":"GameScore"})
                def bpm_frame():
                    b = metrics.BPM(team,year,p,t,players_df,
                                    _include_components=True,_games_prepared=True)
                    b["VORP"] = (b["BPM"]+2)*b["PossessionShare"]*b["TeamGames"]/82
                    b["_bpm_weight"] = b["PossessionShare"]*b["TeamGames"]
                    return b
                calculate(f"{team} BPM/VORP",bpm_frame,team,
                          {c:c for c in ["BPM","OBPM","DBPM","VORP","_bpm_weight"]})
                ws = calculate(f"{team} Win Shares",
                               lambda:metrics._calculate_win_shares(team,year,p,t,players_df,_include_details=True),
                               team,{c:c for c in ["OWS","DWS","WS","PointsProduced","OffPoss","ORtg","DRtg"]})
                # A failed WS calculation shouldn't also suppress independent player ratings.
                if ws is None:
                    calculate(f"{team} Player Ratings",
                              lambda:metrics.teamsOrtgDrtg(team,year,p,_include_components=True,team_stats_df=t),
                              team,{c:c for c in ["ORtg","DRtg","PointsProduced","OffPoss"]})
                def eff_frame():
                    e = metrics._calculate_player_efficiency_metrics(
                        team,year,p,t,_include_details=True,_games_prepared=True)
                    e["AST%"] = e["pAST%"]
                    e["FTr"] = e["FTA/FGA"]
                    return e
                calculate(f"{team} Efficiency",eff_frame,team,{c:c for c in EFFICIENCY})
                try:
                    pace_by_team[str(team).strip().casefold()] = metrics.Pace(team,year,p,t)
                except (ValueError,KeyError) as e:
                    problem(year,f"{team} Pace",e)

            stints["_team_pace"] = stints["_team"].map(pace_by_team)

        for _, vote in selected.iterrows():
            person = vote["personId"]
            player = " ".join(str(vote.get(c)) for c in ("firstName","lastName")
                              if pd.notna(vote.get(c))).strip()
            g = stints.loc[stints["personId"].eq(person)].copy() if "personId" in stints else pd.DataFrame()
            if not g.empty:
                g = g.sort_values(["Minutes","Team"],ascending=[False,True])
                player = g["Player"].iloc[0]
            else:
                problem(year, f"Player {person}", "No matched regular-season player data.")
            vote_team_id = _id(pd.Series([vote.get("teamId",pd.NA)])).iloc[0]
            if pd.notna(vote_team_id):
                award_team = team_names.get(vote_team_id)
            else:
                award_team = None
            team = g["Team"].iloc[0] if not g.empty else (award_team if award_team else pd.NA)
            if award_team is not None:
                match = g.loc[g["teamId"].eq(vote_team_id).fillna(False)] if not g.empty else g
                if not match.empty:
                    team = match["Team"].iloc[0]
            key = str(team).strip().casefold() if pd.notna(team) else ""
            row = {"Season":year,"Year":int(year[-4:]),"personId":person,
                   "Player":player,"MVP Rank":vote["_rank"],"MVP Points":vote["_points"],
                   "MVP First Place Votes":vote["_first"],"Team":team,
                   "Award Team":award_team,"Teams Played For":" / ".join(g["Team"].astype(str)) if not g.empty else pd.NA,
                   "Team Stints":len(g)}
            for col in ("share","voters","secondPlaceVotes","thirdPlaceVotes","fourthPlaceVotes",
                        "fifthPlaceVotes","pointsMax","pointsPublished","pointsComputed",
                        "awardPointsSum","awardPointsAvailable","winner","voteCoverage","pointsSystem"):
                if col in vote:
                    row["MVP "+col] = vote[col]
            if "MVP share" in row:
                row["MVP Share"] = row.pop("MVP share")
            if not records.empty and key in records.index:
                row.update(records.loc[key].to_dict())
            row["Team Record Games"] = row.get("Team Wins",np.nan)+row.get("Team Losses",np.nan)
            row["Team Win%"] = _ratio(row.get("Team Wins",np.nan),row["Team Record Games"])
            if not team_ratings.empty and key in team_ratings.index:
                for col in ("ORtg","DRtg","NetRtg","ORtgRank","DRtgRank","NetRtgRank","Possessions","Games Played"):
                    row["Team "+col] = team_ratings.loc[key,col]
            row["Team Pace"] = (g.loc[g["_team"].eq(key),"_team_pace"].iloc[0]
                                 if not g.empty and "_team_pace" in g and g["_team"].eq(key).any() else np.nan)
            if not g.empty:
                row.update(_combine_stints(g))
                required_checks = ["GameScore","PER","BPM","VORP","WS","ORtg","DRtg","TS%"]
                missing_metrics = [c for c in required_checks if pd.isna(row.get(c,np.nan))]
                row["Missing Metrics"] = ", ".join(missing_metrics)
            else:
                row["Missing Metrics"] = "All player statistics"
            output.append(row)

    if not output:
        raise ValueError("No ranked MVP finalists could be returned.")
    result = pd.DataFrame(output).sort_values(["Season","MVP Rank","MVP Points"],
                                              ascending=[True,True,False]).reset_index(drop=True)
    # Consistent output even if an entire metric fails for every finalist.
    regular = ["Games Played","Games Started","Minutes","MPG","FG%","3P%","FT%","2P%","2P","2PA","2PPG","2PAPG"]
    regular += [column for pair in BOX_COLUMNS.values() for column in pair]
    team_features = ["Team Wins","Team Losses","Team Record Games","Team Win%","Team ORtg","Team DRtg","Team NetRtg",
                     "Team ORtgRank","Team DRtgRank","Team NetRtgRank","Team Possessions","Team Games Played","Team Pace"]
    for c in team_features+["MVP Share"]+regular+ADVANCED:
        if c not in result:
            result[c] = np.nan
    front = ["Season","Year","MVP Rank","Player","personId","Team","Team Wins","Team Losses",
             "Team Win%","MVP Points","MVP Share","MVP First Place Votes","Games Played","Minutes","MPG",
             "PPG","RPG","APG","SPG","BPG","GameScore","PER","BPM","OBPM","DBPM","VORP",
             "OWS","DWS","WS","WS/48","ORtg","DRtg","NetRtg"]
    front = [c for c in front if c in result]
    result = result[front+[c for c in result if c not in front]]
    result.attrs["game_coverage"] = coverages
    result.attrs["calculation_issues"] = issues
    return result
