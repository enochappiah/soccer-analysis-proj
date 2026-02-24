import pandas as pd
from sklearn.linear_model import LinearRegression


class SoccerAnalyticsTool:
    def __init__(self, min_minutes=450):
        self.min_minutes = min_minutes
        self.model = None
        self.feature_names = []
        self.clean_df = None

    def clean_data(self, df):
        df = df.copy()
        df = df.rename(columns={
            "Min": "Minutes",
            "Gls": "Goals",
            "Ast": "Assists",
            "xG": "Expected_Goals",
        })

        if "Player" in df.columns:
            df["Player"] = df["Player"].str.split("\\").str[0]

        if "Minutes" in df.columns:
            df = df[df["Minutes"] >= self.min_minutes].copy()

        if {"Expected_Goals", "Minutes"}.issubset(df.columns):
            df["xG_p90"] = (df["Expected_Goals"] / df["Minutes"]) * 90
        if {"Goals", "Minutes"}.issubset(df.columns):
            df["G_p90"] = (df["Goals"] / df["Minutes"]) * 90
        if {"Goals", "Expected_Goals"}.issubset(df.columns):
            df["Efficiency"] = df["Goals"] / df["Expected_Goals"]
        if {"Shots", "Minutes"}.issubset(df.columns):
            df["shots_p90"] = (df["Shots"] / df["Minutes"]) * 90

        return df

    def train(self, df):
        clean_df = self.clean_data(df)

        features = []
        if "xG_p90" in clean_df.columns:
            features.append("xG_p90")
        if "shots_p90" in clean_df.columns:
            features.append("shots_p90")
        if not features:
            raise ValueError("Training data must include xG and Minutes (and optionally Shots).")
        if "G_p90" not in clean_df.columns:
            raise ValueError("Training data must include Goals and Minutes.")

        X = clean_df[features].values
        y = clean_df["G_p90"].values

        self.model = LinearRegression()
        self.model.fit(X, y)
        self.feature_names = features
        self.clean_df = clean_df

        return clean_df

    def analyze(self, player_stats):
        if self.model is None:
            raise ValueError("Model is not trained. Call train() first.")

        minutes = player_stats.get("MP") or player_stats.get("Minutes")
        if not minutes:
            raise ValueError("player_stats must include MP or Minutes.")

        xg_value = player_stats.get("xG")
        if xg_value is None:
            xg_value = player_stats.get("Expected_Goals")
        if xg_value is None:
            raise ValueError("player_stats must include xG or Expected_Goals.")

        xg_p90 = (xg_value / minutes) * 90
        feature_values = []
        for feature in self.feature_names:
            if feature == "xG_p90":
                feature_values.append(xg_p90)
            elif feature == "shots_p90":
                shots = player_stats.get("Shots")
                if shots is None:
                    raise ValueError("player_stats must include Shots for this model.")
                feature_values.append((shots / minutes) * 90)

        predicted_g90 = self.model.predict([feature_values])[0]

        goals = player_stats.get("Goals")
        if goals is None:
            insight = "Insufficient data for finishing assessment."
        else:
            actual_diff = goals - xg_value
            if actual_diff > 3:
                insight = "Clinical finisher, but statistically likely to regress to the mean."
            elif actual_diff < -3:
                insight = "Currently underperforming; high buy-low potential based on shot quality."
            else:
                insight = "Performance is stable and perfectly matches chance creation quality."

        return {
            "predicted_g90": round(predicted_g90, 2),
            "scouting_insight": insight,
        }

    def get_player_stats(self, player_query):
        if self.clean_df is None:
            raise ValueError("Model is not trained. Call train() first.")

        if "Player" not in self.clean_df.columns:
            raise ValueError("DataFrame does not contain a 'Player' column.")

        # Normalize query for case-insensitive fuzzy matching
        query_lower = player_query.lower().strip()

        # Try exact match first
        exact_match = self.clean_df[self.clean_df["Player"].str.lower() == query_lower]
        if len(exact_match) == 1:
            return self._format_player_stats(exact_match.iloc[0])
        elif len(exact_match) > 1:
            # Multiple exact matches - return all for disambiguation
            return {
                "multiple_matches": True,
                "count": len(exact_match),
                "players": [self._format_player_stats(row) for _, row in exact_match.iterrows()],
                "message": f"Found {len(exact_match)} players matching '{player_query}'. Please specify which one."
            }

        # Try partial match (contains)
        partial_match = self.clean_df[self.clean_df["Player"].str.lower().str.contains(query_lower, na=False)]
        if len(partial_match) == 1:
            return self._format_player_stats(partial_match.iloc[0])
        elif len(partial_match) > 1:
            # Multiple partial matches - return all for disambiguation
            return {
                "multiple_matches": True,
                "count": len(partial_match),
                "players": [self._format_player_stats(row) for _, row in partial_match.iterrows()],
                "message": f"Found {len(partial_match)} players matching '{player_query}'. Please specify which one."
            }

        # No match found
        available_players = self.clean_df["Player"].tolist()[:10]  # Return sample of available players
        return {
            "error": f"Player '{player_query}' not found.",
            "available_players_sample": available_players,
        }

    def _format_player_stats(self, player_row):
        # Return all available data for the player
        stats = {}
        for col in player_row.index:
            value = player_row[col]
            # Convert to native Python types for JSON serialization
            if pd.isna(value):
                stats[col] = None
            elif isinstance(value, (int, float)):
                stats[col] = float(value) if isinstance(value, float) else int(value)
            else:
                stats[col] = str(value)
        
        # Ensure critical fields for analysis are present
        if "Goals" in stats:
            stats["goals"] = stats["Goals"]
        if "Expected_Goals" in stats:
            stats["xg"] = stats["Expected_Goals"]
        if "Minutes" in stats:
            stats["minutes"] = stats["Minutes"]
        if "Shots" in stats:
            stats["shots"] = stats["Shots"]
        
        return stats
