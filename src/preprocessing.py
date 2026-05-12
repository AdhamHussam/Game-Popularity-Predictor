import re

import numpy as np
import pandas as pd


class Preprocessor:
    """
    Milestone 2 preprocessor built from milestone1 final training + feature selection.

    - Keeps feature engineering identical to the final milestone1 pipeline.
    - Exposes two encoding paths because milestone1 used different encodings:
      1) final training path -> keep selected categorical columns as strings
      2) feature-selection path -> frequency-encode non-numeric columns
    """

    def __init__(self, file_path, target_col="GamePopularity"):
        self.file_path = file_path
        self.target_col = target_col
        self.data = self._load_data(file_path)

    def preprocess(self, drop_problematic=False):
        """
        Main preprocessing step (feature engineering + cleaning, no target leakage encoding).
        """
        return self._build_final_dataset(self.data, drop_problematic=drop_problematic)

    def prepare_for_final_training(self, df_processed=None):
        """
        Final-training compatible output:
        - categorical columns kept as strings (for later train-only target encoding)
        - numeric columns returned separately
        """
        if df_processed is None:
            df_processed = self.preprocess()

        cat_cols = [
            c for c in ["PriceCurrency", "DRMNotice", "ExtUserAcctNotice"]
            if c in df_processed.columns
        ]
        feature_cols = [c for c in df_processed.columns if c != self.target_col]
        num_cols = [c for c in feature_cols if c not in cat_cols]

        X = df_processed[cat_cols + num_cols].copy()
        y = df_processed[self.target_col].copy() if self.target_col in df_processed.columns else None
        return X, y, cat_cols, num_cols

    def prepare_for_feature_selection(self, df_processed=None):
        """
        Feature-selection compatible output:
        - frequency-encode every non-numeric feature (same idea as milestone1 top-k path)
        """
        if df_processed is None:
            df_processed = self.preprocess()

        feature_cols = [c for c in df_processed.columns if c != self.target_col]
        X = df_processed[feature_cols].copy()

        bool_cols = X.select_dtypes(include="bool").columns.tolist()
        if bool_cols:
            X[bool_cols] = X[bool_cols].astype(int)

        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        for col in non_numeric_cols:
            freq_map = X[col].astype(str).value_counts(normalize=True)
            X[col] = X[col].astype(str).map(freq_map).fillna(0.0)

        X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median(numeric_only=True)).fillna(0)

        y = df_processed[self.target_col].copy() if self.target_col in df_processed.columns else None
        return X, y

    def _build_final_dataset(self, df_input, drop_problematic=False):
        df = df_input.copy()

        if "ReleaseDate" in df.columns:
            dt = pd.to_datetime(df["ReleaseDate"], errors="coerce")
            df["ReleaseYear"] = dt.dt.year
            df["ReleaseMonth"] = dt.dt.month
            df["ReleaseDayOfWeek"] = dt.dt.dayofweek
            df["DaysSinceRelease"] = (pd.Timestamp("2017-01-01") - dt).dt.days

        if "DemoCount" in df.columns:
            demo = pd.to_numeric(df["DemoCount"], errors="coerce").fillna(0)
            df["HasDemo"] = (demo > 0).astype(int)

        if "DeveloperCount" in df.columns:
            dev = pd.to_numeric(df["DeveloperCount"], errors="coerce").fillna(0)
            df["MultipleDevs"] = (dev > 1).astype(int)

        if "DLCCount" in df.columns:
            dlc = pd.to_numeric(df["DLCCount"], errors="coerce").fillna(0)
            df["DLCCountCat"] = np.where(dlc > 1, 2, dlc).astype(int)

        if "Metacritic" in df.columns:
            df["Metacritic_Bins"] = self._safe_qcut_int(df["Metacritic"], q=4, zero_as_zero=True)

        if "MovieCount" in df.columns:
            df["MovieCountCat"] = self._safe_qcut_int(df["MovieCount"], q=4, zero_as_zero=False)

        if "PackageCount" in df.columns:
            package_count = pd.to_numeric(df["PackageCount"], errors="coerce").fillna(0)
            df["PackageCountCat"] = np.where(package_count > 1, 2, package_count).astype(int)

        if "PublisherCount" in df.columns:
            publisher_count = pd.to_numeric(df["PublisherCount"], errors="coerce").fillna(0)
            df["PublisherCountCat"] = (publisher_count > 1).astype(int)

        if {"PriceInitial", "PriceFinal"}.issubset(df.columns):
            price_initial = pd.to_numeric(df["PriceInitial"], errors="coerce").fillna(0)
            price_final = pd.to_numeric(df["PriceFinal"], errors="coerce").fillna(0)

            df["HasDiscount"] = (price_final < price_initial).astype(int)
            df["DiscountAmt"] = price_initial - price_final
            df["DiscountPct"] = np.where(price_initial > 0, (price_initial - price_final) / price_initial, 0.0)
            df["IsFreeFinal"] = (price_final == 0).astype(int)

        if "SupportedLanguages" in df.columns:
            lang_series = df["SupportedLanguages"].fillna("")
            df["HasEnglish"] = lang_series.str.contains("english", case=False, na=False).astype(int)
            df["LanguageCount"] = lang_series.apply(self._count_supported_languages).astype(int)

        for col in ["AboutText", "Background", "ShortDescrip", "DetailedDescrip", "Reviews", "LegalNotice"]:
            if col in df.columns:
                df[f"{col}_Len"] = df[col].fillna("").astype(str).str.len()

        if "Website" in df.columns:
            website_clean = df["Website"].fillna("").astype(str).str.strip().str.lower()
            df["HasWebsite"] = website_clean.ne("").astype(int)
            df["IsComWebsite"] = website_clean.str.rstrip("/").str.endswith(".com").astype(int)
            df["IsHttpWebsite"] = website_clean.str.startswith("http").astype(int)

        if "SupportEmail" in df.columns:
            support_email = df["SupportEmail"].fillna("").astype(str).str.strip()
            df["HasSupportEmail"] = support_email.ne("").astype(int)

        if "SupportURL" in df.columns:
            support_url = df["SupportURL"].fillna("").astype(str).str.strip()
            df["HasSupportURL"] = support_url.ne("").astype(int)

        if "DRMNotice" in df.columns:
            df["HasDRMNotice"] = df["DRMNotice"].fillna("").astype(str).str.strip().ne("").astype(int)

        if "ExtUserAcctNotice" in df.columns:
            df["HasExtUserAcct"] = df["ExtUserAcctNotice"].fillna("").astype(str).str.strip().ne("").astype(int)

        if "LegalNotice" in df.columns:
            df["HasLegalNotice"] = df["LegalNotice"].fillna("").astype(str).str.strip().ne("").astype(int)

        genre_cols = [c for c in df.columns if c.startswith("GenreIs")]
        if genre_cols:
            df["GenreCount"] = df[genre_cols].fillna(False).astype(bool).astype(int).sum(axis=1)

        category_cols = [c for c in df.columns if c.startswith("Category")]
        if category_cols:
            df["CategoryCount"] = df[category_cols].fillna(False).astype(bool).astype(int).sum(axis=1)

        platform_cols = [c for c in ["PlatformWindows", "PlatformLinux", "PlatformMac"] if c in df.columns]
        if platform_cols:
            df["PlatformCount"] = df[platform_cols].fillna(False).astype(bool).astype(int).sum(axis=1)

        reqs_cols = [
            "PCReqsHaveMin", "PCReqsHaveRec", "LinuxReqsHaveMin",
            "LinuxReqsHaveRec", "MacReqsHaveMin", "MacReqsHaveRec",
        ]
        present_reqs = [c for c in reqs_cols if c in df.columns]
        if present_reqs:
            df["ReqsCount"] = df[present_reqs].fillna(False).astype(bool).astype(int).sum(axis=1)

        heavy_tail_cols = [
            "SteamSpyOwners", "SteamSpyOwnersVariance", "SteamSpyPlayersEstimate",
            "SteamSpyPlayersVariance", "AchievementCount", "DLCCount", "MovieCount",
            "ScreenshotCount", "PriceInitial", "PriceFinal",
        ]
        for col in heavy_tail_cols:
            if col in df.columns:
                values = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)
                df[f"{col}_log"] = np.log1p(values)

        if {"SteamSpyPlayersEstimate", "SteamSpyOwners"}.issubset(df.columns):
            owners = pd.to_numeric(df["SteamSpyOwners"], errors="coerce").replace(0, np.nan)
            players = pd.to_numeric(df["SteamSpyPlayersEstimate"], errors="coerce")
            ratio = players / owners
            df["PlayersToOwnersRatio"] = ratio.replace([np.inf, -np.inf], np.nan).fillna(0).clip(0, 10)

        if {"AchievementCount", "PriceFinal"}.issubset(df.columns):
            achievement = pd.to_numeric(df["AchievementCount"], errors="coerce")
            price_final = pd.to_numeric(df["PriceFinal"], errors="coerce")
            df["AchievementsPerPrice"] = achievement / (price_final + 1)

        if {"MovieCount", "ScreenshotCount"}.issubset(df.columns):
            movie = pd.to_numeric(df["MovieCount"], errors="coerce")
            screenshot = pd.to_numeric(df["ScreenshotCount"], errors="coerce")
            df["MoviesPerScreenshot"] = movie / (screenshot + 1)

        drop_cols = [
            "QueryID", "ResponseID", "QueryName", "ResponseName", "AboutText",
            "Background", "ShortDescrip", "DetailedDescrip", "HeaderImage",
            "LegalNotice", "Reviews", "SupportedLanguages", "SupportEmail",
            "SupportURL", "Website", "PCMinReqsText", "PCRecReqsText",
            "LinuxMinReqsText", "LinuxRecReqsText", "MacMinReqsText",
            "MacRecReqsText", "ReleaseDate",
        ]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

        problematic_features = [
            "SteamSpyOwners", "SteamSpyOwnersVariance", "SteamSpyPlayersEstimate",
            "SteamSpyPlayersVariance", "SteamSpyOwners_log", "SteamSpyOwnersVariance_log",
            "SteamSpyPlayersEstimate_log", "SteamSpyPlayersVariance_log",
            "DRMNotice", "ExtUserAcctNotice",
        ]
        if drop_problematic:
            df = df.drop(columns=[c for c in problematic_features if c in df.columns], errors="ignore")

        bool_cols = df.select_dtypes(include="bool").columns.tolist()
        if bool_cols:
            df[bool_cols] = df[bool_cols].astype(int)

        cat_cols = [c for c in ["PriceCurrency", "DRMNotice", "ExtUserAcctNotice"] if c in df.columns]
        for col in cat_cols:
            df[col] = df[col].fillna("missing").astype(str).str.strip()
            df.loc[df[col] == "", col] = "missing"

        # Ensure target column is handled correctly based on whether it is Classification or Regression
        if self.target_col in df.columns:
            if self.target_col == "GamePopularity":
                # Classification target (Milestone 2)
                df[self.target_col] = df[self.target_col].fillna("missing").astype(str).str.strip()
                df.loc[df[self.target_col] == "", self.target_col] = "missing"
            else:
                # Regression target (Milestone 1 - e.g., RecommendationCount)
                df[self.target_col] = pd.to_numeric(df[self.target_col], errors="coerce").fillna(0)

        numeric_cols = [c for c in df.columns if c not in cat_cols + [self.target_col]]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if numeric_cols:
            df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
            medians = df[numeric_cols].median(numeric_only=True)
            df[numeric_cols] = df[numeric_cols].fillna(medians).fillna(0)

        return df

    @staticmethod
    def _count_supported_languages(value):
        if pd.isna(value):
            return 0
        cleaned = re.sub(r"<[^>]+>", " ", str(value))
        parts = [p.strip() for p in re.split(r"[,;|/]", cleaned) if p.strip()]
        return len(parts)

    @staticmethod
    def _safe_qcut_int(series, q=4, zero_as_zero=False):
        s = pd.to_numeric(series, errors="coerce")
        out = pd.Series(np.nan, index=s.index, dtype="float64")

        if zero_as_zero:
            out[:] = 0
            non_zero = s[s > 0].dropna()
            if non_zero.nunique() >= 2:
                bins = pd.qcut(
                    non_zero,
                    q=min(q, non_zero.nunique()),
                    labels=False,
                    duplicates="drop",
                )
                out.loc[bins.index] = bins.astype(float) + 1
            return out.fillna(0).astype(int)

        non_null = s.dropna()
        if non_null.nunique() < 2:
            return s.fillna(0).astype(int)

        bins = pd.qcut(
            non_null,
            q=min(q, non_null.nunique()),
            labels=False,
            duplicates="drop",
        )
        out.loc[bins.index] = bins.astype(float)
        return out.fillna(0).astype(int)

    @staticmethod
    def _load_data(file_path):
        return pd.read_csv(file_path)