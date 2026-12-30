"""Dataset splitter with chronological ordering and leak prevention for Person 1."""

import logging
import pandas as pd
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)


class DatasetSplitter:
    """Splits interactions into train, validation, and test sets."""

    def __init__(
        self,
        method: str = "chronological",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42
    ):
        self.method = method.lower()
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

    def split(self, interactions_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Perform train/val/test split with leak prevention."""
        df = interactions_df.copy()

        if self.method == "chronological" and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            if df["timestamp"].notna().sum() > 0:
                df = df.sort_values(by="timestamp").reset_index(drop=True)
                n = len(df)
                train_idx = int(n * self.train_ratio)
                val_idx = int(n * (self.train_ratio + self.val_ratio))

                train_df = df.iloc[:train_idx]
                val_df = df.iloc[train_idx:val_idx]
                test_df = df.iloc[val_idx:]

                logger.info("Performed chronological dataset split.")
                return train_df, val_df, test_df

        # Fallback to per-user chronological or random split if no timestamps
        logger.info("Timestamps unavailable or random splitting requested. Performing per-user chronological/random split.")
        train_list, val_list, test_list = [], [], []

        for uid, group in df.groupby("internal_user_id"):
            group = group.sample(frac=1.0, random_state=self.random_seed).reset_index(drop=True)
            n = len(group)
            if n < 3:
                # If too few interactions, put all in train to avoid empty test/val
                train_list.append(group)
                continue

            tr_idx = max(1, int(n * self.train_ratio))
            v_idx = max(tr_idx + 1, int(n * (self.train_ratio + self.val_ratio)))

            train_list.append(group.iloc[:tr_idx])
            val_list.append(group.iloc[tr_idx:v_idx])
            test_list.append(group.iloc[v_idx:])

        train_df = pd.concat(train_list, ignore_index=True) if train_list else pd.DataFrame(columns=df.columns)
        val_df = pd.concat(val_list, ignore_index=True) if val_list else pd.DataFrame(columns=df.columns)
        test_df = pd.concat(test_list, ignore_index=True) if test_list else pd.DataFrame(columns=df.columns)

        return train_df, val_df, test_df
