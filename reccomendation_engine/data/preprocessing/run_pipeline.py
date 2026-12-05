"""Main execution script for Person 1's data preprocessing and graph construction pipeline."""

import os
try:
    import yaml
except ImportError:
    yaml = None
import logging

from reccomendation_engine.data.preprocessing.data_loader import DataLoader
from reccomendation_engine.data.preprocessing.data_cleaner import DataCleaner
from reccomendation_engine.data.preprocessing.id_mapper import IDMapper
from reccomendation_engine.data.preprocessing.dataset_splitter import DatasetSplitter
from reccomendation_engine.data.preprocessing.graph_builder import GraphBuilder
from reccomendation_engine.data.preprocessing.graph_exporter import GraphExporter
from reccomendation_engine.data.preprocessing.statistics import StatisticsCalculator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("PipelineRunner")


def load_config(config_path: str = "reccomendation_engine/config/data_config.yaml") -> dict:
    if yaml is not None and os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f) or {}
    return {
        "dataset": {"raw_data_dir": "reccomendation_engine/data/raw", "processed_data_dir": "reccomendation_engine/data/processed"},
        "behaviors": ["view", "click", "wishlist", "play", "complete"],
        "split": {"method": "chronological", "train_ratio": 0.8, "validation_ratio": 0.1, "test_ratio": 0.1, "random_seed": 42}
    }


def run_preprocessing_pipeline():
    config = load_config()
    dataset_cfg = config.get("dataset", {})
    behaviors = config.get("behaviors", ["view", "click", "wishlist", "play", "complete"])
    split_cfg = config.get("split", {})

    raw_dir = dataset_cfg.get("raw_data_dir", "reccomendation_engine/data/raw")
    processed_dir = dataset_cfg.get("processed_data_dir", "reccomendation_engine/data/processed")

    logger.info("Step 1: Loading raw data...")
    loader = DataLoader(raw_data_dir=raw_dir)
    games_df, users_df, interactions_df = loader.load_raw_data()

    logger.info("Step 2: Cleaning data...")
    cleaner = DataCleaner(valid_behaviors=behaviors)
    cleaned = cleaner.clean(games_df, users_df, interactions_df)
    games_df = cleaned["games_df"]
    users_df = cleaned["users_df"]
    interactions_df = cleaned["interactions_df"]

    logger.info("Step 3: Generating deterministic ID mappings...")
    mapper = IDMapper(processed_data_dir=processed_dir)
    interactions_df, user_to_idx, game_to_idx = mapper.fit_transform(users_df, games_df, interactions_df)
    num_users = len(user_to_idx)
    num_games = len(game_to_idx)

    logger.info(f"Mapped {num_users} users and {num_games} games.")

    logger.info("Step 4: Performing train/validation/test split...")
    splitter = DatasetSplitter(
        method=split_cfg.get("method", "chronological"),
        train_ratio=split_cfg.get("train_ratio", 0.8),
        val_ratio=split_cfg.get("validation_ratio", 0.1),
        test_ratio=split_cfg.get("test_ratio", 0.1),
        random_seed=split_cfg.get("random_seed", 42),
    )
    train_df, val_df, test_df = splitter.split(interactions_df)

    logger.info(f"Split sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    logger.info("Step 5: Constructing behavior-specific training graphs...")
    builder = GraphBuilder(num_users=num_users, num_games=num_games, behavior_names=behaviors)
    train_adjs = builder.build_graphs(train_df)

    logger.info("Step 6: Exporting processed data and graphs...")
    exporter = GraphExporter(processed_data_dir=processed_dir)
    exporter.export(
        games_df=games_df,
        users_df=users_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        adjs=train_adjs,
        num_users=num_users,
        num_games=num_games,
        behavior_names=behaviors,
    )

    logger.info("Step 7: Calculating dataset statistics...")
    stats_calc = StatisticsCalculator(processed_data_dir=processed_dir)
    stats_calc.calculate_and_save(users_df, games_df, interactions_df, train_df, train_adjs, behaviors)

    logger.info("Person 1 data preprocessing and graph construction pipeline completed successfully!")


if __name__ == "__main__":
    run_preprocessing_pipeline()
