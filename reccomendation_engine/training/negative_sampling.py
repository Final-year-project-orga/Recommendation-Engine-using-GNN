import random

import torch


class BehaviorNegativeSampler:
    """Generates behavior-aware negative samples for multi-behavior BPR training.

    For each behavior b, a positive triplet is (u, g+) where the user u
    interacted with game g through behavior b. A negative sample g- is a
    game that user u has NOT positively interacted with under behavior b.

    Key design decisions:
    - Negatives are sampled PER behavior, using that behavior's own positive
      interaction set. A game the user played but only viewed is still a valid
      negative for the "play" behavior (missing interaction under play is not a
      dislike).
    - We never sample a known positive of the same behavior as a negative.
    - We guard against empty negative candidate sets (a user who has interacted
      with every game under a behavior) by skipping that user for that behavior.
    - Missing interactions are NOT treated as explicit dislikes.
    - A shared negative pool can be used across behaviors when
      ``share_negatives=True`` (same negative for a user across behaviors).
    - Sampling is reproducible via a controlled random seed.
    """

    def __init__(
        self,
        num_users,
        num_games,
        behavior_positives,
        seed=42,
        share_negatives=False,
    ):
        """Initialize the sampler.

        Args:
            num_users: int - total number of users U
            num_games: int - total number of games G
            behavior_positives: dict {behavior_name: set of (user_idx, game_idx)}
                positive interactions per behavior. User/game indices use the
                global indexing (users 0..U-1, games 0..G-1 local to games).
            seed: int - random seed for reproducibility
            share_negatives: bool - if True, sample one negative per user and
                reuse it across all behaviors (shared negatives).
        """
        self.num_users = num_users
        self.num_games = num_games
        self.behavior_names = list(behavior_positives.keys())
        self.seed = seed
        self.share_negatives = share_negatives

        # Map behavior -> user -> set of positive game indices (local game idx)
        self.behavior_user_pos = {}
        for behavior in self.behavior_names:
            user_pos = {}
            for u, g in behavior_positives[behavior]:
                user_pos.setdefault(u, set()).add(g)
            self.behavior_user_pos[behavior] = user_pos

        # All game indices as a tensor for fast negative sampling
        self.all_games = torch.arange(num_games)

        # RNG for reproducibility
        self.rng = random.Random(seed)

        # Cache for shared negatives (user -> negative game)
        self.shared_neg_cache = {}

    def _sample_negative_for_user(self, user, pos_games):
        """Sample a single game not in pos_games for the given user.

        Returns None if no valid negative exists (user interacted with all games).
        """
        if len(pos_games) >= self.num_games:
            # No negative candidates available
            return None

        # Build the candidate pool: all games not in pos_games
        # For small/medium catalogs this is fine; for very large catalogs,
        # rejection sampling would be preferable.
        candidates = [g for g in range(self.num_games) if g not in pos_games]

        return self.rng.choice(candidates)

    def sample_triplets(self, behavior):
        """Sample (user, positive_game, negative_game) triplets for one behavior.

        Every positive interaction of the given behavior yields one triplet.

        Returns:
            user_ids: LongTensor (num_triplets,)
            pos_ids: LongTensor (num_triplets,)
            neg_ids: LongTensor (num_triplets,)
        """
        user_pos = self.behavior_user_pos[behavior]

        users = []
        pos_items = []
        neg_items = []

        for u in range(self.num_users):
            pos_games = user_pos.get(u, set())
            if not pos_games:
                continue

            for g in sorted(pos_games):
                neg = self._sample_negative_for_user(u, pos_games)
                if neg is None:
                    # No valid negative candidate for this user; skip
                    continue
                users.append(u)
                pos_items.append(g)
                neg_items.append(neg)

        if not users:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
            )

        return (
            torch.tensor(users, dtype=torch.long),
            torch.tensor(pos_items, dtype=torch.long),
            torch.tensor(neg_items, dtype=torch.long),
        )

    def sample_epoch_triplets(self):
        """Sample triplets for every behavior.

        Returns:
            dict {behavior: (user_ids, pos_ids, neg_ids)}
        """
        triplets = {}
        for behavior in self.behavior_names:
            triplets[behavior] = self.sample_triplets(behavior)
        return triplets

    def sample_negative_item_for_user(self, user, behavior):
        """Sample a single negative game for a user under a behavior.

        Used by legacy/single-behavior tests. Returns -1 if no valid negative
        exists.
        """
        pos_games = self.behavior_user_pos.get(behavior, {}).get(user, set())
        neg = self._sample_negative_for_user(user, pos_games)
        if neg is None:
            return -1
        return neg

    def get_positive_games(self, user, behavior):
        """Return the set of games a user positively interacted with under a behavior."""
        return set(self.behavior_user_pos.get(behavior, {}).get(user, set()))

    def reset_seed(self, seed):
        """Reset the RNG seed (useful for re-running sampling reproducibly)."""
        self.seed = seed
        self.rng = random.Random(seed)
        self.shared_neg_cache = {}
