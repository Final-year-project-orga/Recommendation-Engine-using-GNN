"""MongoDB connection and game/user inventory service using PyMongo."""

import os
import logging
import random
from typing import Dict, Any, List, Optional
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_mongo_client: Optional[MongoClient] = None
_db = None


def get_mongo_client() -> MongoClient:
    global _mongo_client
    if _mongo_client is None:
        uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
        try:
            _mongo_client = MongoClient(uri, serverSelectionTimeoutMS=3000)
            _mongo_client.admin.command('ping')
            logger.info(f"Successfully connected to MongoDB at {uri}")
        except Exception as e:
            logger.warning(f"Failed to connect to MongoDB ({e}). Running in offline/fallback mode.")
            _mongo_client = None
    return _mongo_client


def get_db():
    global _db
    if _db is None:
        client = get_mongo_client()
        if client is not None:
            # Database name: "games"
            _db = client["games"]
    return _db


def seed_database():
    """Flood MongoDB 'games' database, 'games_data' collection with at least 100 rich games."""
    db = get_db()
    if db is None:
        logger.warning("MongoDB not available. Skipping database seeding.")
        return False

    try:
        games_col = db["games_data"]
        users_col = db["users"]

        # Always ensure at least 100 games
        if games_col.count_documents({}) < 100:
            games_col.delete_many({}) # Clean slate for full flood

            base_titles = [
                "Elden Ring", "Cyberpunk 2077", "Baldur's Gate 3", "Counter-Strike 2", "Hades II",
                "Grand Theft Auto V", "Sid Meier's Civilization VI", "Stardew Valley", "Forza Horizon 5",
                "EA Sports FC 25", "Hogwarts Legacy", "Helldivers 2", "Palworld", "Monster Hunter Wilds",
                "Black Myth: Wukong", "Dragon's Dogma 2", "Tekken 8", "Street Fighter 6", "Final Fantasy VII Rebirth",
                "Alan Wake 2", "Resident Evil 4", "Dead Space", "Armored Core VI", "Starfield",
                "Diablo IV", "Zelda: Tears of the Kingdom", "Super Mario Odyssey", "Metroid Prime 4", "Persona 3 Reload",
                "Like a Dragon: Infinite Wealth", "Prince of Persia: The Lost Crown", "Suicide Squad", "Skull and Bones",
                "Destiny 2", "Apex Legends", "Warframe", "Dota 2", "League of Legends", "Valorant",
                "Overwatch 2", "Call of Duty: Modern Warfare III", "Battlefield 2042", "Rainbow Six Siege", "Rust",
                "Ark: Survival Ascended", "Subnautica", "The Witcher 3: Wild Hunt", "Red Dead Redemption 2", "God of War Ragnarok",
                "Spider-Man 2", "Horizon Forbidden West", "Ghost of Tsushima", "Death Stranding", "Control",
                "Disco Elysium", "Hollow Knight", "Celeste", "Dead Cells", "Slay the Spire",
                "Factorio", "Satisfactory", "RimWorld", "Cities: Skylines II", "Planet Zoo",
                "Kerbal Space Program", "Microsoft Flight Simulator", "Assetto Corsa Competizione", "Dirt Rally 2.0", "F1 24",
                "NBA 2K25", "Madden NFL 25", "WWE 2K24", "PGA Tour", "MLB The Show 24",
                "Age of Empires IV", "Total War: Warhammer III", "Stellaris", "Crusader Kings III", "Hearts of Iron IV",
                "Company of Heroes 3", "XCOM 2", "Divinity: Original Sin 2", "Path of Exile", "Grim Dawn",
                "Torchlight II", "Diablo II: Resurrected", "Titan Quest", "Last Epoch", "V Rising",
                "Valheim", "Enshrouded", "Nightingale", "Sons of the Forest", "Green Hell",
                "The Forest", "Rafty", "Terraria", "Risk of Rain 2", "Gunfire Reborn"
            ]

            genres_pool = [
                "RPG|Action", "Action|FPS", "Strategy|Simulation", "Simulation|Indie|RPG",
                "Action|Open World", "Sports|Simulation", "Racing|Sports", "Indie|Roguelike",
                "Action|Adventure", "Strategy|RPG", "MMORPG|Action", "Horror|Action"
            ]

            platforms_pool = [
                "PC|PS5|Xbox", "PC|PS5", "PC", "PC|Switch", "PC|Switch|Mobile", "PC|Xbox", "PC|PS5|Xbox|Switch"
            ]

            images_pool = [
                "https://images.unsplash.com/photo-1538481199705-c710c4e965fc?auto=format&fit=crop&w=600&q=80",
                "https://images.unsplash.com/photo-1542751371-adc38448a05e?auto=format&fit=crop&w=600&q=80",
                "https://images.unsplash.com/photo-1612287233202-b51b366167ef?auto=format&fit=crop&w=600&q=80",
                "https://images.unsplash.com/photo-1550745165-9bc0b252726f?auto=format&fit=crop&w=600&q=80",
                "https://images.unsplash.com/photo-1511512578047-dfb367046420?auto=format&fit=crop&w=600&q=80",
                "https://images.unsplash.com/photo-1612810806563-4cb8265db55f?auto=format&fit=crop&w=600&q=80",
                "https://images.unsplash.com/photo-1560253023-3ec5d502959f?auto=format&fit=crop&w=600&q=80",
                "https://images.unsplash.com/photo-1511919884226-fd3cad34687c?auto=format&fit=crop&w=600&q=80",
                "https://images.unsplash.com/photo-1508098682722-e99c43a406b2?auto=format&fit=crop&w=600&q=80"
            ]

            games_to_insert = []
            for idx, title in enumerate(base_titles, start=101):
                games_to_insert.append({
                    "game_id": idx,
                    "name": title,
                    "genres": random.choice(genres_pool),
                    "platforms": random.choice(platforms_pool),
                    "price": random.choice([0, 499, 999, 1499, 1999, 2499, 2999, 3999, 4999]),
                    "rating": round(random.uniform(3.5, 4.9), 1),
                    "popularity": random.randint(70, 100),
                    "multiplayer": random.choice([True, False]),
                    "image_url": random.choice(images_pool)
                })

            games_col.insert_many(games_to_insert)
            logger.info(f"Successfully flooded MongoDB with {len(games_to_insert)} games in database 'games', collection 'games_data'.")

        # 2. Ensure Users Collection
        if users_col.count_documents({}) == 0:
            sample_users = [
                {"user_id": "U0", "username": "Saptarshi", "preferred_genres": ["RPG", "Action"], "platforms": ["PC", "PS5"], "level": 42},
                {"user_id": "U1", "username": "Swarnava", "preferred_genres": ["Strategy", "Simulation"], "platforms": ["PC"], "level": 28},
                {"user_id": "U2", "username": "Shubhadip", "preferred_genres": ["Action", "FPS"], "platforms": ["PC", "Xbox"], "level": 35},
                {"user_id": "U3", "username": "Retovash", "preferred_genres": ["Indie", "RPG"], "platforms": ["PC", "Switch"], "level": 19},
                {"user_id": "U4", "username": "GuestShopper", "preferred_genres": ["Sports", "Racing"], "platforms": ["PC", "PS5"], "level": 10}
            ]
            users_col.insert_many(sample_users)
            logger.info("Successfully seeded 5 users into MongoDB collection 'users'.")

        return True
    except Exception as e:
        logger.error(f"Error seeding MongoDB: {e}")
        return False


def get_available_items_mongo(item_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Fetch available game metadata for given game IDs from MongoDB 'games' database, 'games_data' collection."""
    db = get_db()
    if db is None:
        return {}

    try:
        games_col = db["games_data"]
        formatted_ids = []
        for i in item_ids:
            formatted_ids.append(i)
            if isinstance(i, str) and i.isdigit():
                formatted_ids.append(int(i))
            elif isinstance(i, int):
                formatted_ids.append(str(i))

        query = {"game_id": {"$in": formatted_ids}}
        cursor = games_col.find(query)
        products = {}
        for doc in cursor:
            gid = str(doc.get("game_id"))
            genres_raw = doc.get("genres", "Action")
            genres_list = genres_raw.split("|") if isinstance(genres_raw, str) else genres_raw

            platforms_raw = doc.get("platforms", "PC")
            platforms_list = platforms_raw.split("|") if isinstance(platforms_raw, str) else platforms_raw

            price_raw = float(doc.get("price", 1999))
            price_val = price_raw / 100.0 if price_raw > 100 else price_raw

            products[gid] = {
                "game_id": gid,
                "item_id": gid,
                "name": doc.get("name", f"Game {gid}"),
                "genres": genres_list,
                "category": genres_list[0] if genres_list else "Action",
                "brand": "Valve",
                "platforms": platforms_list,
                "price": price_val,
                "rating": float(doc.get("rating", 4.5)),
                "popularity": int(doc.get("popularity", 80)),
                "multiplayer": bool(doc.get("multiplayer", True)),
                "image_url": doc.get("image_url", "https://images.unsplash.com/photo-1538481199705-c710c4e965fc?auto=format&fit=crop&w=600&q=80"),
                "stock": 50
            }
        return products
    except Exception as e:
        logger.warning(f"MongoDB query failed ({e}). Returning empty dict.")
        return {}
