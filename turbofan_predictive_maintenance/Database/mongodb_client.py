import os
from pathlib import Path

from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import PyMongoError
from dotenv import load_dotenv

# project root = two folders above Database/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_env = PROJECT_ROOT / ".env"
if _env.is_dir():  # in case .env is still a folder
    _env = _env / ".env"
load_dotenv(_env)


class MongoDBClient:
    def __init__(self):
        self.uri = os.getenv("MONGODB_URI") or os.getenv("MONGODB_URL")
        self.database_name = os.getenv("MONGODB_DATABASE", "turbofan_db")

        if not self.uri:
            raise ValueError("MONGODB_URI is missing from .env")

        self.client = MongoClient(
            self.uri,
            serverSelectionTimeoutMS=5000
        )

        self.db = self.client[self.database_name]

        self.sensor_collection = self.db["engine_sensor_data"]
        self.prediction_collection = self.db["predictions"]

        self.create_indexes()

    def test_connection(self):
        try:
            self.client.admin.command("ping")
            return True
        except PyMongoError as error:
            raise ConnectionError(
                f"MongoDB connection failed: {error}"
            )

    def create_indexes(self):
        self.sensor_collection.create_index(
            [("unit", ASCENDING), ("cycle", ASCENDING)]
        )

        self.prediction_collection.create_index(
            [("unit", ASCENDING), ("created_at", DESCENDING)]
        )

    def save_sensor_data(self, records):
        if not records:
            return 0

        result = self.sensor_collection.insert_many(records)
        return len(result.inserted_ids)

    def save_predictions(self, records):
        if not records:
            return 0

        result = self.prediction_collection.insert_many(records)
        return len(result.inserted_ids)

    def get_predictions(self, unit_id=None, limit=100):
        query = {}

        if unit_id is not None:
            query["unit"] = unit_id

        return list(
            self.prediction_collection.find(
                query,
                {"_id": 0}
            )
            .sort("created_at", DESCENDING)
            .limit(limit)
        )

    def close(self):
        self.client.close()