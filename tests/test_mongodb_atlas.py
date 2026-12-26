import os

from dotenv import load_dotenv
from pymongo import MongoClient


def test_mongodb_atlas_connection():
    load_dotenv()
    uri = os.getenv("MONGODB_URL")

    if not uri:
        raise ValueError("MONGODB_URL is not set")

    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    try:
        result = client.admin.command("ping")
        assert result["ok"] == 1
    finally:
        client.close()


if __name__ == "__main__":
    test_mongodb_atlas_connection()
    print("MongoDB Atlas connection successful")