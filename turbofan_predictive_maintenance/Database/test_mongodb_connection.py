"""Quick MongoDB connection test.

Usage (from the project root, venv activated):
    pip install pymongo python-dotenv certifi
    python test_mongodb_connection.py

Set your connection string in a .env file in the project root:
    MONGODB_URL=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
"""

import os
import sys

import certifi
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError

load_dotenv()

MONGODB_URL = os.getenv("MONGODB_URL") or os.getenv("MONGO_DB_URL")


def main() -> int:
    if not MONGODB_URL:
        print("ERROR: MONGODB_URL is not set. Add it to your .env file or environment.")
        return 1

    try:
        client = MongoClient(
            MONGODB_URL,
            tlsCAFile=certifi.where(),
            serverSelectionTimeoutMS=8000,
        )
        client.admin.command("ping")
        print("SUCCESS: Connected to MongoDB.")
        print("Databases:", client.list_database_names())
        return 0
    
    except PyMongoError as exc:
        print(f"FAILED: Could not connect to MongoDB.\n{exc}")
        print(
            "\nCommon fixes:\n"
            "  - Check username/password (URL-encode special characters)\n"
            "  - In MongoDB Atlas, add your IP under Network Access\n"
            "  - Confirm your internet connection / firewall"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())