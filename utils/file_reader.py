# utils/file_reader.py

import pandas as pd
from pathlib import Path
from neo4j import GraphDatabase

# Neo4j connection details
URI = "bolt://localhost:7687"     # or your Neo4j Aura URI
USER = "neo4j"                    # your username
PASSWORD = "Satwik@121"           # your password

class TicketDB:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def get_ticket_info(self, sr_id: int) -> dict:
        query = """
        MATCH (t:Ticket {sr_id: $sr_id})
        RETURN t.sr_description AS description, 
               t.sr_comments AS comments
        """
        with self.driver.session() as session:
            result = session.run(query, sr_id=sr_id)
            record = result.single()
            if record:
                return {
                    "sr_id": sr_id,
                    "description": record["description"],
                    "comments": record["comments"]
                }
            else:
                return None


# ===================== CSV / Parquet Utilities =====================
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def read_csv_summary(filename: str) -> str:
    file_path = DATA_DIR / filename
    df = pd.read_csv(file_path)
    return f"CSV file '{filename}' has {len(df)} rows and {len(df.columns)} columns."

def read_parquet_summary(filename: str) -> str:
    file_path = DATA_DIR / filename
    df = pd.read_parquet(file_path)
    return f"Parquet file '{filename}' has {len(df)} rows and {len(df.columns)} columns."


# ===================== Module-level DB Helper =====================
# Initialize Neo4j connection once
db = TicketDB(URI, USER, PASSWORD)

def get_ticket_info_by_id(sr_id: int) -> dict:
    """
    Fetch ticket information from the Neo4j database.
    Args:
        sr_id: The service request ID of the ticket.
    Returns:
        A dictionary with ticket details or None if not found.
    """
    return db.get_ticket_info(sr_id)
