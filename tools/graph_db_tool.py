# tools/neo4j_tools.py

from server import mcp
from utils.file_reader import get_ticket_info_by_id

@mcp.tool()
def fetch_ticket_info(sr_id: int) -> dict:
    """
    Fetch ticket information from the Neo4j database using sr_id.
    
    Args:
        sr_id: The service request ID of the ticket.
        
    Returns:
        A dictionary containing 'sr_id', 'description', and 'comments', or None if not found.
    """
    return get_ticket_info_by_id(sr_id)
