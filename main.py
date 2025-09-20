from server import mcp

# Import tools so they get registered via decorators
import tools.csv_tools
import tools.parquet_tools   # internal tools
import tools.graph_db_tool   # fectching ticket info from graph db
import tools.ticket_tool    # ticket sumamrisation report

# Entry point to run the server
if __name__ == "__main__":
    
    mcp.run()




# uv run python -m streamlit run prac_client3.py