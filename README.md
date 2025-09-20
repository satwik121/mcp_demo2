# End-to-End Orchestration: Graph DB + MCP + LangChain + Streamlit

This project demonstrates orchestration of a **Graph Database (Neo4j)**, **Model Context Protocol (MCP)** server, **LangChain agent**, and **Streamlit UI** to provide an interactive conversational system.

---

## 🚀 Architecture

1. **MCP Server (`main.py`)**
   - Runs a server that registers tools via decorators.
   - Tools implemented:
     - `summarize_csv_file` – summarize CSV data.
     - `summarize_parquet_file` – summarize Parquet data.
     - `fetch_ticket_info` – fetch ticket details from Neo4j Graph DB.
     - `ticket_summarisation_report` – summarize a service ticket body.

2. **Graph DB (Neo4j)**
   - Runs on a configured port.
   - Stores service request/ticket data.
   - Queried by MCP tools for ticket info retrieval.

3. **LangChain Agent**
   - Powered by `ChatOpenAI`.
   - Uses MCP tools as callable actions.
   - Maintains conversation history with `ConversationBufferMemory`.

4. **Streamlit UI**
   - Chat-based interface.
   - Handles user queries, routes them to LangChain + MCP, and displays results interactively.

---

## ⚙️ Setup Instructions

### Prerequisites
- Python 3.9+
- Neo4j running locally or remotely
- OpenAI API key

### Install Dependencies
```bash
pip install -r requirements.txt
