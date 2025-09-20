import streamlit as st

# st.set_page_config(page_title="LLM MCP Orchestration", page_icon="⚡", layout="wide")

st.title("⚡ End-to-End Orchestration Demo")
st.subheader("Graph DB + MCP + LangChain + Streamlit")

st.markdown("""
Welcome to the **LLM MCP Orchestration Demo**.  
This project demonstrates how to combine modern components into a unified conversational AI system:

---

### 🚀 Architecture

1. **MCP Server (`main.py`)**
   - Registers tools via decorators.
   - Tools implemented:
     - **Summarize CSV File**
     - **Summarize Parquet File**
     - **Fetch Ticket Info** (from Neo4j)
     - **Ticket Summarisation Report**

2. **Graph Database (Neo4j)**
   - Stores service request/ticket data.
   - Queried by MCP tools for contextual ticket info.

3. **LangChain Agent**
   - Powered by `ChatOpenAI`.
   - Uses MCP tools as callable actions.
   - Maintains chat memory for natural conversations.

4. **Streamlit UI**
   - Chat-first interface.
   - Routes user queries → LangChain Agent → MCP Tools → Results.
   - Interactive, client-friendly display.

---

### 🎯 Demo Flow
1. Navigate to the **Chat Page** from the sidebar.  
2. Ask questions like:
   - *"Summarize the CSV file data"*
   - *"Fetch details for ticket 123"*
   - *"Summarize this service request body"*

3. The system orchestrates **LLM → MCP → Graph DB** to give contextual answers.

---

### ✅ Why This Matters
- **Seamless Orchestration** of multiple systems.  
- **Scalable**: easily add new MCP tools.  
- **Client-ready**: clean UI with explainable flow.  

---
""")

st.info("👉 Use the sidebar to switch to the **Chat Page** and try the demo live!")
