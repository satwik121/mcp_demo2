import os
import logging
import streamlit as st
import asyncio
import threading

from dotenv import load_dotenv

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import BaseTool
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.tools import ToolException
from langchain.memory import ConversationBufferMemory
from pydantic import BaseModel, Field
# from home import *
import streamlit as st
# st.set_page_config(page_title="LLM MCP Chat", page_icon="🤖")
# -------------------------------------------------------------------
# Logging setup
# -------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# -------------------------------------------------------------------
# Load env
# -------------------------------------------------------------------
load_dotenv()


# -------------------------------------------------------------------
# Tool Schemas
# -------------------------------------------------------------------
class CSVToolSchema(BaseModel):
    filename: str = Field(description="Name of the CSV file")


class ParquetToolSchema(BaseModel):
    filename: str = Field(description="Name of the Parquet file")


class TicketToolSchema(BaseModel):
    sr_id: int = Field(description="Service request ID")


class TicketSummarisationSchema(BaseModel):
    service_ticket_body: str = Field(description="Full text body of the ticket")


class MCPTool(BaseTool):
    def __init__(self, name: str, description: str, session: ClientSession, args_schema=None):
        super().__init__(name=name, description=description, args_schema=args_schema)
        self._session = session

    def _run(self, **kwargs):
        raise NotImplementedError("Use async instead")

    async def _arun(self, **kwargs):
        try:
            result = await self._session.call_tool(self.name, kwargs)
            return str(result.content[0].text if getattr(result, "content", None) else result)
        except Exception as e:
            raise ToolException(f"Error calling MCP tool {self.name}: {e}")


class SimpleLangChainMCPAgent:
    SCHEMA_MAP = {
        "summarize_csv_file": CSVToolSchema,
        "summarize_parquet_file": ParquetToolSchema,
        "fetch_ticket_info": TicketToolSchema,
        "ticket_summarisation_report": TicketSummarisationSchema,
    }

    def __init__(self, server_script_path: str):
        self.server_script_path = server_script_path
        self.session = None
        self.exit_stack = None
        self.agent_executor = None

        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
        )

        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )

    async def setup_agent(self):
        from contextlib import AsyncExitStack

        self.exit_stack = AsyncExitStack()

        command = "python" if self.server_script_path.endswith(".py") else "node"
        params = StdioServerParameters(command=command, args=[self.server_script_path])
        stdio_transport = await self.exit_stack.enter_async_context(stdio_client(params))
        self.stdio, self.write = stdio_transport

        self.session = await self.exit_stack.enter_async_context(ClientSession(self.stdio, self.write))
        await self.session.initialize()

        tools = (await self.session.list_tools()).tools
        logger.info(f"Connected to MCP server with tools: {[t.name for t in tools]}")

        langchain_tools = [
            MCPTool(
                name=tool.name,
                description=tool.description,
                session=self.session,
                args_schema=self.SCHEMA_MAP.get(tool.name),
            )
            for tool in tools
        ]

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", """You are a helpful assistant with access to tools."""),
                ("placeholder", "{chat_history}"),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )

        agent = create_openai_tools_agent(self.llm, langchain_tools, prompt)

        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=langchain_tools,
            verbose=True,
            memory=self.memory,
        )

    async def query(self, question: str):
        result = await self.agent_executor.ainvoke({"input": question})
        return result["output"]


# -------------------------------------------------------------------
# Background event loop runner
# -------------------------------------------------------------------
class AsyncLoopThread:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run_coro(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()


# -------------------------------------------------------------------
# Streamlit App
# -------------------------------------------------------------------
st.set_page_config(page_title="LLM MCP Chat", page_icon="🤖")

tab1, tab2 = st.tabs(["🏠 Home", "🤖 Chatbot"])

# ---------------- Home Tab ----------------
with tab1:
    from home import *

# ---------------- Chatbot Tab ----------------
with tab2:
    if "loop" not in st.session_state:
        st.session_state.loop = AsyncLoopThread()
    if "agent" not in st.session_state:
        agent = SimpleLangChainMCPAgent("main.py")
        st.session_state.loop.run_coro(agent.setup_agent())
        st.session_state.agent = agent
        st.session_state.messages = []
        logger.info("Agent initialized")

    st.title("🤖 LLM MCP Chat")

    # Show history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
    if prompt := st.chat_input("Ask about your data..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("⏳ Thinking...")

            response = st.session_state.loop.run_coro(st.session_state.agent.query(prompt))
            placeholder.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})


