import asyncio
import os
from typing import Optional
from contextlib import AsyncExitStack
from langchain.memory import ConversationBufferMemory


from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import BaseTool
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# Tool Schemas
class CSVToolSchema(BaseModel):
    filename: str = Field(description="Name of the CSV file (e.g., 'sample.csv')")

class ParquetToolSchema(BaseModel):
    filename: str = Field(description="Name of the Parquet file")

class TicketToolSchema(BaseModel):
    sr_id: int = Field(description="Service request ID of the ticket")

class TicketSummarisationSchema(BaseModel):
    service_ticket_body: str = Field(description="Full text body of the service ticket to summarise")


class MCPTool(BaseTool):
    """Wrapper to adapt MCP tools for LangChain."""

    def __init__(self, name: str, description: str, session: ClientSession, args_schema=None):
        super().__init__(name=name, description=description, args_schema=args_schema)
        self._session = session

    def _run(self, **kwargs) -> str:
        raise NotImplementedError("Use async version instead")

    async def _arun(self, **kwargs) -> str:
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
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.agent_executor: Optional[AgentExecutor] = None

        # ✅ add conversation memory
        from langchain.memory import ConversationBufferMemory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )

    async def connect_to_mcp_server(self):
        command = "python" if self.server_script_path.endswith(".py") else "node"

        params = StdioServerParameters(command=command, args=[self.server_script_path])
        stdio_transport = await self.exit_stack.enter_async_context(stdio_client(params))
        self.stdio, self.write = stdio_transport

        self.session = await self.exit_stack.enter_async_context(ClientSession(self.stdio, self.write))
        await self.session.initialize()

        tools = (await self.session.list_tools()).tools
        print(f"Connected to MCP server with tools: {[t.name for t in tools]}")
        return tools

    async def setup_agent(self):
        mcp_tools = await self.connect_to_mcp_server()

        langchain_tools = [
            MCPTool(
                name=tool.name,
                description=tool.description,
                session=self.session,
                args_schema=self.SCHEMA_MAP.get(tool.name),
            )
            for tool in mcp_tools
        ]

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant with access to tools.
            - Use summarize_csv_file for CSV queries
            - Use summarize_parquet_file for Parquet queries
            - Use fetch_ticket_info to fetch ticket details
            - Use ticket_summarisation_report to get summarise ticket prompt and as per the instructions gave the text into that structured format
            Also handle general questions when tools are not needed."""),

            ("placeholder", "{chat_history}"),  # ✅ memory goes here
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])

        agent = create_openai_tools_agent(self.llm, langchain_tools, prompt)

        # ✅ plug in memory
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=langchain_tools,
            verbose=True,
            memory=self.memory
        )



    async def query(self, question: str) -> str:
        if not self.agent_executor:
            raise ValueError("Agent not setup. Call setup_agent() first.")
        try:
            result = await self.agent_executor.ainvoke({"input": question})
            return result["output"]
        except Exception as e:
            return f"Error processing query: {e}"

    async def cleanup(self):
        await self.exit_stack.aclose()


async def main():
    agent = SimpleLangChainMCPAgent("main.py")  # Path to MCP server script

    try:
        print("Setting up agent...")
        await agent.setup_agent()
        print("Agent ready!")

        while True:
            question = input("\nAsk about your data (or 'quit' to exit): ").strip()
            if question.lower() == "quit":
                break

            if question:
                print("\nProcessing...")
                answer = await agent.query(question)
                print(f"\nAnswer: {answer}")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        await agent.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
