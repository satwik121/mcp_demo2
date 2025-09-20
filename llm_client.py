import asyncio
import os
from typing import Optional, List, Dict, Any
from contextlib import AsyncExitStack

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

# Create specific tool schemas
class CSVToolSchema(BaseModel):
    filename: str = Field(description="Name of the CSV file (e.g., 'sample.csv')")

class ParquetToolSchema(BaseModel):
    filename: str = Field(description="Name of the Parquet file")

class TicketToolSchema(BaseModel):
    sr_id: int = Field(description="Service request ID of the ticket")

class MCPTool(BaseTool):
    """Wrapper to make MCP tools work with LangChain"""
    
    def __init__(self, name: str, description: str, session: ClientSession, args_schema=None):
        super().__init__(name=name, description=description, args_schema=args_schema)
        self._session = session
    
    def _run(self, **kwargs) -> str:
        """Synchronous version - not used"""
        raise NotImplementedError("Use async version")
    
    async def _arun(self, **kwargs) -> str:
        """Execute the MCP tool"""
        try:
            result = await self._session.call_tool(self.name, kwargs)
            return str(result.content[0].text if hasattr(result, 'content') and result.content else result)
        except Exception as e:
            raise ToolException(f"Error calling MCP tool {self.name}: {str(e)}")

class SimpleLangChainMCPAgent:
    def __init__(self, server_script_path: str):
        self.server_script_path = server_script_path
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.agent_executor: Optional[AgentExecutor] = None
        
        # Initialize OpenAI
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
    
    async def connect_to_mcp_server(self):
        """Connect to the MCP server"""
        is_python = self.server_script_path.endswith('.py')
        command = "python" if is_python else "node"
        
        server_params = StdioServerParameters(
            command=command,
            args=[self.server_script_path],
            env=None
        )
        
        stdio_transport = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        self.stdio, self.write = stdio_transport
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(self.stdio, self.write)
        )
        
        await self.session.initialize()
        
        # Get available tools
        response = await self.session.list_tools()
        tools = response.tools
        print(f"Connected to MCP server with tools: {[tool.name for tool in tools]}")
        
        return tools
    
    async def setup_agent(self):
        """Setup the LangChain agent with MCP tools"""
        # Connect to MCP server and get tools
        mcp_tools = await self.connect_to_mcp_server()
        
        # Create LangChain tools with proper schemas
        langchain_tools = []
        
        for tool in mcp_tools:
            # Set appropriate schema based on tool name
            args_schema = None
            if tool.name == 'summarize_csv_file':
                args_schema = CSVToolSchema
            elif tool.name == 'summarize_parquet_file':
                args_schema = ParquetToolSchema
            elif tool.name == 'fetch_ticket_info':
                args_schema = TicketToolSchema
            
            langchain_tool = MCPTool(
                name=tool.name,
                description=tool.description,
                session=self.session,
                args_schema=args_schema
            )
            langchain_tools.append(langchain_tool)
        
        # Create the prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that can use tools to answer questions about files and data. You have a tools attached
            When a user asks about a CSV file, use the summarize_csv_file tool with the filename they mention and ticket tool for ticket related queries.

            Also help them with the general queries they ask
            """),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}")
        ])
        
        # Create agent
        agent = create_openai_tools_agent(self.llm, langchain_tools, prompt)
        self.agent_executor = AgentExecutor(agent=agent, tools=langchain_tools, verbose=True)
    
    async def query(self, question: str) -> str:
        """Process a query using the agent"""
        if not self.agent_executor:
            raise ValueError("Agent not setup. Call setup_agent() first.")
        
        try:
            result = await self.agent_executor.ainvoke({"input": question})
            return result["output"]
        except Exception as e:
            return f"Error processing query: {str(e)}"
    
    async def cleanup(self):
        """Clean up resources"""
        await self.exit_stack.aclose()

async def main():
    # Path to your MCP server script
    server_path = "main.py"  # Change this to your MCP server path
    
    # Create agent
    agent = SimpleLangChainMCPAgent(server_path)
    
    try:
        # Setup the agent
        print("Setting up agent...")
        await agent.setup_agent()
        print("Agent ready!")
        
        # Interactive loop
        while True:
            question = input("\nAsk about your data (or 'quit' to exit): ").strip()
            
            if question.lower() == 'quit':
                break
            
            if question:
                print("\nProcessing...")
                answer = await agent.query(question)
                print(f"\nAnswer: {answer}")
            
        # Example usage:
        # "Summarize sample.csv"
        # "What's in the sample.csv file?"
    
    except Exception as e:
        print(f"Error: {str(e)}")
    
    finally:
        await agent.cleanup()

if __name__ == "__main__":
    asyncio.run(main())