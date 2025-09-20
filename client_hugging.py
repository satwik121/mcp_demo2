import asyncio
import os
from typing import Optional, List, Dict, Any, Iterator
from contextlib import AsyncExitStack
import json
import re

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import BaseTool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel  # Changed from LLM
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.tools import ToolException
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult  # Added these imports
from pydantic import BaseModel, Field

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

from dotenv import load_dotenv

load_dotenv()

# Create specific tool schemas
class CSVToolSchema(BaseModel):
    filename: str = Field(description="Name of the CSV file (e.g., 'sample.csv')")

class ParquetToolSchema(BaseModel):
    filename: str = Field(description="Name of the Parquet file")

class TicketToolSchema(BaseModel):
    sr_id: int = Field(description="Service request ID of the ticket")

class HuggingFaceChatModel(BaseChatModel):  # Changed to inherit from BaseChatModel
    """Custom LangChain Chat Model wrapper for Hugging Face models"""
    
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    cache_dir: str = "D:/huggingface/models"
    max_new_tokens: int = 512
    temperature: float = 0.7
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model = None
        self._tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """Load the Hugging Face model and tokenizer"""
        print(f"Loading model: {self.model_name}")
        
        # Fixed: use torch_dtype properly
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",  # Let the model decide the best dtype
            device_map="auto",
            cache_dir=self.cache_dir
        )
        
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir
        )
        
        # Set pad_token if it doesn't exist
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        
        print("Model loaded successfully!")
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate chat response from the model"""
        
        # Convert messages to the format expected by the tokenizer
        formatted_messages = []
        for message in messages:
            if isinstance(message, SystemMessage):
                formatted_messages.append({"role": "system", "content": message.content})
            elif isinstance(message, HumanMessage):
                formatted_messages.append({"role": "user", "content": message.content})
            elif isinstance(message, AIMessage):
                formatted_messages.append({"role": "assistant", "content": message.content})
        
        # Apply chat template
        text = self._tokenizer.apply_chat_template(
            formatted_messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize input
        model_inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        
        # Generate response
        with torch.no_grad():
            generated_ids = self._model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True if self.temperature > 0 else False,
                pad_token_id=self._tokenizer.pad_token_id
            )
        
        # Remove prompt tokens from output
        generated_ids = [
            output_ids[len(input_ids):] 
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        # Decode response
        response = self._tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # Apply stop sequences if provided
        if stop:
            for stop_seq in stop:
                if stop_seq in response:
                    response = response.split(stop_seq)[0]
        
        response = response.strip()
        
        # Return ChatResult with ChatGeneration
        message = AIMessage(content=response)
        generation = ChatGeneration(message=message)
        return ChatResult(generations=[generation])
    
    @property
    def _identifying_params(self) -> Dict[str, Any]:
        """Get the identifying parameters."""
        return {
            "model_name": self.model_name,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature
        }
    
    @property
    def _llm_type(self) -> str:
        """Return type of llm."""
        return "huggingface_chat_custom"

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
            print(f"DEBUG: Calling MCP tool '{self.name}' with args: {kwargs}")
            result = await self._session.call_tool(self.name, kwargs)
            print(f"DEBUG: MCP tool result type: {type(result)}")
            
            if hasattr(result, 'content') and result.content:
                # Handle different content types
                content = result.content[0]
                print(f"DEBUG: Content type: {type(content)}")
                if hasattr(content, 'text'):
                    output = str(content.text)
                else:
                    output = str(content)
            else:
                output = str(result)
            
            print(f"DEBUG: Final tool output: {output}")
            return output
        except Exception as e:
            print(f"DEBUG: Error in MCP tool: {str(e)}")
            raise ToolException(f"Error calling MCP tool {self.name}: {str(e)}")

class SimpleLangChainMCPAgent:
    def __init__(self, server_script_path: str, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", cache_dir: str = "D:/huggingface/models"):
        self.server_script_path = server_script_path
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.agent_executor: Optional[AgentExecutor] = None
        
        # Initialize Hugging Face Chat Model
        print("Initializing Hugging Face Chat Model...")
        self.llm = HuggingFaceChatModel(  # Changed to use the chat model
            model_name=model_name,
            cache_dir=cache_dir,
            max_new_tokens=1024,  # Increased for better tool calling
            temperature=0.0  # Set to 0 for more deterministic tool calling
        )
        print("Chat Model initialized!")
    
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
            ("system", """You are a helpful assistant that can use tools to answer questions about files and data. 

Available tools:
- summarize_csv_file: Use this to analyze CSV files. Provide the filename as parameter.
- summarize_parquet_file: Use this to analyze Parquet files. Provide the filename as parameter.  
- fetch_ticket_info: Use this to get ticket information. Provide the sr_id as parameter.

IMPORTANT INSTRUCTIONS:
- When a user asks about a CSV file (like "sr.csv", "sample.csv", etc.), ALWAYS use the summarize_csv_file tool with the exact filename they mention.
- When a user asks about a Parquet file, ALWAYS use the summarize_parquet_file tool.
- When a user asks about ticket information with an ID number, ALWAYS use the fetch_ticket_info tool.
- For questions like "length of sr.csv", "analyze sr.csv", "what's in sr.csv", etc., use summarize_csv_file with filename "sr.csv".
- Extract the filename from the user's question and use it exactly as mentioned.

Examples:
- User: "length of sr.csv" → Use summarize_csv_file with filename="sr.csv"
- User: "what's in sample.csv" → Use summarize_csv_file with filename="sample.csv"  
- User: "get ticket 12345" → Use fetch_ticket_info with sr_id=12345

For simple greetings like 'hi' or 'hello', respond directly without using tools."""),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}")
        ])
        
        # Create agent with OpenAI tools format
        agent = create_openai_tools_agent(self.llm, langchain_tools, prompt)
        self.agent_executor = AgentExecutor(
            agent=agent, 
            tools=langchain_tools, 
            verbose=True,
            max_iterations=5,  # Increased iterations
            early_stopping_method="generate",
            return_intermediate_steps=True,
            handle_parsing_errors=True  # Added to handle parsing errors gracefully
        )
    
    async def query(self, question: str) -> str:
        """Process a query using the agent"""
        if not self.agent_executor:
            raise ValueError("Agent not setup. Call setup_agent() first.")
        
        try:
            print(f"\nProcessing query: {question}")
            result = await self.agent_executor.ainvoke({"input": question})
            return result["output"]
        except Exception as e:
            print(f"Error details: {str(e)}")
            import traceback
            traceback.print_exc()
            return f"Error processing query: {str(e)}"
    
    async def cleanup(self):
        """Clean up resources"""
        await self.exit_stack.aclose()

async def main():
    # Path to your MCP server script
    server_path = "main.py"  # Change this to your MCP server path
    
    # Create agent with Hugging Face model
    agent = SimpleLangChainMCPAgent(
        server_script_path=server_path,
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        cache_dir="D:/huggingface/models"
    )
    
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
    
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
    
    finally:
        await agent.cleanup()

if __name__ == "__main__":
    asyncio.run(main())