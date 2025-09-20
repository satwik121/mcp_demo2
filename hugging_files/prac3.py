import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import initialize_agent, Tool, AgentType
# from langchain import LLMChain
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from transformers import pipeline
import datetime
from langchain.chains import LLMChain   # ✅ correct import

# ----------------------------
# 1. Load Hugging Face model
# ----------------------------
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
cache_dir = "D:/huggingface/models"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    cache_dir=cache_dir
)
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)

# Create a text-generation pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=256,
    do_sample=True,
    temperature=0.7
)

# Wrap HF model for LangChain
llm = HuggingFacePipeline(pipeline=pipe)

# ----------------------------
# 2. Define a tool
# ----------------------------
def get_current_time(_):
    return f"The current time is {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

tools = [
    Tool(
        name="get_current_time",
        func=get_current_time,
        description="Use this tool to get the current date and time"
    )
]

# system_prompt = """You are a helpful AI agent.
# If you need to use a tool, ONLY output:
# Action: <tool name>
# Action Input: <input>

# Do not provide Final Answer in the same step.
# Wait for the Observation first.
# """


# ----------------------------
# 3. Create Agent
# ----------------------------
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    # handle_parsing_errors=True,
    # agent_kwargs={"system_message": system_prompt}
)


# ----------------------------
# 4. Conversation
# ----------------------------
print(agent.run("Give me a short introduction about AI in healthcare."))

# print(agent.run("What is the current time?"))
