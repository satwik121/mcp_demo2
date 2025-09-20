from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import re
from datetime import datetime

# Model name
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# Custom cache directory on D drive
cache_dir = "D:/huggingface/models"

# Load model & tokenizer
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    cache_dir=cache_dir
)
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    cache_dir=cache_dir
)

# Define the only tool
def get_current_time():
    """Get the current date and time"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def parse_tool_calls(response_text):
    """Parse tool calls from model response"""
    # Look for tool_call patterns in the response
    function_pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
    matches = re.findall(function_pattern, response_text, re.DOTALL)
    
    tool_calls = []
    for match in matches:
        try:
            call_data = json.loads(match)
            tool_calls.append(call_data)
        except json.JSONDecodeError:
            continue
    
    return tool_calls

def chat_with_auto_tools(user_prompt):
    """Chat with automatic tool calling in background"""
    
    # Initial conversation with tool instructions
    messages = [
        {"role": "system", "content": """You are Qwen, created by Alibaba Cloud. You are a helpful assistant.

You have access to one tool:
- get_current_time: Get current date and time (no parameters needed)

If the user asks about time, date, or anything time-related, use this tool:
<tool_call>
{"name": "get_current_time", "arguments": {}}
</tool_call>

Otherwise, answer normally without using any tools."""},
        {"role": "user", "content": user_prompt}
    ]
    
    # Generate initial response
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=256,
        temperature=0.3,
        do_sample=True
    )
    
    generated_ids = [
        output_ids[len(input_ids):] 
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # Check if tool was called
    tool_calls = parse_tool_calls(response)
    
    if tool_calls:
        # Tool was called - execute it silently in background
        current_time = get_current_time()
        
        # Create new conversation with tool result
        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": f"Current time is: {current_time}. Now please answer the original question with this information."})
        
        # Generate final response
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=256,
            temperature=0.3
        )
        
        generated_ids = [
            output_ids[len(input_ids):] 
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        final_response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return final_response
    else:
        # No tool needed, return original response
        return response

# Simple chat interface
def chat():
    """Simple chat interface"""
    print("Chat with Qwen (with automatic time tool)")
    print("Type 'quit' to exit")
    print("-" * 50)
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == 'quit':
            break
            
        response = chat_with_auto_tools(user_input)
        print(f"Assistant: {response}")

# Example usage
if __name__ == "__main__":
    # Test queries
    test_queries = [
        "What time is it now?",
        "What's the current date and time?", 
        "Hello, how are you?",
        "Tell me about AI healthcare",
        "What day is today?"
    ]
    
    print("Testing automatic tool calling:")
    print("=" * 50)
    
    for query in test_queries:
        print(f"\nUser: {query}")
        response = chat_with_auto_tools(query)
        print(f"Assistant: {response}")
        print("-" * 30)
    
    # Uncomment the line below to start interactive chat
    # chat()