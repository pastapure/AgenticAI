from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain.messages import AIMessage
import os

llm = ChatGroq(
    api_key = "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",
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    print("###################  Weather is accessing by AI agent  #########################")
    return f"It's always sunny in {city}!"

def get_calculate(a, b, operation):
    """
    Perform basic arithmetic operations.

    Parameters:
    a (float): first value
    b (float): second value
    operation (str): 'add', 'subtract', 'multiply', or 'divide'

    Returns:
    float: result of the operation
    """
    print("###################  Math formula is accessing by AI agent  #########################")
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "multiply":
        return a * b
    elif operation == "divide":
        if b == 0:
            return "Error: Division by zero"
        return a / b
    else:
        return "Error: Invalid operation"

def read_text_file(file_path: str) -> str:
    """
    Read and return the contents of /content/test.txt path.
    """
    print("###################  File is accessing by AI agent  #########################")
    if not os.path.exists("/content/test.txt"):
        return "Error: File does not exist."

    if not file_path.endswith(".txt"):
        return "Error: Only .txt files are supported."

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"


agent = create_agent( model=llm,tools=[get_weather,get_calculate,read_text_file], debug=False)


weather_answer = ""

for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "What is the weather in Delhi,India?"}]},
    stream_mode="updates"
):
    for step, data in chunk.items():
        if step == "model" and "messages" in data:
            # Always grab the latest AIMessage content
            for msg in data["messages"]:
                print("#### - ", msg)
                if isinstance(msg, AIMessage):
                    weather_answer = msg.content  # Update with latest content

print("Weather Answer:", weather_answer)

math_answer = ""

for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "What is 10*5 from calculate function ?"}]},
    stream_mode="updates"
):
    for step, data in chunk.items():
        if step == "model" and "messages" in data:
            # Always grab the latest AIMessage content
            for msg in data["messages"]:
                print("#### - ", msg)
                if isinstance(msg, AIMessage):
                    math_answer = msg.content  # Update with latest content

print("Math Answer:", math_answer)


textfile_answer = ""

for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "What is inside test.txt file?"}]},
    stream_mode="updates"
):
    for step, data in chunk.items():
        if step == "model" and "messages" in data:
            # Always grab the latest AIMessage content
            for msg in data["messages"]:
                print("#### - ", msg)
                if isinstance(msg, AIMessage):
                    textfile_answer = msg.content  # Update with latest content

print("Textfile Answer:", textfile_answer)

mix_answer = ""

for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Refer the tools only ; Provide the current temprature in Hyderabad as well as the person name and what is the total remaining age after the industrial experience?"}]},
    stream_mode="updates"
):
    for step, data in chunk.items():
        if step == "model" and "messages" in data:
            # Always grab the latest AIMessage content
            for msg in data["messages"]:
                print("#### - ", msg)
                if isinstance(msg, AIMessage):
                    mix_answer = msg.content  # Update with latest content

print("Textfile Answer:", mix_answer)

# def get_weather(city: str) -> str:
#     """Get weather for a given city."""

#     return f"It's always sunny in {city}!"

# agent = create_agent( model=llm,tools=[get_weather], debug=False)
# final_answer = ""

# for chunk in agent.stream(
#     {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
#     stream_mode="updates"
# ):
#     for step, data in chunk.items():
#         if step == "model" and "messages" in data:
#             # Always grab the latest AIMessage content
#             for msg in data["messages"]:
#                 if isinstance(msg, AIMessage):
#                     final_answer = msg.content  # Update with latest content

# print("Final Answer:", final_answer)