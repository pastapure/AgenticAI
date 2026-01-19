import operator
import os
from typing import Annotated, Sequence, TypedDict

from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode

# --- Tools Setup ---
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

@tool
def get_calculate(a: float, b: float, operation: str) -> str:
    """
    Perform basic arithmetic operations.
    
    Parameters:
    a (float): first value
    b (float): second value
    operation (str): 'add', 'subtract', 'multiply', or 'divide'
    """
    if operation == "add":
        return str(a + b)
    elif operation == "subtract":
        return str(a - b)
    elif operation == "multiply":
        return str(a * b)
    elif operation == "divide":
        if b == 0:
            return "Error: Division by zero"
        return str(a / b)
    else:
        return "Error: Invalid operation"

@tool
def read_text_file(file_path: str) -> str:
    """
    Read and return the contents of a text file.
    """
    if not os.path.exists(file_path):
        return "Error: File does not exist."

    if not file_path.endswith(".txt"):
        return "Error: Only .txt files are supported."

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"
    
tools = [get_weather, get_calculate, read_text_file]

# --- State Definition ---
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    plan: str
    feedback: str
    iterations: int

# Initialize LLM
llm = ChatGroq(
    api_key = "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",
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# --- Agents (Nodes) ---

def planner_agent(state: AgentState):
    """
    The Planner Agent creates a step-by-step plan based on the user's request
    and any feedback from the Critic.
    """
    print("---PLANNER---")
    messages = state["messages"]
    feedback = state.get("feedback")
    
    system_prompt = (
        "You are a strategic planner. Given a user request, create a comprehensive step-by-step plan. "
        "The plan should be clear and actionable for an executor."
    )
    
    if feedback:
        system_prompt += (
            f"\n\nPREVIOUS FEEDBACK: {feedback}\n"
            "Update the plan to address this feedback."
        )
        
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"messages": messages})
    
    # Update the plan and increment iterations
    return {
        "plan": response.content, 
        "iterations": state.get("iterations", 0) + 1
    }

def executor_agent(state: AgentState):
    """
    The Executor Agent executes the plan using available tools.
    """
    print("---EXECUTOR---")
    plan = state["plan"]
    messages = state["messages"]
    
    # Bind tools to the LLM so it can execute the plan
    executor_llm = llm.bind_tools(tools)
    
    system_prompt = (
        "You are an executor. Your goal is to execute the following plan step by step using the available tools.\n"
        f"--- PLAN ---\n{plan}\n--- END PLAN ---\n"
        "Provide the output of your execution. If you need to use tools, do so. "
        "If you have completed the plan, provide a final summary."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages")
    ])
    
    chain = prompt | executor_llm
    response = chain.invoke({"messages": messages})
    
    return {"messages": [response]}

def critic_agent(state: AgentState):
    """
    The Critic Agent reviews the execution against the plan and provides feedback.
    """
    print("---CRITIC---")
    messages = state["messages"]
    plan = state["plan"]
    
    system_prompt = (
        "You are a critic. Review the execution of the plan. "
        "Check if the plan was followed and if the user's request is satisfied. "
        "If the execution is satisfactory and complete, output exactly 'APPROVED'. "
        "If not, provide constructive feedback on what needs to be improved or fixed."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", f"Current Plan: {plan}"),
        MessagesPlaceholder(variable_name="messages")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"messages": messages})
    
    return {"feedback": response.content}

# --- Routers ---

def executor_router(state: AgentState):
    """Routes to 'tools' if the executor called a tool, otherwise to 'critic'."""
    messages = state["messages"]
    last_message = messages[-1]
    
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return "critic"

def critic_router(state: AgentState):
    """Routes to 'planner' if feedback indicates issues, otherwise END."""
    feedback = state.get("feedback", "")
    iterations = state.get("iterations", 0)
    
    if "APPROVED" in feedback:
        print("---Workflow Completed: APPROVED---")
        return END
    
    if iterations >= 5: # Limit iterations to prevent infinite loops
        print("---Workflow Completed: Max Iterations Reached---")
        return END
        
    print(f"---Workflow Continuing: Feedback received (Iteration {iterations})---")
    return "planner"

# --- Workflow Construction ---

workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_agent)
workflow.add_node("executor", executor_agent)
workflow.add_node("critic", critic_agent)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "executor")
workflow.add_conditional_edges("executor", executor_router, {"tools": "tools", "critic": "critic"})
workflow.add_edge("tools", "executor")
workflow.add_conditional_edges("critic", critic_router, {"planner": "planner", END: END})

app = workflow.compile()

if __name__ == "__main__":
    print("Starting Multi-Agent Workflow...")
    
    # Create a dummy file for testing
    with open("test_file.txt", "w") as f:
        f.write("I am Sandeep  age is 45 and my total years of experience is 16 yers.")
        
    user_input = "What is the weather in Delhi? Calculate 10 + 5. Also read the file 'test_file.txt'."
    #Provide the current temprature in Hyderabad as well as the person name and what is the total remaining age after the industrial experience?
    initial_state = {"messages": [HumanMessage(content=user_input)], "iterations": 0}
    
    for event in app.stream(initial_state):
        for key, value in event.items():
            print(f"\n--- Node: {key} ---")
            if key == "planner":
                print(f"Plan: {value.get('plan')}")
            elif key == "executor":
                for msg in value.get("messages", []):
                    if msg.content:
                        print(f"Executor: {msg.content}")
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tc in msg.tool_calls:
                            print(f"Tool Call: {tc['name']} args: {tc['args']}")
            elif key == "tools":
                for msg in value.get("messages", []):
                    print(f"Tool Output: {msg.content}")
            elif key == "critic":
                print(f"Critic Feedback: {value.get('feedback')}")
            else:
                print(value)