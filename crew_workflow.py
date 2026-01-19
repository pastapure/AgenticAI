import os
# Set dummy OpenAI key to bypass CrewAI validation when using Groq/Custom LLMs
os.environ["OPENAI_API_KEY"] = "NA"

from crewai import Agent, Task, Crew, Process, tool
from crewai_tools import FileReadTool
from langchain_groq import ChatGroq

# --- Tools Setup ---

@tool("Get Weather")
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

@tool("Calculate")
def get_calculate(a: float, b: float, operation: str) -> str:
    """Perform basic arithmetic operations. Args: a (float), b (float), operation (str)"""
    if operation == "add":
        return str(a + b)
    elif operation == "subtract":
        return str(a - b)
    elif operation == "multiply":
        try:
            return str(a * b)
        except Exception:
             return str(float(a) * float(b))
    elif operation == "divide":
        if b == 0:
            return "Error: Division by zero"
        return str(a / b)
    else:
        return "Error: Invalid operation"

# Instantiate built-in tools
file_read_tool = FileReadTool()

# List of tools for the agent
crew_tools = [get_weather, get_calculate, file_read_tool]

# --- LLM Setup (Same as workflow.py) ---
llm = ChatGroq(
    api_key = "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",
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# --- CrewAI Agents ---

planner = Agent(
    role='Strategic Planner',
    goal='Create a comprehensive step-by-step plan based on the user request.',
    backstory=(
        "You are a strategic planner. Given a user request, you create a comprehensive step-by-step plan. "
        "The plan should be clear and actionable for an executor."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False
)

executor = Agent(
    role='Executor',
    goal='Execute the plan using available tools.',
    backstory=(
        "You are an executor. Your goal is to execute the plan step by step using the available tools. "
        "You should provide the output of yours execution."
    ),
    tools=crew_tools,
    llm=llm,
    verbose=True,
    allow_delegation=False
)

critic = Agent(
    role='Critic',
    goal='Review the execution of the plan and provide feedback.',
    backstory=(
        "You are a critic. Review the execution of the plan. "
        "Check if the plan was followed and if the user's request is satisfied. "
        "If the execution is satisfactory and complete, output exactly 'APPROVED'. "
        "If not, provide constructive feedback on what needs to be improved or fixed."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False
)

def create_workflow(user_input):
    # --- CrewAI Tasks ---
    
    # Task 1: Planner creates the plan
    plan_task = Task(
        description=(
            f"User Request: {user_input}\n\n"
            "Create a comprehensive step-by-step plan to resolve the user request."
        ),
        expected_output="A list of actionable steps.",
        agent=planner
    )

    # Task 2: Executor follows the plan
    execute_task = Task(
        description=(
            "Execute the plan provided by the Strategic Planner. "
            "Use the available tools strictly as needed. "
            "Report the results of each step."
        ),
        expected_output="Detailed execution report including tool outputs and final answer.",
        agent=executor,
        context=[plan_task] # Depends on the plan
    )

    # Task 3: Critic reviews the work
    critique_task = Task(
        description=(
            "Review the execution report from the Executor. "
            "Compare it against the original plan and the user request. "
            "If the request is fully satisfied, return 'APPROVED'. "
            "Otherwise, explain what is missing."
        ),
        expected_output="Feedback string or 'APPROVED'.",
        agent=critic,
        context=[plan_task, execute_task]
    )

    # --- Crew Definition ---
    crew = Crew(
        agents=[planner, executor, critic],
        tasks=[plan_task, execute_task, critique_task],
        process=Process.sequential,
        verbose=True
    )
    
    return crew

if __name__ == "__main__":
    print("Starting CrewAI Workflow...")
    
    # Create a dummy file for testing (Same as workflow.py)
    with open("test_file.txt", "w") as f:
        f.write("I am Sandeep  age is 45 and my total years of experience is 16 yers.")
        
    user_input = "What is the weather in Delhi? Calculate 10 + 5. Also read the file 'test_file.txt'."
    
    crew = create_workflow(user_input)
    result = crew.kickoff()
    
    print("\n################################################")
    print("## Final Result ##")
    print("################################################\n")
    print(result)
