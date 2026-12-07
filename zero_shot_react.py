from langchain_ibm import ChatWatsonx
from langchain_core.tools import tool
from langchain.agents import create_agent
from dotenv import load_dotenv
import os
import re

load_dotenv()

# ============================================================
# 1. LLM CREATION
# ============================================================

llm = ChatWatsonx(
    model_id=os.getenv("WATSONX_MODEL_ID"),
    url=os.getenv("WATSONX_URL"),
    project_id=os.getenv("WATSONX_PROJECT_ID"),
    apikey=os.getenv("WATSONX_APIKEY"),
    params={
        "temperature": 0.2,
        "max_new_tokens": 200,
    },
)

# ============================================================
# 2. USER PROMPT
# ============================================================
query = "Add 10.2 to -3. Add the result to -20.56"
prompt = ("Tu es un agent ReAct."
        "Utilise les outils mis à ta disposition pour" \
        "répondre à l'utilisateur")

# ============================================================
# 3. TOOLS
# ============================================================

@tool
def addition(query :str):
    """
    Extracts numbers from query and return the sum
    """
    numbers = re.findall(r"-?\d+(?:\.\d+)?", query)
    return {"result": sum(float(n) for n in numbers)}

tools = [addition]
# ============================================================
# 4. ZERO SHOT ReAct Agent
# ============================================================

agent = create_agent(model=llm, tools=tools,
                     system_prompt=prompt)

# ============================================================
# 5. TEST
# ============================================================

response = agent.invoke(
    {
        "messages":[{"role":"user","content":query}]
    }
)

for message in response["messages"]:
    if message.type =="ai" and message.content:
        print(message.content)