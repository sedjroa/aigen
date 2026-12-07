from langchain_core.tools import Tool, tool
from math import prod
import re

@tool
def sum_numbers(query :str):
    """
    Extracts numbers from query and return the sum
    """
    numbers = re.findall(r"-?\d+(?:\.\d+)?", query)
    return {"result": sum(float(n) for n in numbers)}


def prod_numbers(query :str):
    """
    Extracts numbers from query and return the product
    """
    numbers = re.findall(r"-?\d+(?:\.\d+)?", query)
    transit = [float(n) for n in numbers]
    return {"result": prod(transit)}

prod_tool = Tool(
    name="MultiplicationTool",
    func=prod_numbers,
    description="Extracts numbers from query and return the product"
)

sentence = "Add 10.2 to -3. Add the result to -20.56"

print(sum_numbers.invoke(sentence))
print(prod_tool.invoke(sentence))
