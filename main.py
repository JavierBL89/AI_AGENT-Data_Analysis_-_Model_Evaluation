import re
import os
from dotenv import load_dotenv
from agent import agent_executor

load_dotenv()



def main():
    result = agent_executor.invoke({"input": "List the CSVs in ./data and evaluate each one automatically."})
    print(result["output"])




if __name__ == "__main__":
    main()


