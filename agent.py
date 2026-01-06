from langchain_openai import ChatOpenAI
from langchain.agents import tool, create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chat_models import init_chat_model


from tool_kit import (
list_csv_files, preload_datasets, get_dataset_summaries, call_dataframe_method,
  clean_dataset, convert_columns_to_numeric, handle_missing_values, one_hot_encode_categoricals,
  reduce_feature_correlation, remove_low_variance_features,  # if you have it
  suggest_target_column, infer_task_type,
  evaluate_classification_dataset, evaluate_regression_dataset,
  prepare_and_evaluate
)



prompt= ChatPromptTemplate.from_messages([
    ("system",
     "You are a data science assistant. Use the available tools to analyze CSV files. "
     "Your job is to determine whether each dataset is for classification or regression, based on its structure."),
     ("user", "{input}"),
     MessagesPlaceholder(variable_name="agent_scratchpad") # Required for tool-calling agents
])

# chatbot object
llm= init_chat_model("gpt-4o-mini", model_provider="openai",streaming=False, temperature=0)

tools = [
  list_csv_files, preload_datasets, get_dataset_summaries, call_dataframe_method,
  clean_dataset, convert_columns_to_numeric, handle_missing_values, one_hot_encode_categoricals,
  reduce_feature_correlation, remove_low_variance_features,  # if you have it
  suggest_target_column, infer_task_type,
  evaluate_classification_dataset, evaluate_regression_dataset,
  prepare_and_evaluate
]
agent= create_openai_tools_agent(
    tools= tools,
    llm= llm,
    prompt= prompt
)

##### EXAMPLE tools_call request #####
    # response= agent.invoke({  
    #     "input": "Can you tell me about the dataset?",
    #     "intermediate_steps": []
    # })
    # action= response[0]
    # # Print the key details
    # print("🧠 Agent decided to call a tool:")
    # print("Tool Name:", action.tool)
    # print("Tool Input:", action.tool_input)
    # print("Log:\n", action.log.strip())

#### Wrap Agent into an Executor to handle end-to-end calls #####

agent_executor= AgentExecutor.from_agent_and_tools(
    agent= agent,
    tools= tools,
    verbose= True,
   return_intermediate_steps=True,  # so you can see tool outputs
)
result = agent_executor.invoke({"input": "Can you tell me about the dataset?"})

print("\n=== FINAL OUTPUT ===")
print(result["output"])


# print("\n=== INTERMEDIATE STEPS (tool calls + results) ===")
# for step in result["intermediate_steps"]:
#     action, observation = step
#     print(f"\nTool: {action.tool}")
#     print("Input:", action.tool_input)
#     print("Result:", observation)


if __name__ == "__main__":
    print("App running...")