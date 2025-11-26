from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# # normal call

# response = llm.invoke("Hello there from Pune")
# print(response.content)


# using a prompt template

# template = PromptTemplate.from_template(
#     "Write a poem about {topic} in a funny way in 10 words"
# )
# topic = input("Enter a topic: ")
# prompt = template.format(topic=topic)
# res = llm.invoke(prompt).content
# print(res)


# using LCEL chain (modern langchain v1.0+ syntax)

# template = PromptTemplate.from_template(
#     "Explain {topic} in a funny way in 10 words"
# )

# chain = template | llm

# result = chain.invoke({"topic": "Python"})
# print(result.content)



# Manual conversation history (list of messages)
history = []

def chat_with_memory(user_input):
    # Add context from history
    full_prompt = "\n".join(history) + f"\nHuman: {user_input}\nAI: "
    print("=============")
    print(full_prompt)
    print("=============")

    response = llm.invoke(full_prompt).content
    # Save to history
    history.append(f"Human: {user_input}")
    history.append(f"AI: {response}")
    
    return response

# Use it
print(chat_with_memory("My name is Riya"))
print(chat_with_memory("What is my name?"))

