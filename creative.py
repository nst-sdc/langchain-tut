from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()

# Create Gemini model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


# 1. Prompt: generate ONE creative idea
idea_template = PromptTemplate.from_template(
    "Give me one short creative idea based on the topic: {topic}"
)
idea_chain = idea_template | llm

# 2. Prompt: create a catchy headline
headline_template = PromptTemplate.from_template(
    "Write a catchy 10-word headline for this idea: {idea}"
)
headline_chain = headline_template | llm

# 3. Prompt: create a tweet thread
tweet_template = PromptTemplate.from_template(
    "Write a 3-tweet short thread for this idea: {idea}"
)
tweet_chain = tweet_template | llm

# 4. Prompt: write a 4-line poem
poem_template = PromptTemplate.from_template(
    "Write a rhyming 4-line poem about this idea: {idea}"
)
poem_chain = poem_template | llm


# === Interactive Program ===
topic = input("Enter a topic: ")

# Step 1: Generate idea
idea = idea_chain.invoke({"topic": topic})
idea_text = idea.content
print("\nIdea:", idea_text)

# Step 2: Headline
headline = headline_chain.invoke({"idea": idea_text})
print("\nHeadline:", headline.content)

# Step 3: Tweet Thread
tweets = tweet_chain.invoke({"idea": idea_text})
print("\nTweet Thread:\n", tweets.content)

# Step 4: Poem
poem = poem_chain.invoke({"idea": idea_text})
print("\nPoem:\n", poem.content)
