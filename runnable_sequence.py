from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")
model_google = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

prompt1 = PromptTemplate(
    template="Write a joke about {topic}.",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Explain the following joke - {joke}",
    input_variables=["joke"]
)

prompt3 = PromptTemplate(
    template="Explain about {topic} like I'm a 5 year old.",
    input_variables=["topic"]
)

parser = StrOutputParser()

chain = RunnableSequence( prompt1, model, parser, prompt2, model_google, parser)

new_chain = RunnableSequence(prompt3, model, parser)

result = new_chain.invoke({"topic": "runnables in langchain"})

print(result)