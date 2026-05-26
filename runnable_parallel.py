from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel
from dotenv import load_dotenv

load_dotenv()

model1 = ChatGroq(model="openai/gpt-oss-20b")
model2 = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

prompt1 = PromptTemplate(
    template="Write a tweet about {topic}. by keeping in check about the character limit of twitter/X.",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Write a linkedin post about {topic}. by keeping in check about the character limit of linkedin.",
    input_variables=["topic"]
)

parser = StrOutputParser()

chain1 = RunnableSequence(prompt1, model1, parser)

chain2 = RunnableSequence(prompt2, model2, parser)

parallel_chain = RunnableParallel({
    'tweet': chain1,
    'linkedin_post': chain2
})

result = parallel_chain.invoke({"topic": "Current AI job market"})

print(f"Tweet: \n {result['tweet']}")
print(f"LinkedIn Post: \n {result['linkedin_post']}")
