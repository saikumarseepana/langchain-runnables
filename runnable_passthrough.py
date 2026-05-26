from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model1 = ChatGroq(model="openai/gpt-oss-20b")
model2 = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

prompt1 = PromptTemplate(
    template="Write a joke about {topic}.",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Explain the following joke - {joke}",
    input_variables=["joke"]
)

parser = StrOutputParser()

# passthrough = RunnablePassthrough()

joke_generator_chain = RunnableSequence(prompt1, model1, parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explanation': RunnableSequence(prompt2, model2, parser),
})

final_chain = RunnableSequence(joke_generator_chain, parallel_chain)

print(final_chain.invoke({"topic": "Art"}))

