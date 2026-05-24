from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = PromptTemplate(
    template="Suggest a single catchy blog title about {topic}.",
    input_variables=["topic"]
)

# parser = StrOutputParser()

topic = input("Enter a topic: ")

formatted_prompt = prompt.format(topic = topic)

blog_title = model.invoke(formatted_prompt)

print(f"Suggested blog title: {blog_title.content}")