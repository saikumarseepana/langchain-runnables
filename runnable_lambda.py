# def word_count(text):
#     return len(text.split())

# if __name__ == "__main__":
#     text = "Hello world! This is a test."
#     print(word_count(text))
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda
from dotenv import load_dotenv

load_dotenv()

def word_counter(text):
    return len(text.split())

runnable_word_counter = RunnableLambda(word_counter)

model = ChatGroq(model="openai/gpt-oss-20b")

prompt1 = PromptTemplate(
    template="write a joke about {topic}.",
    input_variables=["topic"]
)

parser = StrOutputParser()

joke_generator = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(lambda x: len(x.split()))
    # 'word_count': runnable_word_counter
})

final_chain = RunnableSequence(joke_generator, parallel_chain)

result = final_chain.invoke({"topic": "modern art"})

final_result = """{} \n Word count - {}""".format(result["joke"], result["word_count"])

print(final_result)