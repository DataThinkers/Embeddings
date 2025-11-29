from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

sentences = [
    "The weather is nice today.",
    "It is a bright and sunny day.",
    "I love eating pizza on weekends.",
    "Artificial Intelligence is transforming industries."
]

llm = OpenAIEmbeddings()

reply = llm.embed_documents(sentences)

print(len(reply))
print(reply[0][:5])



