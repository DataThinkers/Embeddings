from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()


llm = OpenAIEmbeddings()

text = input("Enter the text")

reply = llm.embed_query(text)

print(reply)

print(len(reply))


