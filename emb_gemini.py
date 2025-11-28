from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


llm = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

text = input("Enter the text")

reply = llm.embed_query(text)

print(reply)

print(len(reply))


