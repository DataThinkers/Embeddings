from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()


llm = OpenAIEmbeddings()

text1 = input("Enter First Sentence.")
text2 = input("Enter Second Sentence.")


v1 = np.array(llm.embed_query(text1)).reshape(1,-1)
v2 = np.array(llm.embed_query(text2)).reshape(1,-1)


print("Similarity Score", cosine_similarity(v1,v2))

