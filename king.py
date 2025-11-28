from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()


llm = OpenAIEmbeddings()

v_king = np.array(llm.embed_query("King"))
v_man = np.array(llm.embed_query("Man"))
v_woman = np.array(llm.embed_query("Woman"))
v_queen = np.array(llm.embed_query("Queen"))

analogy = v_king - v_man + v_woman

analogy = analogy.reshape(1,-1)

v_queen = v_queen.reshape(1,-1)

print("Similarity :" , cosine_similarity(analogy,v_queen))
