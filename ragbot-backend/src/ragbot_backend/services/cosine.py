import numpy as np

# Suppose 'stored_chunks' is a list of dicts: [{"text": "...", "vector": [...]}, ...]
# And 'question_vec' is the embedding list for the user's question

def cosine_similarity(vec_a, vec_b):
    return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))

# Step 2: Score every chunk against the question
scored_chunks = []
for chunk in stored_chunks:
    score = cosine_similarity(question_vec, chunk["vector"])
    scored_chunks.append((score, chunk["text"]))

# Sort highest score first and grab the top 3
scored_chunks.sort(reverse=True, key=lambda x: x[0])
top_3_texts = [text for score, text in scored_chunks[:3]]

# Step 3: Join those 3 plain texts together to send to Ollama
context = "\n\n".join(top_3_texts)
