from sentence_transformers import SentenceTransformer, util

# Load the pre-trained MiniLM model (384-dim output, small + fast enough
# for real-time use, per our Chunk 1 discussion on latency trade-offs).
model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "I just adopted a golden retriever puppy and named him Max.",       # 0: normal
    "The new coffee shop downtown has amazing pastries.",               # 1: normal
    "Our city council approved funding for a new public library.",      # 2: normal
    "The election results were manipulated by corrupt officials behind closed doors.",  # 3: bot1
    "Officials secretly rigged the vote count to steal the election.",  # 4: bot2 (reworded bot1)
]

messy_additions = [
    "Gas prices are insane right now, my wallet can't take it.",              # 5: coincidental topic 1
    "My paycheck barely covers gas anymore, everything's so expensive.",     # 6: coincidental topic 2 (NOT coordinated)
    "idk man they definitely rigged something, feels off this time fr",      # 7: lazy/vague bot post (same narrative as 3/4, badly worded)
    "lol",                                                                    # 8: short vague noise
]

sentences = sentences + messy_additions

embeddings = model.encode(sentences)
print("Embedding matrix shape:", embeddings.shape)

similarities = util.cos_sim(embeddings, embeddings)
print(similarities)
