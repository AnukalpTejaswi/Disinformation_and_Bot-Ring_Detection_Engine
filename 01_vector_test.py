# 01_vector_test.py
# Phase 1 Sandbox: Validating semantic similarity as a bot-ring detection signal
#
# Goal: Prove that reworded bot posts pushing the same narrative score
# higher in cosine similarity than unrelated posts - even with zero
# shared vocabulary - and understand where this signal gets noisy.

from sentence_transformers import SentenceTransformer, util

# Load the pre-trained MiniLM model (384-dim output, small + fast enough
# for real-time use, per our Chunk 1 discussion on latency trade-offs).
model = SentenceTransformer('all-MiniLM-L6-v2')

# --- Clean test set ---
sentences = [
    "I just adopted a golden retriever puppy and named him Max.",       # 0: normal
    "The new coffee shop downtown has amazing pastries.",               # 1: normal
    "Our city council approved funding for a new public library.",      # 2: normal
    "The election results were manipulated by corrupt officials behind closed doors.",  # 3: bot1
    "Officials secretly rigged the vote count to steal the election.",  # 4: bot2 (reworded bot1)
]

# --- Messy/real-world-style additions ---
messy_additions = [
    "Gas prices are insane right now, my wallet can't take it.",              # 5: coincidental topic 1
    "My paycheck barely covers gas anymore, everything's so expensive.",     # 6: coincidental topic 2 (NOT coordinated)
    "idk man they definitely rigged something, feels off this time fr",      # 7: lazy/vague bot post (same narrative as 3/4, badly worded)
    "lol",                                                                    # 8: short vague noise
]

sentences = sentences + messy_additions

embeddings = model.encode(sentences)
print("Embedding matrix shape:", embeddings.shape)  # expect (9, 384)

similarities = util.cos_sim(embeddings, embeddings)
print(similarities)

# --- Key findings from this run (documented for the record) ---
# (3,4) clean bot pair (election fraud, reworded)   -> 0.6457
# (5,6) coincidental pair (gas prices, unrelated)   -> 0.6024
# (3,7) clean bot1 vs lazy/vague bot post           -> 0.2880
# (4,7) clean bot2 vs lazy/vague bot post           -> 0.4019
#
# Conclusion: pairwise cosine similarity alone cannot reliably separate
# genuine coordination from coincidental topic overlap (0.65 vs 0.60 is
# too close), and genuine bot posts can score LOW against each other if
# poorly reworded (0.29-0.40). This is why detection must rely on DENSITY
# of similar posts across many accounts (DBSCAN), not single-pair scores.
# -> Motivates Phase 2: DBSCAN clustering test.
