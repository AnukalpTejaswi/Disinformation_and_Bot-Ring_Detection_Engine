from sentence_transformers import SentenceTransformer, util

# Load the pre-trained model. The first time you run this,
# it will download the model weights (~80MB) from HuggingFace's servers.
model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "I just adopted a golden retriever puppy and named him Max.",       # normal 1
    "The new coffee shop downtown has amazing pastries.",               # normal 2
    "Our city council approved funding for a new public library.",      # normal 3
    "The election results were manipulated by corrupt officials behind closed doors.",  # bot 1
    "Officials secretly rigged the vote count to steal the election.",  # bot 2 (reworded version of bot 1)
]

messy_additions = [
    "Gas prices are insane right now, my wallet can't take it.",              # coincidental topic 1
    "My paycheck barely covers gas anymore, everything's so expensive.",     # coincidental topic 2 (similar topic, NOT coordinated)
    "idk man they definitely rigged something, feels off this time fr",      # lazy/vague bot-ish post
    "lol",                                                                    # short vague noise
]


sentences = sentences + messy_additions

embeddings = model.encode(sentences)

print(embeddings.shape)

similarities = util.cos_sim(embeddings, embeddings)
print(similarities)