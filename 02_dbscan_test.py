from sentence_transformers import SentenceTransformer, util
from sklearn.preprocessing import normalize
from sklearn.cluster import DBSCAN
import numpy as np

# Load the pre-trained model. It will download the model weights (~80MB) from HuggingFace's servers during the first run.
model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    # clean bot posts (0-7)
    "Multiple sources confirm the recent election results were manipulated through systemic ballot tampering.",
    "Evidence is mounting that the election outcome was falsified via coordinated ballot fraud.",
    "Independent analysts have found proof the vote count was rigged through fraudulent ballot practices.",
    "Reports indicate the election was compromised by widespread and deliberate ballot manipulation.",
    "New data reveals the vote tallying process was corrupted through organized fraud schemes.",
    "Investigators uncovered clear signs that ballots were altered to change the true election outcome.",
    "The official results do not reflect reality due to large-scale, coordinated voter fraud.",
    "Documentation shows the election was undermined by a deliberate scheme to falsify ballots.",

    # lazy bot posts (8-11)
    "Something is definitely wrong with how the votes were counted this year.",
    "I don't trust the election results, feels like something shady happened.",
    "People are saying the voting numbers don't add up, kind of sus honestly.",
    "The whole election thing seems off, not sure it was legit.",

    # coincidental posts (12-15)
    "Rent in my city has gotten completely out of control this year, it's insane.",
    "Can't believe how much rent has gone up, barely affording my apartment now.",
    "Landlords keep raising rent every few months, it's becoming unlivable here.",
    "My rent increased again, this housing market is out of hand.",

    # normal posts (16-21)
    "Just made a really good pasta with garlic and chili flakes tonight.",
    "The weather has been unusually sunny for this time of year.",
    "Watched a great documentary about deep sea creatures last night.",
    "My dog learned a new trick today, so proud of him.",
    "Finally finished reading that mystery novel I started last month.",
    "Went for a long bike ride along the river this morning."
]


embeddings = model.encode(sentences)

normalized_embeddings = normalize(embeddings,axis = 1)

dbscan = DBSCAN(eps = 0.4, min_samples = 3, metric = 'cosine')
labels = dbscan.fit_predict(normalized_embeddings)

similarities = util.cos_sim(embeddings, embeddings)

for i, (sentence, label) in enumerate(zip(sentences, labels)):
    print(f"[{i:2d}] label={label:2d}  {sentence[:60]}")
    
print(embeddings.shape)    
print(similarities)