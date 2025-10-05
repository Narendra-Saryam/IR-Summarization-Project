from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Small corpus
corpus = [
    "The Eiffel Tower was built in 1889 in Paris and is one of the most iconic structures in the world.",
    "Sentence-BERT is a modification of BERT that uses siamese networks to derive sentence embeddings for semantic similarity and retrieval.",
    "Machine learning allows computers to learn patterns from data without being explicitly programmed.",
    "The Amazon rainforest is the largest tropical rainforest in the world, home to diverse species and critical for global oxygen production.",
    "Python is a high-level programming language popular for data science, web development and AI applications.",
]

print("Loading models...")
retriever = SentenceTransformer('all-MiniLM-L6-v2')
summ_tokenizer = AutoTokenizer.from_pretrained('t5-small')
summ_model = AutoModelForSeq2SeqLM.from_pretrained('t5-small')

corpus_embeddings = retriever.encode(corpus, convert_to_tensor=True)

def retrieve_and_summarize(query, top_k=2):
    query_emb = retriever.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(query_emb, corpus_embeddings)[0]
    topk = torch.topk(scores, k=top_k)
    results = []
    for score, idx in zip(topk.values, topk.indices):
        text = corpus[int(idx)]
        results.append({'text': text, 'score': float(score)})

    print(f"\n🔎 Query: {query}")
    for r in results:
        print(f"Score: {r['score']:.4f} | {r['text']}")

    combined = " ".join([r['text'] for r in results])
    inputs = summ_tokenizer("summarize: " + combined, return_tensors='pt', truncation=True)
    outputs = summ_model.generate(inputs['input_ids'], max_length=80, num_beams=4)
    summary = summ_tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n🧩 Summary:", summary)

if __name__ == "__main__":
    query = input("Enter your query: ")
    retrieve_and_summarize(query)
