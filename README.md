# 🔎 Information Retrieval + Text Summarization

This project combines **Sentence-BERT** for semantic retrieval and **T5-small** for text summarization.  
It retrieves the most relevant documents for a query and generates short, human-readable summaries.

## 🚀 Features
- Uses **SentenceTransformer** (`all-MiniLM-L6-v2`) for efficient text retrieval  
- Uses **T5-small** model for abstractive summarization  
- Lightweight and Colab-friendly (small dataset)  
- Modular — can be extended to RAG or domain-specific summarization

---

## 🧩 Example Output

**Query:** Who built the Eiffel Tower?  
**Retrieved:** The Eiffel Tower was built in 1889 in Paris and is one of the most iconic structures in the world.  
**Summary:** The Eiffel Tower was built in Paris in 1889 and is a major landmark.

---

## 🧠 Requirements

pip install -r requirements.txt


## ▶️ Run Script
To test locally:

python app.py

Or open the notebook:

IR_with_Summarization.ipynb

---

## 📜 References
- [Sentence-BERT Paper](https://arxiv.org/abs/1908.10084)
- [T5 Paper](https://arxiv.org/abs/1910.10683)
