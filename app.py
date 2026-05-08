from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

embeddings = HuggingFaceEmbeddings()
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

generator = pipeline("text-generation", model="distilgpt2")

while True:
    query = input("\nAsk something (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    results = db.similarity_search(query, k=2)
    context = " ".join([doc.page_content for doc in results])

    prompt = f"Answer the question based on context:\n\nContext: {context}\n\nQuestion: {query}\nAnswer:"

    response = generator(prompt, max_length=150, num_return_sequences=1)

    print("\nChatbot Answer:")
    print(response[0]['generated_text'])
