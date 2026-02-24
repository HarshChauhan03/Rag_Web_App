from flask import Flask, render_template, request
import faiss
import numpy as np
import PyPDF2
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
generator = pipeline("text-generation", model="gpt2")

documents = []
index = None
chat_history = ""

def read_pdf(file_path):
    text = ""
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() + " "
    return text

@app.route("/", methods=["GET", "POST"])
def home():
    global documents, index, chat_history

    response = None

    if request.method == "POST":

        # Handle PDF upload
        if "pdf" in request.files:
            pdf_file = request.files["pdf"]
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], pdf_file.filename)
            pdf_file.save(file_path)

            pdf_text = read_pdf(file_path)
            documents = pdf_text.split(". ")
            documents = [doc.strip() for doc in documents if len(doc) > 30]

            embeddings = embed_model.encode(documents).astype("float32")
            dimension = embeddings.shape[1]

            index = faiss.IndexFlatL2(dimension)
            index.add(embeddings)

            response = "PDF processed successfully!"

        # Handle question
        elif "question" in request.form and index is not None:
            query = request.form["question"]
            query_vector = embed_model.encode([query]).astype("float32")
            distances, indices = index.search(query_vector, k=1)

            retrieved_doc = documents[indices[0][0]]

            prompt = f"""
Previous Conversation:
{chat_history}

Context:
{retrieved_doc}

Question:
{query}

Answer:
"""

            output = generator(prompt, max_length=200)
            answer = output[0]["generated_text"]

            chat_history += f"\nUser: {query}\nBot: {answer}\n"

            response = answer

    return render_template("index.html", response=response)

if __name__ == "__main__":
    app.run(debug=True)