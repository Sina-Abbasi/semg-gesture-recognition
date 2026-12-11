import os
import re
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from groq import Groq

# Common words that carry no meaning for search. Without this list, words like "which" or "are"
# get a high BM25 weight, because they are rare in technical documentation.
# "not" and "no" are deliberately kept: removing them can flip the meaning of a question.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does", "did",
    "what", "which", "who", "why", "how", "when", "where", "of", "in", "on", "at", "to",
    "for", "from", "by", "with", "about", "and", "or", "this", "that", "these", "those",
    "it", "its", "i", "you", "we", "they", "my", "your", "can", "could", "should", "would",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, split on anything that is not a letter/digit, drop stopwords.
    The default tokenizer (text.split) treats "Filter" and "filter," as different words."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


class ProjectRAGEngine:
    def __init__(self, docs_path: str = "."):
        self.docs_path = docs_path
        self.retriever = None
        
        # Initialize Groq Client
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set.")
        self.client = Groq(api_key=api_key)

        # Llama 3.3 70B was removed from Groq (HTTP 404), so the model is now configurable.
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    def load_documents(self):
        docs = []
        # Load README.md 
        readme_path = os.path.join(self.docs_path, "README.md")
        if os.path.exists(readme_path):
            loader = TextLoader(readme_path, encoding="utf-8")
            docs.extend(loader.load())

        # Load any .md or .txt files in reports folder
        reports_dir = os.path.join(self.docs_path, "reports")
        if os.path.exists(reports_dir):
            for file in os.listdir(reports_dir):
                if file.endswith(".md") or file.endswith(".txt"):
                    file_path = os.path.join(reports_dir, file)
                    loader = TextLoader(file_path, encoding="utf-8")
                    docs.extend(loader.load())
        return docs

    def build_index(self):
        docs = self.load_documents()
        if not docs:
            print("No documentation files found to index.")
            return

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(docs)

        # Ultra-lightweight BM25 Search Engine (No PyTorch/SentenceTransformers needed!)
        self.retriever = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
        self.retriever.k = 3
        print(f"RAG Index built successfully with {len(chunks)} chunks using BM25!")

    def ask(self, query: str) -> str:
        if not self.retriever:
            return "RAG Index is not initialized or no documents were found."

        retrieved_docs = self.retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        prompt = f"""You are an AI assistant helping with a software project.
Answer the following question based ONLY on the provided context.
If the answer is not in the context, say that the documentation does not contain this information.
Do not use outside knowledge and do not invent details.

Context:
{context}

Question: {query}
Answer:"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            reasoning_effort="low",  # gpt-oss "thinks" before answering; low = faster and fewer tokens
        )

        return response.choices[0].message.content