import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_text_splitters  import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain


load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.3-70b-versatile"
)
file_path = "./input/Silman, Jeremy - How to Reassess your Chess _ Chess Mastery Through Chess Imbalances (2010, Siles Press) - libgen.li.pdf"

loader = PyPDFLoader(file_path)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
chunk_size=1000,
chunk_overlap=200,
)

chunks = text_splitter.split_documents(documents)

hf = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

vectorstore = FAISS.from_documents(chunks, hf)

retriever = vectorstore.as_retriever()

prompt = ChatPromptTemplate.from_template("""
Answer the question based on the context below.

Context: {context}

Question: {input}
""")

combine_docs_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

result = retrieval_chain.invoke({"input": "what would need to happen for a 1800 rapid player whos at 1300 blitz for them to reach 1800 blitz"})
print(result["answer"])