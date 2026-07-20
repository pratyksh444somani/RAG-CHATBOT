import os
import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()
DB_PATH = ".chroma_db"

st.set_page_config(page_title="RAG Document Assistant", page_icon="🤖", layout="centered")

st.markdown("""
<style>
.block-container{
    padding-top:3rem;
}
footer{
    visibility:hidden;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_rag_backend():
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

    if not api_key:
        st.error("Missing Gemini API Key. Please create a .env file.")
        return None, None

    os.environ["GOOGLE_API_KEY"] = api_key

    if not os.path.exists(DB_PATH):
        st.error("Vector database not found. Run ingest.py first.")
        return None, None

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 6})

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.3
    )

    return retriever, llm

retriever, llm = initialize_rag_backend()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I've loaded your document index. What would you like to know?"
        }
    ]

st.title("Document Knowledge Base")
st.caption("Retrieval-Augmented Generation Chatbot powered by Gemini")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if user_query := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": user_query})

    with st.chat_message("user"):
        st.write(user_query)

    if retriever and llm:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()

            with st.spinner("Searching document context..."):
                try:
                    matched_docs = retriever.invoke(user_query)

                    context_text = "\n\n".join(
                        [doc.page_content for doc in matched_docs]
                    )

                    prompt = f"""You are a precise document analysis assistant.

Answer ONLY from the provided context.

If the answer is not present in the context, reply:
"I don't know based on the provided document."

Context:
{context_text}

Question:
{user_query}

Answer:
"""

                    response = llm.invoke(prompt)

                    response_placeholder.write(response.content)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response.content,
                        }
                    )

                except Exception as e:
                    error = f"Error: {e}"
                    response_placeholder.write(error)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error,
                        }
                    )
    else:
        st.warning("Backend initialization failed.")