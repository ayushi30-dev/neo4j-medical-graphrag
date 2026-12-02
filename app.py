import os
from dotenv import load_dotenv
import streamlit as st
import neo4j
from neo4j_graphrag.llm import OllamaLLM
from neo4j_graphrag.embeddings import OllamaEmbeddings
from neo4j_graphrag.retrievers import VectorCypherRetriever
from neo4j_graphrag.generation import GraphRAG

load_dotenv()

st.set_page_config(page_title="Neo4j Clinical GraphRAG", layout="centered")
st.title("🏥 Clinical Drug Interaction GraphRAG (Neo4j + Ollama)")
st.caption("Powered by Neo4j AuraDB Free & local Llama 3.1")

RETRIEVAL_QUERY = """
MATCH (node)-[:FROM_CHUNK]-(entity)
OPTIONAL MATCH (entity)-[r1]-(neighbor1)
OPTIONAL MATCH (neighbor1)-[r2]-(neighbor2)
RETURN 
    node.text AS source_text,
    collect(DISTINCT coalesce(entity.name, entity.id, '') + 
            ' -[' + type(r1) + ']-> ' + coalesce(neighbor1.name, neighbor1.id, '') +
            ' -[' + type(r2) + ']-> ' + coalesce(neighbor2.name, neighbor2.id, '')) AS graph_paths
"""

@st.cache_resource
def init_graphrag():
    driver = neo4j.GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
    )
    llm = OllamaLLM(model_name="llama3.1:8b", model_params={"temperature": 0})
    embedder = OllamaEmbeddings(model="nomic-embed-text")
    retriever = VectorCypherRetriever(
        driver=driver,
        index_name="chunk_vector_index",
        retrieval_query=RETRIEVAL_QUERY,
        embedder=embedder,
    )
    return GraphRAG(retriever=retriever, llm=llm)

rag = init_graphrag()

query = st.text_area(
    "Ask a clinical or multi-hop drug interaction question:",
    value="Is it safe to prescribe Fluconazole to Rohan Verma (P-104)? Explain the full chain of risks.",
    height=90,
)

if st.button("Run Neo4j GraphRAG"):
    with st.spinner("Querying Neo4j vector index & traversing graph relationships..."):
        result = rag.search(query_text=query, retriever_config={"top_k": 3}, return_context=True)
        st.subheader("Answer:")
        st.write(result.answer)

        with st.expander("🔍 View Traversed Neo4j Graph Context (Proof of Multi-Hop)"):
            for item in result.retriever_result.items:
                st.code(item.content)