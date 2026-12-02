import os
import asyncio
from dotenv import load_dotenv
import neo4j
from neo4j_graphrag.llm import OllamaLLM
from neo4j_graphrag.embeddings import OllamaEmbeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.indexes import create_vector_index

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# 1. Define strict Node Labels and Relationship Types for clean graph modeling
NODE_TYPES = ["Patient", "Drug", "Enzyme", "Condition", "Risk"]
RELATIONSHIP_TYPES = [
    "PRESCRIBED",
    "METABOLIZED_BY",
    "INHIBITS",
    "HAS_HISTORY_OF",
    "INCREASES_RISK_OF",
    "CONTRAINDICATED_WITH",
]

async def main():
    driver = neo4j.GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

    # 2. Initialize free local Ollama LLM and Embedding models
    llm = OllamaLLM(
        model_name="llama3.1:8b",
        model_params={"temperature": 0},
    )
    embedder = OllamaEmbeddings(model="nomic-embed-text")

    # 3. Create a Vector Index in Neo4j for hybrid vector + graph search (768 dims for nomic-embed-text)
    create_vector_index(
        driver,
        name="chunk_vector_index",
        label="Chunk",
        embedding_property="embedding",
        dimensions=768,
        similarity_fn="cosine",
    )

    # 4. Initialize Neo4j's official SimpleKGPipeline
    kg_builder = SimpleKGPipeline(
        llm=llm,
        driver=driver,
        embedder=embedder,
        schema={
            "node_types": NODE_TYPES,
            "relationship_types": RELATIONSHIP_TYPES,
        },
        from_pdf=False,
    )

    # 5. Read all .txt files from data/ and ingest into Neo4j
    data_dir = "./data"
    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith(".txt"):
            filepath = os.path.join(data_dir, filename)
            print(f"Processing {filename} into Neo4j AuraDB...")
            with open(filepath, "r", encoding="utf-8") as f:
                text_content = f.read()
                await kg_builder.run_async(text=text_content)

    driver.close()
    print("\n✅ Knowledge Graph & Vector Index successfully created in Neo4j AuraDB!")

if __name__ == "__main__":
    asyncio.run(main())