"""
SOP FAISS Index Creator - Production Grade (Pure LangChain)
===========================================================
Robust data ingestion pipeline using LangChain standards.

Features:
- Pure LangChain components (no custom wrappers)
- FAISS Flat Index (100% accuracy for small datasets)
- Comprehensive error handling
- Validation at each step
- Detailed logging
- Retrieval quality testing

Usage:
    python scripts/create_sop_index.py

Author: ThubIQ Healthcare
Version: 3.0.0
"""

import os
import sys
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()

# =============================================================================
# LANGCHAIN IMPORTS
# =============================================================================
from langchain_community.document_loaders import Docx2txtLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


# =============================================================================
# LOGGING SETUP
# =============================================================================
def setup_logging() -> logging.Logger:
    """Configure production logging with file and console output."""
    
    # Create logs directory
    log_dir = Path(__file__).parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    
    # Create logger
    logger = logging.getLogger("sop_indexer")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    
    # File handler (detailed)
    file_handler = logging.FileHandler(
        log_dir / f"index_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
        encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    
    # Console handler (clean)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


# =============================================================================
# CONFIGURATION
# =============================================================================
class Config:
    """Configuration loaded from environment variables."""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        
        # Paths
        self.data_dir = self.project_root / os.getenv("DATA_DIR", "data")
        self.index_dir = self.project_root / os.getenv("FAISS_INDEX_DIR", "sop_faiss_index")
        
        # Chunking
        self.chunk_size = int(os.getenv("SOP_CHUNK_SIZE", 500))
        self.chunk_overlap = int(os.getenv("SOP_CHUNK_OVERLAP", 100))
        
        # Retrieval
        self.top_k = int(os.getenv("SOP_RETRIEVAL_TOP_K", 3))
        
        # Azure OpenAI
        self.azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.azure_api_version = os.getenv("AZURE_OPENAI_EMBEDDING_API_VERSION", "2024-02-15-preview")
        self.embedding_model = os.getenv("AZURE_OPENAI_EMBEDDING")
    
    def validate(self) -> Tuple[bool, List[str]]:
        """Validate required configuration."""
        
        errors = []
        
        # Check paths
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
        
        # Check Azure credentials
        if not self.azure_endpoint:
            errors.append("Missing: AZURE_OPENAI_ENDPOINT")
        if not self.azure_api_key:
            errors.append("Missing: AZURE_OPENAI_API_KEY")
        if not self.embedding_model:
            errors.append("Missing: AZURE_OPENAI_EMBEDDING")
        
        return len(errors) == 0, errors


# =============================================================================
# STEP 1: LOAD DOCUMENTS
# =============================================================================
def load_documents(config: Config, logger: logging.Logger) -> Optional[List[Document]]:
    """
    Load all DOCX documents from data directory.
    
    Uses LangChain DirectoryLoader with Docx2txtLoader.
    """
    
    logger.info("\n" + "=" * 60)
    logger.info("📁 STEP 1: Loading Documents")
    logger.info("=" * 60)
    
    try:
        # Check for DOCX files
        docx_files = list(config.data_dir.glob("*.docx"))
        
        if not docx_files:
            logger.error(f"❌ No .docx files found in {config.data_dir}")
            return None
        
        logger.info(f"Found {len(docx_files)} document(s):")
        for f in docx_files:
            size_kb = f.stat().st_size / 1024
            logger.info(f"   📄 {f.name} ({size_kb:.1f} KB)")
        
        # LangChain DirectoryLoader
        loader = DirectoryLoader(
            str(config.data_dir),
            glob="**/*.docx",
            loader_cls=Docx2txtLoader,
            show_progress=True,
            use_multithreading=True
        )
        
        documents = loader.load()
        
        if not documents:
            logger.error("❌ No content extracted from documents")
            return None
        
        # Log document details
        total_chars = sum(len(doc.page_content) for doc in documents)
        total_words = sum(len(doc.page_content.split()) for doc in documents)
        
        logger.info(f"\n✅ Loaded {len(documents)} document section(s)")
        logger.info(f"   📊 Total characters: {total_chars:,}")
        logger.info(f"   📊 Total words: {total_words:,}")
        
        return documents
        
    except Exception as e:
        logger.error(f"❌ Failed to load documents: {str(e)}")
        logger.debug(f"Stack trace:", exc_info=True)
        return None


# =============================================================================
# STEP 2: SPLIT INTO CHUNKS
# =============================================================================
def split_documents(
    documents: List[Document], 
    config: Config, 
    logger: logging.Logger
) -> Optional[List[Document]]:
    """
    Split documents into chunks using RecursiveCharacterTextSplitter.
    
    Optimized for voice responses (smaller chunks = concise answers).
    """
    
    logger.info("\n" + "=" * 60)
    logger.info("✂️ STEP 2: Splitting Documents")
    logger.info("=" * 60)
    
    try:
        logger.info(f"Settings: chunk_size={config.chunk_size}, overlap={config.chunk_overlap}")
        
        # LangChain RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            add_start_index=True,
            separators=[
                "\n\n\n",   # Triple newline (section breaks)
                "\n\n",     # Double newline (paragraphs)
                "\n",       # Single newline
                ". ",       # Sentences
                "? ",       # Questions
                "! ",       # Exclamations
                "; ",       # Semicolons
                ", ",       # Commas
                " ",        # Words
                ""          # Characters
            ]
        )
        
        # Split documents
        chunks = text_splitter.split_documents(documents)
        
        if not chunks:
            logger.error("❌ No chunks created")
            return None
        
        # Enrich metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"chunk_{i+1:03d}"
            chunk.metadata["chunk_index"] = i + 1
            chunk.metadata["total_chunks"] = len(chunks)
            chunk.metadata["char_count"] = len(chunk.page_content)
            chunk.metadata["word_count"] = len(chunk.page_content.split())
            
            # Source name (clean)
            source_path = chunk.metadata.get("source", "unknown")
            chunk.metadata["source_name"] = Path(source_path).name
        
        # Statistics
        char_counts = [c.metadata["char_count"] for c in chunks]
        word_counts = [c.metadata["word_count"] for c in chunks]
        
        logger.info(f"\n✅ Created {len(chunks)} chunks")
        logger.info(f"   📊 Avg chunk size: {sum(char_counts)//len(chunks)} chars")
        logger.info(f"   📊 Avg words/chunk: {sum(word_counts)//len(chunks)}")
        logger.info(f"   📊 Min chunk: {min(char_counts)} chars")
        logger.info(f"   📊 Max chunk: {max(char_counts)} chars")
        
        # Chunks per source
        source_counts = {}
        for chunk in chunks:
            source = chunk.metadata["source_name"]
            source_counts[source] = source_counts.get(source, 0) + 1
        
        logger.info("\n   Chunks per document:")
        for source, count in source_counts.items():
            logger.info(f"      📄 {source}: {count} chunks")
        
        return chunks
        
    except Exception as e:
        logger.error(f"❌ Failed to split documents: {str(e)}")
        logger.debug(f"Stack trace:", exc_info=True)
        return None


# =============================================================================
# STEP 3: CREATE EMBEDDINGS
# =============================================================================
def create_embeddings(config: Config, logger: logging.Logger) -> Optional[AzureOpenAIEmbeddings]:
    """
    Initialize Azure OpenAI Embeddings.
    
    Uses text-embedding-ada-002 (1536 dimensions).
    """
    
    logger.info("\n" + "=" * 60)
    logger.info("🔢 STEP 3: Initializing Embeddings")
    logger.info("=" * 60)
    
    try:
        logger.info(f"Model: {config.embedding_model}")
        logger.info(f"Endpoint: {config.azure_endpoint[:50]}...")
        
        # LangChain AzureOpenAIEmbeddings
        embeddings = AzureOpenAIEmbeddings(
            azure_deployment=config.embedding_model,
            azure_endpoint=config.azure_endpoint,
            api_key=config.azure_api_key,
            api_version=config.azure_api_version
        )
        
        # Test embedding
        logger.info("Testing embedding generation...")
        test_text = "How do I schedule an appointment?"
        test_embedding = embeddings.embed_query(test_text)
        
        if not test_embedding or len(test_embedding) == 0:
            logger.error("❌ Embedding test failed - empty result")
            return None
        
        logger.info(f"\n✅ Embeddings initialized")
        logger.info(f"   📊 Dimension: {len(test_embedding)}")
        logger.info(f"   📊 Test text: \"{test_text}\"")
        
        return embeddings
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize embeddings: {str(e)}")
        logger.debug(f"Stack trace:", exc_info=True)
        return None


# =============================================================================
# STEP 4: CREATE FAISS INDEX
# =============================================================================
def create_faiss_index(
    chunks: List[Document],
    embeddings: AzureOpenAIEmbeddings,
    logger: logging.Logger
) -> Optional[FAISS]:
    """
    Create FAISS vector store with Flat Index.
    
    Flat Index provides 100% accuracy (exact search).
    Ideal for datasets < 10,000 vectors.
    """
    
    logger.info("\n" + "=" * 60)
    logger.info("📦 STEP 4: Creating FAISS Index")
    logger.info("=" * 60)
    
    try:
        logger.info(f"Index type: Flat (exact search)")
        logger.info(f"Vectors to index: {len(chunks)}")
        
        # LangChain FAISS - uses Flat Index by default
        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )
        
        logger.info(f"\n✅ FAISS index created")
        logger.info(f"   📊 Total vectors: {vectorstore.index.ntotal}")
        
        return vectorstore
        
    except Exception as e:
        logger.error(f"❌ Failed to create FAISS index: {str(e)}")
        logger.debug(f"Stack trace:", exc_info=True)
        return None


# =============================================================================
# STEP 5: SAVE INDEX
# =============================================================================
def save_index(
    vectorstore: FAISS,
    config: Config,
    logger: logging.Logger
) -> bool:
    """
    Save FAISS index to disk.
    
    Creates index.faiss and index.pkl files.
    """
    
    logger.info("\n" + "=" * 60)
    logger.info("💾 STEP 5: Saving Index")
    logger.info("=" * 60)
    
    try:
        # Create output directory
        config.index_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Output directory: {config.index_dir}")
        
        # LangChain FAISS save
        vectorstore.save_local(str(config.index_dir))
        
        # Verify files
        index_file = config.index_dir / "index.faiss"
        pkl_file = config.index_dir / "index.pkl"
        
        if not index_file.exists() or not pkl_file.exists():
            logger.error("❌ Index files not created")
            return False
        
        # File sizes
        index_size = index_file.stat().st_size / 1024
        pkl_size = pkl_file.stat().st_size / 1024
        
        logger.info(f"\n✅ Index saved successfully")
        logger.info(f"   📄 index.faiss: {index_size:.1f} KB")
        logger.info(f"   📄 index.pkl: {pkl_size:.1f} KB")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to save index: {str(e)}")
        logger.debug(f"Stack trace:", exc_info=True)
        return False


# =============================================================================
# STEP 6: TEST RETRIEVAL
# =============================================================================
def test_retrieval(
    vectorstore: FAISS,
    config: Config,
    logger: logging.Logger
) -> dict:
    """
    Test retrieval quality with sample queries.
    
    Returns performance metrics.
    """
    
    logger.info("\n" + "=" * 60)
    logger.info("🔍 STEP 6: Testing Retrieval")
    logger.info("=" * 60)
    
    # Test queries covering all SOP topics
    test_queries = [
        ("How should I greet a caller?", "greeting"),
        ("How do I schedule an appointment?", "scheduling"),
        ("What is the cancellation policy?", "cancellation"),
        ("Do you accept walk-ins?", "walk-in"),
        ("What is the late arrival policy?", "late arrival"),
        ("How do I provide directions?", "directions"),
        ("What should I say about wait times?", "wait times"),
        ("How do I end a call?", "closing"),
        ("What are the online booking steps?", "online booking"),
        ("How should I handle putting someone on hold?", "hold"),
    ]
    
    # LangChain retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.top_k}
    )
    
    results = []
    total_time = 0
    
    import time
    
    for query, expected_topic in test_queries:
        start = time.time()
        
        # LangChain invoke
        docs = retriever.invoke(query)
        
        query_time = (time.time() - start) * 1000  # ms
        total_time += query_time
        
        results.append({
            "query": query,
            "expected_topic": expected_topic,
            "time_ms": round(query_time, 2),
            "results": [
                {
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "source": doc.metadata.get("source_name"),
                    "preview": doc.page_content[:80].replace("\n", " ") + "..."
                }
                for doc in docs
            ]
        })
    
    # Print results
    logger.info(f"\nRetrieval Results (top_k={config.top_k}):")
    logger.info("-" * 60)
    
    for r in results:
        logger.info(f"\n❓ Query: \"{r['query']}\"")
        logger.info(f"   ⏱️  Time: {r['time_ms']}ms")
        
        for i, res in enumerate(r["results"], 1):
            logger.info(f"   [{i}] {res['chunk_id']} | {res['source']}")
            logger.info(f"       {res['preview']}")
    
    # Metrics
    avg_time = total_time / len(test_queries)
    
    metrics = {
        "total_queries": len(test_queries),
        "avg_time_ms": round(avg_time, 2),
        "total_time_ms": round(total_time, 2)
    }
    
    logger.info(f"\n✅ Retrieval test complete")
    logger.info(f"   📊 Queries: {metrics['total_queries']}")
    logger.info(f"   📊 Avg time: {metrics['avg_time_ms']}ms")
    
    return {"metrics": metrics, "results": results}


# =============================================================================
# STEP 7: SAVE INDEX METADATA
# =============================================================================
def save_index_info(
    chunks: List[Document],
    config: Config,
    retrieval_metrics: dict,
    pipeline_time: float,
    logger: logging.Logger
) -> bool:
    """
    Save index metadata to JSON file.
    """
    
    logger.info("\n" + "=" * 60)
    logger.info("📄 STEP 7: Saving Index Metadata")
    logger.info("=" * 60)
    
    try:
        # Source distribution
        source_dist = {}
        for chunk in chunks:
            source = chunk.metadata.get("source_name", "unknown")
            source_dist[source] = source_dist.get(source, 0) + 1
        
        # Build index info
        index_info = {
            "meta": {
                "version": "3.0.0-LangChain",
                "created_at": datetime.now().isoformat(),
                "index_type": "FAISS Flat (exact search)"
            },
            "config": {
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
                "top_k": config.top_k,
                "embedding_model": config.embedding_model
            },
            "statistics": {
                "total_chunks": len(chunks),
                "total_documents": len(source_dist),
                "total_characters": sum(c.metadata["char_count"] for c in chunks),
                "total_words": sum(c.metadata["word_count"] for c in chunks),
                "avg_chunk_chars": round(sum(c.metadata["char_count"] for c in chunks) / len(chunks), 1),
                "avg_chunk_words": round(sum(c.metadata["word_count"] for c in chunks) / len(chunks), 1)
            },
            "sources": source_dist,
            "performance": {
                "pipeline_time_seconds": round(pipeline_time, 2),
                "retrieval_avg_ms": retrieval_metrics["metrics"]["avg_time_ms"]
            },
            "chunks": [
                {
                    "id": c.metadata["chunk_id"],
                    "source": c.metadata["source_name"],
                    "chars": c.metadata["char_count"],
                    "words": c.metadata["word_count"],
                    "preview": c.page_content[:100].replace("\n", " ") + "..."
                }
                for c in chunks
            ]
        }
        
        # Save to JSON
        info_path = config.index_dir / "index_info.json"
        
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(index_info, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ Index info saved: {info_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to save index info: {str(e)}")
        return False


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main() -> bool:
    """
    Execute the complete indexing pipeline.
    
    Steps:
    1. Load documents
    2. Split into chunks
    3. Create embeddings
    4. Create FAISS index
    5. Save index
    6. Test retrieval
    7. Save metadata
    """
    
    import time
    pipeline_start = time.time()
    
    # Setup
    logger = setup_logging()
    config = Config()
    
    # Header
    logger.info("\n" + "=" * 60)
    logger.info("🚀 SOP FAISS INDEX CREATOR")
    logger.info("   Pure LangChain | Production Grade | v3.0.0")
    logger.info("=" * 60)
    
    # Validate configuration
    logger.info("\n⚙️ Validating configuration...")
    valid, errors = config.validate()
    
    if not valid:
        for error in errors:
            logger.error(f"   ❌ {error}")
        return False
    
    logger.info("   ✅ Configuration valid")
    logger.info(f"   📁 Data: {config.data_dir}")
    logger.info(f"   📦 Index: {config.index_dir}")
    logger.info(f"   ✂️ Chunk size: {config.chunk_size}")
    logger.info(f"   🔗 Overlap: {config.chunk_overlap}")
    
    # Step 1: Load documents
    documents = load_documents(config, logger)
    if not documents:
        return False
    
    # Step 2: Split into chunks
    chunks = split_documents(documents, config, logger)
    if not chunks:
        return False
    
    # Step 3: Create embeddings
    embeddings = create_embeddings(config, logger)
    if not embeddings:
        return False
    
    # Step 4: Create FAISS index
    vectorstore = create_faiss_index(chunks, embeddings, logger)
    if not vectorstore:
        return False
    
    # Step 5: Save index
    if not save_index(vectorstore, config, logger):
        return False
    
    # Step 6: Test retrieval
    retrieval_results = test_retrieval(vectorstore, config, logger)
    
    # Step 7: Save metadata
    pipeline_time = time.time() - pipeline_start
    save_index_info(chunks, config, retrieval_results, pipeline_time, logger)
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("✅ INDEX CREATED SUCCESSFULLY")
    logger.info("=" * 60)
    logger.info(f"   📄 Documents: {len(set(c.metadata['source_name'] for c in chunks))}")
    logger.info(f"   📦 Chunks: {len(chunks)}")
    logger.info(f"   💾 Location: {config.index_dir}")
    logger.info(f"   ⏱️ Total time: {pipeline_time:.2f}s")
    logger.info(f"   🔍 Avg retrieval: {retrieval_results['metrics']['avg_time_ms']}ms")
    logger.info("=" * 60)
    
    return True


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)