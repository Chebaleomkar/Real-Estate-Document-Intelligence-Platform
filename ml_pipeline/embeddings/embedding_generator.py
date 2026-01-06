"""
Embedding Generator Module

Generates vector embeddings for property documents using
Sentence Transformers. These embeddings enable semantic search.

Uses: all-MiniLM-L6-v2 (fast, good quality, 384 dimensions)
"""

from typing import List, Dict, Any, Optional
import numpy as np


# Global model cache to avoid reloading
_model_cache = {}


def get_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """
    Get or load the sentence transformer model.
    
    Uses caching to avoid reloading the model multiple times.
    
    Args:
        model_name: Name of the sentence-transformers model
        
    Returns:
        SentenceTransformer model instance
    """
    if model_name not in _model_cache:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )
        
        print(f"Loading embedding model: {model_name}...")
        _model_cache[model_name] = SentenceTransformer(model_name)
        print("Model loaded successfully!")
    
    return _model_cache[model_name]


def generate_embedding(
    text: str,
    model_name: str = "all-MiniLM-L6-v2"
) -> np.ndarray:
    """
    Generate embedding vector for a single text.
    
    Args:
        text: Input text to embed
        model_name: Sentence transformer model name
        
    Returns:
        Numpy array of embedding (384 dimensions by default)
    """
    model = get_embedding_model(model_name)
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding


def generate_embeddings_batch(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
    show_progress: bool = True
) -> np.ndarray:
    """
    Generate embeddings for multiple texts efficiently.
    
    Args:
        texts: List of texts to embed
        model_name: Sentence transformer model name
        batch_size: Number of texts to process at once
        show_progress: Whether to show progress bar
        
    Returns:
        Numpy array of shape (n_texts, embedding_dim)
    """
    model = get_embedding_model(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True
    )
    return embeddings


def create_property_embedding_text(
    extracted_data: Dict[str, Any],
    original_text: str
) -> str:
    """
    Create optimized text for embedding from extracted property data.
    
    Combines structured fields with original text for better
    semantic search quality.
    
    Args:
        extracted_data: Extracted property data dictionary
        original_text: Original document text
        
    Returns:
        Optimized text for embedding
    """
    parts = []
    
    # Property type
    prop_type = extracted_data.get('property_type', '')
    if prop_type and prop_type != 'unknown':
        parts.append(f"Property type: {prop_type}")
    
    # Bedrooms
    bedrooms = extracted_data.get('bedrooms')
    if bedrooms:
        parts.append(f"{bedrooms} BHK {bedrooms} bedroom")
    
    # Price
    price = extracted_data.get('price', {})
    if price.get('display'):
        parts.append(f"Price: {price['display']}")
    
    # Location
    location = extracted_data.get('location', {})
    loc_parts = []
    if location.get('area'):
        loc_parts.append(location['area'])
    if location.get('city'):
        loc_parts.append(location['city'])
    if loc_parts:
        parts.append(f"Location: {' '.join(loc_parts)}")
    
    # Size
    size = extracted_data.get('size', {})
    if size.get('built_up_area'):
        parts.append(f"Size: {int(size['built_up_area'])} sq ft")
    elif size.get('carpet_area'):
        parts.append(f"Area: {int(size['carpet_area'])} sq ft carpet area")
    
    # Amenities
    amenities = extracted_data.get('amenities', [])
    if amenities:
        parts.append(f"Amenities: {', '.join(amenities)}")
    
    # Combine with original text (trimmed)
    structured_info = ". ".join(parts)
    
    # Take first 500 chars of original text
    original_snippet = original_text[:500] if len(original_text) > 500 else original_text
    
    return f"{structured_info}. {original_snippet}"


def compute_similarity(
    query_embedding: np.ndarray,
    document_embeddings: np.ndarray
) -> np.ndarray:
    """
    Compute cosine similarity between query and documents.
    
    Args:
        query_embedding: Single query embedding (1D array)
        document_embeddings: Multiple document embeddings (2D array)
        
    Returns:
        Array of similarity scores (0 to 1)
    """
    # Normalize vectors
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    doc_norms = document_embeddings / np.linalg.norm(document_embeddings, axis=1, keepdims=True)
    
    # Cosine similarity
    similarities = np.dot(doc_norms, query_norm)
    
    return similarities


def find_similar_properties(
    query: str,
    property_embeddings: np.ndarray,
    property_data: List[Dict[str, Any]],
    top_k: int = 5,
    min_score: float = 0.3,
    model_name: str = "all-MiniLM-L6-v2"
) -> List[Dict[str, Any]]:
    """
    Find properties similar to a natural language query.
    
    Args:
        query: Search query in natural language
        property_embeddings: Pre-computed property embeddings
        property_data: List of property data dictionaries
        top_k: Maximum number of results to return
        min_score: Minimum similarity score threshold
        model_name: Embedding model name
        
    Returns:
        List of matching properties with similarity scores
    """
    # Generate query embedding
    query_embedding = generate_embedding(query, model_name)
    
    # Compute similarities
    similarities = compute_similarity(query_embedding, property_embeddings)
    
    # Get top-k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Build results
    results = []
    for idx in top_indices:
        score = float(similarities[idx])
        
        if score >= min_score:
            result = {
                **property_data[idx],
                'match_score': round(score, 3)
            }
            results.append(result)
    
    return results


def get_embedding_dimension(model_name: str = "all-MiniLM-L6-v2") -> int:
    """
    Get the embedding dimension for a model.
    
    Args:
        model_name: Sentence transformer model name
        
    Returns:
        Embedding dimension (e.g., 384 for all-MiniLM-L6-v2)
    """
    model = get_embedding_model(model_name)
    return model.get_sentence_embedding_dimension()
