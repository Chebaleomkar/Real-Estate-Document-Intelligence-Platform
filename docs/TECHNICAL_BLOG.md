# Building an AI-Powered Real Estate Document Intelligence Platform

*A comprehensive guide to building an NLP pipeline for property document analysis and semantic search*

---

## 🎯 The Problem

Real estate agents deal with hundreds of property documents daily—listings, agreements, appraisals, and more. These documents are often:

- **Unstructured**: Information scattered across paragraphs
- **Inconsistent**: Different formats, languages, and writing styles
- **Hard to search**: Finding specific properties requires manual scanning

**The Question**: How can we automatically extract, structure, and enable intelligent search across these documents?

---

## 💡 The Solution: Document Intelligence Pipeline

We built a complete NLP pipeline that:

1. **Ingests** documents (PDF, DOCX, TXT)
2. **Extracts** structured data using pattern matching and NLP
3. **Generates embeddings** for semantic understanding
4. **Stores** in a vector database for fast retrieval
5. **Searches** using natural language queries

```
Document → Parse → Extract → Embed → Store → Search
```

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                            │
│              (Web UI / API Endpoints / CLI)                       │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                        FASTAPI BACKEND                            │
│  POST /upload    POST /search    GET /properties    POST /extract │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                       ML PIPELINE                                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐   │
│  │  Document   │  │    NLP      │  │   Semantic Search       │   │
│  │  Parser     │──▶  Extractor  │──▶   (Vector DB)           │   │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📦 Tech Stack

| Component | Technology | Why? |
|-----------|------------|------|
| **NLP Extraction** | Regex + Pattern Matching | Fast, interpretable, no training required |
| **Embeddings** | Sentence Transformers | State-of-the-art, runs locally |
| **Vector DB** | ChromaDB | Simple, persistent, good for prototypes |
| **Backend** | FastAPI | Async, auto-docs, type-safe |
| **Document Parsing** | PyMuPDF, python-docx | Reliable PDF/DOCX extraction |

---

## 🔧 Building the Pipeline

### Step 1: Document Ingestion

The first step is loading documents from various formats:

```python
# ml_pipeline/ingestion/document_loader.py

def load_document(file_path: str) -> dict:
    """
    Load document from any supported format.
    Returns dict with content, metadata, word count.
    """
    file_type = detect_file_type(file_path)
    
    if file_type == 'txt':
        content = load_text_file(file_path)
    elif file_type == 'pdf':
        content = load_pdf_file(file_path)  # Using PyMuPDF
    elif file_type == 'docx':
        content = load_docx_file(file_path)  # Using python-docx
    
    return {
        'content': clean_text(content),
        'file_name': Path(file_path).name,
        'word_count': len(content.split()),
    }
```

**Key Design Decisions:**
- Support multiple encodings (UTF-8, UTF-16, Latin-1)
- Clean and normalize text (remove extra whitespace)
- Return structured metadata alongside content

---

### Step 2: NLP Entity Extraction

This is the core intelligence layer. We extract structured fields from unstructured text:

```python
# ml_pipeline/extraction/property_extractor.py

def extract_property_data(text: str) -> dict:
    """Extract all property information from text."""
    return {
        'property_type': extract_property_type(text),
        'bedrooms': extract_bedrooms(text),
        'price': extract_price(text),
        'location': extract_location(text),
        'size': extract_size(text),
        'amenities': extract_amenities(text),
        'contact': extract_contact(text),
    }
```

#### Extracting Property Type

```python
PROPERTY_TYPE_PATTERNS = {
    'apartment': [r'\bapartment\b', r'\bflat\b', r'\b\d+\s*bhk\b'],
    'villa': [r'\bvilla\b', r'\bindependent\s+house\b', r'\bbungalow\b'],
    'plot': [r'\bplot\b', r'\bland\b', r'\b\d+x\d+\b'],
    'commercial': [r'\boffice\s+space\b', r'\bcommercial\b', r'\bshop\b'],
}

def extract_property_type(text: str) -> str:
    text_lower = text.lower()
    
    # Score each type based on pattern matches
    type_scores = {}
    for prop_type, patterns in PROPERTY_TYPE_PATTERNS.items():
        score = sum(len(re.findall(p, text_lower)) for p in patterns)
        type_scores[prop_type] = score
    
    # Return highest scoring type
    return max(type_scores, key=type_scores.get) if max(type_scores.values()) > 0 else 'unknown'
```

#### Extracting Indian Price Formats

Indian real estate uses unique price formats that need special handling:

```python
def extract_price(text: str) -> dict:
    """Handle ₹45 Lakhs, Rs 2.8 Crores, etc."""
    text_lower = text.lower()
    
    # Pattern: X Lakhs (1 Lakh = 100,000)
    lakh_match = re.search(r'[₹rs.\s]*(\d+\.?\d*)\s*(?:lakhs?|lacs?|l)\b', text_lower)
    if lakh_match:
        value = float(lakh_match.group(1)) * 100000
        return {
            'value': int(value),
            'display': f"₹{lakh_match.group(1)} Lakhs",
            'currency': 'INR'
        }
    
    # Pattern: X Crores (1 Crore = 10,000,000)
    crore_match = re.search(r'[₹rs.\s]*(\d+\.?\d*)\s*(?:crores?|cr)\b', text_lower)
    if crore_match:
        value = float(crore_match.group(1)) * 10000000
        return {
            'value': int(value),
            'display': f"₹{crore_match.group(1)} Crores",
            'currency': 'INR'
        }
    
    return {'value': None, 'display': 'Not specified'}
```

---

### Step 3: Embedding Generation

We use Sentence Transformers to create semantic embeddings:

```python
# ml_pipeline/embeddings/embedding_generator.py

from sentence_transformers import SentenceTransformer

# Load model (cached globally)
model = SentenceTransformer('all-MiniLM-L6-v2')

def generate_embedding(text: str) -> np.ndarray:
    """Generate 384-dimensional embedding for text."""
    return model.encode(text, convert_to_numpy=True)

def create_property_embedding_text(extracted_data: dict, original_text: str) -> str:
    """Combine structured data with original text for better embeddings."""
    parts = []
    
    # Add structured fields
    if extracted_data.get('property_type'):
        parts.append(f"Property type: {extracted_data['property_type']}")
    if extracted_data.get('bedrooms'):
        parts.append(f"{extracted_data['bedrooms']} BHK")
    if extracted_data.get('location', {}).get('city'):
        parts.append(f"Location: {extracted_data['location']['city']}")
    
    # Combine with original text (first 500 chars)
    return ". ".join(parts) + ". " + original_text[:500]
```

**Why this approach?**
- Pre-pending structured fields improves search relevance
- Including original text captures nuances
- 384 dimensions balance quality vs. speed

---

### Step 4: Vector Storage with ChromaDB

```python
# ml_pipeline/embeddings/vector_store.py

import chromadb

def get_chroma_client(persist_directory: str = "./chroma_db"):
    """Create persistent ChromaDB client."""
    return chromadb.PersistentClient(path=persist_directory)

def add_property_to_store(collection, property_id, embedding, metadata, document):
    """Store property with embedding and metadata."""
    # Flatten nested metadata for ChromaDB
    flat_metadata = flatten_metadata(metadata)
    
    collection.add(
        ids=[property_id],
        embeddings=[embedding],
        metadatas=[flat_metadata],
        documents=[document[:5000]]  # Limit document size
    )

def search_properties(collection, query_embedding, n_results=10):
    """Semantic search using cosine similarity."""
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )
```

---

### Step 5: Smart Search with Query Parsing

The magic happens when we combine semantic search with structured filtering:

```python
# ml_pipeline/search/search_engine.py

def parse_search_query(query: str) -> dict:
    """
    Extract filters from natural language.
    
    "3 BHK under 50 lakhs in Bangalore"
    → {'bedrooms': 3, 'max_price': 5000000, 'city': 'Bangalore'}
    """
    filters = {}
    query_lower = query.lower()
    
    # Extract bedrooms
    bhk_match = re.search(r'(\d+)\s*(?:bhk|bedroom)', query_lower)
    if bhk_match:
        filters['bedrooms'] = int(bhk_match.group(1))
    
    # Extract price constraint
    under_lakh = re.search(r'under\s*(\d+)\s*lakhs?', query_lower)
    if under_lakh:
        filters['max_price'] = float(under_lakh.group(1)) * 100000
    
    # Extract city
    cities = ['bangalore', 'mumbai', 'pune', 'delhi']
    for city in cities:
        if city in query_lower:
            filters['city'] = city.title()
            break
    
    return filters

def search(query: str, collection, n_results=10):
    """Full search pipeline."""
    # 1. Parse query for filters
    filters = parse_search_query(query)
    
    # 2. Generate semantic embedding
    query_embedding = generate_embedding(query)
    
    # 3. Vector search (get extra for post-filtering)
    raw_results = search_properties(collection, query_embedding, n_results * 2)
    
    # 4. Apply structured filters
    filtered_results = apply_filters(raw_results, filters)
    
    return filtered_results[:n_results]
```

---

## 🚀 FastAPI Backend

We wrapped everything in a clean REST API:

```python
# backend/main.py

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

app = FastAPI(
    title="Real Estate Document Intelligence API",
    description="AI-powered property document analysis"
)

class SearchRequest(BaseModel):
    query: str
    limit: int = 10

@app.post("/api/search")
async def search_properties(request: SearchRequest):
    """
    Semantic search with natural language.
    
    Examples:
    - "3 BHK apartments in Bangalore under 50 lakhs"
    - "Villa with swimming pool"
    """
    result = pipeline_search(request.query, request.limit)
    return {
        "query": request.query,
        "results": result['results'],
        "filters_applied": result['filters']
    }

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a property document."""
    # Save temp file, process, store, return extracted data
    result = process_document(file)
    return {"document_id": result['id'], "extracted": result['data']}

@app.post("/api/extract")
async def extract_preview(text: str):
    """Preview extraction without storing."""
    return extract_property_data(text)
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/search` | POST | Semantic property search |
| `/api/upload` | POST | Upload & process document |
| `/api/extract` | POST | Preview extraction |
| `/api/properties` | GET | List all properties |
| `/api/properties/{id}` | GET | Get property details |
| `/api/stats` | GET | Database statistics |

---

## 📊 Example Results

### Input Document:
```text
Beautiful 3 BHK apartment in Whitefield, Bangalore.
Located near metro, 1500 sq ft, ₹45 lakhs.
Modern amenities: gym, pool, parking.
Contact: Rahul Sharma - 9876543210
```

### Extracted Output:
```json
{
  "property_type": "apartment",
  "bedrooms": 3,
  "price": {
    "value": 4500000,
    "display": "₹45 Lakhs"
  },
  "location": {
    "city": "Bangalore",
    "area": "Whitefield",
    "state": "Karnataka"
  },
  "size": {
    "built_up_area": 1500
  },
  "amenities": ["Swimming Pool", "Gym", "Parking"],
  "contact": {
    "name": "Rahul Sharma",
    "phone": "9876543210"
  }
}
```

### Search Query:
```
"3 bedroom apartments under 50 lakhs?"
```

### Search Result:
```
✓ Property Type: 3 BHK Apartment
✓ Location: Whitefield, Bangalore
✓ Price: ₹45 Lakhs
✓ Match Score: 94%
```

---

## 🎓 Key Learnings

### 1. Regex is Powerful for Domain-Specific Extraction
For well-defined patterns (BHK, Indian prices, phone numbers), regex outperforms ML models in speed and accuracy.

### 2. Hybrid Search Works Best
Combining semantic embeddings with structured filters gives better results than either alone.

### 3. Embedding Text Quality Matters
Pre-pending structured fields to the raw text significantly improves search relevance.

### 4. Start Simple, Iterate
We started with regex extraction before considering transformer models—and regex was sufficient for 90%+ of cases.

---

## 🚀 Running the Project

```bash
# Clone the repository
git clone https://github.com/Chebaleomkar/Real-Estate-Document-Intelligence-Platform.git
cd Real-Estate-Document-Intelligence-Platform

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the API server
python run_server.py

# Visit API docs
open http://localhost:8000/docs
```

---

## 📈 Future Improvements

1. **Advanced NER**: Use spaCy or fine-tuned BERT for entity extraction
2. **OCR Support**: Handle scanned documents with Tesseract
3. **Multilingual**: Expand Hindi/regional language support
4. **Analytics Dashboard**: Property trends, price insights
5. **Authentication**: User workspaces and access control

---

## 🏁 Conclusion

We built a complete document intelligence pipeline that:
- Processes unstructured property documents
- Extracts structured data using NLP
- Enables semantic search with natural language
- Serves results via a clean REST API

This architecture is applicable beyond real estate—any domain with unstructured documents (legal, medical, HR) can benefit from similar pipelines.

---

**Author**: Omkar Chebale  
**Repository**: [GitHub](https://github.com/Chebaleomkar/Real-Estate-Document-Intelligence-Platform)

---

*If you found this useful, give the repo a ⭐!*
