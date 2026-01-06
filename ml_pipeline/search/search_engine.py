"""
Property Search Engine

High-level search interface that combines semantic search with
structured filtering. This is the main search interface for the platform.
"""

from typing import List, Dict, Any, Optional
import re


def parse_search_query(query: str) -> Dict[str, Any]:
    """
    Parse natural language query to extract filters.
    
    Examples:
        "3 BHK under 50 lakhs in Bangalore"
        → {'bedrooms': 3, 'max_price': 5000000, 'city': 'Bangalore'}
        
    Args:
        query: Natural language search query
        
    Returns:
        Dictionary with extracted filters
    """
    query_lower = query.lower()
    filters = {}
    
    # Extract bedrooms
    bhk_match = re.search(r'(\d+)\s*(?:bhk|bedroom|bed)', query_lower)
    if bhk_match:
        filters['bedrooms'] = int(bhk_match.group(1))
    
    # Extract price constraints
    # "under X lakhs" / "below X lakhs"
    under_lakh = re.search(r'(?:under|below|less than|max)\s*(?:rs\.?|₹)?\s*(\d+\.?\d*)\s*(?:lakhs?|l)', query_lower)
    if under_lakh:
        filters['max_price'] = float(under_lakh.group(1)) * 100000
    
    # "above X lakhs" / "minimum X lakhs"
    above_lakh = re.search(r'(?:above|over|more than|min|minimum)\s*(?:rs\.?|₹)?\s*(\d+\.?\d*)\s*(?:lakhs?|l)', query_lower)
    if above_lakh:
        filters['min_price'] = float(above_lakh.group(1)) * 100000
    
    # "X to Y lakhs" / "X-Y lakhs"
    range_lakh = re.search(r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*(?:lakhs?|l)', query_lower)
    if range_lakh:
        filters['min_price'] = float(range_lakh.group(1)) * 100000
        filters['max_price'] = float(range_lakh.group(2)) * 100000
    
    # Under crores
    under_crore = re.search(r'(?:under|below|less than|max)\s*(?:rs\.?|₹)?\s*(\d+\.?\d*)\s*(?:crores?|cr)', query_lower)
    if under_crore:
        filters['max_price'] = float(under_crore.group(1)) * 10000000
    
    # Extract property type
    if any(word in query_lower for word in ['apartment', 'flat']):
        filters['property_type'] = 'apartment'
    elif 'villa' in query_lower:
        filters['property_type'] = 'villa'
    elif 'plot' in query_lower or 'land' in query_lower:
        filters['property_type'] = 'plot'
    elif 'commercial' in query_lower or 'office' in query_lower:
        filters['property_type'] = 'commercial'
    elif 'farmhouse' in query_lower or 'farm' in query_lower:
        filters['property_type'] = 'farmhouse'
    
    # Extract city
    cities = [
        ('bangalore', 'Bangalore'), ('bengaluru', 'Bangalore'),
        ('mumbai', 'Mumbai'), ('pune', 'Pune'),
        ('delhi', 'Delhi'), ('hyderabad', 'Hyderabad'),
        ('chennai', 'Chennai'), ('kolkata', 'Kolkata'),
        ('gurgaon', 'Gurugram'), ('noida', 'Noida')
    ]
    
    for city_lower, city_proper in cities:
        if city_lower in query_lower:
            filters['city'] = city_proper
            break
    
    # Extract specific areas (Bangalore)
    bangalore_areas = [
        'whitefield', 'koramangala', 'hsr layout', 'btm layout',
        'electronic city', 'indiranagar', 'jayanagar', 'marathahalli',
        'bannerghatta', 'sarjapur', 'devanahalli', 'hebbal'
    ]
    
    for area in bangalore_areas:
        if area in query_lower:
            filters['area'] = area.title()
            break
    
    # Extract amenities
    amenity_keywords = {
        'pool': 'Swimming Pool',
        'swimming': 'Swimming Pool',
        'gym': 'Gym',
        'parking': 'Parking',
        'garden': 'Garden',
        'security': 'Security'
    }
    
    found_amenities = []
    for keyword, amenity in amenity_keywords.items():
        if keyword in query_lower:
            found_amenities.append(amenity)
    
    if found_amenities:
        filters['amenities'] = found_amenities
    
    return filters


def apply_filters(
    properties: List[Dict[str, Any]],
    filters: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Apply structured filters to search results.
    
    Handles both nested and flattened metadata structures.
    
    Args:
        properties: List of property dictionaries
        filters: Filter criteria from parse_search_query
        
    Returns:
        Filtered list of properties
    """
    filtered = []
    
    for prop in properties:
        include = True
        
        # Get metadata from property (handle different structures)
        metadata = prop.get('metadata', prop.get('extracted_data', prop))
        
        # Helper to get value from nested or flattened metadata
        def get_value(nested_key: str, flat_key: str):
            """Get value from either nested dict or flat key."""
            # Try nested first
            keys = nested_key.split('.')
            val = metadata
            for k in keys:
                if isinstance(val, dict):
                    val = val.get(k)
                else:
                    val = None
                    break
            if val is not None:
                return val
            # Try flattened key
            return metadata.get(flat_key)
        
        # Filter by bedrooms
        if 'bedrooms' in filters and include:
            prop_bedrooms = get_value('bedrooms', 'bedrooms')
            # Handle string or int
            if prop_bedrooms is not None:
                try:
                    prop_bedrooms = int(prop_bedrooms)
                except (ValueError, TypeError):
                    prop_bedrooms = None
            if prop_bedrooms is None or prop_bedrooms != filters['bedrooms']:
                include = False
        
        # Filter by max price
        if 'max_price' in filters and include:
            prop_price = get_value('price.value', 'price_value')
            if prop_price is not None:
                try:
                    prop_price = float(prop_price)
                    if prop_price > filters['max_price']:
                        include = False
                except (ValueError, TypeError):
                    pass  # Can't filter, keep the result
        
        # Filter by min price
        if 'min_price' in filters and include:
            prop_price = get_value('price.value', 'price_value')
            if prop_price is not None:
                try:
                    prop_price = float(prop_price)
                    if prop_price < filters['min_price']:
                        include = False
                except (ValueError, TypeError):
                    pass  # Can't filter, keep the result
        
        # Filter by property type
        if 'property_type' in filters and include:
            prop_type = get_value('property_type', 'property_type')
            if prop_type:
                prop_type_lower = str(prop_type).lower()
                if prop_type_lower != filters['property_type'].lower():
                    include = False
            else:
                include = False
        
        # Filter by city
        if 'city' in filters and include:
            prop_city = get_value('location.city', 'location_city')
            if prop_city:
                if str(prop_city).lower() != filters['city'].lower():
                    include = False
            else:
                include = False
        
        # Filter by area
        if 'area' in filters and include:
            prop_area = get_value('location.area', 'location_area')
            if prop_area:
                if filters['area'].lower() not in str(prop_area).lower():
                    include = False
            else:
                include = False
        
        if include:
            filtered.append(prop)
    
    return filtered


def format_search_results(
    results: List[Dict[str, Any]],
    include_document: bool = False
) -> str:
    """
    Format search results for display.
    
    Args:
        results: List of search results
        include_document: Whether to include document text
        
    Returns:
        Formatted string output
    """
    if not results:
        return "No matching properties found."
    
    output_lines = [f"Found {len(results)} matching properties:\n"]
    output_lines.append("=" * 60)
    
    for i, result in enumerate(results, 1):
        metadata = result.get('metadata', result.get('extracted_data', result))
        
        # Property header
        prop_type = metadata.get('property_type', 'Unknown').title()
        bedrooms = metadata.get('bedrooms')
        
        if bedrooms:
            header = f"{i}. {bedrooms} BHK {prop_type}"
        else:
            header = f"{i}. {prop_type}"
        
        output_lines.append(f"\n{header}")
        output_lines.append("-" * 40)
        
        # Match score
        score = result.get('match_score', 0)
        output_lines.append(f"   Match Score: {score:.0%}")
        
        # Location
        location = metadata.get('location', {})
        if isinstance(location, dict):
            area = location.get('area', '')
            city = location.get('city', '')
        else:
            area = metadata.get('location_area', '')
            city = metadata.get('location_city', '')
        
        if area or city:
            loc_str = ', '.join(filter(None, [area, city]))
            output_lines.append(f"   Location: {loc_str}")
        
        # Price
        price = metadata.get('price', {})
        if isinstance(price, dict):
            price_display = price.get('display', 'N/A')
        else:
            price_display = metadata.get('price_display', 'N/A')
        
        output_lines.append(f"   Price: {price_display}")
        
        # Size
        size = metadata.get('size', {})
        if isinstance(size, dict):
            built_up = size.get('built_up_area')
        else:
            built_up = metadata.get('size_built_up_area')
        
        if built_up:
            output_lines.append(f"   Size: {int(built_up)} sq ft")
        
        # Amenities
        amenities = metadata.get('amenities', '')
        if isinstance(amenities, list):
            amenities_str = ', '.join(amenities[:5])
        else:
            amenities_str = str(amenities)[:50] if amenities else ''
        
        if amenities_str:
            output_lines.append(f"   Amenities: {amenities_str}")
        
        # Document snippet
        if include_document:
            doc = result.get('document', '')
            if doc:
                snippet = doc[:200] + "..." if len(doc) > 200 else doc
                output_lines.append(f"\n   Document: {snippet}")
    
    output_lines.append("\n" + "=" * 60)
    
    return "\n".join(output_lines)


def search(
    query: str,
    collection,
    embedding_model,
    n_results: int = 10,
    apply_structured_filters: bool = True
) -> Dict[str, Any]:
    """
    Perform semantic search with optional structured filtering.
    
    This is the main search function that:
    1. Parses the query for filters
    2. Generates query embedding
    3. Searches vector store
    4. Applies structured filters
    5. Returns formatted results
    
    Args:
        query: Natural language search query
        collection: ChromaDB collection
        embedding_model: Sentence transformer model
        n_results: Maximum results to return
        apply_structured_filters: Whether to apply post-search filters
        
    Returns:
        Dictionary with:
            - query: Original query
            - filters: Extracted filters
            - results: Matching properties
            - count: Number of results
    """
    from ..embeddings.embedding_generator import generate_embedding
    from ..embeddings.vector_store import search_properties
    
    # Parse query for filters
    filters = parse_search_query(query)
    
    # Generate query embedding
    query_embedding = generate_embedding(query)
    
    # Search vector store (get more results for filtering)
    raw_results = search_properties(
        collection,
        query_embedding.tolist(),
        n_results=n_results * 2  # Get more for post-filtering
    )
    
    # Apply structured filters if enabled
    if apply_structured_filters and filters:
        filtered_results = apply_filters(raw_results, filters)
    else:
        filtered_results = raw_results
    
    # Limit to requested number
    final_results = filtered_results[:n_results]
    
    return {
        'query': query,
        'filters': filters,
        'results': final_results,
        'count': len(final_results),
        'total_before_filter': len(raw_results)
    }
