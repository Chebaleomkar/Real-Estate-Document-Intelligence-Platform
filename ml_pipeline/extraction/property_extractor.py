"""
Property Extractor Module

Extracts structured property information from unstructured text using
regex patterns and NLP techniques.

Extracted Fields:
    - Property type (apartment, villa, plot, commercial, farmhouse)
    - Bedrooms (BHK configuration)
    - Price (in various Indian formats)
    - Location (city, area, pincode)
    - Size (square feet)
    - Amenities (gym, pool, parking, etc.)
    - Contact information (name, phone, email)
"""

import re
from typing import Optional, List, Dict, Any


# ============================================
# PROPERTY TYPE EXTRACTION
# ============================================

PROPERTY_TYPE_PATTERNS = {
    'apartment': [
        r'\bapartment\b', r'\bflat\b', r'\b\d+\s*bhk\b', r'\bpenthouse\b',
        r'\bstudio\b', r'\bresidential\s+unit\b'
    ],
    'villa': [
        r'\bvilla\b', r'\bindependent\s+house\b', r'\bbungalow\b',
        r'\bduplex\b', r'\btriplex\b', r'\brow\s+house\b'
    ],
    'plot': [
        r'\bplot\b', r'\bland\b', r'\bsite\b', r'\b\d+x\d+\b',
        r'\bresidential\s+plot\b', r'\bground\b'
    ],
    'commercial': [
        r'\boffice\s+space\b', r'\bcommercial\b', r'\bshop\b', r'\bshowroom\b',
        r'\bwarehouse\b', r'\bretail\b', r'\bworkstation\b'
    ],
    'farmhouse': [
        r'\bfarmhouse\b', r'\bfarm\s+house\b', r'\bagricultural\b',
        r'\bfarm\s*land\b', r'\borchard\b'
    ]
}


def extract_property_type(text: str) -> str:
    """
    Extract property type from text.
    
    Args:
        text: Property description text
        
    Returns:
        Property type: apartment, villa, plot, commercial, farmhouse, or unknown
    """
    text_lower = text.lower()
    
    # Count matches for each type
    type_scores = {}
    
    for prop_type, patterns in PROPERTY_TYPE_PATTERNS.items():
        score = 0
        for pattern in patterns:
            matches = re.findall(pattern, text_lower)
            score += len(matches)
        type_scores[prop_type] = score
    
    # Return the type with highest score
    if max(type_scores.values()) > 0:
        return max(type_scores, key=type_scores.get)
    
    return 'unknown'


# ============================================
# BEDROOM/BHK EXTRACTION
# ============================================

def extract_bedrooms(text: str) -> Optional[int]:
    """
    Extract number of bedrooms from text.
    
    Handles formats like:
        - "3 BHK", "3BHK", "3 bhk"
        - "3 Bedrooms", "3 bedroom"
        - "Bedrooms: 3"
    
    Args:
        text: Property description text
        
    Returns:
        Number of bedrooms or None if not found
    """
    text_lower = text.lower()
    
    # Pattern: X BHK (most common in Indian listings)
    bhk_match = re.search(r'(\d+)\s*bhk', text_lower)
    if bhk_match:
        return int(bhk_match.group(1))
    
    # Pattern: X Bedroom(s)
    bedroom_match = re.search(r'(\d+)\s*bedroom', text_lower)
    if bedroom_match:
        return int(bedroom_match.group(1))
    
    # Pattern: Bedrooms: X
    bedroom_colon_match = re.search(r'bedrooms?\s*[:=]\s*(\d+)', text_lower)
    if bedroom_colon_match:
        return int(bedroom_colon_match.group(1))
    
    return None


# ============================================
# PRICE EXTRACTION
# ============================================

def extract_price(text: str) -> Dict[str, Any]:
    """
    Extract price from text.
    
    Handles Indian price formats:
        - ₹45 Lakhs, Rs 45 lakh, 45L
        - ₹2.8 Crores, Rs 2.8 cr, 2.8Cr
        - ₹22,00,000 (direct amount)
        - $500,000 (USD)
    
    Args:
        text: Property description text
        
    Returns:
        Dictionary with:
            - value: Numeric value in rupees
            - display: Human-readable format
            - raw: Original matched text
    """
    text_lower = text.lower()
    
    # Pattern: X Lakhs/Lakh/L
    lakh_patterns = [
        r'[₹rs.\s]*(\d+\.?\d*)\s*(?:lakhs?|lacs?|l)\b',
        r'(?:price|cost|rate)[:\s]*[₹rs.\s]*(\d+\.?\d*)\s*(?:lakhs?|lacs?|l)',
    ]
    
    for pattern in lakh_patterns:
        match = re.search(pattern, text_lower)
        if match:
            value = float(match.group(1)) * 100000
            return {
                'value': int(value),
                'display': f"₹{match.group(1)} Lakhs",
                'currency': 'INR',
                'raw': match.group(0)
            }
    
    # Pattern: X Crores/Crore/Cr
    crore_patterns = [
        r'[₹rs.\s]*(\d+\.?\d*)\s*(?:crores?|cr)\b',
        r'(?:price|cost|rate)[:\s]*[₹rs.\s]*(\d+\.?\d*)\s*(?:crores?|cr)',
    ]
    
    for pattern in crore_patterns:
        match = re.search(pattern, text_lower)
        if match:
            value = float(match.group(1)) * 10000000
            return {
                'value': int(value),
                'display': f"₹{match.group(1)} Crores",
                'currency': 'INR',
                'raw': match.group(0)
            }
    
    # Pattern: Direct amount ₹XX,XX,XXX
    direct_pattern = r'[₹rs.\s]*([\d,]+)\b'
    match = re.search(direct_pattern, text_lower)
    if match:
        value_str = match.group(1).replace(',', '')
        if len(value_str) >= 5:  # At least 5 digits (likely a price)
            value = int(value_str)
            if value >= 100000:  # At least 1 lakh
                return {
                    'value': value,
                    'display': f"₹{value:,}",
                    'currency': 'INR',
                    'raw': match.group(0)
                }
    
    return {
        'value': None,
        'display': 'Not specified',
        'currency': None,
        'raw': None
    }


# ============================================
# LOCATION EXTRACTION
# ============================================

# Major Indian cities
INDIAN_CITIES = [
    'bangalore', 'bengaluru', 'mumbai', 'delhi', 'hyderabad', 'chennai',
    'kolkata', 'pune', 'ahmedabad', 'jaipur', 'lucknow', 'kanpur',
    'nagpur', 'indore', 'thane', 'bhopal', 'visakhapatnam', 'vadodara',
    'ghaziabad', 'ludhiana', 'agra', 'nashik', 'faridabad', 'meerut',
    'rajkot', 'varanasi', 'srinagar', 'aurangabad', 'dhanbad', 'amritsar',
    'navi mumbai', 'allahabad', 'ranchi', 'howrah', 'coimbatore', 'jabalpur',
    'gwalior', 'vijayawada', 'jodhpur', 'madurai', 'raipur', 'kota',
    'gurgaon', 'gurugram', 'noida', 'greater noida', 'mysore', 'mysuru'
]

# Popular Bangalore areas
BANGALORE_AREAS = [
    'whitefield', 'koramangala', 'hsr layout', 'btm layout', 'electronic city',
    'indiranagar', 'jayanagar', 'jp nagar', 'bannerghatta', 'marathahalli',
    'bellandur', 'sarjapur', 'yelahanka', 'hebbal', 'malleshwaram',
    'rajajinagar', 'basavanagudi', 'mg road', 'brigade road', 'ulsoor',
    'richmond town', 'lavelle road', 'sadashivanagar', 'devanahalli',
    'hennur', 'horamavu', 'ramamurthy nagar', 'kr puram', 'mahadevapura'
]


def extract_location(text: str) -> Dict[str, Optional[str]]:
    """
    Extract location details from text.
    
    Args:
        text: Property description text
        
    Returns:
        Dictionary with:
            - city: City name
            - area: Locality/area name
            - pincode: PIN code
            - state: State name
    """
    text_lower = text.lower()
    
    result = {
        'city': None,
        'area': None,
        'pincode': None,
        'state': None
    }
    
    # Extract city
    for city in INDIAN_CITIES:
        if city in text_lower:
            # Handle Bangalore/Bengaluru
            if city in ['bangalore', 'bengaluru']:
                result['city'] = 'Bangalore'
                result['state'] = 'Karnataka'
            elif city in ['gurgaon', 'gurugram']:
                result['city'] = 'Gurugram'
                result['state'] = 'Haryana'
            elif city in ['mysore', 'mysuru']:
                result['city'] = 'Mysore'
                result['state'] = 'Karnataka'
            else:
                result['city'] = city.title()
            break
    
    # Extract area (for Bangalore properties)
    for area in BANGALORE_AREAS:
        if area in text_lower:
            result['area'] = area.title()
            if not result['city']:
                result['city'] = 'Bangalore'
                result['state'] = 'Karnataka'
            break
    
    # Extract pincode (6 digits)
    pincode_match = re.search(r'\b(\d{6})\b', text)
    if pincode_match:
        result['pincode'] = pincode_match.group(1)
    
    # Extract state from explicit mentions
    states = {
        'karnataka': 'Karnataka',
        'maharashtra': 'Maharashtra',
        'tamil nadu': 'Tamil Nadu',
        'telangana': 'Telangana',
        'andhra pradesh': 'Andhra Pradesh',
        'kerala': 'Kerala',
        'delhi': 'Delhi',
        'haryana': 'Haryana',
        'uttar pradesh': 'Uttar Pradesh',
        'rajasthan': 'Rajasthan'
    }
    
    for state_lower, state_proper in states.items():
        if state_lower in text_lower:
            result['state'] = state_proper
            break
    
    return result


# ============================================
# SIZE EXTRACTION
# ============================================

def extract_size(text: str) -> Dict[str, Optional[float]]:
    """
    Extract property size from text.
    
    Args:
        text: Property description text
        
    Returns:
        Dictionary with:
            - built_up_area: Built-up/super built-up area in sq ft
            - carpet_area: Carpet area in sq ft
            - plot_area: Plot area in sq ft
    """
    text_lower = text.lower()
    
    result = {
        'built_up_area': None,
        'carpet_area': None,
        'plot_area': None
    }
    
    # Pattern: XXXX sq ft / sqft / sft / square feet
    size_pattern = r'(\d+(?:,\d+)?)\s*(?:sq\.?\s*ft|sqft|sft|square\s*feet)'
    
    # Built-up area
    buildup_match = re.search(r'(?:built[-\s]?up|super\s+built[-\s]?up)\s*(?:area)?[:\s]*' + size_pattern, text_lower)
    if buildup_match:
        result['built_up_area'] = float(buildup_match.group(1).replace(',', ''))
    
    # Carpet area
    carpet_match = re.search(r'carpet\s*(?:area)?[:\s]*' + size_pattern, text_lower)
    if carpet_match:
        result['carpet_area'] = float(carpet_match.group(1).replace(',', ''))
    
    # Plot area
    plot_match = re.search(r'(?:plot|land|site)\s*(?:area)?[:\s]*' + size_pattern, text_lower)
    if plot_match:
        result['plot_area'] = float(plot_match.group(1).replace(',', ''))
    
    # Generic size (if no specific type found)
    if not any(result.values()):
        generic_match = re.search(size_pattern, text_lower)
        if generic_match:
            result['built_up_area'] = float(generic_match.group(1).replace(',', ''))
    
    # Also check for acres (for plots/farmland)
    acres_match = re.search(r'(\d+\.?\d*)\s*(?:acres?)', text_lower)
    if acres_match:
        acres = float(acres_match.group(1))
        # 1 acre = 43,560 sq ft
        result['plot_area'] = acres * 43560
    
    return result


# ============================================
# AMENITIES EXTRACTION
# ============================================

AMENITY_PATTERNS = {
    'swimming_pool': [r'\bpool\b', r'\bswimming\b'],
    'gym': [r'\bgym\b', r'\bgymnasium\b', r'\bfitness\b'],
    'parking': [r'\bparking\b', r'\bcar\s+park\b'],
    'security': [r'\bsecurity\b', r'\bcctv\b', r'\bguard\b', r'\bgated\b'],
    'power_backup': [r'\bpower\s*backup\b', r'\bgenerator\b', r'\bdg\s*set\b'],
    'lift': [r'\blift\b', r'\belevator\b'],
    'clubhouse': [r'\bclub\s*house\b', r'\bcommunity\s+hall\b'],
    'garden': [r'\bgarden\b', r'\bpark\b', r'\blandscap\b'],
    'children_play_area': [r'\bplay\s*area\b', r'\bchildren\b', r'\bkids\b'],
    'tennis_court': [r'\btennis\b'],
    'basketball_court': [r'\bbasketball\b'],
    'jogging_track': [r'\bjogging\b', r'\btrack\b'],
    'rainwater_harvesting': [r'\brainwater\b', r'\bharvesting\b'],
    'solar': [r'\bsolar\b'],
    'ev_charging': [r'\bev\s*charg\b', r'\belectric\s*vehicle\b'],
    'intercom': [r'\bintercom\b'],
    'water_supply': [r'\bwater\s*supply\b', r'\bborewell\b', r'\bcauvery\b'],
    'modular_kitchen': [r'\bmodular\s*kitchen\b'],
    'spa': [r'\bspa\b', r'\bsauna\b', r'\bjacuzzi\b'],
    'party_hall': [r'\bparty\s*hall\b', r'\bbanquet\b']
}


def extract_amenities(text: str) -> List[str]:
    """
    Extract amenities from text.
    
    Args:
        text: Property description text
        
    Returns:
        List of amenity names found
    """
    text_lower = text.lower()
    found_amenities = []
    
    for amenity, patterns in AMENITY_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text_lower):
                # Convert to readable format
                readable = amenity.replace('_', ' ').title()
                if readable not in found_amenities:
                    found_amenities.append(readable)
                break
    
    return found_amenities


# ============================================
# CONTACT EXTRACTION
# ============================================

def extract_contact(text: str) -> Dict[str, Optional[str]]:
    """
    Extract contact information from text.
    
    Args:
        text: Property description text
        
    Returns:
        Dictionary with:
            - name: Contact person name
            - phone: Phone number
            - email: Email address
    """
    result = {
        'name': None,
        'phone': None,
        'email': None
    }
    
    # Extract phone number (Indian 10-digit)
    phone_patterns = [
        r'\b(\d{10})\b',
        r'\b(\d{5}[-\s]?\d{5})\b',
        r'\+91[-\s]?(\d{10})\b'
    ]
    
    for pattern in phone_patterns:
        match = re.search(pattern, text)
        if match:
            phone = match.group(1).replace('-', '').replace(' ', '')
            if len(phone) == 10 and phone[0] in '6789':
                result['phone'] = phone
                break
    
    # Extract email
    email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    if email_match:
        result['email'] = email_match.group(0)
    
    # Extract name (look near contact/owner/seller keywords)
    name_patterns = [
        r'(?:owner|seller|contact|agent|broker)[:\s]+(?:mr\.?|mrs\.?|ms\.?|dr\.?)?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
        r'(?:name)[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
    ]
    
    for pattern in name_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            result['name'] = match.group(1).strip()
            break
    
    return result


# ============================================
# MAIN EXTRACTION FUNCTION
# ============================================

def extract_property_data(text: str) -> Dict[str, Any]:
    """
    Extract all property information from text.
    
    This is the main entry point for property extraction.
    
    Args:
        text: Property description text
        
    Returns:
        Dictionary containing all extracted property data
    """
    return {
        'property_type': extract_property_type(text),
        'bedrooms': extract_bedrooms(text),
        'price': extract_price(text),
        'location': extract_location(text),
        'size': extract_size(text),
        'amenities': extract_amenities(text),
        'contact': extract_contact(text),
    }


def format_property_summary(extracted_data: Dict[str, Any]) -> str:
    """
    Format extracted data as a human-readable summary.
    
    Args:
        extracted_data: Output from extract_property_data()
        
    Returns:
        Formatted string summary
    """
    lines = []
    
    # Property type and bedrooms
    prop_type = extracted_data.get('property_type', 'Unknown').title()
    bedrooms = extracted_data.get('bedrooms')
    if bedrooms:
        lines.append(f"✓ Property Type: {bedrooms} BHK {prop_type}")
    else:
        lines.append(f"✓ Property Type: {prop_type}")
    
    # Location
    loc = extracted_data.get('location', {})
    if loc.get('area') or loc.get('city'):
        location_str = ', '.join(filter(None, [loc.get('area'), loc.get('city')]))
        lines.append(f"✓ Location: {location_str}")
    
    # Price
    price = extracted_data.get('price', {})
    if price.get('display') and price.get('value'):
        lines.append(f"✓ Price: {price['display']}")
    
    # Size
    size = extracted_data.get('size', {})
    if size.get('built_up_area'):
        lines.append(f"✓ Size: {int(size['built_up_area'])} sq ft")
    elif size.get('carpet_area'):
        lines.append(f"✓ Carpet Area: {int(size['carpet_area'])} sq ft")
    elif size.get('plot_area'):
        lines.append(f"✓ Plot Area: {int(size['plot_area'])} sq ft")
    
    # Amenities
    amenities = extracted_data.get('amenities', [])
    if amenities:
        lines.append(f"✓ Amenities: {', '.join(amenities[:5])}")
        if len(amenities) > 5:
            lines.append(f"  ... and {len(amenities) - 5} more")
    
    # Contact
    contact = extracted_data.get('contact', {})
    if contact.get('name') or contact.get('phone'):
        contact_str = contact.get('name', 'Unknown')
        if contact.get('phone'):
            contact_str += f" ({contact['phone']})"
        lines.append(f"✓ Contact: {contact_str}")
    
    return '\n'.join(lines)
