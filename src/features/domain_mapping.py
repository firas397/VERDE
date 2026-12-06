# src/features/domain_mapping.py

import re

# Mots-clés par catégorie cible (ordre important : le premier match gagne)
KEYWORD_RULES = {
    "coding": [
        "programming", "coding", "code", "algorithm", "web development",
        "software", "database", "sql", "api", "devops", "javascript",
        "python", "java", "computer vision", "machine learning",
        "deployment", "git", "debugging", "data structure", "networking",
        "cybersecurity", "cloud", "docker", "backend", "frontend"
    ],
    "math": [
        "math", "geometry", "algebra", "calculus", "number theory",
        "statistics", "probability", "trigonometry", "topology",
        "combinatorics", "arithmetic", "equation"
    ],
    "science": [
        "physics", "chemistry", "biology", "astronomy", "science",
        "medicine", "engineering", "neuroscience", "genetics",
        "ecology", "geology"
    ],
    "writing": [
        "writing", "literature", "poetry", "creative", "story",
        "novel", "essay", "journalism", "screenwriting", "blog"
    ],
    "summarization": [
        "summary", "summarization", "synthesis", "report", "review",
        "analysis of document"
    ],
    "reasoning": [
        "reasoning", "logic puzzle", "critical thinking"
    ],
    # All other tasks use the same canonical label consumed by the catalog.
}

def map_domain(raw_domain: str) -> str:
    if not isinstance(raw_domain, str):
        return "general"
    
    text = raw_domain.lower()
    
    for category, keywords in KEYWORD_RULES.items():
        for kw in keywords:
            if kw in text:
                return category
    
    return "general"