#!/usr/bin/env python3
"""
Convert Jason_Profile_70.json into instruction-response pairs for fine-tuning.
Generates diverse question formats from the facts in the profile.
"""

import json
import random
from pathlib import Path

# Question templates for different fact types
QUESTION_TEMPLATES = [
    "{fact}",
    "Tell me about {fact_lower}",
    "What do you know about {fact_lower}",
    "Can you describe {fact_lower}",
    "Information about {fact_lower}",
    "Details on {fact_lower}",
]

# More specific templates based on fact content
SPECIFIC_TEMPLATES = {
    "work": [
        "Where does Jason work?",
        "What is Jason's job?",
        "What does Jason do professionally?",
        "Tell me about Jason's work experience",
        "What is Jason's profession?",
    ],
    "study": [
        "What does Jason study?",
        "What is Jason studying?",
        "Where does Jason go to school?",
        "What is Jason's education?",
        "Tell me about Jason's studies",
    ],
    "projects": [
        "What projects has Jason worked on?",
        "Tell me about Jason's AI projects",
        "What has Jason built?",
        "What are Jason's technical projects?",
    ],
    "personal": [
        "What are Jason's preferences?",
        "Tell me about Jason's lifestyle",
        "What does Jason like to do?",
        "How does Jason work?",
    ],
    "values": [
        "What are Jason's values?",
        "What drives Jason?",
        "What is Jason's mindset?",
        "What are Jason's goals?",
    ],
}

def generate_questions_from_fact(fact_text, section_name):
    """Generate multiple question formats from a fact."""
    questions = []
    
    # Extract key phrases from fact
    fact_lower = fact_text.lower()
    
    # Generate questions based on fact content
    if "currently" in fact_lower or "serves" in fact_lower or "works" in fact_lower:
        # Work-related
        if "Service Canada" in fact_text:
            questions.append("Where does Jason Hao work?")
            questions.append("What is Jason Hao's current job?")
        questions.append(f"Tell me about Jason Hao's work: {fact_text}")
        questions.append(f"What does Jason Hao do: {fact_text}")
    
    if "study" in fact_lower or "university" in fact_lower or "master" in fact_lower:
        questions.append("What does Jason Hao study?")
        questions.append("Where does Jason Hao go to school?")
        questions.append(f"Tell me about Jason Hao's education: {fact_text}")
    
    if "project" in fact_lower or "built" in fact_lower or "developed" in fact_lower:
        questions.append(f"Tell me about Jason Hao's project: {fact_text}")
        questions.append(f"What has Jason Hao built: {fact_text}")
    
    if "prefers" in fact_lower or "likes" in fact_lower or "enjoys" in fact_lower:
        questions.append(f"What does Jason Hao prefer: {fact_text}")
        questions.append(f"Tell me about Jason Hao's preferences: {fact_text}")
    
    # General question formats
    questions.append(f"Who is Jason Hao? {fact_text}")
    questions.append(f"Tell me about Jason Hao. {fact_text}")
    
    # Use fact directly as context for various question formats
    fact_short = fact_text[:100] + "..." if len(fact_text) > 100 else fact_text
    questions.append(f"Can you tell me about Jason Hao? {fact_short}")
    
    return list(set(questions))  # Remove duplicates

def convert_profile_to_dataset(profile_path, output_path):
    """Convert JSON profile to instruction-response dataset."""
    
    # Load profile
    with open(profile_path, 'r', encoding='utf-8') as f:
        profile = json.load(f)
    
    name = profile.get("name", "Jason Hao")
    summary = profile.get("summary", "")
    sections = profile.get("sections", {})
    
    # Start with summary-based entries
    entries = []
    
    # Add summary entries
    if summary:
        entries.append({
            "instruction": "Who is Jason Hao?",
            "response": summary
        })
        entries.append({
            "instruction": "Tell me about Jason Hao",
            "response": summary
        })
        entries.append({
            "instruction": "Can you describe Jason Hao?",
            "response": summary
        })
    
    # Process each section
    for section_name, facts_list in sections.items():
        for fact_item in facts_list:
            fact_text = fact_item.get("fact", "")
            if not fact_text:
                continue
            
            # Generate multiple question formats
            questions = generate_questions_from_fact(fact_text, section_name)
            
            for question in questions[:3]:  # Use up to 3 variations per fact
                entries.append({
                    "instruction": question,
                    "response": fact_text
                })
            
            # Also add direct fact-to-response pairs
            # Create variations of the fact as a question
            fact_lower_start = fact_text.lower().split('.')[0]
            if len(fact_lower_start) < 50:  # Only use if reasonably short
                entries.append({
                    "instruction": f"Tell me about {fact_lower_start}",
                    "response": fact_text
                })
    
    # Shuffle entries for better training
    random.seed(42)  # For reproducibility
    random.shuffle(entries)
    
    # Write to JSONL
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"✅ Converted profile to dataset:")
    print(f"   Input: {profile_path}")
    print(f"   Output: {output_path}")
    print(f"   Total entries: {len(entries)}")
    print(f"   Facts processed: {sum(len(facts) for facts in sections.values())}")
    
    return len(entries)

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    profile_path = project_root / "data" / "Jason_Profile_70.json"
    output_path = project_root / "data" / "custom_dataset.jsonl"
    
    if not profile_path.exists():
        print(f"❌ Profile file not found: {profile_path}")
        exit(1)
    
    num_entries = convert_profile_to_dataset(profile_path, output_path)
    
    print(f"\n✅ Dataset created with {num_entries} instruction-response pairs!")
    print(f"   Run validation: python3 src/validate_dataset.py")

