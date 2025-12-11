#!/bin/bash
# Setup git repository for the project

cd "/Users/jasonhao/Desktop/2025 MSAI/CS6120/Project"

# Initialize git if not already initialized
if [ ! -d ".git" ]; then
    echo "📦 Initializing git repository..."
    git init
fi

# Add all files
echo "📝 Adding files to git..."
git add .

# Show status
echo ""
echo "📊 Git status:"
git status --short | head -50

echo ""
echo "✅ Files added to git!"
echo ""
echo "To commit, run:"
echo "  git commit -m 'Initial commit: NLP course project with LoRA fine-tuning'"
echo ""
echo "To see what will be committed:"
echo "  git status"

