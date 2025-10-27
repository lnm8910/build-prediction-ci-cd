#!/bin/bash

# Update and Commit README with Zenodo DOI
# Run this script to commit the README update to GitHub

echo "=========================================="
echo "Updating GitHub Repository with Zenodo DOI"
echo "=========================================="
echo ""

# Check if we're in the right directory
if [ ! -f "README.md" ]; then
    echo "❌ Error: README.md not found. Are you in the build-prediction-ci-cd directory?"
    exit 1
fi

# Show current status
echo "📊 Current git status:"
git status
echo ""

# Add README.md
echo "📝 Adding README.md..."
git add README.md
echo ""

# Commit with message
echo "💾 Committing changes..."
git commit -m "Update README with Zenodo DOI: 10.5281/zenodo.17451718

- Add permanent Zenodo archive DOI badge
- Update Zenodo link in Links section
- Code now permanently archived and citable

DOI: 10.5281/zenodo.17451718
Archive: https://doi.org/10.5281/zenodo.17451718"

echo ""

# Push to GitHub
echo "🚀 Pushing to GitHub..."
git push origin main

echo ""
echo "=========================================="
echo "✅ README updated with Zenodo DOI!"
echo "=========================================="
echo ""
echo "🔗 Your repository: https://github.com/lnm8910/build-prediction-ci-cd"
echo "📦 Zenodo archive: https://doi.org/10.5281/zenodo.17451718"
echo ""
echo "Next steps:"
echo "1. Verify update at: https://github.com/lnm8910/build-prediction-ci-cd"
echo "2. Recompile paper with updated Data Availability statement"
echo "3. Submit to MDPI AI: https://susy.mdpi.com/"
echo ""
