#!/bin/bash

# Configure local Qwen endpoint
export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_API_KEY=not-needed
MODEL="Qwen/Qwen3-0.6B"

# Define output folder name
OUTPUT_DIR="book_editions"
mkdir -p "$OUTPUT_DIR"

VERSION=1

echo "=== Starting Infinite Epistemological Evolution Loop ==="

while true; do
    OUTPUT_FILE="$OUTPUT_DIR/never_before_written_masterpiece_v$VERSION.txt"
    echo "--- Generating Edition v$VERSION at $(date) ---"
    
    # Run AIP and capture both stdout and stderr to debug errors if they occur
    ./aip -m 6 -f prompts.txt -j -x openai --model "$MODEL"> "$OUTPUT_FILE" 2>&1
    
    # Check if the file is empty (size 0)
    if [ ! -s "$OUTPUT_FILE" ]; then
        echo "[WARNING] Edition v$VERSION resulted in a blank file! Check your Ollama server or model name."
        rm -f "$OUTPUT_FILE"
    else
        echo "Edition v$VERSION successfully saved to $OUTPUT_FILE."
        VERSION=$((VERSION + 1))
    fi
    
    # Pause for 10 seconds before retrying/next iteration
    sleep 10
done