#!/bin/bash

# Usage: ./run.sh [flask|streamlit]
# Default is flask

APP_TYPE=${1:-flask}

# Check if conda is installed and vit_env exists
if command -v conda &> /dev/null; then
    CONDA_RUN="conda run --no-capture-output -n vit_env"
else
    CONDA_RUN=""
fi

if [ "$APP_TYPE" = "flask" ]; then
    echo "=================================================="
    echo " Starting Vision Transformer Explorer (Flask)"
    echo " Running on: http://127.0.0.1:5002"
    echo "=================================================="
    if [ -n "$CONDA_RUN" ]; then
        $CONDA_RUN python app.py
    else
        python app.py
    fi
elif [ "$APP_TYPE" = "streamlit" ]; then
    echo "=================================================="
    echo " Starting Vision Transformer Explorer (Streamlit)"
    echo "=================================================="
    if [ -n "$CONDA_RUN" ]; then
        $CONDA_RUN streamlit run streamlit_app.py
    else
        streamlit run streamlit_app.py
    fi
else
    echo "Usage: ./run.sh [flask|streamlit]"
    exit 1
fi
