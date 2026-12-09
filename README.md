# Topic-Modeling-for-Research-Papers-_Group-14_Final-Project

## Project Description

This is a university project for Data Science and AI Programming, where we as a group of two, use a pre-trained text embedding model from hugging face to run on a research papers dataset, to cluster common topics from it. We perform data cleaning, Exploratory Data Analysis (EDA), run the model, evaluation and analysis, compare it with another model, and discuss the findings.

### Business Goal

The motivation behind this project was to identify more efficient ways of doing certain business operations. We wanted to integrate the model in research operations, to speed up the R&D Technology Scouting (Trend Scouting) in software companies, and bring efficiency.

### Dataset Selection and Context

- **Source:** [anoyresearcher/prism_paper_data](https://huggingface.co/datasets/anoyresearcher/prism_paper_data)
- **Original Dataset Size:** Built over 47,214 papers designed to generate LLM-based peer reviews and evaluate them.
- **Our Sample Size:** (`sample_df`) contains 4000 high-quality documents (1000 papers and 3000 reviews). Reviews are removed during cleaning, so we only worked with a sample of 1000 research papers.

### Model Selection and Context

- **Source:**  [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- **Rich semantic representation:** Trained on broad text, designed for text embedding and works great with long text understanding, text classification and text clustering.

### How to run the code

1. **Download or open the notebook:** Open (`Topic_Modeling_Group_14.ipynb`) in Google Colab and **Copy to Drive** (or clone this repo and upload the .ipynb to Colab).
2. **Select a GPU runtime:** In Colab, go to **Runtime** → **Change runtime type** → **T4 GPU** so Qwen3-Embedding-0.6B and DistilBERT run fast (~1–2 minutes total).
3. **Run all cells in order:** Click **Runtime** → **Run all** (or run cell-by-cell from top to bottom) to stream the dataset, clean the 1,000 papers, generate Qwen3 embeddings & topic groups, run the evaluations, and generate all charts in results/figures/.




