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


## Results & Key Findings

* **Topic Discovery:** Using `Qwen/Qwen3-Embedding-0.6B` on 1,000 cleaned research papers (filtered from a 4,000-document sample of the 47K+ `prism_paper_data` dataset), we naturally identified **5 distinct AI research subtopics**:
  * **Topic 0:** Graph & Neural Networks (37.3%)
  * **Topic 1:** Image, Diffusion & 3D Generation (22.7%)
  * **Topic 2:** Large Language Models & Prompting (19.7%)
  * **Topic 3:** Reinforcement Learning & Policy (11.5%)
  * **Topic 4:** Fairness & Tabular Data (8.8%)
* **ROUGE Evaluation:** Closest semantic matches outperformed the unrelated-paper baseline across all ROUGE metrics:
  * **ROUGE-1 (Unigram):** `0.334` vs. `0.239`
  * **ROUGE-2 (Bigram):** `0.048` vs. `0.017`
  * **ROUGE-L (LCS):** `0.163` vs. `0.124`
* **Independent Full-Body Verification:** Clusters formed solely from paper titles and abstracts achieved **87.2% agreement (872/1,000 papers)** when independently verified against the unseen full paper bodies.
* **Unsupervised vs. Supervised Comparison:** Fine-tuning `distilbert-base-uncased` on the unsupervised cluster labels improved full-body verification match on 300 unseen test papers from **74.0%** (zero-shot Qwen3) to **83.3%**, achieving **84.3%** topic classification accuracy.

### Strengths & Limitations
* **Strengths:** `Qwen/Qwen3-Embedding-0.6B` captures deep semantic relationships from titles and abstracts alone while remaining lightweight and fast, enabling an unsupervised-to-supervised pipeline scalable for R&D trend scouting.
* **Limitations & Challenges:** Because all papers belong to the broader AI domain, overlapping subtopics caused occasional boundary mismatches; additionally, working with unlabeled, zipped data required custom full-body verification and manual checks rather than standard supervised model evaluation metrics like, confusion-matrix.

## How to run the code

1. **Download or open the notebook:** Open `Topic_Modeling_Group_14.ipynb` in Google Colab and `Copy to Drive`  (or clone this repo and upload the .ipynb to Colab).
2. **Select a GPU runtime:** In Colab, go to `Runtime` → `Change runtime type` → `T4 GPU` so Qwen3-Embedding-0.6B and DistilBERT run fast (~1–2 minutes total).
3. **Run all cells in order:** Click `Runtime` → `Run all` (or run cell-by-cell from top to bottom) to stream the dataset, clean the 1,000 papers, generate Qwen3 embeddings & topic groups, run the evaluations, and generate all charts in results/figures/.

<br>
<br>



*Note: We defined the business objective, selected the `prism_paper_data` dataset and `Qwen/Qwen3-Embedding-0.6B` model, identified and removed peer-review noise during data cleaning, designed the custom evaluation and supervised comparison strategy, and wrote all analysis, observations, and conclusions. Gemini in Colab was used as a coding assistant to generate Python boilerplate for data loading, clustering, evaluation metrics, and visualizations from our prompts, with every output verified and refined by us.*




