# Research Paper Assistant 📚

**Point it at a research topic. It crawls arXiv citations, builds a graph and vector knowledge base, and a crew of LLM agents writes a cited review paper.**

[![Live animated walkthrough](https://img.shields.io/badge/▶_Live_walkthrough-see_how_it_works-6c8cff?style=for-the-badge)](https://saiteja12-g.github.io/deep_research_final/walkthrough.html)
[![Demo video](https://img.shields.io/badge/YouTube-demo_video-ff0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/CLq7E8Y3Pk4)

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![CrewAI](https://img.shields.io/badge/CrewAI-agents-ff5a50)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1c3c3c)
![Neo4j](https://img.shields.io/badge/Neo4j-graph-4581C3?logo=neo4j&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vectors-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)

---

## Why I built it

Writing a literature review means finding the right papers, following their citations, reading them, and then pulling the themes together. This project automates that whole loop: discovery, reading, organizing, and a first draft of the review, with citations back to the source papers.

## How it works

1. **Search arXiv** for papers that match your query.
2. **Walk the citation network** breadth-first, keeping only papers above a similarity threshold to the topic.
3. **Parse each PDF** with PyMuPDF and unstructured to pull out text, tables, figures and references. An LLM turns the chunks into structured metadata.
4. **Build a knowledge base.** Text and figure embeddings go into ChromaDB. Papers, authors and citation links go into Neo4j.
5. **Hybrid retrieval.** Semantic search plus graph queries surface themes, methods, strengths and limitations across the papers.
6. **Agents write the review.** A CrewAI crew (Research Specialist, Scientific Writer, Publication Editor) outlines, writes and checks a cited review paper.

▶ **[Watch these steps animated](https://saiteja12-g.github.io/deep_research_final/walkthrough.html)**

### Model architecture
![Model Architecture](files/image-1.png)

### Agent workflow
![Agent Workflow](files/image.png)

## Highlights

- **Citation-aware discovery:** BFS over the arXiv citation graph instead of a single keyword search.
- **Two kinds of memory:** a Neo4j graph for who-cites-whom and a ChromaDB vector store for meaning.
- **Figures, not just text:** images are extracted from papers and embedded alongside the text.
- **Multi-agent writing:** separate agents research, write and edit, so the draft is checked before it is saved.
- **Two ways to run it:** a command-line workflow manager and a Streamlit UI.

## Tech stack

Python · CrewAI · LangChain · OpenAI GPT-4 · ChromaDB · Neo4j · sentence-transformers · PyMuPDF · Streamlit · Docker (for Neo4j)

## Quick start

### Prerequisites

- Python 3.9+
- Docker (to run Neo4j)
- An OpenAI API key

### Install

```bash
git clone https://github.com/saiteja12-g/deep_research_final.git
cd deep_research_final
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-api-key-here
```

### Run the full pipeline

```bash
python workflow.py --query "Single image to 3D" --full-workflow
```

Or run one stage at a time:

```bash
python workflow.py --query "Single image to 3D" --extract-only --max-depth 2 --max-papers 5   # find and download papers
python workflow.py --load-only                                                               # load them into the databases
python workflow.py --query "Single image to 3D" --generate-review                            # write the review
python workflow.py --generate-review --continue                                              # resume a review in progress
```

### Run the Streamlit UI

```bash
streamlit run frontend.py
```

Then open `http://localhost:8501`. From the UI you can configure settings, start Neo4j, and run extraction, loading or review generation.

### Run components individually

```bash
# 1. Start Neo4j
docker run -p 7474:7474 -p 7687:7687 --env NEO4J_AUTH=neo4j/research123 neo4j:latest

# 2. Extract papers from arXiv
python papers_extractor_bfs.py

# 3. Process and load papers into the knowledge base
python knowledge_base.py

# 4. Generate a review paper
python main.py --query "Your research topic"
```

## Project structure

| File | What it does |
|---|---|
| `workflow.py` | Workflow manager for the full pipeline or single stages |
| `frontend.py` | Streamlit app |
| `papers_extractor_bfs.py` | arXiv search and BFS citation traversal |
| `processing_pipeline.py` | Text and image processing |
| `knowledge_base.py` | Neo4j and ChromaDB storage |
| `citation_mapper.py` | Maps citations between papers |
| `review_writer.py` | CrewAI agents that write the review |
| `main.py` | Command-line review generation |

| Folder | Contents |
|---|---|
| `papers/` | Downloaded PDFs |
| `papers_summary/` | Extracted metadata (JSON) |
| `output/` | Generated review papers and figures |
| `chroma_db/` | Vector store |
| `neo4j/` | Graph database files |

## Troubleshooting

- **Docker:** make sure Docker is running and you can create containers.
- **OpenAI rate limits:** add waits or retries between calls.
- **Memory:** lower the batch sizes in extraction and processing.
- **Neo4j connection:** start the Neo4j container before any knowledge base step.

## Acknowledgements

[arXiv API](https://arxiv.org/help/api/index) · [OpenAI](https://openai.com/) · [Neo4j](https://neo4j.com/) · [ChromaDB](https://www.trychroma.com/) · [Streamlit](https://streamlit.io/)

---

Built by [Sai Teja Gilukara](https://github.com/saiteja12-g)
