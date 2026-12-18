# Academic Research

Welcome to my central academic code repository. It hosts the official code, data and supplementary pipelines for my published journal papers.

Each project is self-contained in its own folder, and every figure, table and statistic in a paper regenerates from the bundled data with the commands given in that folder's `README.md`.

---

## 📚 Publications & Pipelines

### 1. [A Multilevel Meta-Analysis of Visual Reasoning in Multimodal Large Language Models](./2026_mllm_meta_analysis)
* **Authors:** Piyush Sharma, Varsha Sahni, Rijwan Khan, Himanshu Gupta
* **Status:** Published, *Scientific Reports* **16**, 43191 (2026). Open access (CC BY 4.0).
* **DOI:** [10.1038/s41598-026-72982-1](https://doi.org/10.1038/s41598-026-72982-1)
* **Code Folder:** [`/2026_mllm_meta_analysis`](./2026_mllm_meta_analysis)
* **Description:** A multilevel meta-analysis of **21 Multimodal Large Language Models (MLLMs)** across **7 visual-reasoning benchmarks** (102 observations). It normalizes scores into standardized effect sizes, fits a multilevel mixed-effects model with benchmark scores nested within models (DerSimonian–Laird random-effects pooling as a secondary check), tests moderators (training strategy, vision-encoder family, model scale) with subgroup analyses and meta-regression, assesses publication bias (Egger's test, trim-and-fill), computes inter-benchmark correlations, maps the accuracy–efficiency Pareto frontier, and runs a robustness suite (Hedges' g comparison, leave-one-out, excluding proprietary models, influence diagnostics, Galbraith plot).
* **Tech Stack:** Python, NumPy, Pandas, SciPy, Statsmodels, scikit-learn, Matplotlib, Seaborn

### More papers
Code for papers that are under review or in preparation is kept private and is added here, with its own folder or repository link, once each paper is accepted.

---

## 🚀 How to Use This Repository

Each publication is self-contained within its own folder to prevent dependency conflicts. To run the code for a specific paper:

1. Clone this repository:
   ```bash
   git clone https://github.com/Piyush-Sh-bit/research-publications.git
   cd research-publications
   ```

2. Go to the publication's folder:
   ```bash
   cd 2026_mllm_meta_analysis
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Reproduce the analysis (the folder's own `README.md` lists what each step produces):
   ```bash
   python code/run_analysis.py
   ```

---

## 📖 Citation

If you use this code, please cite the paper:

```bibtex
@article{sharma2026multilevel,
  title   = {A multilevel meta-analysis of visual reasoning in multimodal large language models},
  author  = {Sharma, Piyush and Sahni, Varsha and Khan, Rijwan and Gupta, Himanshu},
  journal = {Scientific Reports},
  volume  = {16},
  pages   = {43191},
  year    = {2026},
  doi     = {10.1038/s41598-026-72982-1}
}
```

---

## 👨‍💻 About Me
Author: Piyush Sharma

Feel free to open an Issue with any questions about the methodology or the code of any of the papers.

---
*© 2026 Piyush Sharma. For code licensing, please refer to the `LICENSE` file in each project folder.*
