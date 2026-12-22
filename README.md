# Menu-Based Automation & Machine Learning Toolbox

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

A Python-based collection of interactive automation utilities, predictive models, and machine learning learning tools. The project brings multiple workflows into a menu-driven interface for experimentation and learning.

## Modules

| Category | Features in the script |
| --- | --- |
| Machine learning | Salary, laptop price, electricity bill and student result prediction |
| NLP | Sentiment analysis, PDF resume text extraction, skills extraction, job matching and word clouds |
| Automation | Google search, WhatsApp and social media integration modules |
| Learning tools | Data imputation, feature encoding, initializers, optimizers, activation and pooling concepts |
| Generative AI | LLM exploration and mini text-generation module |

## How it is organized

```mermaid
flowchart TD
    M[Interactive menu] --> P[Prediction models]
    M --> N[NLP and resume analysis]
    M --> A[Automation utilities]
    M --> L[ML learning and LLM exploration]
```

The main script is [MENU_BASED.py](MENU_BASED.py). Each module is represented as a separate function to organize the workflows.

## Run locally

```bash
git clone https://github.com/shivam-sharma-BKBIET/MENU_BASED-Automation-ML-Project.git
cd MENU_BASED-Automation-ML-Project
python -m venv .venv
# Activate the environment and install the packages imported in MENU_BASED.py.
streamlit run MENU_BASED.py
```

Some modules require external services, datasets or credentials. Configure your own test credentials locally and never commit secrets. For messaging or social integrations, use a sandbox or test account; launching a demonstration should not contact real recipients.

## Related project

[Advanced ML Toolbox](https://github.com/shivam-sharma-BKBIET/Advanced-ML-TOOLBOX) showcases a more modular frontend/backend architecture, deployment configuration and model explainability.

**Shivam Sharma** · [GitHub](https://github.com/shivam-sharma-BKBIET) · [LinkedIn](https://www.linkedin.com/in/shivam-sharma-91123127b/)
