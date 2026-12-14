# 🎫 SupportAI : AI-Powered Customer Support Intelligence System

An AI-powered customer support system that combines **Machine Learning, Retrieval-Augmented Generation (RAG), and Generative AI** to automate customer support ticket analysis and response generation.

The application classifies customer queries into predefined categories, retrieves relevant information from a knowledge base, and generates contextual responses using Google's Gemini API.

## Live Demo: https://ai-customer-support-intelligence.streamlit.app/

## 🚀 Project Overview

Customer support teams often handle large volumes of repetitive queries. Manually categorizing tickets and finding relevant solutions can be time-consuming.

This project demonstrates an intelligent workflow that automates three major tasks:

1. **Ticket Classification:** Predicts the category of an incoming customer support ticket using a Machine Learning model.
2. **FAQ Retrieval:** Searches a knowledge base to identify information relevant to the customer's query.
3. **Response Generation:** Uses Gemini to generate a clear and context-aware response based on the retrieved information.

## ✨ Key Features

- Automated customer support ticket classification.
- Five ticket categories:
  - Billing Inquiry
  - Cancellation Request
  - Product Inquiry
  - Refund Request
  - Technical Issue
- TF-IDF-based text feature extraction.
- Logistic Regression classification model.
- Semantic FAQ retrieval using Sentence Transformers.
- FAISS vector similarity search.
- Context-aware response generation using Google Gemini.
- Interactive Streamlit web interface.
- Dataset statistics and ticket category distribution visualization.
- Error handling and timeout protection for AI response generation.

## 🏗️ System Architecture

The application follows a three-stage processing pipeline:

```text
        Customer Support Ticket
                   |
                   v
          Ticket Preprocessing
                   |
          +--------+--------+
          |                 |
          v                 v
    ML Classification   FAQ Retrieval
          |                 |
          v                 v
    Predicted Category  Sentence Embeddings
                            |
                            v
                      FAISS Similarity
                          Search
                            |
                            v
                    Relevant FAQ Context
                            |
          +-----------------+
          |
          v
     Gemini API
          |
          v
   Generated Response
          |
          v
     Streamlit UI
```

## 🧠 Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Text Vectorization | TF-IDF |
| Classification Algorithm | Logistic Regression |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database / Search | FAISS |
| Generative AI | Google Gemini API |
| Web Application | Streamlit |
| Model Persistence | Joblib |
| Environment Management | Python dotenv |

## 📊 Dataset

The project uses a customer support ticket dataset containing approximately 8,300 original records.

Relevant columns include:
- Ticket Subject
- Ticket Description
- Ticket Type

### Data Preprocessing

The preprocessing pipeline includes:

- Selecting relevant text and category columns.
- Removing records with missing values in required fields.
- Combining ticket subjects and descriptions into a single text feature.
- Removing duplicate records.
- Preparing the cleaned dataset for model training.

After preprocessing and deduplication, the dataset contains **3,258 records across five ticket categories**.

## 🤖 Machine Learning Model

A Logistic Regression classifier is trained using TF-IDF features.

### Workflow

1. Convert ticket text into numerical features using `TfidfVectorizer`.
2. Extract unigram and bigram features.
3. Train a Logistic Regression classifier.
4. Use class weighting to address category imbalance.
5. Evaluate the model using a group-based train-test split.

### Model Configuration

- Algorithm: Logistic Regression
- Feature Extraction: TF-IDF
- Maximum Features: 5,000
- N-gram Range: (1, 2)
- Maximum Iterations: 1,000
- Class Weight: Balanced

### Model Evaluation

A group-based validation approach was used to reduce data leakage from repeated ticket subjects.

**Validation Accuracy: 74.06%**

The validation results indicate that the model can identify ticket categories with reasonable performance, although accuracy varies across categories.

The dataset contains repetitive and template-based examples, so performance on unseen real-world customer queries may differ.

## 📚 Retrieval-Augmented Generation (RAG)

The application uses a semantic search pipeline to retrieve relevant FAQs before generating a response.

### Retrieval Pipeline

1. Store FAQ questions and answers in a JSON knowledge base.
2. Convert FAQ text into embeddings using `all-MiniLM-L6-v2`.
3. Normalize the embeddings.
4. Store the vectors in a FAISS index.
5. Convert incoming customer queries into embeddings.
6. Retrieve the top three most similar FAQs using vector similarity search.

The system uses normalized embeddings with FAISS inner-product search, which corresponds to cosine similarity.

A similarity threshold is also used to avoid generating responses when sufficiently relevant FAQ information cannot be found.

## 💬 Generative AI Response Generation

Google Gemini is integrated to generate customer-support responses.

The retrieved FAQ information is supplied as context to the language model.

The prompt instructs the model to:

- Use only the provided FAQ information.
- Avoid inventing company policies or order statuses.
- Provide clear and polite responses.
- Direct customers to the relevant support team when the available information is insufficient.

This approach helps keep generated responses grounded in the knowledge base.

## 🖥️ Application Interface

The Streamlit application allows users to:

1. Enter a ticket subject.
2. Describe the customer's issue.
3. Analyze the ticket.
4. View the predicted category and model confidence estimate.
5. Inspect the retrieved FAQs and similarity scores.
6. View the AI-generated customer response.
7. Explore dataset statistics and category distribution.

## 📁 Project Structure

```text
AI_Customer_Support_Intelligence/
│
├── app.py
├── .env
├── .gitignore
│
├── data/
│   ├── tickets.csv
│   └── cleaned_tickets.csv
│
├── knowledge_base/
│   └── faqs.json
│
├── models/
│   ├── ticket_classifier.pkl
│   ├── ticket_classifier_final.pkl
│   ├── faq_index.faiss
│   └── faq_metadata.json
│
├── notebooks/
│   ├── 01_data_exploration.py
│   ├── 02_data_preprocessing.py
│   ├── 03_model_training.py
│   ├── 04_model_validation.py
│   ├── 05_build_rag.py
│   ├── 06_generate_response.py
│   └── 07_save_final_model.py
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Customer-Support-Intelligence.git

cd AI-Customer-Support-Intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn streamlit joblib google-genai sentence-transformers faiss-cpu python-dotenv
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Replace the placeholder with your own Google Gemini API key.

**Important:** Never upload your `.env` file or expose your API key publicly.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## ⚠️ Limitations

- The dataset contains repetitive and template-based examples, which may affect generalization to unseen queries.
- Model confidence represents the classifier's predicted probability, not a guarantee of correctness.
- FAQ content is illustrative and does not represent verified policies of a real company.
- Generated responses depend on the relevance and completeness of retrieved FAQ information.
- The project is a prototype and has not been tested in a production customer-support environment.

## 🔮 Future Improvements

- Expand the training dataset with more diverse and real-world support tickets.
- Experiment with advanced classification models and transformer-based architectures.
- Improve retrieval using hybrid search and reranking.
- Add ticket priority prediction and sentiment analysis.
- Integrate conversation history for multi-turn support.
- Add human-in-the-loop review and feedback mechanisms.
- Deploy the application on a cloud platform.

## 👨‍💻 Author

**Rishit Raj**  
B.Tech – Engineering Physics  
Indian Institute of Technology (ISM), Dhanbad

---

*This project was developed to explore the practical integration of Machine Learning, semantic search, Retrieval-Augmented Generation, and Generative AI in an automated customer support workflow.*
