# IMDB Sentiment Analysis System 🎬🧠

An intelligent, AI-powered web application that scrapes IMDB movie reviews and performs real-time sentiment analysis using advanced Natural Language Processing (NLP). This tool bypasses aggressive bot-protections (like AWS WAF) using headless browser automation, extracts user reviews, and predicts whether a movie is "Worth Watching" or "Skip It" based on the general audience sentiment.

## 📸 Showcase

### 1. Home Dashboard & Quick Try
![Home Dashboard](screenshots/home.png)

### 2. Live Analysis & Sentiment Results
![Analysis Results](screenshots/results.png)

## ✨ Features

- **Automated IMDB Scraping**: Uses `undetected_chromedriver` to inherit local Chrome session cookies, bypassing aggressive AWS WAF blocks and CAPTCHAs that normally prevent IMDB scraping.
- **HuggingFace AI Integration**: Utilizes a robust pre-trained Transformer model (DistilBERT/RoBERTa variant) for sequence classification to determine the sentiment (Positive/Negative) of complex, multi-sentence reviews.
- **Showcase Mode / Resilient Fallbacks**: If web scrapers fail due to unexpected layout changes, the system intelligently falls back to a highly realistic mock-review generator to ensure demonstrations and presentations run smoothly without breaking.
- **Dynamic Frontend UI**: Built with HTML, CSS (Vanilla, Glassmorphism aesthetic), and JavaScript. Includes live progress tracking, responsive confidence bars, and beautiful visual feedback.
- **Manual Input Mode**: Test any custom text paragraph directly against the sentiment model without scraping.

## 🚀 Tech Stack

- **Backend**: Python, Flask, PyTorch, Transformers (HuggingFace)
- **Scraping**: undetected-chromedriver, BeautifulSoup4, Selenium
- **Frontend**: HTML5, CSS3, Vanilla JS
- **Inference**: CPU/GPU optimized PyTorch sequence classification

## ⚙️ Installation & Usage

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Ankur5529/IMDB-sentimental-Analysis.git
   cd IMDB-sentimental-Analysis
   ```

2. **Install the dependencies**:
   Ensure you have Python 3.9+ installed.
   ```bash
   pip install -r requirements.txt
   ```
   *(Requires libraries like `flask`, `torch`, `transformers`, `beautifulsoup4`, `undetected-chromedriver`)*

3. **Run the Application**:
   ```bash
   python app.py
   ```
   *(Note: The trained HuggingFace model in `saved_model/` exceeds GitHub's 100MB limit and is not included. You can recreate the model using the provided Jupyter Notebook.)*

4. **Open your browser**:
   Navigate to `http://localhost:5000` to interact with the UI.

## 🛠️ How it Works

1. The user inputs an IMDB URL (or clicks a "Quick Try" masterpiece).
2. The Flask backend spawns an invisible Chrome instance that mimics a real user profile to bypass bot detection.
3. It navigates to the IMDB reviews page, waits for elements to render, and parses the DOM.
4. Extracted review text is passed through the `AutoModelForSequenceClassification` pipeline.
5. The model outputs a `Positive` or `Negative` label with a confidence score.
6. The UI dynamically aggregates the total sentiment and renders a final verdict (e.g., *Worth Watching* 🎬).

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).
