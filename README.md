# 🤖 AI-Integrated System – Anomaly Detection

A web-based AI application that embeds a Machine Learning model to detect system anomalies in real time. Built with Python (Flask) on the backend and a clean HTML/JS frontend.

## 🚀 Features
- Real-time anomaly detection using Random Forest Classifier
- REST API endpoints for single and batch predictions
- Data preprocessing pipeline (StandardScaler)
- Clean web UI with instant results
- JSON API support for integration with other services

## 🛠️ Tech Stack
| Layer | Technology |
|-------|-----------|
| Backend | Python, Flask |
| ML Model | Scikit-learn (Random Forest) |
| Data Processing | NumPy, Pandas |
| Frontend | HTML5, CSS3, JavaScript |
| API | RESTful JSON API |

## 📁 Project Structure
```
ai-integrated-system/
├── app.py               # Flask app + ML model
├── templates/
│   └── index.html       # Web UI
├── requirements.txt
└── README.md
```

## ⚙️ Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/lakshmigeetha-cmd/ai-integrated-system.git
cd ai-integrated-system

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python app.py
```

Then open **http://localhost:5000** in your browser.

## 🔌 API Endpoints

### Single Prediction
```
POST /predict
Content-Type: application/json

{ "cpu": 85, "memory": 90, "network": 750, "error_rate": 0.3 }
```
**Response:**
```json
{ "prediction": "Anomaly Detected", "confidence": 0.94, "status": "alert" }
```

### Batch Prediction
```
POST /batch
{ "data": [[40, 50, 200, 0.02], [85, 90, 750, 0.3]] }
```

## 👩‍💻 Author
**GeethaLakshmi** — [LinkedIn](https://www.linkedin.com/in/geetha-lakshmi-130456330) · [GitHub](https://github.com/lakshmigeetha-cmd)
