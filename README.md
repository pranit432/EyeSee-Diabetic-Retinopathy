# EyeSee - Diabetic Retinopathy Detection System

EyeSee is an AI-powered web application that detects and grades Diabetic Retinopathy (DR) from retinal fundus images. It uses a fine-tuned Xception convolutional neural network to classify a scan into one of five clinically recognized DR severity stages, and serves predictions in real time through a Flask web app with user authentication.

Diabetic retinopathy is a leading cause of preventable blindness among diabetic patients, and manual grading by ophthalmologists is time-consuming and dependent on scarce specialist availability. EyeSee automates that first-pass screening step, aiming to make DR triage faster and more accessible.

## Features

- **Automated Diagnosis** - Instant DR stage prediction from an uploaded fundus image, powered by a fine-tuned Xception CNN.
- **User Authentication** - Registration and login with Flask session management.
- **Live Image Preview** - Client-side preview (FileReader API) of the selected scan before it's submitted.
- **Responsive UI** - Built with HTML5, CSS3, JavaScript and Bootstrap 5.

## Demo

| Home | Upload & Preview | Prediction Result |
|---|---|---|
| ![Home](Output%20Images/out3.png) | ![Upload](Output%20Images/out5.png) | ![Result](Output%20Images/out6.png) |

A full walkthrough is available in `Project Demonstration.mp4`.

## Model

- **Architecture:** Xception (Extreme Inception), pre-trained on ImageNet, fine-tuned with a custom classification head for 5-class DR grading.
- **Input:** 299 x 299 x 3 RGB retinal fundus images.
- **Output classes:** `No DR`, `Mild`, `Moderate`, `Severe`, `Proliferative DR`.
- **Dataset:** Retinal fundus images sourced from standard DR-grading challenges (e.g. APTOS 2019 Blindness Detection / EyePACS-style data), split into training and test sets.

### Training Results

10 epochs of fine-tuning were run, tracking training/validation accuracy and loss at each epoch:

![Training and Validation Accuracy](Output%20Images/training_validation_accuracy.png)
![Training and Validation Loss](Output%20Images/training_validation_loss.png)

Training accuracy improved from 61.2% (epoch 1) to 73.7% (epoch 10); validation accuracy fluctuated between roughly 65-74% across epochs, settling at 70.6% by the final epoch - typical volatility when fine-tuning a large pre-trained network on a comparatively small, class-imbalanced medical imaging dataset.

### Final Evaluation

The saved model checkpoint was evaluated on the held-out test set:

![Test Evaluation Metrics](Output%20Images/test_evaluation_metrics.png)

| Metric | Value |
|---|---|
| Test Accuracy | **71.39%** |
| Test Loss | **1.8532** |

A 71.39% accuracy across five DR severity classes is well above the ~20% random-guess baseline, and the small gap between training (73.7%) and test (71.39%) accuracy suggests the model generalizes reasonably rather than overfitting. Further gains would likely come from additional data augmentation, class-balancing across DR stages, and a longer training schedule with learning-rate scheduling.

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, JavaScript (ES6), Bootstrap 5 |
| Backend | Flask (Python) |
| ML / Deep Learning | TensorFlow, Keras (Xception transfer learning) |
| Image Processing | OpenCV, Pillow (PIL) |
| Database | IBM Cloudant (NoSQL) - user accounts |

## Project Structure

```
ITR_Project/
├── app.py                              # Flask application (routes, model inference, auth)
├── Project.ipynb                       # Model training & evaluation notebook
├── Cloudant.ipynb                      # Cloudant database connection notebook
├── diabetic_retinopathy_xception.h5    # Trained Xception model weights
├── requirements.txt                    # Python dependencies
├── templates/                          # Flask HTML templates (index, login, register, prediction, logout)
├── static/assets/                      # CSS, JS and vendor assets (Bootstrap, AOS, etc.)
├── Output Images/                      # UI and training/evaluation screenshots
├── Project_Documentation.docx          # Technical documentation
└── Project Demonstration.mp4           # Recorded project walkthrough
```

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/pranit432/EyeSee-Diabetic-Retinopathy.git
   cd EyeSee-Diabetic-Retinopathy
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   pip install cloudant
   ```

3. **Configure environment variables**

   The app connects to an IBM Cloudant database for user accounts, and uses a Flask secret key to sign session cookies. Set these as environment variables rather than editing them into the code:

   ```bash
   export CLOUDANT_API_KEY="your-cloudant-api-key"
   export CLOUDANT_ACCOUNT_NAME="your-cloudant-account-name"
   export FLASK_SECRET_KEY="a-long-random-string"
   ```

   (On Windows PowerShell, use `$env:CLOUDANT_API_KEY = "..."` etc.)

4. **Run the app**
   ```bash
   python app.py
   ```
   Then open [http://127.0.0.1:5000/](http://127.0.0.1:5000/) in your browser.

## Future Enhancements

- Grad-CAM heatmap visualization to highlight the retinal regions driving each prediction.
- Cloud storage integration for longitudinal patient record-keeping.
- Downloadable PDF diagnostic reports.
- Multi-factor authentication for stronger healthcare data privacy compliance.

## Acknowledgements

Built as a capstone project for the Artificial Intelligence Credit Course conducted by SmartBridge in collaboration with Google for Developers (India Edu Program).
