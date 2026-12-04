# EyeSee - Diabetic Retinopathy Detection System

EyeSee is an AI-powered web application that detects and grades Diabetic Retinopathy (DR) from retinal fundus images. It uses a fine-tuned Xception convolutional neural network to classify a scan into one of five clinically recognized DR severity stages, and serves predictions in real time through a Flask web app with user authentication.

Diabetic retinopathy is a leading cause of preventable blindness among diabetic patients, and manual grading by ophthalmologists is time-consuming and dependent on scarce specialist availability. EyeSee automates that first-pass screening step, aiming to make DR triage faster and more accessible.

## Features

- **Automated Diagnosis** - Instant DR stage prediction from an uploaded fundus image, powered by a fine-tuned Xception CNN.
- **User Authentication** - Registration and login with Flask session management.
- **Live Image Preview** - Client-side preview of the selected scan before it's submitted.
- **Scan History** - A My scans page lists each user's past analyses with the image, predicted stage and date. Access to each image is checked on the server, so users only see their own.
- **Safer Uploads** - Only JPG and PNG files are accepted, and they are saved under generated filenames.
- **Severity Scale** - The predicted stage is marked on a five-step scale, and the home page illustrates all five stages.
- **Responsive UI** - Built with HTML5, a custom CSS3 stylesheet and a little vanilla JavaScript.

## Demo

| Home | Upload | Result (sample data) |
|---|---|---|
| ![Home](Output%20Images/ui_home.png) | ![Upload](Output%20Images/ui_upload.png) | ![Result](Output%20Images/ui_result.png) |

The home page also explains the five severity stages:

![The five diabetic retinopathy stages](Output%20Images/ui_stages.png)

Past results are kept on the My scans page (shown with sample data):

![Scan history page](Output%20Images/ui_history.png)

A walkthrough of the app with its earlier interface is available in `Project Demonstration.mp4`.

## Model

- **Architecture:** Xception (Extreme Inception), pre-trained on ImageNet, used as a frozen feature extractor with a trainable custom classification head for 5-class DR grading.
- **Input:** 299 x 299 x 3 RGB retinal fundus images.
- **Output classes:** `No DR`, `Mild`, `Moderate`, `Severe`, `Proliferative DR`.
- **Dataset:** Retinal fundus images sourced from standard DR-grading challenges (e.g. APTOS 2019 Blindness Detection / EyePACS-style data) - **3,662 training images** and **734 testing images** across the 5 classes.

### Data Pipeline

Images are loaded via Keras' `ImageDataGenerator` (target size 299x299, batch size 64, rescaled to [0, 1]). The training generator applies data augmentation - random rotation (up to 30°), width/height shifts (up to 20%), brightness variation (80-120%), zoom (up to 20%), and horizontal/vertical flips - to improve robustness on the comparatively small training set:

![Data Augmentation Pipeline](Output%20Images/data_augmentation_pipeline.png)

### Model Parameters

The Xception base is kept **frozen** (non-trainable) to retain its ImageNet-learned features; only the custom classification head on top is trained:

![Model Parameter Summary](Output%20Images/model_parameter_summary.png)

| | Parameters | Size |
|---|---|---|
| Total | 21,885,485 | 83.49 MB |
| Trainable (classification head) | 1,024,005 | 3.91 MB |
| Non-trainable (frozen Xception base) | 20,861,480 | 79.58 MB |

### Training Results

10 epochs of fine-tuning were run, tracking training/validation accuracy and loss at each epoch:

![Training and Validation Accuracy](Output%20Images/training_validation_accuracy.png)
![Training and Validation Loss](Output%20Images/training_validation_loss.png)

Training accuracy improved steadily across epochs; validation accuracy fluctuated between roughly 65-74% across epochs, settling at 70.6% by the final epoch - typical volatility when fine-tuning a large pre-trained network on a comparatively small, class-imbalanced medical imaging dataset.

### Final Evaluation

The saved model checkpoint was evaluated on the held-out test set:

![Test Evaluation Metrics](Output%20Images/test_evaluation_metrics.png)

| Metric | Value |
|---|---|
| Test Accuracy | **71.39%** |
| Test Loss | **1.8532** |

A 71.39% accuracy across five DR severity classes is well above the ~20% random-guess baseline, and the close alignment between validation and test performance suggests the model generalizes reasonably rather than overfitting. Further gains would likely come from additional data augmentation, class-balancing across DR stages, and a longer training schedule with learning-rate scheduling.

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, JavaScript (ES6), Jinja templates |
| Backend | Flask (Python) |
| ML / Deep Learning | TensorFlow, Keras (Xception transfer learning) |
| Image Processing | OpenCV, Pillow (PIL) |
| Database | IBM Cloudant (NoSQL) - user accounts and scan records |

## Project Structure

```
ITR_Project/
├── app.py                              # Flask application (routes, model inference, auth, scan history)
├── Project.ipynb                       # Model training & evaluation notebook
├── Cloudant.ipynb                      # Cloudant database connection notebook
├── diabetic_retinopathy_xception.h5    # Trained Xception model weights
├── requirements.txt                    # Python dependencies
├── templates/                          # Flask HTML templates (shared base layout and pages)
├── static/assets/                      # Stylesheet and images
├── uploads/                            # Uploaded scan images (created at runtime, not committed)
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
   ```

3. **Configure environment variables**

   The app connects to an IBM Cloudant database for user accounts and scan records, and uses a Flask secret key to sign session cookies. Set these as environment variables rather than editing them into the code:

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
- Cloud storage for scan images, which are currently saved on the machine running the app.
- Deleting saved scans.
- Downloadable PDF diagnostic reports.
- Multi-factor authentication for stronger healthcare data privacy compliance.

## Acknowledgements

Built as a capstone project for the Artificial Intelligence Credit Course conducted by SmartBridge in collaboration with Google for Developers (India Edu Program).
