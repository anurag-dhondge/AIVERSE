# 🚀 AIVERSE — AI-Powered Image Intelligence Platform

*🚧 Under Development*

**One Platform • Infinite AI Possibilities**

A unified full-stack Computer Vision, Generative AI, and Intelligent Surveillance platform integrating 10 specialized systems into a single interactive dashboard.

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Next.js 16](https://img.shields.io/badge/Next.js-16%20(React%2019)-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-Enabled-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Tailwind CSS v4](https://img.shields.io/badge/Tailwind%20CSS-v4-06B6D4?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Flask](https://img.shields.io/badge/Flask-Backend%20API-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Computer%20Vision-00FFFF?logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![Diffusers](https://img.shields.io/badge/GenAI-Stable%20Diffusion%20%2B%20ControlNet-FF6F00?logo=huggingface&logoColor=white)](https://huggingface.co/docs/diffusers/)

---

## 📌 Overview

**AIVERSE (One Platform, Infinite Possibilities)** is an AI-powered image intelligence platform that combines classical image processing, deep learning, computer vision, generative AI, and intelligent surveillance.

The platform provides an integrated environment for:

- Restoring blurred and degraded images.
- Enhancing image quality, contrast and sharpness.
- Detecting and recognizing objects.
- Generating image quality evaluation reports.
- Creating images from text prompts and sketches.
- Counting objects through webcam and uploaded videos.
- Identifying suspicious objects and generating alerts.
- Monitoring security, traffic and retail environments.
- Comparing original and processed images through visual differences.
- Managing generated and processed outputs.

The application follows a full-stack architecture with a **Next.js frontend and Flask-based Python backend**.

---

## 📑 Table of Contents

1. [Core Capabilities – 10 Systems](#-core-capabilities--10-systems)
2. [Architecture & Pipelines](#-architecture--pipelines)
3. [Technology Stack](#-technology-stack)
4. [Project Structure](#-project-structure)
5. [Prerequisites](#-prerequisites)
6. [Installation](#-installation)
7. [Running the Application](#-running-the-application)
8. [API Endpoints](#-api-endpoints)
9. [Environment Variables](#-environment-variables)
10. [Troubleshooting](#-troubleshooting)
11. [Team & Credits](#-team--credits)

---

# ✨ Core Capabilities & 10 Systems

## 1. Image Restoration System

Restores degraded, blurred and noisy images using traditional image processing and deep learning techniques.

**Pipeline:**

`Blurred Image` → `Image Loading` → `Noise Reduction` → `Blur Estimation` → `Richardson–Lucy Restoration` → `Sharpening` → `CLAHE Enhancement` → `Restored Output`

**Modules:**
- Image Loading Module – Loads blurred images.
- Denoising Module – Removes unwanted noise.
- Blur Detection Module – Estimates blur levels.
- Restoration Module – Restores image details.
- Enhancement Module – Improves sharpness and contrast.
- Output Module – Saves restored images.

**Algorithms & Models:**
- Richardson–Lucy Deconvolution
- DeblurGAN-v2
- Non-Local Means (NLM) Denoising
- CLAHE

**Datasets:**
- Custom Blurred Image Dataset
- Synthetic Noisy Image Samples
- COCO Dataset

## 2. Image Enhancement System

Improves image visibility, contrast, brightness and sharpness.

**Pipeline:**

`Input Image` → `LAB Color Conversion` → `CLAHE Enhancement` → `Sharpening` → `Enhanced Output`

**Modules:**
- Color Conversion Module – Converts RGB images into LAB color space.
- CLAHE Module – Enhances local contrast.
- Sharpening Module – Improves image clarity.
- Output Module – Saves enhanced images.

**Algorithms:**
- CLAHE
- Unsharp Masking

**Datasets:**
- Low-Light Image Dataset
- Noisy Image Samples
- OpenCV Sample Images

## 3. Object Detection System

Detects and classifies multiple objects in images and videos using deep learning.

**Pipeline:**

`Input Image/Video` → `YOLO Detection` → `Bounding Box Prediction` → `Object Classification` → `Annotated Output`

**Modules:**
- Input Module – Loads images and videos.
- YOLO Detection Module – Detects objects.
- Parsing Module – Extracts detection information.
- Annotation Module – Draws bounding boxes and labels.
- Saving Module – Saves annotated outputs.

**Algorithms:**
- YOLOv8
- CNN Feature Extraction

**Dataset:**
- COCO Dataset

## 4. Image Recognition System

Recognizes image categories using CNN-based classification.

**Pipeline:**

`Input Image` → `CNN Feature Extraction` → `Softmax Classification` → `Top-5 Predictions` → `Recognized Output`

**Modules:**
- Input Module – Loads images.
- CNN Module – Extracts image features.
- Classification Module – Predicts image categories.
- Annotation Module – Displays predictions.
- Saving Module – Saves recognition results.

**Algorithms:**
- Convolutional Neural Networks (CNN)
- Softmax Classification

**Dataset:**
- ImageNet Dataset

## 5. Smart Report Generation System

Evaluates image quality by comparing original and processed images.

**Pipeline:**

`Original Image + Processed Image` → `PSNR Calculation` → `SSIM Calculation` → `Summary Generation` → `JSON Report Export`

**Modules:**
- Metric Module – Calculates image quality metrics.
- Summary Module – Generates evaluation summaries.
- Report Module – Creates structured reports.
- Export Module – Exports JSON reports.

**Algorithms & Metrics:**
- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index (SSIM)

**Datasets:**
- Original and Processed Image Pairs
- Evaluation Image Dataset

## 6. Sketch-to-Image Generation System

Transforms user-provided sketches into AI-generated images using guided diffusion models.

**Pipeline:**

`Sketch Input` → `Sketch Enhancement` → `ControlNet Guidance` → `Stable Diffusion` → `Generated AI Image`

**Modules:**
- Sketch Module – Loads sketches.
- Preprocessing Module – Enhances sketch inputs.
- ControlNet Module – Guides image generation.
- Diffusion Module – Generates images.
- Saving Module – Saves generated images.

**Models & Algorithms:**
- Stable Diffusion
- ControlNet

**Datasets:**
- Sketchy Dataset
- QuickDraw Dataset
- Custom Sketch Dataset

## 7. Text-to-Image Generation System

Generates images from natural-language prompts using generative AI.

**Additional Capabilities:**
- Image-to-Image Transformation
- Frame-by-Frame Video Restoration
- Output Vault Management
- Original and Generated Image Comparison
- Difference Overlay Visualization

**Pipeline:**

`Text Prompt` → `CLIP Encoding` → `Latent Noise` → `Stable Diffusion` → `Generated AI Image`

**Modules:**
- Prompt Module – Accepts text prompts.
- CLIP Encoder Module – Encodes text prompts.
- Diffusion Module – Generates images.
- Saving Module – Stores generated images.

**Models & Algorithms:**
- Stable Diffusion
- CLIP Text Embeddings
- Hugging Face Diffusers

**Datasets:**
- LAION-5B Dataset
- COCO Captions Dataset

## 8. Object Counting System

Provides real-time and video-based object counting using computer vision.

### A. Webcam Object Counting

**Pipeline:**

`Live Webcam Feed` → `Frame Capture` → `YOLO Detection` → `Object Counting` → `Bounding Box Annotation` → `Live Count Display`

**Modules:**
- Webcam Module – Captures live webcam frames.
- Detection Module – Detects objects.
- Counting Module – Calculates object counts.
- Annotation Module – Displays bounding boxes.
- Display Module – Shows live counts.

**Algorithms:**
- YOLO
- CNN Feature Extraction
- Dictionary-Based Counting

**Datasets:**
- COCO Dataset
- Open Images Dataset

### B. Uploaded Video Counting

**Pipeline:**

`Upload Video` → `Frame Extraction` → `YOLO Detection` → `Object Counting` → `Frame Annotation` → `Processed Video Output`

**Modules:**
- Video Loader Module – Loads uploaded videos.
- Frame Extraction Module – Extracts video frames.
- Detection Module – Detects objects.
- Counting Module – Calculates object counts.
- Video Writer Module – Generates processed videos.

**Algorithms:**
- YOLO
- CNN Feature Extraction
- Dictionary-Based Counting

**Datasets:**
- MOT Dataset
- COCO Dataset
- Traffic Surveillance Videos

## 9. Suspicious Activity Alerts

Analyzes visual inputs to identify potentially suspicious objects or activities and generate alerts.

### A. Webcam Safety Mode

**Pipeline:**

`Live Webcam Feed` → `YOLO Detection` → `Threat Analysis` → `Weapon Detection` → `Alert Generation` → `Live Alert Display`

**Modules:**
- Webcam Module – Captures live webcam footage.
- Detection Module – Detects relevant objects.
- Threat Module – Analyzes potential threats.
- Alert Module – Generates warnings.
- Display Module – Displays alerts.

**Algorithms:**
- YOLO
- Distance Analysis
- Intersection over Union (IoU)

**Datasets:**
- Weapon Detection Dataset
- COCO Dataset
- CCTV Surveillance Dataset

### B. Image Alert Scan

**Pipeline:**

`Input Image` → `YOLO Detection` → `Threat Analysis` → `Alert Generation` → `Annotated Alert Output`

**Modules:**
- Image Loader Module – Loads input images.
- Detection Module – Detects relevant objects.
- Threat Module – Analyzes suspicious objects.
- Alert Module – Generates alerts.
- Saving Module – Saves annotated images.

**Algorithms:**
- YOLO
- Distance Analysis
- IoU

**Datasets:**
- Suspicious Activity Image Dataset
- Weapon Detection Dataset

### C. Uploaded Video Alert Scan

**Pipeline:**

`Upload Video` → `Frame Processing` → `YOLO Detection` → `Action Recognition` → `Threat Analysis` → `Alert Timeline Generation` → `Processed Alert Video`

**Modules:**
- Video Loader Module – Loads videos.
- Detection Module – Detects objects and people.
- Action Recognition Module – Analyzes abnormal actions.
- Timeline Module – Stores alert history.
- Video Writer Module – Saves processed videos.

**Algorithms:**
- YOLO
- CNN
- Temporal Analysis
- IoU

**Datasets:**
- UCF Crime Dataset
- CCTV Surveillance Video Dataset
- Violence Detection Dataset

## 10. Domain-Specific Surveillance System

Provides intelligent monitoring solutions for security, traffic management and retail environments.

### A. Smart Surveillance Image Monitoring

**Pipeline:**

`CCTV Image` → `YOLO Detection` → `Face Detection` → `Person Monitoring` → `Suspicious Activity Analysis` → `Alert Generation` → `Annotated Output`

**Modules:**
- Image Loader Module – Loads CCTV images.
- YOLO Detection Module – Detects people and objects.
- Face Detection Module – Detects human faces.
- Alert Analysis Module – Analyzes suspicious activities.
- Annotation Module – Displays detection results.
- Report Module – Generates surveillance reports.

**Algorithms:**
- YOLO
- Haar Cascade / Face Detection
- Distance Analysis
- Bounding Box Analysis

**Datasets:**
- CCTV Surveillance Dataset
- COCO Dataset
- Custom Security Footage Dataset

### B. Traffic Surveillance Monitoring

**Pipeline:**

`Traffic Image/Video` → `Vehicle Detection` → `Vehicle Counting` → `Congestion Analysis` → `Traffic Density Estimation` → `Annotated Traffic Output`

**Modules:**
- Vehicle Detection Module – Detects vehicles.
- Counting Module – Counts traffic objects.
- Congestion Module – Analyzes traffic density.
- Annotation Module – Displays vehicle labels.
- Report Module – Generates traffic reports.

**Algorithms:**
- YOLO
- CNN
- Congestion Estimation
- Bounding Box Area Analysis

**Datasets:**
- Traffic Surveillance Dataset
- COCO Dataset
- Highway CCTV Videos

### C. Retail Surveillance Monitoring

**Pipeline:**

`Retail Store Video` → `Customer Detection` → `Product Detection` → `Shelf Monitoring` → `Heatmap Generation` → `Shoplifting Alert Detection` → `Retail Analytics Output`

**Modules:**
- Customer Detection Module – Detects customers.
- Product Detection Module – Detects store products.
- Shelf Monitoring Module – Monitors product shelves.
- Heatmap Module – Visualizes customer movement.
- Alert Module – Identifies potentially suspicious activity.
- Analytics Module – Generates retail insights.

**Algorithms:**
- YOLO
- Heatmap Analysis
- Distance Analysis
- Shelf Density Analysis

**Datasets:**
- Retail Store Dataset
- Shopping Mall Surveillance Dataset
- COCO Dataset

---

# 🏗️ Architecture & Pipelines

AIVERSE follows a modular full-stack architecture that separates frontend interaction, backend processing and AI model execution.

### 1. Frontend Architecture

- Built with Next.js 16 and React 19.
- TypeScript for type-safe development.
- Tailwind CSS v4 for responsive styling.
- Framer Motion for UI animations.
- Interactive dashboard for accessing all 10 systems.

### 2. Backend Architecture

- Python 3.10 runtime.
- Flask REST API.
- Flask-CORS for cross-origin communication.
- Modular processing and model integration.
- File upload and output management.

### 3. Vision & Restoration Pipeline

`Input Media` → `Preprocessing` → `Denoising` → `Blur Estimation` → `Restoration` → `Enhancement` → `Quality Evaluation` → `Output`

Includes:
- Non-Local Means Denoising.
- Richardson–Lucy Deconvolution.
- DeblurGAN-v2.
- CLAHE and Sharpening.
- PSNR and SSIM evaluation.
- Difference Overlay Visualization.

### 4. Generative AI Pipeline

`Prompt / Sketch / Reference Image` → `CLIP / ControlNet Conditioning` → `Latent Diffusion Sampling` → `Generated Output` → `Output Vault`

Includes:
- Stable Diffusion.
- Hugging Face Diffusers.
- CLIP Text Embeddings.
- ControlNet Guidance.

### 5. Real-Time & Asynchronous Processing

AIVERSE supports synchronous processing for immediate operations and asynchronous job orchestration for computationally intensive tasks.

Example job workflow:

`Job Start` → `Job ID Generation` → `Background Processing` → `Job Status Tracking` → `Result Retrieval`

Planned/implemented API patterns:

- `/api/job/start`
- `/api/job/<id>`

---

# 🧰 Technology Stack

## Backend

| Technology | Purpose |
|---|---|
| Python 3.10 | Core programming language |
| Flask | Backend REST API |
| Flask-CORS | Cross-origin communication |
| OpenCV | Image and video processing |
| NumPy | Numerical computation |
| Pillow | Image manipulation |
| PyTorch | Deep learning framework |
| Hugging Face Diffusers | Generative AI pipelines |
| Transformers | Transformer-based models |
| Ultralytics YOLOv8 | Object detection |

## Frontend

| Technology | Purpose |
|---|---|
| Next.js 16 | Frontend framework |
| React 19 | UI development |
| TypeScript | Type-safe JavaScript |
| Tailwind CSS v4 | Styling |
| Framer Motion | Animations |

## AI & Algorithms

| Area | Algorithms / Models |
|---|---|
| Image Restoration | Richardson–Lucy, DeblurGAN-v2 |
| Denoising | Non-Local Means |
| Enhancement | CLAHE, Unsharp Masking |
| Object Detection | YOLOv8 |
| Image Recognition | CNN, Softmax |
| Image Evaluation | PSNR, SSIM |
| Image Generation | Stable Diffusion |
| Sketch Generation | ControlNet |
| Text Understanding | CLIP |
| Surveillance | YOLO, IoU, Temporal Analysis |

---

# 📁 Project Structure

```text
AIVERSE/
│
├── app.py
├── config.py
├── requirements.txt
├── .env
│
├── processing/
│   ├── restoration/
│   ├── enhancement/
│   └── evaluation/
│
├── generative/
│   ├── text_to_image/
│   ├── sketch_to_image/
│   └── image_to_image/
│
├── vision_utils/
│   ├── detection/
│   ├── recognition/
│   ├── counting/
│   └── surveillance/
│
├── models/
├── trained_model/
│
├── static/
│   ├── uploads/
│   └── outputs/
│
├── frontend/
│
├── scripts/
│   └── dev.ps1
│
└── docs/
```

---

# ⚙️ Prerequisites

Install the following before running AIVERSE:

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| Node.js | 18+ |
| npm | Compatible with installed Node.js |
| Git | Latest stable |
| GPU | Optional, NVIDIA CUDA-compatible GPU recommended |

For generative AI and video-processing workflows, a GPU is recommended for better performance.

---

# 📥 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/anurag-dhondge/aiverse.git

cd aiverse
```

### 2. Backend Setup

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Frontend Setup

Navigate to the frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Return to the project root when required:

```bash
cd ..
```

---

# ▶️ Running the Application

### Option 1: Start Backend

From the project root:

```bash
python app.py
```

Backend development server:

```text
http://localhost:8000
```

### Option 2: Start Frontend

From the frontend directory:

```bash
npm run dev
```

Frontend development server:

```text
http://localhost:3000
```

### Application URLs

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend | http://localhost:8000 |

---

# 🔌 API Endpoints

The Flask backend provides REST API endpoints for image processing, detection, generation and surveillance workflows.

The following is an endpoint documentation structure; verify the actual route names against `app.py` before using them.

| System | API Function |
|---|---|
| Image Restoration | Restore degraded images |
| Image Enhancement | Enhance image quality |
| Object Detection | Detect objects in images/videos |
| Image Recognition | Classify image categories |
| Smart Reports | Generate PSNR/SSIM reports |
| Sketch-to-Image | Generate images from sketches |
| Text-to-Image | Generate images from prompts |
| Object Counting | Count detected objects |
| Suspicious Alerts | Analyze suspicious objects and activities |
| Domain Surveillance | Monitor security, traffic and retail environments |

### Asynchronous Job Processing

```text
POST /api/job/start
GET  /api/job/<id>
```

These routes represent the asynchronous job workflow. Confirm their implementation and request/response formats in the backend before integration.

---

# 🔐 Environment Variables

Create a `.env` file in the project root.

Example configuration:

```env
FLASK_ENV=development
FLASK_DEBUG=True
```

Add any model paths, API credentials or configuration values required by your implementation.

**Security:** Never commit API keys, passwords, private tokens or sensitive environment variables to GitHub.

---

# 🛠️ Troubleshooting

### Python Dependency Issues

```bash
python --version
pip install -r requirements.txt
```

Ensure the correct virtual environment is activated.

### Frontend Dependency Issues

```bash
node --version
npm --version
npm install
```

### Backend Connection Issues

- Confirm Flask is running on port 8000.
- Check frontend API base URL configuration.
- Verify Flask-CORS configuration.
- Check browser console and backend terminal logs.

### GPU / CUDA Issues

- Verify NVIDIA GPU availability.
- Check PyTorch CUDA compatibility.
- Ensure compatible drivers are installed.
- Use CPU execution if GPU acceleration is unavailable.

### Large Model Loading

Stable Diffusion and other deep learning models can require significant memory. Use suitable model configurations and consider lower-memory inference settings.

---

# 👥 Team & Credits

**Project:** AIVERSE – One Platform, Infinite AI Possibilities

**Institution:** P.E.S. Modern College of Engineering, Pune

**Degree:** B.E. Artificial Intelligence & Machine Learning

**Project Duration:** 12 Months

**Project Team:**
- Anurag Dhondge – Team Leader
- Sushant
- Rudresh
- Jayraj

**Project Guide:** Prof. Yogita Fatangare

---

# 🎯 Project Vision

AIVERSE aims to bring multiple AI-powered image intelligence, generative AI and surveillance capabilities into a unified platform.

Instead of using separate applications for image restoration, enhancement, object detection, image generation, counting and surveillance, users can access these specialized workflows through one integrated interface.

**One Platform • Infinite AI Possibilities**

---

## 📌 Project Status

**Under Development 🚧**

New capabilities, model integrations, workflow improvements and performance optimizations are being developed progressively.

---

## 🔗 Connect & Explore

- **GitHub:** https://github.com/anurag-dhondge
- **AIVERSE Repository:** https://github.com/anurag-dhondge/aiverse
- **LinkedIn:** https://linkedin.com/in/anuragd2004

⭐ If you find this project interesting, consider giving the repository a star!
