# 🦷 Dental Bite Force Measurement & Analysis System

An AI-assisted dental occlusion analysis system that estimates bite force distribution using uploaded teeth images and generates intuitive pressure heatmaps for clinical assessment support.

This project provides a **software-based alternative to sensor-driven dental bite force systems**, enabling dentists and researchers to visualize occlusal pressure patterns without requiring physical pressure sensors or specialized dental hardware.

---

## 📌 Overview

Dental bite force analysis plays an important role in identifying:

- Uneven bite pressure
- Occlusal imbalance
- Jaw alignment issues
- Teeth grinding (Bruxism)
- Orthodontic irregularities

Traditional systems for bite force measurement rely on expensive sensor-based devices. This project introduces a **computer vision–based approach** where a dental image is uploaded and processed to simulate bite pressure distribution through **heatmap visualization**.

The system estimates occlusal force regions by analyzing image intensity and structural patterns in dental photographs.

---

## ✨ Features

✅ Upload dental/teeth image  
✅ Automated image preprocessing  
✅ Simulated bite force estimation  
✅ Pressure heatmap generation  
✅ Occlusal hotspot visualization  
✅ Lightweight and easy to use  
✅ No hardware required  

---

## 🧠 How It Works

The system follows a simple image-processing pipeline:

1. **Upload Teeth Image**  
   User uploads a dental image.

2. **Image Preprocessing**  
   The image is resized and converted to grayscale.

3. **Pressure Estimation**  
   Darker contact regions are treated as higher-pressure areas.

4. **Heatmap Generation**  
   A pressure heatmap is created using image intensity inversion and smoothing techniques.

5. **Visualization**  
   Heatmap is overlaid on the uploaded dental image for easier interpretation.

---

## ⚙️ Tech Stack

### Programming Language
- Python 3.x

### Libraries Used
- OpenCV
- NumPy
- Matplotlib
- Flask

---

## 🏗️ Project Architecture

```text
           Upload Teeth Image
                    │
                    ▼
          Image Preprocessing
        (Resize + Grayscale)
                    │
                    ▼
         Pressure Estimation
      (Intensity-Based Analysis)
                    │
                    ▼
         Heatmap Generation
        (Gaussian Smoothing)
                    │
                    ▼
         Dental Visualization
```

---

## 📂 Project Structure

```text
Dental-Bite-Force-Analysis/
│── static/
│   ├── teeth.jpg
│   ├── result.png
│
│── templates/
│   └── index.html
│
│── app.py
│── requirements.txt
│── README.md
```

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Dental-Bite-Force-Analysis.git
```

Navigate to project directory:

```bash
cd Dental-Bite-Force-Analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

Start the Flask server:

```bash
python app.py
```

Open browser:

```text
http://127.0.0.1:5000
```

Upload a teeth image and generate the pressure heatmap.

---

## 📸 Sample Workflow

### Input
Dental/teeth image uploaded by user.

### Processing
Image intensity and structural analysis performed.

### Output
Pressure heatmap visualization indicating:

🔴 High pressure areas  
🟡 Moderate pressure areas  
🔵 Low pressure areas

---

## 🔬 Methodology

The proposed system estimates bite force using image-processing techniques rather than hardware sensors.

### Steps:
- Grayscale conversion
- Intensity inversion
- Pressure simulation
- Gaussian smoothing
- Heatmap overlay generation

This approach serves as a **proof-of-concept system** for software-assisted dental force analysis.

---

## 🎯 Applications

- Dental clinics
- Orthodontic analysis
- Bite force visualization
- Dental research
- Educational demonstrations
- Clinical decision support

---

## 📈 Future Enhancements

- AI-based bite force prediction
- Tooth segmentation using deep learning
- Real-time clinical dashboard
- Upper vs lower jaw force comparison
- Machine learning–based anomaly detection
- 3D dental pressure modeling

---

## 🧪 Research Motivation

This project was inspired by modern digital occlusion systems and aims to provide an affordable, software-driven alternative for bite force visualization and analysis.

The objective is to support dentists with **quantitative insights** rather than relying entirely on subjective visual evaluation.

---

## 🤝 Contribution

Contributions are welcome!

Feel free to:
- Fork the repository
- Create feature branches
- Submit pull requests
- Report bugs or suggest improvements

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

Developed as a research and educational project for exploring **Dental Sensor Analytics, Computer Vision, and Clinical Decision Support Systems**.
