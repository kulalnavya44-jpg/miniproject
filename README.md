# AI-Based Underground Utility Detection, Mapping and Excavation Safety Using Simulated GPR Data

A Python and Streamlit application for preprocessing simulated Ground Penetrating Radar (GPR) data, detecting subsurface utilities with AI, estimating utility depth, generating subsurface maps, assessing excavation safety risks, and exporting inspection reports.

## Project Structure

```text
underground_utility_detection/
├── app.py                  # Main Streamlit web application
├── database.py             # Local database storage & query helpers
├── preprocessing.py        # GPR signal preprocessing & noise filtering
├── detection.py            # AI-based utility/hyperbola detection
├── depth_estimation.py     # Depth & soil velocity estimation
├── mapping.py              # 2D/3D utility mapping & plotting
├── safety.py               # Excavation risk & clearance zone analysis
├── report.py               # Inspection & safety report generation
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .gitignore              # Git ignore rules
├── models/                 # Trained AI/ML model weights & artifacts
├── sample_data/            # Simulated GPR datasets for testing
└── outputs/                # Generated maps, logs, and exported reports
```
