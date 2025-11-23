# CI/CD Deep Learning Demo

This project demonstrates a Continuous Integration and Continuous Deployment (CI/CD) pipeline for a Deep Learning application using GitHub Actions.

## Project Overview

The project consists of:
- **Model**: A simple Convolutional Neural Network (CNN) built with PyTorch to classify MNIST digits.
- **Training**: A script (`src/train.py`) to train the model.
- **Testing**: Unit tests (`tests/test_model.py`) to verify model architecture and outputs.
- **CI/CD**: A GitHub Actions workflow (`.github/workflows/ci_cd.yml`) that automates testing and containerization.

## Structure

```
.
├── .github/workflows/
│   └── ci_cd.yml      # GitHub Actions workflow
├── src/
│   ├── model.py       # Neural Network definition
│   └── train.py       # Training script
├── tests/
│   └── test_model.py  # Unit tests
├── Dockerfile         # Container definition
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## CI/CD Pipeline

The pipeline is defined in `.github/workflows/ci_cd.yml` and consists of two jobs:

1.  **build-and-test**:
    *   Sets up Python environment.
    *   Installs dependencies.
    *   Runs linting (flake8) to check code quality.
    *   Runs unit tests (pytest) to ensure model correctness.

2.  **docker-build**:
    *   Runs only if the tests pass and on `push` events.
    *   Builds a Docker image containing the application.

## How to Run Locally

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run Tests**:
    ```bash
    pytest
    ```

3.  **Train Model**:
    ```bash
    python src/train.py
    ```

4.  **Build Docker Image**:
    ```bash
    docker build -t dl-demo .
    ```
