## Certified Adversarial Robustness of Image-to-Structured Data Models Using Semantic Constraint Reinforcement Learning

A Robust Image-to-Structured-Data Processing system that uses adversarial testing, semantic constraint validation, and reinforcement learning-based recovery to improve the reliability and consistency of information extracted from visual documents.

## About
Certified Adversarial Robustness of Image-to-Structured Data Models Using Semantic Constraint Reinforcement Learning is a project focused on improving the reliability of automated information extraction from visual documents such as receipts, invoices, forms, and tables.

Traditional document-processing systems use Optical Character Recognition (OCR) and information extraction techniques to convert images into machine-readable structured data. However, image noise, distortions, and adversarial perturbations can affect recognition accuracy, resulting in missing, incorrect, or inconsistent information.

This project addresses these challenges by evaluating extraction performance under different perturbations, applying semantic constraints to identify inconsistencies, and exploring reinforcement learning-based recovery strategies to improve the reliability of extracted information.

Receipt images are used as the primary evaluation domain to demonstrate the proposed approach.

## Features
- Implements an image-to-structured-data extraction pipeline.

- Performs image preprocessing and OCR-based text recognition.

- Supports structured information extraction from visual documents.

- Evaluates extraction performance under adversarial perturbations.

- Identifies semantic inconsistencies using constraint validation.

- Explores reinforcement learning-based recovery strategies.

- Evaluates text extraction performance using CER and WER.

- Supports local processing, history management, and result export.

- Compares extraction performance under clean and perturbed conditions.

## Requirements
* Operating System: Windows 10/11 (64-bit).

* Programming Language: Python 3.10 or later.

* Development Environment: Visual Studio / Visual Studio Code.

* Application Framework: PySide6 for the desktop graphical user interface.

* OCR Engine: Tesseract OCR for text recognition.

* Image Processing: OpenCV and Pillow.

* Data Processing: NumPy and Pandas.

* Evaluation: Character Error Rate (CER) and Word Error Rate (WER).

* Dataset: CORD (Consolidated Receipt Dataset) for document extraction evaluation.

* Version Control: Git and GitHub.

Additional Dependencies: Required Python packages are listed in requirements.txt.
## System Architecture


<img width="714" height="783" alt="Architecture" src="https://github.com/user-attachments/assets/50c66fa0-d5c0-4437-97d6-467123f27ba1" />



## Output


#### Output 1 – Document Upload and Structured Data Extraction

<img width="1917" height="1140" alt="Screenshot 2026-12-23 143441" src="https://github.com/user-attachments/assets/0b1859f1-bb92-40d4-8cdb-a982ddfabe99" />

The application accepts a document image, processes it, and displays the extracted information in a structured format.

#### Output 2 – Adversarial Perturbation Testing

<img width="1917" height="1136" alt="Screenshot 2026-12-23 143502" src="https://github.com/user-attachments/assets/d9baf966-4b73-44b4-91ab-13554bfac6b3" />

The system applies image perturbations and compares the resulting extraction with the original output to identify changes caused by altered inputs.

#### Output 3 – Semantic Constraint Validation

<img width="1917" height="1137" alt="Screenshot 2026-12-23 143524" src="https://github.com/user-attachments/assets/48860767-8291-4443-a457-222ee90ced4b" />

The extracted information is checked for inconsistencies and violations of predefined semantic relationships.

#### Output 4 – Reinforcement Learning-Based Recovery

<img width="1917" height="1136" alt="Screenshot 2026-12-23 143622" src="https://github.com/user-attachments/assets/f08a2a9c-7e0f-4ee7-9ca5-60a55660069d" />

The recovery policy evaluates extraction results and selects an appropriate action, such as accepting the output, reprocessing the image, or requesting manual review.

#### Output 5 –  CORD Dataset Evaluation

<img width="1917" height="1142" alt="Screenshot 2026-12-23 143641" src="https://github.com/user-attachments/assets/db5419fe-b4db-4333-b6fc-6e8b573a299d" />

The system evaluates text extraction performance using Character Error Rate (CER) and Word Error Rate (WER).

## Results and Impact

The project investigates the reliability of image-to-structured-data extraction systems under normal and adversarial conditions.

By combining adversarial testing, semantic constraint validation, and reinforcement learning-based recovery, the system aims to identify extraction errors and improve the consistency of structured outputs.

The evaluation provides insights into how visual perturbations affect information extraction and how semantic relationships can support more reliable document-processing systems.

The proposed approach can serve as a foundation for applications in automated document processing, financial data extraction, business record management, and other intelligent information-processing systems.

## SDG Alignment

- SDG 4 – Quality Education: Encourages research and development in reliable artificial intelligence and intelligent information-processing technologies.

- SDG 9 – Industry, Innovation and Infrastructure: Supports the development of robust and reliable automated document-processing systems.

- SDG 16 – Peace, Justice and Strong Institutions: Promotes trustworthy, consistent, and accountable automated information processing.

## Authors

* Siddarth A. S.

* Mithik Jain G.

* Department: Computer Science and Engineering
* Institution: Saveetha Engineering College, Chennai.

## Articles published / References
1. S. Park, S. Shin, B. Lee, J. Lee, J. Surh, M. Seo, and H. Lee, "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing," in Proc. NeurIPS 2019 Workshop on Document Intelligence, 2019.

2. R. Smith, "An Overview of the Tesseract OCR Engine," in Proc. Ninth International Conference on Document Analysis and Recognition (ICDAR), vol. 2, pp. 629–633, 2007.

3. Y. Xu, M. Li, L. Cui, S. Huang, F. Wei, and M. Zhou, "LayoutLM: Pre-training of Text and Layout for Document Image Understanding," in Proc. ACM SIGKDD, pp. 1192–1200, 2020.

4. I. J. Goodfellow, J. Shlens, and C. Szegedy, "Explaining and Harnessing Adversarial Examples," in Proc. International Conference on Learning Representations (ICLR), 2015.

5. A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, "Towards Deep Learning Models Resistant to Adversarial Attacks," in Proc. International Conference on Learning Representations (ICLR), 2018.

6. R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction, 2nd ed. MIT Press, 2018.



