Automated Clinical Information Extraction from Medical Notes Using Large Language Models (LLMs): Project Aims and Objectives

Background 

Electronic health records (EHRs) contain vast amounts of valuable clinical information stored in unstructured text formats, particularly within clinical notes. While these notes contain crucial patient information, manually extracting structured data is time-consuming and resource-intensive. Traditional natural language processing (NLP) has shown limited success due the complexity of medical terminology, context-dependent meanings, and variations in documentation styles. Recent advances in large language models (LLMs), particularly domain-specific models like UCSF’s Versa, offer promising new approaches for automated information extraction from clinical text. 

Project Aim:
This project aims to develop and validate an automated system utilizing UCSF’s Versa LLM for accurate and efficient extraction of clinically relevant information from unstructured medical notes, with the goal of improving data accessibility for clinical research and care delivery.

Objectives: 
Design and implement a comprehensive pipeline for processing clinical notes using Versa LLMs while maintaining patient confidentiality 
Develop specialized prompting frameworks to optimizing extraction accuracy for key clinical elements 
Create a modular architecture that can be easily adapted for different types of clinical information 

Methods: 
Data Preparation (done through REDCap)
The dataset comes from the FAST650 dataset, which includes clinical notes and ultrasound information from children who presented with a chief complaint of trauma in the Emergency Department at UCSF BCH or Oakland BCH. 

Model Implementation with Versa

 -  Develop pre-processing rules (removing patient names?) for patient confidentiality and generalizability 
 -  Design/iterate through specialized prompts for different types of clinical information (i.e. clearly structured physical exam data, yes/no for specific symptoms, etc.)
 -  Create fallback mechanisms for handling ambiguous or unclear information 
 -  Define “uncertainty” and provide the same directions for GPT and clinicians to determine ground truth
   
Validation and Performance Assessment 
 -  Obtain the “ground truth” through manual review from clinicians in order to calculate accuracy metrics: precision, recall, F1-score 
 -  Determine extraction accuracy across different data types 
 -  Compare performance again existing NLP systems to show its efficacy/improvements

Loading in the data 

To load in the data, download the FAST200 "Encounters" from REDCap and and run it through the redcap_cleaning.ipynb script. The ground truth is located in the FAST200 IAI Risk dataset (also in REDCap). 

