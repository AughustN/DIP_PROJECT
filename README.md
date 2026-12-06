# SigLIP and MedSigLIP for Medical Image Classification

A survey and seminar project for the course CSC16005 Digital Image and Video Processing, Faculty of Information Technology, University of Science, VNU HCM.

Team: GitRemoveAll (Group 02).

## Overview

Image classification assigns semantic labels to an image based on its visual content. Vision language models such as CLIP extend this task to zero shot classification over an open label space by learning a shared embedding space for images and text with a contrastive objective. CLIP normalizes its loss with a softmax over the whole batch, which makes training memory hungry and expensive.

SigLIP replaces the softmax with a sigmoid loss that treats every image text pair as an independent binary decision. This removes the global normalization, lowers memory use, and works better at small batch sizes.

MedSigLIP transfers SigLIP to the medical domain. Starting from the SigLIP 400M parameter encoder, it is fine tuned on more than 33 million medical image text pairs covering chest X ray, dermatology, ophthalmology, histopathology, and CT and MRI slices, while the original web data is kept in the training mixture so that general capability is not lost. The result is a single encoder for zero shot and data efficient classification across many medical specialties.

This project studies how this line of models was developed, compares the methods under one common framework, and analyzes MedSigLIP in detail from offline data preparation to online training, inference and reported results.

## Report structure

The report is written in Vietnamese with LaTeX.

Chapter 1 introduces the image classification problem, the move from CLIP to SigLIP and then to MedSigLIP, the problem statement, and a seven step framework: data preparation, image encoding, text encoding, alignment, medical domain adaptation, inference, and evaluation.

Chapter 2 reviews related work along two lines of development. The general line covers ConVIRT, CLIP, LiT, SigLIP and SigLIP 2. The medical line covers CheXzero, BiomedCLIP, ELIXR and MedSigLIP. Every method is placed on the same framework and compared stage by stage, including offline data preparation.

Chapter 3 presents MedSigLIP as the main method: data sources, pairing and filtering, image preprocessing, the two tower architecture, the sigmoid loss, the 2% medical data mixing strategy, zero shot and linear probe inference, and the results reported by the authors.

## Repository layout

The repository contains six folders and two files.

1. `1.1 Doc`: the compiled report `main.pdf` and everything needed to rebuild it: the LaTeX source (`main.tex` and one file per chapter) in `latex`, the figures in `figures`, the logos in `images`, and the bibliography `refs.bib`. Figures taken from papers are cropped from the original PDFs and cited in their captions.
2. `1.2 BTLN`: group assignment materials.
3. `1.3. Slide`: the seminar slide deck (`.pptx`).
4. `1.4. Reference`: papers used as sources, grouped into surveys and per model architecture.
5. `1.5 Data`: datasets used in the experiments.
6. `1.6 SourceCode`: source code of the experiments.
7. `README.md`: this file.
8. `.gitignore`: files and folders excluded from the repository.

## Building the report

The report uses pdfLaTeX with biblatex and Biber. From the `1.1 Doc/latex` folder run:

```
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex
```

## Main references

1. Radford et al., Learning Transferable Visual Models From Natural Language Supervision, ICML 2021.
2. Zhai et al., Sigmoid Loss for Language Image Pre Training, ICCV 2023.
3. Tschannen et al., SigLIP 2: Multilingual Vision Language Encoders, 2025.
4. Sellergren et al., An open vision language model for diverse medical applications, Nature Medicine, 2026.
5. Zhang et al., Vision Language Models for Vision Tasks: A Survey, 2024.
6. Zhao et al., CLIP in Medical Imaging: A Survey, Medical Image Analysis, 2025.