# AgroVision AI portfolio material

## Repository description

Deep learning-based plant disease classification using Custom CNN, MobileNetV2 and ResNet50, featuring 98.27% benchmark accuracy, comparative research analytics and efficient CPU inference.

## Résumé entry

**AgroVision AI · Plant disease image classification**

- Audited 54,305 original PlantVillage color images, removed 21 exact RGB duplicates, and froze group-aware splits across 14 crop species and 38 categories.
- Evaluated six CNN model versions and delivered a 4.99 MB optimized classifier that scored 98.27% held-out accuracy and 98.00% macro F1 with 26.01 ms median local CPU inference and preprocessing.
- Shipped a React and FastAPI research application with offline Windows inference and a live Vercel demo that runs the optimized CNN in-browser through ONNX Runtime Web. [Source](https://github.com/Shivam-Kumar-Tiwari/AgroVision-AI) · [Demo](https://agrovision-ai-jade.vercel.app/)

## One-minute explanation

AgroVision AI classifies leaf photos across 38 healthy and diseased crop categories. I audited the PlantVillage images using decoded RGB hashes and kept known views of each physical leaf in the same split. I compared a custom CNN, MobileNetV2, and ResNet50 on two frozen experiments. On the FULL held-out set of 8,497 images, the optimized CNN achieved 98.27% accuracy and 98.00% macro F1. It also had the smallest model file and the lowest measured CPU latency. The Windows app connects a React interface to FastAPI and TensorFlow, so users can analyze an image and inspect confusion matrices and training curves offline. The strongest caveat is dataset shift. PlantVillage images have fairly controlled backgrounds, so field images need separate evaluation.

## LinkedIn draft

I built AgroVision AI for my B.Tech CSE minor project at Dev Bhoomi Uttarakhand University. The app classifies leaf images across 38 PlantVillage categories and lets you compare Custom CNN, MobileNetV2, and ResNet50 by accuracy, macro F1, and CPU latency.

After auditing more than 54,000 original color images and preserving known leaf groups across splits, I measured 98.27% held-out accuracy and 98.00% macro F1 with a 4.99 MB custom CNN. On the tested Windows CPU, median preprocessing and inference took 26.01 ms. The project includes an offline React and FastAPI app with training curves, confusion matrices, and per-class results.

The benchmark helped me learn how split design, checkpoint selection, and hardware affect the conclusions you can draw from an ML experiment.

## Internship interview notes

| Topic | Suggested explanation |
| --- | --- |
| Split design | Exact decoded-pixel deduplication and documented physical leaf groups reduce train/test overlap. Frozen QUICK assignments give a 1,686-image paired comparison between model generations. |
| Checkpoint selection | Fit on training data, choose the final candidate on validation, and evaluate the locked export on held-out sets. Both data size and training schedules changed between QUICK and FULL. |
| Architecture | React sends the image to FastAPI on the local machine. Pillow corrects orientation and resizes pixels. Model-specific preprocessing is embedded in Keras, and class IDs map the 38 softmax outputs into human-readable labels. |
| Deployment | The Windows edition uses one loopback process with a bounded model cache. The importer verifies artifacts and selects a snapshot only after staging checks pass. Host latency and browser latency require separate measurement. |
| Next experiment | Collect expert-labeled field photographs from independent devices and sites. Measure domain shift, score calibration, and behavior on uncertain or unsupported inputs. |
