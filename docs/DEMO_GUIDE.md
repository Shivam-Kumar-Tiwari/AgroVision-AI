# AgroVision AI Presentation and Demonstration

## Before the demonstration

1. Extract the FULL submission ZIP. Double-click `Start_AgroVision.cmd` once with internet access if the virtual environment is new. Keep the console open and use its loopback URL, usually `http://127.0.0.1:8000/`.
2. Check that the experiment selector opens on FULL and shows three available models. Verify Shivam Kumar on About the Project.
3. Rehearse a held-out Tomato Early blight sample in Leaf detection. The input’s known class in the selector is a reference for checking the experiment. Keep the presentation and the one-page revision sheet open separately.

## Five-minute presentation script

**0:00–0:45 · Project and question.** “I am Shivam Kumar. AgroVision AI is my minor project. It classifies photographs of individual plant leaves into one of 38 crop-condition categories and runs locally on Windows. My research question was how the original dataset subset, an expanded dataset, and three network architectures compare when the test conditions and deployment costs are recorded.”

**0:45–1:35 · Dataset and leakage.** “The published benchmark has 54,306 images. Our archive supplied 54,305 original color images. A segmented grape Esca image lacked a matching color original. Removing 21 exact RGB duplicates left 54,284 unique images across 14 crops. FULL trained on 37,352 images and reserved 8,435 for validation and 8,497 for testing. I preserved every QUICK partition assignment, including the 1,686 common test photos. Known physical leaf groups stay together. A further 1,743 test images come from 355 documented groups absent from QUICK.”

**1:35–2:25 · Architectures and phases.** “Phase 1 established a working MobileNetV2 pipeline. Phase 2 added a small scratch CNN and ResNet50. Phase 3 selected a larger four-block scratch CNN on validation, raising QUICK test accuracy from 38.91 to 93.36 percent. Phase 4 trained the optimized CNN from scratch and the other two models from ImageNet. The transfer models first fit a new head with the backbone frozen, then adjusted selected upper layers at a lower learning rate. The winning checkpoints were selected on validation before testing.”

**2:25–3:25 · Actual results and CPU cost.** “On the FULL test set, the CNN scored 98.27 percent accuracy and 98.00 percent macro F1. MobileNetV2 scored 97.93 and 97.40. ResNet50 scored 97.89 and 97.60. On the exact same 1,686 images, the FULL models improved accuracy by 4.92, 5.28 and 3.20 percentage points, respectively. Comparing the same images matters because the full test sets differ in size. Training strategy changed as well as data size, so this measures their combined effect. The CNN ran in 26.01 milliseconds median on this CPU, with a 27.18 millisecond P95, and was the smallest FULL model.”

**3:25–4:30 · Live application.** “The overview distinguishes published, usable, training, validation and test counts. I’ll select the FULL CNN and analyze one photographed leaf. The response shows crop, condition, health status, the three highest scores and the time spent on model inference. I’ll then show how the original QUICK test photos are used in the paired chart and where the training and validation curves appear for MobileNetV2.”

**4:30–5:00 · Limits and conclusion.** “PlantVillage photographs often have controlled backgrounds. These benchmark scores describe the provided classes and images. Field photos, unfamiliar leaves and similar symptoms need independent evaluation. A softmax score expresses the model’s ranking of known labels. The optimized FULL CNN is the best practical choice among the tested models for this laptop. The next step is to collect an independently annotated field dataset.”

## Live application steps

1. **Overview** · Start in FULL. Show 54,284 verified images, 37,352 training images and three available models. Switch to QUICK and show 11,227 selected images, then return to FULL.
2. **Leaf detection** · Keep the optimized CNN selected. Pick the held-out Tomato Early blight image and select **Analyze leaf**. Read the returned crop, condition and confidence. Explain that the displayed time is the forward pass, while the repeated CPU benchmark also includes preprocessing.
3. **Model comparison** · Switch the paired chart between accuracy and macro F1, then point to the common test size and paired interval. Scroll to the scorecards to show model size and CPU P95.
4. **Analytics** · Select MobileNetV2 in FULL. Identify the frozen-head and fine-tuning stages, open the confusion matrix, and show the independent subset. Switch to QUICK and select the archived original CNN.
5. **About the project** · Show the academic details. Use the disease library for symptoms and general precautions if asked.

## Recovery

- If the browser opens the wrong port, use the exact URL displayed by the startup console. The launcher will try a neighboring port if 8000 is busy.
- After dependency installation, restart the same extracted folder offline. Leave its `.venv`, `artifacts` and `frontend/dist` directories in place.
- If an evaluated FULL model reports a loading error, switch to QUICK for the demonstration. To restore QUICK as the startup default, use the verified command in the README.
- If a sample scores differently than expected, report the actual prediction and compare it with the known test label. The saved reports retain the full evaluation.
