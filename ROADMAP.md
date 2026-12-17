# From bird landmarks to explainable species identification

The current localizer estimates where each part is visible. The next question is which visible features distinguish the predicted species from its closest alternative.

1. **Establish a species baseline.** Train two 200-class ViT-B/16 classifiers with cross-entropy. Initialize one from ImageNet-21k and one from the epoch 53 landmark backbone. Keep the split IDs, preprocessing, seeds and optimization schedule identical. Compare top-1, top-5, per-species recall and calibration. Select models on validation data.
2. **Measure evidence for each prediction.** Compare attention rollout, ViT Grad-CAM and integrated gradients. Aggregate attribution around visible landmarks, accounting for overlap and background. Check whether masking highly ranked parts reduces the predicted class margin more than masking random regions of equal area.
3. **Compare architectures.** Benchmark a shared transformer with species, coordinate and visibility heads against independent models. Try pooling patch features around each visible landmark and summing per-part contributions to each species logit. Check whether the strongest contributions distinguish commonly confused species.
4. **Name the visual traits.** Train attribute predictors using CUB’s 312 attributes and annotation certainty. Compare a classifier that consumes predicted attributes with the image baseline. Evaluate trait accuracy separately from species accuracy.
5. **Generate grounded explanations.** Pass the predicted species, closest alternative, supported traits and measured part contributions to a language model. Omit uncertain traits. Audit generated statements against image evidence and show the corresponding regions.
6. **Handle uploaded photographs.** Replace annotated boxes with automatic bird detection. Compare detected and annotated crops, including unusual orientations, missed detections and multiple birds. Build an upload page with ranked species, landmark overlays and explanations.

Use validation data for iteration. Since the CUB test results have already informed project decisions, reserve a fresh evaluation set for the final end-to-end assessment.
