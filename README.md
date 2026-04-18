# LW4_Improving-CNN-Performance-Using-Regularization-Fine-Tuning-and-Advanced-Evaluation_CSC120

GDRIVE link: https://drive.google.com/drive/folders/19oy7WYlHUFdy3h8TCm34t7I_FQAkSr_o?usp=sharing

COLAB Link: https://colab.research.google.com/drive/1kFoQTNNCaOXOgHAvdtTHjlqHi2nmB50S?usp=sharing

---

# Activity 3: Model Enhancement and Performance Optimization

## Guide Questions (Student Explanation & Reflection)

### A. Model Evaluation Analysis

**1. What were the weakest-performing classes based on the confusion matrix?**

Answer: The weakest-performing classes were those with the most off-diagonal values in the confusion matrix — typically mushroom species that share similar visual characteristics such as cap shape, color, and gill structure. Species within the same genus were most commonly confused with each other, such as the four *Agaricus* species (*Agaricus arvensis*, *Agaricus augustus*, *Agaricus campestris*, and *Agaricus sylvicola*) which share similar white-to-brown cap coloration and ring structures, and the two *Cortinarius* species (*Cortinarius mucosus* and *Cortinarius violaceus*) which have similar overall morphology. These inter-genus and intra-genus confusions represent the hardest classification boundaries for the model given the single-specimen-per-class dataset limitation.

**2. How did Precision, Recall, and F1-score vary across classes?**

Answer: Precision, Recall, and F1-score varied significantly across the 20 mushroom classes. Visually distinctive species with unique morphological features — such as *Hericium erinaceus* (distinctive spiny white appearance), *Geastrum rufescens* (unique star-shaped structure), and *Auricularia auricula-judae* (distinctive ear-shaped brown fruiting body) — achieved higher scores across all three metrics because their visual features are unlike any other class in the dataset. In contrast, species with similar cap shapes and colors — particularly within the *Agaricus* genus — showed lower Precision, Recall, and F1-scores due to higher inter-class confusion. The bar chart visualization confirmed this variation, with some classes achieving near-perfect scores while others showed notably weaker performance.

**3. What does a low recall indicate in your model?**

Answer: A low recall for a specific mushroom class means the model frequently failed to identify actual instances of that species — predicting a different class when the image actually belonged to it. This results in a high number of false negatives for that class. In a mushroom identification context, low recall is particularly concerning for toxic species like *Amanita muscaria*, *Omphalotus olearius*, and *Conocybe apala* — failing to identify a toxic mushroom as dangerous (false negative) poses a direct safety risk. Low recall typically occurred in classes that visually resemble neighboring species, where the model defaulted to predicting the more visually dominant class instead.

**4. How does AUC score reflect model performance compared to accuracy?**

Answer: The AUC (Area Under the ROC Curve) score measures the model's ability to distinguish between all class pairs across all possible classification thresholds, providing a more complete picture of performance than accuracy alone. While accuracy only measures whether the top predicted class is correct, AUC evaluates how well the model ranks the correct class above all incorrect ones — across every possible confidence threshold. A model can achieve high accuracy by correctly classifying the majority of easy examples while still struggling with ambiguous cases, but AUC will expose this weakness. For our 20-class mushroom classifier, the overall AUC score reflected the model's discriminative ability across all 190 possible class pairs, making it a more robust evaluation metric than the single validation accuracy figure.


### B. Model Improvement

**5. How did data augmentation affect validation accuracy?**

Answer: Stronger data augmentation in the LW4 enhanced model — maintaining `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.3)`, `RandomZoom(0.3)`, `RandomBrightness(0.3)`, and `RandomContrast(0.3)` — contributed to the improved validation accuracy of **96.70%** compared to the LW3 baseline of 93.20%. By simulating diverse lighting conditions, viewing angles, and contrast levels across all 20 species, the augmentation pipeline forced the model to learn robust, transformation-invariant features of each mushroom species rather than memorizing the specific rotational angles present in the training set. This was particularly impactful given the single-specimen-per-class dataset structure, where augmentation served as the primary source of visual diversity during training.

**6. Why is Batch Normalization important in CNNs?**

Answer: Batch Normalization normalizes the activations between layers by adjusting and scaling them to have zero mean and unit variance within each mini-batch. This stabilizes and accelerates training by reducing internal covariate shift — the tendency for the distribution of layer inputs to change as the parameters of preceding layers are updated during training. In this mushroom classifier, `BatchNormalization` was applied after every Conv2D layer (Conv2D(32), Conv2D(64), Conv2D(128)), which prevented the extreme validation loss instability seen in early epochs (56.35 in Epoch 1 of LW3). It also acts as a mild regularizer, reducing the dependence on dropout alone, and allowed the model to converge more consistently to strong validation accuracy across training runs.

**7. What role did Dropout play in improving your model?**

Answer: Dropout randomly deactivates a proportion of neurons during each training step — `Dropout(0.4)` after the convolutional blocks and `Dropout(0.5)` after the Dense(256) layer — forcing the network to develop redundant and distributed feature representations rather than relying on specific neurons. This prevented co-adaptation, where neurons become overly dependent on each other's outputs, which is a primary cause of overfitting on small or low-diversity datasets like ours. The evidence of Dropout's effectiveness was the minimal gap between training accuracy (90.40%) and validation accuracy (96.70%) in the LW4 enhanced model — indicating strong generalization with no significant overfitting despite training on only 4,000 images across 20 classes.

**8. How did Early Stopping prevent overfitting?**

Answer: Early Stopping monitored `val_loss` during training and automatically halted training when it failed to improve for 5 consecutive epochs, restoring the best weights from **Epoch 5** (val_accuracy: 96.70%, val_loss: 0.0644). Without Early Stopping, the model would have continued training through Epoch 20, risking the memorization of training-specific patterns as the optimizer made increasingly fine-grained adjustments to already well-tuned weights. In the LW4 training results, training stopped at Epoch 10 with best weights restored from Epoch 5 — demonstrating that continuing beyond the optimal point would have degraded validation performance rather than improved it, as the slight val_loss increase from Epoch 5 onward confirmed.


### C. Performance Comparison

**9. What improvements were observed after modifying the model?**

Answer: The LW4 enhanced model showed clear and measurable improvements across all metrics compared to the LW3 baseline:

| Metric | LW3 Baseline | LW4 Enhanced | Change |
|--------|-------------|--------------|--------|
| Training Accuracy | 80.23% | **90.40%** | ⬆️ +10.17% |
| Training Loss | 0.5330 | **0.2867** | ⬇️ improved |
| Validation Accuracy | 93.20% | **96.70%** | ⬆️ +3.50% |
| Validation Loss | 0.2215 | **0.0644** | ⬇️ improved |

The enhanced model trained in only 10 epochs (vs. 30 in LW3) before Early Stopping triggered, yet achieved higher accuracy — indicating the architectural improvements (larger Conv filters starting at 32, Dense(256) instead of Dense(128), lower learning rate of 0.0001) made each epoch more efficient and effective. Both models achieved the **Good to Excellent** benchmark rating, with the LW4 enhanced model firmly in the **Excellent** category on all validation metrics.

**10. Which enhancement contributed the most to performance improvement? Why?**

Answer: The **lower base learning rate (0.0001) combined with ReduceLROnPlateau scheduling** contributed the most to the performance improvement. A learning rate of 0.0001 (vs. 0.001 in LW3) forced the optimizer to make smaller, more precise weight updates — preventing it from overshooting the optimal weight values that define sharp class boundaries between visually similar species like the four *Agaricus* varieties. This careful optimization strategy enabled the model to reach 93.80% validation accuracy as early as Epoch 4 and peak at **96.70%** by Epoch 5, compared to LW3 where the model required 29 epochs to reach 93.20%. The precision of the lower learning rate was the key factor that allowed all other architectural improvements (BatchNorm, larger filters, Dense(256)) to fully contribute to performance.

**11. Did the gap between training and validation accuracy decrease? Explain.**

Answer: In the LW4 enhanced model, the training-validation accuracy gap was **6.30%** (training: 90.40%, validation: 96.70%), where validation accuracy exceeded training accuracy — a pattern caused by the aggressive Dropout(0.4/0.5) suppressing training scores while the model generalized strongly on validation data. Compared to LW3 where the gap was **12.97%** (training: 80.23%, validation: 93.20%), the LW4 gap decreased significantly. This reduction indicates stronger and more balanced learning — the higher base Conv filters (32→64→128 vs. 16→32→128) and larger Dense(256) layer gave the model enough capacity to learn richer feature representations during training, bringing training accuracy closer to validation accuracy while simultaneously pushing validation accuracy higher.


### D. Explainability (Grad-CAM Integration)

**12. How did Grad-CAM help in understanding model predictions?**

Answer: Grad-CAM (Gradient-weighted Class Activation Mapping) helped understand model predictions by generating a heatmap that visualized which spatial regions of the mushroom image most strongly influenced the model's classification decision. It computed the gradients of the predicted class score with respect to the feature maps of the last convolutional layer, then weighted and averaged those feature maps to produce a coarse localization map. Applied to the LW3 baseline model, the Grad-CAM overlay revealed which parts of the mushroom — cap, gills, stem, or background — the model prioritized when making its prediction. This moved evaluation beyond just accuracy numbers, providing visual confirmation of whether the model was reasoning about biologically meaningful features or exploiting irrelevant image artifacts.

**13. Did the improved model focus on more relevant regions? Provide evidence.**

Answer: The Grad-CAM heatmap overlay showed activation concentrated on the mushroom's cap and stem regions — the most biologically distinctive parts of each species — rather than on the image background or surrounding forest floor. This is consistent with the model's strong validation accuracy of 93.20% (LW3) and 96.70% (LW4), which would not be achievable if the model were relying on background features that vary randomly across images. A model exploiting irrelevant background regions would produce scattered or background-centered heatmaps and would fail to generalize across the augmented training images where backgrounds were intentionally varied through brightness and contrast transformations. The focused heatmap on mushroom-specific regions provides visual evidence that the model learned biologically meaningful features.

**14. Why is explainability important in real-world AI applications?**

Answer: In real-world applications — especially safety-critical ones like mushroom identification where a misclassification between *Amanita muscaria* (toxic) and *Agaricus campestris* (edible) could result in serious harm or death — it is not sufficient for a model to simply achieve high accuracy. Explainability tools like Grad-CAM allow domain experts (mycologists, medical professionals) to verify that the model is making decisions based on relevant biological features rather than spurious correlations in the training data. This builds trust and enables error diagnosis: if Grad-CAM reveals the model is focusing on the background instead of the mushroom cap, developers know to improve the dataset or preprocessing pipeline before deployment. Explainability is also increasingly required by regulation in high-stakes AI systems across healthcare, food safety, and environmental monitoring — making it an essential component of responsible AI development beyond academic performance metrics.
