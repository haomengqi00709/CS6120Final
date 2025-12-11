# Understanding Your Baseline Results

## 📊 Phase 1: Custom Dataset ✅

**Status**: Success - Dataset exists and validated

**What this means:**
- Your custom dataset (`data/custom_dataset.jsonl`) is ready
- Contains 213 instruction-response pairs about Jason Hao
- Format is valid and ready for fine-tuning

**Next step**: This dataset will be used in Phase 3 for LoRA fine-tuning.

---

## 📊 Phase 2: Baseline Evaluation Results

### 1. SST-2 Sentiment Classification

**Accuracy: 85.32%** (744 correct out of 872 samples)

**What this means:**
- ✅ **Good performance!** The model correctly classifies sentiment 85% of the time
- This is well above random chance (50%)
- The model can distinguish between positive and negative sentiment reasonably well

**Interpretation:**
- **Baseline performance**: This is your model's performance BEFORE LoRA fine-tuning
- **After LoRA**: You'll compare this to see if fine-tuning improves or hurts sentiment understanding
- **Expected change**: Fine-tuning on your custom dataset might slightly decrease this (catastrophic forgetting) or maintain it (good retention)

**Sample results show:**
- Model is generating clean responses: `"Positive."` or `"Negative."`
- Classification is working correctly

---

### 2. WikiText-2 Perplexity

**Average Perplexity: 964.88** ⚠️
**Median Perplexity: 53.34** ✅
**Range: 6.17 to 53,664**

**What this means:**
- ⚠️ **High average perplexity** - The average is very high (bad)
- ✅ **Reasonable median** - Most samples have reasonable perplexity (~53)
- 📊 **High variance** - Some samples have extremely high perplexity (outliers)

**Interpretation:**
- The **median (53.34)** is more representative than the average
- A perplexity of ~50-60 is reasonable for a 0.5B model
- The high average is caused by outliers (some samples with perplexity >50,000)
- This suggests:
  - Model handles most text reasonably well
  - Some specific text samples cause issues (possibly formatting, special characters, or very long sequences)

**What perplexity means:**
- **Lower = Better** (model is more confident/accurate)
- **Typical ranges**:
  - Good: 10-50
  - Acceptable: 50-100
  - Poor: >100
- Your median of 53 is in the acceptable range

**Why the high average?**
- A few samples with extremely high perplexity skew the average
- This is common with small models on diverse text
- The median (53.34) is a better metric to focus on

---

### 3. Probing Analysis

**Best Layer: Layer 15** (out of 28 layers)

**What this means:**
- Probing trains a simple classifier (logistic regression) on hidden states from each layer
- **Layer 15** has the best accuracy for sentiment classification
- This tells you **where in the model** sentiment information is most clearly encoded

**Interpretation:**
- **Early layers (0-5)**: Lower-level features (words, syntax)
- **Middle layers (6-15)**: Semantic understanding, task-specific features
- **Late layers (16-27)**: High-level reasoning, output preparation

**Layer 15 being best suggests:**
- Sentiment information is well-encoded in the middle-to-late layers
- The model has learned to represent sentiment clearly by this point
- After LoRA fine-tuning, you'll compare if this changes

**What to look for after LoRA:**
- Does the best layer change? (indicates representation shift)
- Do probing accuracies increase? (better sentiment encoding)
- Do they decrease? (possible catastrophic forgetting)

---

## 📈 Summary Table

| Metric | Value | Interpretation | Status |
|--------|-------|----------------|--------|
| **SST-2 Accuracy** | 85.32% | Good sentiment classification | ✅ Good |
| **WikiText-2 PPL (median)** | 53.34 | Acceptable language modeling | ✅ Acceptable |
| **WikiText-2 PPL (avg)** | 964.88 | Skewed by outliers | ⚠️ Use median |
| **Best Probing Layer** | Layer 15/28 | Sentiment encoded in mid-late layers | ✅ Informative |

---

## 🎯 What These Results Tell You

### Before LoRA Fine-tuning:
1. ✅ Model has good sentiment understanding (85% accuracy)
2. ✅ Model has reasonable language modeling (median PPL ~53)
3. ✅ Sentiment is best encoded in Layer 15

### What to Compare After LoRA:
1. **SST-2 Accuracy**: 
   - **Same/Better** → Model retained sentiment capability ✅
   - **Worse** → Possible catastrophic forgetting ⚠️

2. **WikiText-2 Perplexity**:
   - **Same/Better** → Model retained language modeling ✅
   - **Worse** → Possible fluency loss ⚠️

3. **Probing Best Layer**:
   - **Same layer** → Representation structure unchanged
   - **Different layer** → Fine-tuning changed internal representations
   - **Higher accuracy** → Better sentiment encoding
   - **Lower accuracy** → Possible degradation

---

## 📝 Next Steps

1. **Phase 3: LoRA Fine-tuning**
   - Fine-tune on your custom dataset (213 examples about Jason Hao)
   - This will teach the model personalized knowledge

2. **Phase 4: Post-Finetuning Evaluation**
   - Re-run all three evaluations
   - Compare results to these baselines

3. **Phase 5: Visualization**
   - Create plots showing before/after comparisons
   - Analyze which layers changed most

---

## 🔍 Detailed Files

For more details, check:
- `outputs/eval_baseline/sst2_results.json` - Full SST-2 results
- `outputs/eval_baseline/wikitext2_ppl.json` - Full perplexity stats
- `outputs/eval_baseline/probing_results.json` - Layer-by-layer probing accuracies

