# Validation-only explanations

All six models: jointly permuted blocks of 32 CNN channels, measured by validation macro-F1 drop. All families use identical permutations in the original 960-dimensional embedding space. Native projection is applied after this perturbation. Blocks are arbitrary latent channel indices, not named bottle properties. Negative drops are retained in CSV.

Linear and retained-native heads: Grad-CAM at the last convolution; the native resolution is 7x7 for input 224.

RBF-SVM: 4x4 input occlusion grid. Each patch is replaced by RGB 128 and the entire CNN+SVM prediction is recomputed. Heatmaps display positive drops in the original predicted-class OVR decision score; signed values are saved separately. Decision scores are not probabilities. This is not Grad-CAM.

These are diagnostics on the validation photos, not causal proof of background reliance. Occluded images can be out of distribution, particularly with transparent PET. Correlated channels can make permutation importance unstable. No test-based fitting or model selection occurs here.
