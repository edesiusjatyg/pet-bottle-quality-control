# Label context and resolution ablation

Selected by TRAIN CV: **guarded_bottle_320**.

Frozen pretrained MobileNetV3 + frozen native projection; only the 5124-parameter output is trained. Identical parent CV and augmentation policy. Selection does not use validation or test. Label context uses full ROI width and vertical range 12–82%, preserving body reference. Guarded variants return the full photograph when ROI axis is unknown. Validation is not independent after prior development; fresh independent photos are needed for final evaluation.

```csv
model,learning_rate,cv_macro_f1,train_macro_f1,train_accuracy,val_macro_f1,val_accuracy
bottle_224,0.003,0.7870767195767195,1.0,1.0,0.9177018633540374,0.9148936170212766
bottle_320,0.001,0.7976370851370851,0.9847926267281106,0.9838709677419355,0.8550316406852909,0.851063829787234
guarded_bottle_224,0.003,0.7698941798941799,1.0,1.0,0.8359962406015038,0.8297872340425532
guarded_bottle_320,0.001,0.8028354978354978,0.9847926267281106,0.9838709677419355,0.8550316406852909,0.851063829787234
label_context_224,0.003,0.801415343915344,1.0,1.0,0.8570464767616192,0.851063829787234
label_context_320,0.003,0.7860233285233285,1.0,1.0,0.8339470217044588,0.8297872340425532
```
