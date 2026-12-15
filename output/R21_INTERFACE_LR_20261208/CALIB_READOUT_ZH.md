# 接口学习率：三种子CALIB选择

一个接口/分组的三种子共用所选学习率，不选最佳种子。

|接口/分组|3e-5 CALIB三种子|3e-6 CALIB三种子|所选LR|
|---|---|---|---:|
|target_single/semantic|114/128/139|135/137/132|3e-06|
|target_single/shared|133/137/137|137/137/134|3e-06|
|target_single/type|137/131/137|135/139/134|3e-06|
|target_pair/semantic|136/136/135|122/133/131|3e-05|
|target_pair/shared|134/133/130|132/128/124|3e-05|
|target_pair/type|105/132/134|130/131/135|3e-06|
