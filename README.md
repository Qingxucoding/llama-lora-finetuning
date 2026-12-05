# Llama 低秩微调

基于固定版本的 Llama 3.2 1B 搭建参数高效微调、验证选择和批量推理流程。

## 实现

- 用 PEFT 为注意力的 Q/K/V/O 投影加入 LoRA，固定模型版本、数据指纹和训练配置。
- 使用 PyTorch、Transformers 与 bitsandbytes，记录训练进度和验证生成指标，按固定验证样本选择 checkpoint 和解码设置。
- 原始训练配置为 LoRA rank 64、学习率 5e-5、3 个训练轮次。Notebook 包含预测格式检查和运行产物导出。

## 查看方式

打开 [微调 Notebook](llama_lora_finetuning.ipynb)。查看用 Kaggle CUDA 环境编写的设备、依赖和配置单元。原流程要求兼容 CUDA 的单卡、指定模型快照及与 Notebook 中指纹匹配的两份获准访问的 CSV。用 `LLAMA_DATA_DIR` 指向含 `train_data.csv`、`test_data.csv` 的目录。可用 `LLAMA_MODEL_DIR` 指定已下载的匹配模型快照。基础权重为 Hugging Face 上的 `NousResearch/Llama-3.2-1B`，其分发遵循模型来源的条款。

源码包提供训练和推理流程。历史数据、预测、训练权重与平台结果由原始归档保存；公开包可阅读代码，完整实验需另行具备匹配输入。
