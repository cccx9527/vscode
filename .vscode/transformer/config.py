import torch
"""
模型超参数
决定模型架构
"""
d_model=512
n_heads=8
n_layers=6
d_k=64
d_v=64
d_ff=2048
dropout=0.1

"""
词汇表和标记配置
涉及预处理 分词
"""
src_vocab_size=32000
tgt_vocab_size=32000
padding_idx=0
bos_idx=2
eos_idx=3
"""
训练配置
"""
batch_size =32
epoch_num=3
lr=3e-4
"""
文件路径
"""

data_dir="./transformer/data"
train_data_path="./transformer/data/train.json"
dev_data_path="./transformer/data/dev.json"
test_data_path="./transformer/data/test.json"
test__data_path=test_data_path

model_path="transformer/wight"
test_model_path="transformer/wight"
test__model_path=test_model_path

"""
运行设备
"""
gpu_id="0"
device_id=[0]

if gpu_id !="":
    device=torch.device(f"cuda:{gpu_id}")
else:
    device = torch.device("cpu")
